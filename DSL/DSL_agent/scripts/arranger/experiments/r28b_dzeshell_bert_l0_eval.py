"""Prepare, execute and independently verify the nine R28b Layer 0 instances."""

import argparse
from collections import Counter
from contextlib import ExitStack
import gc
from json import JSONDecodeError
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from arranger.runners.slurm_a800 import (
    SlurmA800Config, build_srun_command, resolve_slurm_environment, validate_toolchain_binaries,
)
from . import r27a_bert_base_t128_eval as prior

ARMS = prior.ARMS
CORE, LINEAR, O_LN1, FFN, LN2 = ARMS
INSTANCES = {
    CORE: (("layer_0", 0, None),),
    LINEAR: prior.INSTANCES[LINEAR],
    O_LN1: (("layer_0", 0, None),),
    FFN: tuple((f"l0_s{i}", 0, i) for i in range(3)),
    LN2: (("layer_0", 0, None),),
}
SAMPLES = 256
MODES = {arm: "rescale_only" if arm == CORE else "off" for arm in ARMS}
COMPONENTS = ("profile", "calibrate", "heldout", *(f"repack_{arm}" for arm in ARMS), *ARMS, "ffn_reconstruction")
DEFAULT_OUTPUT = prior.DEFAULT_OUTPUT.with_name("r28b")
BASELINE = prior.DEFAULT_OUTPUT / "revised/a800-summary.json"
RSS_LIMIT = 4 * 2**30
read, write = prior.read, prior.write


def _ffn_sum(parts):
    first, second, third = parts
    if first.shape != second.shape or first.shape != third.shape:
        raise ValueError("FFN shards must produce the same output geometry")
    return first + second + third


def _profile(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.experiments.r26b_bert_base_t128_eval import _layer_weights
    from arranger.transformer_tensor import run

    manifest = read(args.model / "split_manifest.json")
    keys = ("calibration_split", "heldout_split", "confirm_sample_reads", "report_sample_reads")
    if tuple(manifest[key] for key in keys) != ("train[0:256]", "train[256:512]", 0, 0):
        raise ValueError("Invalid authorized BERT split")
    attn, ffn = bert.BLOCKS
    bound = _layer_weights(args.model)[0]
    programs = {arm: parse(bert._source(arm)) for arm in bert.BLOCKS}
    ranges = {arm: {} for arm in bert.BLOCKS}
    projects = {attn: {"q": "q", "k": "k", "v": "v", "a": "ctx"}, ffn: {"o": "ffn_proj"}}
    directory = args.output / "exact-inputs"
    directory.mkdir()
    fields = ("attn", "ffn", "q", "k", "v", "ctx", "ffn_proj")
    shape = (SAMPLES, prior.LENGTH, prior.WIDTH)
    for split, prefix in (("calibration", "cal"), ("heldout", "held")):
        inputs = bert._data(args.model, split)
        with ExitStack() as stack:
            files = {name: stack.enter_context((directory / f"{prefix}_{name}_l0.npy").open("wb"))
                     for name in fields}
            for handle in files.values():
                np.lib.format.write_array_header_1_0(
                    handle, dict(descr=np.dtype(np.float64).str, fortran_order=False, shape=shape)
                )

            def save_projection(op, value):
                name = projects[arm].get(op.outputs[0])
                if name is not None:
                    np.asarray(value, dtype=np.float64).tofile(files[name])

            for start in range(0, SAMPLES, 4):
                rows = slice(start, start + 4)
                state = inputs["x"][rows]
                for arm in bert.BLOCKS:
                    np.asarray(state, dtype=np.float64).tofile(files["attn" if arm == attn else "ffn"])
                    values = dict(x=state, mask=inputs["mask"][rows]) if arm == attn else dict(x=state)
                    state = run(programs[arm], bound[arm], values, act_mode="exact",
                                observer=bert._ranges(ranges[arm]) if split == "calibration" else None,
                                step_observer=save_projection)
        del inputs
    weights = args.output / "weights"
    weights.mkdir()
    np.savez(weights / "attn_l0.npz", **bound[attn])
    full_ffn = {key: bound[ffn][key] for key in ("ffn.w1", "ffn.b1", "ffn.w2")}
    if full_ffn["ffn.w1"].shape != (3072, 768) or full_ffn["ffn.w2"].shape != (768, 3072):
        raise ValueError("Expected the complete 3072-channel Layer 0 FFN")
    np.savez(args.output / "full-ffn-weights.npz", **full_ffn)
    for arm, instances in INSTANCES.items():
        for name, _, unit in instances:
            if arm == LINEAR:
                named = {key: bound[attn][f"attn.{unit}.{key}"] for key in ("w", "b")}
            elif arm == LN2:
                named = {key: bound[ffn][key] for key in ("ln2.w", "ln2.b")}
            elif arm == FFN:
                span = slice(unit * prior.FFN_WIDTH, (unit + 1) * prior.FFN_WIDTH)
                named = {"ffn.w1": full_ffn["ffn.w1"][span], "ffn.b1": full_ffn["ffn.b1"][span],
                         "ffn.w2": full_ffn["ffn.w2"][:, span]}
            else:
                kind = bert.ARM_CORE_ATTN if arm == CORE else bert.ARM_O_LN1
                named = bert._module_weights(kind, bound, None)
            np.savez(prior._weights_path(args.output, arm, name), **named)
    write(args.output / "layer0-profile.json", ranges)
    return dict(layer=0, calibration_samples=SAMPLES, heldout_samples=SAMPLES)


def _load_weights(path):
    with np.load(path, allow_pickle=False) as weights:
        return {key: weights[key] for key in weights.files}


def _calibrate(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.transformer_tensor import run

    root = args.output
    profile = read(root / "layer0-profile.json")
    params = bert._attention_parameters(profile[bert.ARM_ATTN], adaptive=False)
    params.update(inv_degree=11, final_degree=30)
    program = parse(bert._source(bert.ARM_ATTN, **params))
    x = bert._cached_input(root, "cal", bert.ARM_ATTN, 0)
    masks = bert._data(args.model, "calibration")["mask"]
    weights = _load_weights(root / "weights/attn_l0.npz")
    ranges = {}
    for start in range(0, SAMPLES, 4):
        rows = slice(start, start + 4)
        run(program, weights, dict(x=x[rows], mask=masks[rows]), act_mode="exact", observer=bert._ranges(ranges))
    attention = bert._source(bert.ARM_ATTN, **bert._finish_attention(params, ranges))
    for arm, instances in INSTANCES.items():
        for name, _, _ in instances:
            source, _, frozen = bert._freeze(prior._module_source(arm, attention, profile))
            prior._program_path(root, arm, name).write_text(source)
            write(prior._frozen_path(root, arm, name), frozen)
    return dict(instances=sum(map(len, INSTANCES.values())), calibration_samples=SAMPLES)


def _heldout(args):
    # The frozen R27a verifier has no instance argument. Restrict it inside this isolated worker.
    with patch.object(prior, "INSTANCES", INSTANCES):
        return prior._heldout(args)


def _emit(args, arm):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import _rebound_tape, _template_payloads
    from arranger.experiments.r26a_bert_base_t128_eval import _fixture, _l2
    from arranger.export.template_reuse import capture_package_template

    root, mode = args.output, MODES[arm]
    repacked = read(root / f"repack_{arm}-metrics.json")
    destination = root / "staged" / arm / mode
    template = INSTANCES[arm][0][0]
    base = destination / "packages" / template
    shutil.copytree(root / repacked["package"], base)
    trace = destination / "trace"
    options = dict(prior.TEMPLATE, s2c_lazy_mulcc=mode)
    for name, _, _ in INSTANCES[arm]:
        path = prior._weights_path(root, arm, name)
        np.savez(path, **{key: np.asarray(array, dtype=np.float64) for key, array in _load_weights(path).items()})
    weights = prior._weights_path(root, arm, template)
    started = perf_counter()
    with (destination / "emit.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(base / "trace_model.py"), "--weights", str(weights),
                        "--output-dir", str(trace), "--s2c-lazy-rescale", "--s2c-alap-levels",
                        "--rotation-policy", "direct", "--s2c-lazy-mulcc", mode],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = perf_counter() - started
    tape = _trace_instructions(trace / "trace_model.mlir.gz")
    boots = read(trace / "agent_boot_trace.json")
    ops = Counter(row[1] for row in tape[0])
    keys = read(trace / "trace_rotation_summary.json")["distinct_offsets"]
    inputs = len({v for _, _, operands, _ in tape[0] for v in operands if v.startswith("%arg")})
    graph = (len(boots), ops["mulcc"], ops["rescalec"], ops["rotatec"], keys,
             sum(row.get("atten_factor", 1) for row in boots))
    if not (len(boots) == ops["bootstrapc"] == repacked["boots"] == prior.BOOT_COUNTS[arm]
            and inputs == prior.INPUT_COUNTS[arm] and len(tape[2]) == 3):
        raise ValueError(f"{arm}: emitted interface or Boot count differs")

    def replay(name, program_tape, package):
        rows = {}
        fixtures = prior._packed_refs(root, arm, name, package)
        samples = destination / "samples" / name
        actuals = []
        for tag, (slot_inputs, expected) in zip(prior.REP4_TAGS, fixtures, strict=True):
            actual, peaks = _replay_trace(program_tape, slot_inputs)
            delta = np.abs(actual - expected)
            if (not np.all(delta <= 1e-12 + 1e-12 * np.abs(expected))
                    or len(peaks) != len(boots) or max(peaks.values(), default=0) > .85):
                raise ValueError(f"{arm}/{name}/{tag}: ideal replay or Boot peak failed")
            rows[tag] = dict(max_abs_error=float(delta.max()), sites=len(peaks),
                             max_boot_peak=max(peaks.values(), default=0.0), math_pass=True,
                             sites_over_0p90=0, sites_over_1p00=0)
            if arm == FFN:
                actuals.append(np.stack(actual))
            write(samples / f"{tag}.json", _fixture(slot_inputs, expected))
        if actuals:
            np.save(samples / "ideal-output.npy", np.stack(actuals), allow_pickle=False)
        quantization = _quantize_trace(program_tape)
        quantization["relative_l2"] = {
            tag: _l2(_replay_trace(program_tape, slot_inputs)[0], expected)
            for tag, (slot_inputs, expected) in zip(prior.REP4_TAGS, fixtures, strict=True)
        }
        if not all(np.isfinite(v) and v <= 1e-3 for v in quantization["relative_l2"].values()):
            raise ValueError(f"{arm}/{name}: 28-bit replay gate failed")
        write(samples / "sparse-encode-audit.json", quantization)
        return rows, quantization["relative_l2"]

    with TemporaryDirectory(prefix="constants-", dir=destination) as directory:
        payloads = Path(directory) / "all-encodes.f64"
        structure = (tape[0], tape[2], tape[3])
        _template_payloads(tape, payloads)
        first, first_encoding = replay(template, tape, base)
        del tape
        gc.collect()
        captured = capture_package_template(base, weights, **options)
        signature = captured["structure_signature"]
        if captured["encode_count"] != ops["encode"] or captured["earth_boots"] != boots:
            raise ValueError(f"{arm}: emitted and captured template differ")
        del captured
        gc.collect()
        cases, quantization, bindings = {template: first}, {template: first_encoding}, {}
        for name, _, _ in INSTANCES[arm][1:]:
            target = destination / "packages" / name
            prior.build_rebind_package(base, prior._program_path(root, arm, name).read_text(),
                                       read(prior._frozen_path(root, arm, name)), target,
                                       feature_major=arm != CORE)
            captured = capture_package_template(target, prior._weights_path(root, arm, name), **options)
            if (captured["structure_signature"] != signature or captured["encode_count"] != ops["encode"]
                    or captured["earth_boots"] != boots):
                raise ValueError(f"{arm}/{name}: template signature or Boot contract differs")
            rebound, changed = _rebound_tape(structure, captured, payloads)
            bindings[name] = dict(changed_encodes=changed, replace_fraction=changed / ops["encode"])
            del captured
            cases[name], quantization[name] = replay(name, rebound, target)
            del rebound
            gc.collect()
    result = dict(graph=graph, inputs=inputs, outputs=3, encodes=ops["encode"], emit_wall_s=wall,
                  relinearize=ops["relinearize"], lazy_mulcc_mode=mode, template_signature=signature,
                  bindings=bindings, layers=cases, quantization=quantization)
    write(destination / "graph.json", result)
    return result


def _ffn_reference(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.kernels.layout import MultiTokenLayout, unpack_sequence
    from arranger.transformer_tensor import run

    root = args.output
    names = [name for name, _, _ in INSTANCES[FFN]]
    sources = [prior._program_path(root, FFN, name).read_text() for name in names]
    frozen = [read(prior._frozen_path(root, FFN, name)) for name in names]
    if len(set(sources)) != 1 or any(f != frozen[0] for f in frozen[1:]):
        raise ValueError("FFN shards must share one program and GELU approximation")
    program = parse(sources[0])
    full = _load_weights(root / "full-ffn-weights.npz")
    shards = [_load_weights(prior._weights_path(root, FFN, name)) for name in names]
    for key, axis in (("ffn.w1", 0), ("ffn.b1", 0), ("ffn.w2", 1)):
        if not np.array_equal(np.concatenate([w[key] for w in shards], axis=axis), full[key]):
            raise ValueError(f"FFN shards do not cover the full tensor {key}")
    reps = read(root / "rep4_manifest.json")
    positions = [row["position"] for row in reps]
    exact_rep, approx_rep = {}, {}
    x = np.load(root / "exact-inputs/held_ffn_l0.npy", mmap_mode="r", allow_pickle=False)
    masks = bert._data(args.model, "heldout")["mask"].astype(bool)
    l2 = dict(all=[], active=[])
    reconstruction = dict(exact=0., approx=0.)
    violations = Counter()
    for start in range(0, SAMPLES, 2):
        rows = slice(start, start + 2)
        inputs = dict(x=x[rows])
        exact = run(program, full, inputs, act_mode="exact")
        approximate = bert._frozen_forward(program, full, inputs, frozen[0], violations)
        shard_exact = _ffn_sum([run(program, w, inputs, act_mode="exact") for w in shards])
        shard_approx = _ffn_sum([
            bert._frozen_forward(program, w, inputs, frozen[0], Counter()) for w in shards
        ])
        reconstruction["exact"] = max(reconstruction["exact"], float(np.abs(exact - shard_exact).max()))
        reconstruction["approx"] = max(reconstruction["approx"], float(np.abs(approximate - shard_approx).max()))
        for i, (reference, actual, mask) in enumerate(zip(exact, approximate, masks[rows], strict=True), start):
            l2["all"].append(bert._l2(actual, reference))
            l2["active"].append(bert._l2(actual[mask], reference[mask]))
            if i in positions:
                exact_rep[i], approx_rep[i] = reference.copy(), actual.copy()
    exact = np.stack([exact_rep[i] for i in positions])
    approximate = np.stack([approx_rep[i] for i in positions])
    layout = MultiTokenLayout(prior.SLOTS, prior.LENGTH, prior.WIDTH, prior.DENSE_STRIDE, feature_major=True)
    ideal = [
        np.load(root / "staged" / FFN / MODES[FFN] / "samples" / name / "ideal-output.npy", allow_pickle=False)
        for name in names
    ]
    reconstructed = np.stack([unpack_sequence(_ffn_sum(parts), layout) for parts in zip(*ideal, strict=True)])
    distributions = {scope: bert._distribution(values) for scope, values in l2.items()}
    measured = dict(channels=3072, heldout_samples=SAMPLES, ideal_samples=4,
                    projection="bias-free increment; output bias is included in the frozen LN2 input",
                    plaintext_max_abs=reconstruction, relative_l2=distributions, violations=dict(violations),
                    ideal_max_abs=float(np.abs(reconstructed - approximate).max()))
    write(root / "ffn-reconstruction-metrics.json", measured)
    if (max(reconstruction.values()) > 1e-12 or measured["ideal_max_abs"] > 1e-12
            or len(violations) != 1 or any(violations.values())
            or any(row["median"] > .001 or row["max"] > .002 for row in distributions.values())):
        raise ValueError("Full FFN plaintext or ideal reconstruction failed")
    np.savez(root / "refs/full-ffn.npz", exact=exact, approx=approximate, residual=x[positions])
    return measured


def _worker(args):
    component = args.component
    actions = dict(profile=_profile, calibrate=_calibrate, heldout=_heldout,
                   ffn_reconstruction=_ffn_reference)
    record = dict(component=component)
    started = perf_counter()
    try:
        if component in actions:
            result = actions[component](args)
        elif component.startswith("repack_"):
            result = prior._repack(args, component.removeprefix("repack_"))
        else:
            result = _emit(args, component)
        record.update(status="complete", metrics=result)
    except Exception as error:
        record.update(status="blocked", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record.update(wall_s=perf_counter() - started,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output / f"{component}.json", record)


def _prepare(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if sys.platform != "darwin" or any(os.environ.get(key) != "1" for key in prior.THREADS):
        raise ValueError("Mac preparation requires the specified single-thread environment")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    baseline = read(args.r27a_summary)["comparison"]["r27a"]
    if abs(baseline["online_ms"] - 9893.507776) > .01 or baseline["native_boots"] != 31:
        raise ValueError("R27a comparison evidence differs from the specified baseline")
    command = [sys.executable, "-B", "-m", __spec__.name, "_worker", "--model", str(args.model),
               "--output", str(root)]
    components = {}
    summary = dict(status="R28B_MAC_BLOCKED", components=components, confirm_sample_reads=0,
                   report_sample_reads=0, formal_security="NOT_MET")
    try:
        for component in COMPONENTS:
            print(f"{component} starting", flush=True)
            report = components[component] = run_component(root, command, component)
            print(f"{component} {report['status']} RSS {report['guard_peak_rss_bytes'] / 2**30:.3f} GiB",
                  flush=True)
            if report["status"] != "complete" or report["guard_peak_rss_bytes"] > RSS_LIMIT:
                return 1
        arms = {arm: components[arm]["metrics"] for arm in ARMS}
        if sum(len(rows) for case in arms.values() for rows in case["layers"].values()) != 36:
            raise ValueError("Expected exactly 36 confirmed ideal replays")
        stage = root / "stage"
        stage.mkdir()
        for arm in ARMS:
            shutil.move(root / "staged" / arm, stage / arm)
        for name in ("weights", "refs"):
            shutil.copytree(root / name, stage / name)
        shutil.copy2(root / "rep4_manifest.json", stage)
        write(stage / "r27a-baseline.json", baseline)
        write(stage / "selection.json", dict(status="R28B_MAC_PASS", arms=arms))
        summary.update(status="R28B_MAC_PASS", samples=36, instances=9,
                       peak_rss_bytes=max(v["guard_peak_rss_bytes"] for v in components.values()))
        return 0
    finally:
        write(root / "mac-summary.json", summary)
        print(summary["status"], flush=True)


def _selection(stage):
    saved = read(stage / "selection.json")
    reps = read(stage / "rep4_manifest.json")
    if (saved["status"] != "R28B_MAC_PASS" or set(saved["arms"]) != set(ARMS)
            or tuple(row["tag"] for row in reps) != prior.REP4_TAGS
            or len({row["position"] for row in reps}) != 4):
        raise ValueError("Expected the admitted R28b stage")
    for arm, row in saved["arms"].items():
        if (row["lazy_mulcc_mode"] != MODES[arm] or row["graph"][0] != prior.BOOT_COUNTS[arm]
                or set(row["layers"]) != {name for name, _, _ in INSTANCES[arm]}):
            raise ValueError(f"{arm}: staged instances, mode or Boot count differ")
    return saved["arms"]


def stage_verdict(arms, selection, baseline, reconstruction):
    limits = {CORE: (.015, .001, 45), LINEAR: (1e-5, .0001, 25), O_LN1: (.005, .0005, 32),
              FFN: (.005, .0005, 58), LN2: (.005, .0005, 22)}
    baseline_keys = dict(zip(ARMS, ("core_attn_ms", "qkv_ms", "o_res_ln1_ms", "ffn_ms", "ln2_ms"), strict=True))
    if set(arms) != set(ARMS) or set(selection) != set(ARMS) or set(reconstruction) != set(prior.REP4_TAGS):
        raise ValueError("Incomplete arms or full FFN reconstruction")
    bundles, summaries, comparison, gates = set(), {}, {}, {}
    samples = native = original = compilations = rebindings = 0
    for arm in ARMS:
        names = [name for name, _, _ in INSTANCES[arm]]
        boots = prior.BOOT_COUNTS[arm]
        expected = selection[arm]
        if set(arms[arm]) != set(names) or expected["graph"][0] != boots:
            raise ValueError(f"{arm}: missing instance or different Boot count")
        instances = {}
        for index, name in enumerate(names):
            comp = arms[arm][name]["compilation"]
            runs = arms[arm][name]["runs"]
            bundle = comp["bundle_id"]
            if (not bundle or bundle in bundles or comp["hecate_opt_invocations"] != int(index == 0)
                    or comp["boot_count"] != boots or comp["encode_count"] != expected["encodes"]
                    or set(runs) != set(prior.REP4_TAGS)
                    or (index and (comp["structure_signature"] != expected["template_signature"]
                                   or comp["boot_contract_match"] is not True))):
                raise ValueError(f"{arm}/{name}: compilation or template evidence differs")
            bundles.add(bundle)
            compilations += index == 0
            rebindings += index != 0
            values = list(runs.values())
            if any(r["native_boot_instructions"] != boots or r["host_boot_instructions"] != 0
                   or r["secret_key_assisted_refresh"] is not False or not r["boot_trace_passed"]
                   or r["rotation_keys"] != expected["graph"][4] for r in values):
                raise ValueError(f"{arm}/{name}: native Boot trace differs")
            times = np.array([r["online_execution_ms"] for r in values])
            if not np.isfinite(times).all() or (times <= 0).any():
                raise ValueError(f"{arm}/{name}: invalid runner timings")
            relative = {key: max(r[key] for r in values) for key in prior.L2}
            cosine = {key: min(r[key] for r in values) for key in prior.COSINE}
            imag = max(r["rel_max_imag"] for r in values)
            peak = max(r["allocated_peak_bytes"] for r in values)
            max_l2, max_imag, max_gib = limits[arm]
            gates[name if arm == LINEAR or arm == FFN else arm] = dict(
                l2=max(relative[key] for key in prior.L2 if key.startswith("approx_")) <= max_l2,
                imaginary=imag <= max_imag, memory=peak <= max_gib * 2**30,
            )
            count = sum(r["original_tolerance_passed"] for r in values)
            samples += len(values)
            original += count
            native += sum(r["native_boot_instructions"] for r in values)
            instances[name] = dict(online_median_ms=float(np.median(times)), online_p95_ms=float(np.percentile(times, 95)),
                                   allocated_peak_bytes=peak, l2_max=relative, cosine_min=cosine,
                                   rel_max_imag=imag, original_tolerance_passed_count=count,
                                   compile_s=comp.get("total_compile_and_audit_s"),
                                   rebind_s=comp.get("rebind_and_audit_wall_s"), native_boots_per_sample=boots)
        measured = sum(v["online_median_ms"] for v in instances.values())
        reference = baseline[baseline_keys[arm]]
        comparison[arm] = dict(r28b_ms=measured, r27a_ms=reference, delta_ms=measured - reference)
        summaries[arm] = instances
    if (len(bundles), samples, native, compilations, rebindings) != (9, 36, 124, 5, 4):
        raise ValueError("Expected 9 bundles, 36 decodes, 124 Boots, 5 compilations and 4 rebindings")
    total = sum(values["r28b_ms"] for values in comparison.values())
    pass_ffn = all(row["passed"] for row in reconstruction.values())
    complete = total <= 10500 and pass_ffn and all(all(row.values()) for row in gates.values())
    return dict(status="R28B_A800_COMPLETE" if complete else "R28B_A800_COMPLETE_PARTIAL",
                samples=samples, native_boots=native, native_boots_per_layer=31, publish_compilations=compilations,
                zero_compile_rebindings=rebindings, original_tolerance_passed_count=original, formal_security="NOT_MET",
                summaries=summaries, gates=gates, ffn_reconstruction=reconstruction, ffn_reconstruction_passed=pass_ffn,
                cross_cluster=dict(arms=comparison, r28b_online_ms=total, r27a_online_ms=baseline["online_ms"],
                                   r27a_ffn_s2_estimated=True, r28b_ffn_s2_estimated=False,
                                   delta_ms=total - baseline["online_ms"], layer_runtime_passed=total <= 10500))


def _reconstruct_a800(stage, root):
    from arranger.experiments.r26a_bert_base_t128_eval import _l2
    from arranger.kernels.layout import MultiTokenLayout, unpack_sequence

    layout = MultiTokenLayout(prior.SLOTS, prior.LENGTH, prior.WIDTH, prior.DENSE_STRIDE, feature_major=True)
    refs = _load_weights(stage / "refs/full-ffn.npz")
    masks = np.load(stage / "refs/rep4_mask.npy", allow_pickle=False).astype(bool)
    result = {}
    for i, tag in enumerate(prior.REP4_TAGS):
        decoded_shards = []
        for name, _, _ in INSTANCES[FFN]:
            decoded = read(root / "a800-evidence" / FFN / name / tag / "decoded.json")
            slots = [np.asarray(row["real"]) for row in decoded["outputs"]]
            decoded_shards.append(unpack_sequence(slots, layout))
        delta = _ffn_sum(decoded_shards)
        residual = refs["residual"][i]
        scores = {}
        for key in ("approx", "exact"):
            reference = refs[key][i]
            for label, actual, expected in (("delta", delta, reference),
                                             ("residual", residual + delta, residual + reference)):
                for scope, a, b in (("all", actual, expected), ("active", actual[masks[i]], expected[masks[i]])):
                    a, b = a.ravel(), b.ravel()
                    scores[f"{label}_{key}_{scope}_relative_l2"] = _l2(a, b)
                    scores[f"{label}_{key}_{scope}_cosine"] = float(
                        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        scores["passed"] = all(np.isfinite(v) for v in scores.values()) and all(
            scores[f"{kind}_approx_{scope}_relative_l2"] <= .005
            for kind in ("delta", "residual") for scope in ("all", "active")
        )
        result[tag] = scores
    return result


def _smoke(root, args):
    evidence = root / "toolchain-smoke"
    libs = (args.runner.parent.parent / "lib", Path("/public/software/compiler/nvidia/cuda/11.8/lib64"),
            Path("/public/software/compiler/gcc/12.3.0/lib64"))
    os.environ["LD_LIBRARY_PATH"] = ":".join(
        [*(str(path) for path in libs), *filter(None, [os.environ.get("LD_LIBRARY_PATH")])]
    )
    info = validate_toolchain_binaries(args.hecate_opt, args.runner)
    result_path = evidence / "result.json"
    if args.resume and result_path.is_file():
        saved = read(result_path)
        if (saved.get("loaded_libraries") is not True or saved.get("binary_rebuilds") != 0
                or saved.get("toolchain") != info):
            raise ValueError("Saved toolchain smoke does not match the locked executables")
        print("Reusing verified toolchain smoke", flush=True)
        return
    evidence.mkdir(exist_ok=args.resume)
    checks = (("runner-ldd", ["ldd", str(args.runner)]),
              ("hecate-help", [str(args.hecate_opt), "--help"]),
              ("runner-usage", [str(args.runner), "--help"]))
    for label, command in checks:
        try:
            with (evidence / f"{label}.log").open("x") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f"{label}: locked toolchain smoke failed") from error
        content = (evidence / f"{label}.log").read_text(errors="replace")
        usage = label == "runner-usage" and result.returncode == 2 and "usage: runner PLAN SPEC" in content
        status_ok = result.returncode == 0 or usage
        if not status_ok or any(error in content.lower() for error in
                                ("not found", "undefined symbol", "error while loading shared libraries")):
            raise ValueError(f"{label}: locked toolchain ABI or entry check failed")
    write(result_path, dict(toolchain=info, loaded_libraries=True, binary_rebuilds=0))


def _rebind(stage, arm, name, package, target, expected, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics
    from arranger.export.template_reuse import rebind_compiled_template

    report = rebind_compiled_template(template[0], expected["template_signature"], package,
                                      prior._weights_path(stage, arm, name), target / "rebound",
                                      bundle_id=f"r28b-{arm}-{name}", audit=True,
                                      s2c_lazy_mulcc=expected["lazy_mulcc_mode"], **prior.TEMPLATE)
    path, plan, audit, native = prior._plan_evidence(target / "rebound", arm, expected)
    if (report["bundle_dir"] / "data.bin").stat().st_size > 8 * 2**30:
        raise ValueError(f"{arm}/{name}: rebound plaintext bundle exceeds 8 GiB")
    meta = dict(_binding_report(report), hecate_opt_invocations=0, bundle_id=plan["plaintext_bundle"]["id"],
                **_binding_metrics(plan, audit, template[2], template[3]))
    if meta["bundle_id"] == template[-1]["bundle_id"] or not meta["boot_contract_match"]:
        raise ValueError(f"{arm}/{name}: rebound Boot or bundle audit failed")
    return path, report["bundle_dir"], plan, audit, native, meta


def _completed_instance(target, row):
    if set(row.get("runs", {})) != set(prior.REP4_TAGS):
        return False
    try:
        compilation = read(target / "compilation.json")
        if not compilation or compilation != row.get("compilation"):
            raise ValueError(f"{target}: previous compilation differs from the saved summary")
        for tag in prior.REP4_TAGS:
            decoded = read(target / tag / "decoded.json")
            outputs = decoded.get("outputs", [])
            if (not row["runs"][tag] or decoded.get("slots_per_output") != prior.SLOTS
                    or len(outputs) != 3 or any(len(out.get(key, [])) != prior.SLOTS
                                                for out in outputs for key in ("real", "imaginary"))):
                return False
    except (FileNotFoundError, JSONDecodeError):
        return False
    return True


def _load_template(target, arm, expected, compilation):
    directory = target / "compiled"
    path, plan, audit, native = prior._plan_evidence(directory, arm, expected)
    bundle, = directory.glob("*.bundle")
    if (compilation["bundle_id"] != plan["plaintext_bundle"]["id"]
            or compilation["bundle_id"] != read(bundle / "manifest.json")["bundle_id"]
            or compilation["boot_count"] != audit["boot_count"]):
        raise ValueError(f"{arm}: saved template differs from the compiled evidence")
    return path, bundle, plan, audit, native, compilation


def _a800(args):
    from arranger.experiments.r26b_bert_base_t128_eval import _settle

    root = args.root
    stage = root / "stage"
    selection = _selection(stage)
    env = resolve_slurm_environment()
    if env["partition"] != SlurmA800Config().partition:
        raise ValueError("Run in the designated Southwest Slurm partition")
    summary = root / "a800-summary.json"
    arms, jobs = {}, []
    if args.resume:
        saved = read(summary)
        if saved["profile"] != prior.BOOT_PROFILE or saved["partition"] != env["partition"]:
            raise ValueError("Previous run used a different profile or partition")
        arms = saved["arms"]
        jobs = saved.get("job_ids", [saved["job"]])
    elif summary.exists():
        raise ValueError("Existing A800 results require --resume or a fresh output directory")
    if env["job"] not in jobs:
        jobs.append(env["job"])
    result = dict(status="R28B_A800_BLOCKED", **env, profile=prior.BOOT_PROFILE, arms=arms,
                  confirm_sample_reads=0, report_sample_reads=0, formal_security="NOT_MET",
                  binary_rebuilds=0, job_ids=jobs, slurm_jobs_created=len(jobs), slurm_jobs_cancelled=0)
    try:
        _smoke(root, args)
        write(summary, result)
        for arm in ARMS:
            expected = selection[arm]
            instances = arms.setdefault(arm, {})
            for index, (name, _, _) in enumerate(INSTANCES[arm]):
                target = root / "a800-evidence" / arm / name
                if args.resume and _completed_instance(target, instances.get(name, {})):
                    if index == 0:
                        template = _load_template(target, arm, expected, instances[name]["compilation"])
                    print(f"{arm}/{name} reused", flush=True)
                    continue
                if args.resume and target.exists():
                    if target.resolve() != root.resolve() / "a800-evidence" / arm / name:
                        raise ValueError(f"{arm}/{name}: refusing to clear a linked evidence directory")
                    instances.pop(name, None)
                    write(summary, result)
                    shutil.rmtree(target)
                print(f"{arm}/{name} starting", flush=True)
                target.mkdir(parents=True)
                package = prior._arm_path(stage, arm, expected) / "packages" / name
                _settle(env["device"])
                if index == 0:
                    template = compiled = prior._compile(args, stage, arm, package, target, expected)
                else:
                    compiled = _rebind(stage, arm, name, package, target, expected, template)
                instances[name] = prior._run_device(args, stage, arm, name, package, target,
                                                    compiled, expected, env["gpu_uuid"])
                write(summary, result)
                print(f"{arm}/{name} complete", flush=True)
        reconstruction = _reconstruct_a800(stage, root)
        result.update(stage_verdict(result["arms"], selection, read(stage / "r27a-baseline.json"), reconstruction))
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        write(summary, result)
    print(result["status"], flush=True)
    return 0


def verify_a800(output):
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _compare_metrics
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics, _compare_verdict, _payloads

    stage = output / "stage"
    selection = _selection(stage)
    recorded = read(output / "a800-summary.json")
    rows, lines = {}, []
    for arm in ARMS:
        expected = selection[arm]
        rows[arm] = {}
        for index, (name, _, _) in enumerate(INSTANCES[arm]):
            directory = output / "a800-evidence" / arm / name
            compiled = directory / ("compiled" if index == 0 else "rebound")
            _, plan, audit, native = prior._plan_evidence(compiled, arm, expected)
            meta = read(directory / "compilation.json")
            earth = read(compiled / "agent_boot_trace.json")
            manifest, = compiled.glob("*.bundle/manifest.json")
            if (meta["bundle_id"] != read(manifest)["bundle_id"]
                    or meta["bundle_id"] != plan["plaintext_bundle"]["id"]
                    or meta["boot_count"] != audit["boot_count"] or meta["encode_count"] != len(_payloads(plan))):
                raise ValueError(f"{arm}/{name}: bundle or Boot metadata differs")
            if index == 0:
                base_plan, base_audit, base_earth = plan, audit, earth
            else:
                binding = _binding_metrics(plan, audit, base_plan, base_audit)
                if earth != base_earth or any(meta[key] != value for key, value in binding.items()):
                    raise ValueError(f"{arm}/{name}: independent binding audit differs")
            package = prior._arm_path(stage, arm, expected) / "packages" / name
            moduli = read(package / "config/moduli.json")
            runs = {}
            for i, tag in enumerate(prior.REP4_TAGS):
                path = directory / tag
                fixture = read(path / "fixture.json")
                if fixture != prior._bound_fixture(stage, arm, name, tag, plan, expected):
                    raise ValueError(f"{arm}/{name}/{tag}: bound fixture differs")
                score = prior._score_device(stage, arm, name, i, path, fixture, native, moduli, expected,
                                            _independent_trace)
                if not _compare_metrics(score, recorded["arms"][arm][name]["runs"][tag]):
                    raise ValueError(f"{arm}/{name}/{tag}: independent decoded metrics differ")
                runs[tag] = score
            rows[arm][name] = dict(compilation=meta, runs=runs)
            lines.append(f"{arm}/{name}: 4 decoded samples and {4 * len(native)} native Boots verified")
    verdict = stage_verdict(rows, selection, read(stage / "r27a-baseline.json"), _reconstruct_a800(stage, output))
    if not _compare_verdict(verdict, {key: recorded[key] for key in verdict}):
        raise ValueError("Independent R28b verdict differs")
    lines.extend(("4 zero-compile rebindings verified", "4 complete 3072-channel FFN reconstructions verified",
                  verdict["status"]))
    (output / "a800-verification.log").write_text("\n".join(lines) + "\n")
    return verdict


def _launch(args):
    config = SlurmA800Config(time_limit=args.time_limit, job_name="arranger-r28b")
    argv = [
        sys.executable, "-B", "-m", __spec__.name, "a800", "--root", str(args.root),
        "--hecate-opt", str(args.hecate_opt), "--runner", str(args.runner),
    ]
    if args.resume:
        argv.append("--resume")
    command = build_srun_command(config, argv)
    return subprocess.run(command, check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("prepare", "_worker"):
        item = commands.add_parser(action)
        item.add_argument("--model", type=Path, required=True)
        item.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        if action == "prepare":
            item.add_argument("--r27a-summary", type=Path, default=BASELINE)
        else:
            item.add_argument("--component", choices=COMPONENTS, required=True)
    for action in ("a800", "launch_a800"):
        item = commands.add_parser(action)
        item.add_argument("--root", type=Path, required=True)
        item.add_argument("--hecate-opt", type=Path, required=True)
        item.add_argument("--runner", type=Path, required=True)
        item.add_argument("--resume", action="store_true")
        if action == "launch_a800":
            item.add_argument("--time-limit", default="02:00:00")
    commands.add_parser("verify_a800").add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "verify_a800":
        print(verify_a800(args.output)["status"], flush=True)
        return 0
    return {"prepare": _prepare, "_worker": _worker, "a800": _a800,
            "launch_a800": _launch}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
