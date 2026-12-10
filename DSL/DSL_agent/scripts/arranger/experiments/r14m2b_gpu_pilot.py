"""Prepare frozen R14-M2b components and audit the single-device GPU pilot."""

import argparse
from collections import Counter
from dataclasses import replace
import gc
import importlib
import inspect
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..dsl.ir import WeightRef
from ..dsl.parser import parse
from ..dsl.printer import print_program
from ..dsl.typecheck import referenced_weights
from ..backends.base import BackendError
from ..export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
from ..export.gpu_preflight import (GpuPreflightError, check_boot_level_contract,
                                    check_repack_semantics, check_vram_and_storage_budget,
                                    frozen_plain_forward, run_gpu_preflight)
from ..plan import PlanError
from .r10_paper_metrics import write_json


BERT_LAYER = ('linear', 'linear', 'linear', 'matmul', 'softmax', 'matmul', 'linear',
              'add', 'layernorm', 'linear', 'act', 'linear', 'add', 'layernorm')
SAMPLE_RANGES = {'calibration': range(1000), 'heldout': range(1000, 2000)}
QWEN_STRUCTURE_ONLY = 'PARTIAL_STRUCTURAL_COMPILED_AWAITING_SAMPLES'


def select_bert_indices(indices, attention_mask, *, split):
    allowed = SAMPLE_RANGES.get(split)
    ids = tuple(indices)
    if (allowed is None or len(set(ids)) != len(ids)
            or any(type(index) is not int or index not in allowed for index in ids)):
        raise ValueError('Only the specified SST-2 calibration or held-out split is authorized')
    mask = np.asarray(attention_mask)
    if mask.shape != (len(ids), 40) or not np.isin(mask, (0, 1)).all():
        raise ValueError('Expected the original binary 40-token masks')
    lengths = mask.sum(axis=1)
    if not np.array_equal(mask, np.arange(40) < lengths[:, None]) or np.any(lengths == 0):
        raise ValueError('Expected nonempty right-padded SST-2 samples')
    per_tier = 2 if split == 'calibration' else 1
    selected = []
    for lo, hi in ((1, 12), (13, 24), (25, 40)):
        positions = sorted(np.flatnonzero((lo <= lengths) & (lengths <= hi)), key=ids.__getitem__)
        if len(positions) < per_tier:
            raise ValueError('Missing samples in a required SST-2 length tier')
        selected.extend(int(pos) for pos in positions[:per_tier])
    return selected


def qwen_sample_policy(*, requested=False):
    if requested:
        raise ValueError('Qwen pilot requires the separately authorized presplit 23+20 text records')
    return QWEN_STRUCTURE_ONLY


def bert_layer0(program):
    prefix = program.ops[:5]
    body = program.ops[5:19]
    if (tuple(op.kind for op in prefix) != ('pack', 'pack', 'add', 'add', 'layernorm')
            or tuple(op.kind for op in body) != BERT_LAYER
            or program.params[0].shape != (1, 40, 128) or program.params[1].shape != (1, 40)
            or body[4].attrs['step_inv_iters'] != 1):
        raise GpuPreflightError('S0-REPACK-MISMATCH', 'Expected the accepted BERT Layer 0 finalist')
    embedding, = prefix[-1].outputs
    entry = replace(prefix[0], inputs=('emb',), outputs=(embedding,))
    params = (replace(program.params[0], name='emb'), program.params[1])
    layer = replace(program, name='bert_layer0', params=params, ops=(entry, prefix[1], *body),
                    outputs=body[-1].outputs)
    prelude = replace(program, ops=prefix, outputs=(embedding,))
    return parse(print_program(layer)), parse(print_program(prelude))


def frozen_table(program):
    """Serialize the finalist's existing float64 approximation definitions."""
    from ..export.transformer_package import entry, points

    result = points(program)
    for op in program.ops:
        if op.kind == 'act':
            result[op.outputs[0]] = entry(op.attrs, op)
    return result


def _read(path):
    return json.loads(Path(path).read_text())


def _cpu_peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == 'darwin' else 1024*peak)


def _bert_calibration(root):
    info = _read(root/'model_info.json')
    source = _read(root/'source.json')
    split = info['split']
    ids = list(SAMPLE_RANGES['calibration'])
    if (split['version'] != 'sst2-native-v1' or split['seed'] != 20261024
            or split['calibration'] != ids
            or source['partition']['calibration'] != ids
            or source['partition']['sample_ids'][:1000] != split['sample_ids'][:1000]):
        raise ValueError('Calibration archive lacks the fixed SST-2 native provenance')
    with np.load(root/'calibration.npz', allow_pickle=False) as data:
        mask = data['attention_mask']
        selected = select_bert_indices(ids, mask, split='calibration')
        samples = dict(inputs_embeds=data['inputs_embeds'][selected], attention_mask=mask[selected])
    return samples, [dict(index=ids[pos], sample_id=split['sample_ids'][ids[pos]],
                          tokens=int(mask[pos].sum())) for pos in selected]


def _structural(program, weights, approximation, profile, expected):
    _, repacked = _gpu_program(print_program(program), profile)
    structural = check_repack_semantics(program, repacked, weights, approximation,
                                         expected_output_blocks=expected)
    return repacked, structural


def live_ciphertext_bound(program, weights, approximation, plan, *, dag_class=None):
    """Price the frozen call order at its observed last-use peak."""
    from ..backends.dag import DagBackend
    from ..backends.refresh import RefreshBackend
    from ..lower import lower

    dag = (dag_class or DagBackend)(program.header.slots)
    replay = RefreshBackend(dag, policy='plan', plan=plan, **plan['levels'])
    lower(program, weights, replay, frozen_approximations=approximation)
    if replay.stats()['boots'] != plan['boots']:
        raise ValueError('Liveness pass differs from the frozen Boot plan')
    count = len(dag.kind)
    last_use = list(range(count))
    for i, operands in enumerate(dag.args):
        for value in operands:
            last_use[value] = i
    for value in (*dag._inputs, *dag._outputs):
        last_use[value.nid] = count
    released = np.bincount(last_use, minlength=count+1)
    # The new SSA result and its inputs coexist until the instruction finishes.
    live_before = np.arange(1, count+1) - np.r_[0, np.cumsum(released[:count-1])]
    return int(np.max(live_before, initial=0))


def _preflight_plan(program, repacked, weights, approximation, profile, plan, report, **repack_checks):
    from ..backends.refresh import RefreshBackend
    from ..backends.streaming_count import StreamingCountBackend
    from ..lower import lower

    report.update(plan_boots=plan['boots'], plan_timing=plan.get('timing'))
    gc.collect()
    backend = StreamingCountBackend(profile.slots, boot_out_level=profile.boot['output_level'])
    replay = RefreshBackend(backend, policy='plan', plan=plan, **plan['levels'])
    began = time.monotonic()
    lower(repacked, weights, replay, frozen_approximations=approximation)
    counts = backend.stats()
    if (replay.stats()['boots'] != plan['boots'] or counts['counts']['boot'] != plan['boots']
            or backend._constant_objects):
        raise ValueError('Streaming replay differs from the independently verified package plan')
    report.update(streaming_replay_s=time.monotonic()-began, op_counts=counts)
    del backend, replay
    counts['max_live_ciphertexts'] = live_ciphertext_bound(repacked, weights, approximation, plan)
    report['checks'] = run_gpu_preflight(program, repacked, weights, approximation, profile.spec,
                                         plan, profile.compile_template(), op_counts=counts,
                                         **repack_checks)


def _prepare(program, repacked, weights, approximation, profile, path, report, **repack_checks):
    began = time.monotonic()
    package = repack_program(print_program(program), weights, approximation, path)
    plan = _read(package/'config/refresh_plan.json')
    report.update(package=str(package), export_s=time.monotonic()-began, package_replay=plan['replay'])
    _preflight_plan(program, repacked, weights, approximation, profile, plan, report, **repack_checks)
    return package


def prepare_bert(args, report):
    layer, weights, inputs, selected = _bert_layer_inputs(args)
    approximation, profile = frozen_table(layer), PoseidonGpuProfile()
    repacked, structural = _structural(layer, weights, approximation, profile, [128]*40)
    report.update(structure=structural, statements=len(BERT_LAYER), calibration=selected)
    # Catch any mathematical layout drift before preparing a package.
    report['math'] = check_repack_semantics(layer, repacked, weights, approximation,
                                             calibration_inputs=inputs, expected_output_blocks=[128]*40)
    _prepare(layer, repacked, weights, approximation, profile, args.output/'bert-layer0-gpu8192',
             report, calibration_inputs=inputs, expected_output_blocks=[128]*40)


def _bert_layer_inputs(args):
    layer, prelude = bert_layer0(parse(_read(args.bert_finalist)['source']))
    names = referenced_weights(layer) | referenced_weights(prelude)
    with np.load(args.bert_weights, allow_pickle=False) as data:
        weights = {name: data[name] for name in names}
    raw, selected = _bert_calibration(args.bert_calibration)
    emb, _, _ = frozen_plain_forward(prelude, weights, frozen_table(prelude), raw)
    inputs = dict(emb=emb[0], attention_mask=raw['attention_mask'])
    return layer, weights, inputs, selected


def _bert_mask_levels(recorded, boot_rows, profile, *, checkpoint):
    """Propagate the effects of one physical Q drop past each wrapped Boot."""
    sites = [row['agent_node'] for row in boot_rows]
    bits = {site: 1 << i for i, site in enumerate(sites)}
    rows = iter(boot_rows)
    scale = profile.context['default_scale_log2']
    floor = profile.spec['levels']['lower_bound']
    native_min = profile.boot['input_level_min']
    levels = {-i-1: (profile.boot['output_level'], scale, 0)
              for i in range(len(recorded._inputs))}
    dependencies, conflicts = {}, {}
    forbidden = 0

    for count, node in enumerate(recorded.nodes):
        if count % 1024 == 0:
            checkpoint()
        if node.kind == 'constant':
            continue
        operands = [levels[i] for i in node.args if i in levels]
        if node.kind == 'bootstrap':
            row = next(rows)
            site, level = row['agent_node'], row['emitter_input_level']
            before, _, parents = operands[0]
            if before != level:
                raise ValueError(f'Physical replay differs from baseline emitter at Boot {site}')
            dependencies[site] = parents
            if level == native_min:
                forbidden |= parents | bits[site]
            elif level == native_min+1:
                conflicts[site] = parents
            levels[node.id] = profile.boot['output_level'], profile.boot['output_scale_log2'], bits[site]
            continue
        if node.kind == 'mul':
            # S40 is restored after one plaintext Q or three ciphertext Qs.
            steps = 1 if len(operands) == 1 else 3
            operands = [(level-steps, scale, parents) for level, _, parents in operands]
        elif node.kind == 'add' and len(operands) == 2 and operands[0][1] != operands[1][1]:
            operands = [(level-int(old_scale != scale), scale, parents)
                        for level, old_scale, parents in operands]
        level = min(item[0] for item in operands)
        reduces = 0
        for other, _, parents in operands:
            if other == level:
                reduces |= parents
        if level == floor:
            forbidden |= reduces
        levels[node.id] = level, operands[0][1], reduces
    if next(rows, None) is not None:
        raise ValueError('Emitter and physical replay Boot censuses differ')

    def physical_check(selected):
        selected = set(selected)
        mask_bits = sum(bits[site] for site in selected)
        if mask_bits & forbidden or any(mask_bits & parents for site, parents in conflicts.items()
                                        if site in selected):
            return None
        changes = {}
        for row in boot_rows:
            site = row['agent_node']
            cut = int(site in selected)+int(bool(mask_bits & dependencies[site]))
            if cut:
                changes[str(site)] = {'input_level': row['emitter_input_level']-cut}
        return changes

    eligible = []
    eligible_bits = 0
    for site in sites:
        bit = bits[site]
        if (bit & forbidden or eligible_bits & conflicts.get(site, 0)
                or any(bit & parents for child, parents in conflicts.items() if child in eligible)):
            continue
        eligible.append(site)
        eligible_bits |= bit
    return eligible, physical_check


def _bert_adjoint_graph(recorded, seeds, required=()):
    """Slice exact ancestors of the selected output coordinates."""
    outputs = list(dict.fromkeys(output for output, _ in seeds))
    live = {recorded._outputs[out].nid for out in outputs} | set(required)
    nodes = []
    for node in reversed(recorded.nodes):
        if node.id in live:
            nodes.append(node)
            live.update(node.args)
    graph = SimpleNamespace(slots=recorded.slots, _inputs=recorded._inputs,
                            _outputs=[recorded._outputs[out] for out in outputs], nodes=nodes[::-1])
    return graph, [(outputs.index(output), slot) for output, slot in seeds]


def _record_bert_package(package):
    sys.path.insert(0, str(package))
    try:
        runtime = importlib.import_module('bert_layer0.runtime')
        loader = importlib.import_module('bert_layer0.weights')
        manager = importlib.import_module('bert_layer0.core.manage')

        def owner():
            frame = inspect.currentframe().f_back
            try:
                while frame is not None:
                    if frame.f_code is runtime.model.forward.__code__:
                        return SimpleNamespace(id=frame.f_lineno, lineno=frame.f_lineno)
                    frame = frame.f_back
            finally:
                del frame

        weights = loader.load(package.parent/'weights/bert_layer0.npz')
        recorded = manager.RecordingBackend(8192, owner_resolver=owner)
        nodes = []
        runtime.invoke(recorded, weights, on_planned_boot=nodes.append)
        return runtime, recorded, nodes
    finally:
        sys.path.remove(str(package))


def _balanced_bert_fit_sites(sites, eligible, sample_risk, fit_size):
    """Give each calibration sample a quota within the physical candidate set."""
    risks = np.asarray(sample_risk, dtype=np.float64)
    allowed = set(eligible)
    positions = np.asarray([i for i, site in enumerate(sites) if site in allowed], dtype=np.intp)
    if (risks.ndim != 2 or risks.shape[1] != len(sites) or not len(risks)
            or not 0 < fit_size <= len(positions)):
        raise ValueError('Invalid calibration risks or eligible fit capacity')
    positions = positions[risks[:, positions].max(axis=0) > 0]
    eligible_risk = risks[:, positions]
    maxima = eligible_risk.max(axis=1, keepdims=True, initial=0.)
    norm_risk = np.divide(eligible_risk, maxima, out=np.zeros_like(eligible_risk), where=maxima > 0)

    quota = fit_size//len(risks)
    sample_order = np.argsort(-norm_risk, axis=1, kind='stable')[:, :quota]
    selected = dict.fromkeys(sample_order.ravel().tolist())
    for column in np.argsort(-norm_risk.mean(axis=0), kind='stable'):
        if len(selected) == fit_size:
            break
        selected.setdefault(int(column), None)
    fit_columns = list(selected)
    fit_positions = positions[fit_columns]
    fit_risk = eligible_risk[:, fit_columns]
    eligible_max = eligible_risk.max(axis=0)
    all_max = risks.max(axis=0)
    risk_sum = eligible_risk.sum(axis=1)
    covered = np.divide(fit_risk.sum(axis=1), risk_sum, out=np.zeros(len(risks)), where=risk_sum > 0)
    metrics = dict(
        cumulative_risk_coverage=float(all_max[fit_positions].sum()/all_max.sum()) if all_max.sum() else 0.,
        eligible_risk_coverage=float(eligible_max[fit_columns].sum()/eligible_max.sum()) if eligible_max.sum() else 0.,
        per_sample_fit_coverage=[
            dict(sample=i, quota_sites=quota, covered_sites=int(np.count_nonzero(fit_risk[i])),
                 eligible_risk_coverage=float(covered[i]))
            for i in range(len(risks))
        ],
    )
    return [sites[i] for i in fit_positions], metrics


def _bert_slot_partitions(sites, gradients):
    slots = gradients.shape[-1]
    partitions = {}
    for j, site in enumerate(sites):
        nonzero = np.flatnonzero(np.any(gradients[:, j] != 0.0, axis=(0, 1)))
        width = min(slots, ((int(nonzero[-1])+1+7)//8)*8) if nonzero.size else slots
        partitions[site] = (np.arange(width), np.arange(width, slots)) if width < slots else (np.arange(slots),)
    return partitions


def _propagate_bert_mask_groups(groups, eligible, signatures, observed, physical_check, *, checkpoint):
    fitted = {site for group in groups for site in group['sites']}
    observed_by_signature = Counter(signatures[site] for site in eligible if site in observed)
    kept_by_signature = {}
    for index, group in enumerate(groups):
        for site in group['sites']:
            if site in observed:
                kept_by_signature.setdefault(signatures[site], Counter())[index] += 1
    permitted_groups = {signature: max(counts, key=counts.get)
                        for signature, counts in kept_by_signature.items()
                        if sum(counts.values()) >= .75*observed_by_signature[signature]}
    masked = fitted.copy()
    for site in eligible:
        if site in observed or site in masked or signatures[site] not in permitted_groups:
            continue
        checkpoint()
        if physical_check(masked | {site}) is not None:
            groups[permitted_groups[signatures[site]]]['sites'].append(site)
            masked.add(site)
    return masked


def plan_bert_mask(args, report):
    from ..export.generic_gpu_mask import CalibrationPack, MaskPlanningSpec, plan_generic_gpu_mask
    from ..export.gpu_preflight import check_mask_encode_rounding
    from ..export.poseidon_gpu_boot import boot_locations
    from ..export.poseidon_gpu_search import real_residual_dc_v2
    from ..export.poseidon_gpu_sensitivity import (_IdealBootGraph, boot_site_statistics,
        checkpointed_boot_site_gradients, checkpointed_ideal_sensitivity)

    start = time.monotonic()
    deadline = start+min(args.mask_budget, 300.0)

    def checkpoint():
        if time.monotonic() >= deadline:
            raise TimeoutError('BERT schema-v3 calibration planning expired')

    def progress(stage, **fields):
        report.update(mask_stage=stage, elapsed_s=time.monotonic()-start, **fields)
        write_json(args.report, report)

    _, _, inputs, selected = _bert_layer_inputs(args)
    runtime, recorded, sites = _record_bert_package(args.bert_package)
    baseline = _read(args.bert_base_trace/'agent_boot_trace.json')
    _, evidence = boot_locations(recorded, sites, runtime.refresh_plan(), include_consumers=True)
    if evidence != [{k: v for k, v in row.items() if k != 'emitter_input_level'} for row in baseline]:
        raise ValueError('Calibration and baseline trace use different Boot edges')
    boot_nodes = [node for node in recorded.nodes if node.kind == 'bootstrap']
    mapping = dict(zip(sites, (node.id for node in boot_nodes), strict=True))
    profile = PoseidonGpuProfile()
    eligible, physical_check = _bert_mask_levels(recorded, baseline, profile, checkpoint=checkpoint)
    n, m, slots, limit = len(selected), 8, recorded.slots, 512*2**20
    fit_size = min(len(eligible), 256, limit//(n*m*slots*8))
    peaks, means, influence, cancellable_dc = (np.empty((n, len(sites))) for _ in range(4))
    cases = []
    progress('risk', calibration=selected, total_boots=len(sites), physically_maskable=len(eligible),
             fit_capacity=fit_size)
    for i, row in enumerate(selected):
        checkpoint()
        arrays = [inputs[name][i:i+1] for name in ('emb', 'attention_mask')]
        packed = runtime.pack_arrays(arrays)
        seeds = list(zip(np.linspace(0, row['tokens']-1, m, dtype=int).tolist(),
                         np.linspace(0, 127, m, dtype=int).tolist(), strict=True))
        graph, remapped = _bert_adjoint_graph(recorded, seeds)
        stats = boot_site_statistics(recorded, packed, checkpoint=checkpoint)
        peaks[i], means[i] = np.asarray([stats[mapping[site]] for site in sites]).T
        sensitivity = checkpointed_ideal_sensitivity(graph, packed, remapped, checkpoint=checkpoint,
                                                     checkpoint_stride=16384, max_vector_bytes=limit)
        influence[i] = [sensitivity.influence.get(mapping[site], 0.) for site in sites]
        cancellable_dc[i] = [sensitivity.cancellable_dc.get(mapping[site], 0.) for site in sites]
        cases.append((packed, seeds, _IdealBootGraph(graph, remapped)))
        progress('risk', completed_risk_samples=i+1)
    dc = real_residual_dc_v2(peaks, means)
    fit_sites, coverage = _balanced_bert_fit_sites(sites, eligible, dc*cancellable_dc, fit_size)
    fit_size = len(fit_sites)
    if not fit_sites:
        report.update(fit_sites_count=0, candidate_diagnostics=[], pool_diagnostics=[], **coverage)
        raise GpuPreflightError('S1-BERT-MASK-CPU-FAIL', 'No physically maskable site has cancellable DC risk')
    retained = [mapping[site] for site in fit_sites]
    gradients = np.empty((n, fit_size, m, slots))
    activations, references = np.empty((n, fit_size, slots)), np.empty((n, m))
    progress('gradients', fit_sites_count=fit_size, fit_sites=fit_sites,
             fitted_gradient_bytes=gradients.nbytes, **coverage)
    for i, (packed, seeds, _) in enumerate(cases):
        graph, remapped = _bert_adjoint_graph(recorded, seeds, retained)
        result = checkpointed_boot_site_gradients(graph, packed, remapped, retained,
                                                  checkpoint=checkpoint, checkpoint_stride=16384,
                                                  max_vector_bytes=limit)
        gradients[i] = result.seed_gradients
        activations[i] = [result.activations[site] for site in retained]
        references[i] = result.references
        progress('gradients', completed_gradient_samples=i+1)

    by_site = {site: i for i, site in enumerate(sites)}
    by_node = {node.id: node for node in boot_nodes}
    boot_audit = [dict(agent_node=site, ordinal=by_site[site], layer_index=0,
                       op_group=by_node[mapping[site]].op_id) for site in fit_sites]
    pack = CalibrationPack(model_id='bert_layer0', slots=slots, boot_audit=boot_audit, activations=activations,
                           seed_gradients=gradients, seed_scales=np.maximum(1., np.ptp(references, axis=1)),
                           bucket_ids=[0 if row['tokens'] <= 12 else 1 if row['tokens'] <= 24 else 2
                                       for row in selected], references=references,
                           slot_partitions=_bert_slot_partitions(fit_sites, gradients))
    eligible_set = set(eligible)

    def physical_fit(proposed):
        return physical_check(proposed) if eligible_set.issuperset(proposed) else None

    def prep_delta(groups):
        changes = physical_check([site for group in groups for site in group['sites']])
        levels = [{changes[str(site)]['input_level']+1 for site in group['sites']}
                  | {profile.boot['output_level']} for group in groups]
        return sum(map(len, levels))-len(set().union(*levels))

    def replay(sample, signal, signs, check):
        packed, _, ideal = cases[sample]
        residuals = dict(zip(retained, zip(signal, signs.transpose(1, 0, 2), strict=True), strict=True))

        def inject(node, value):
            item = residuals.get(node)
            if item is None:
                return value
            vector, sign = item
            return value+sign[:, :1]*vector.real+1j*sign[:, 1:]*vector.imag

        live = ideal.bind(packed)
        with np.errstate(over='raise', invalid='raise'):
            ideal.forward(live, 0, len(ideal.nodes), checkpoint=check, boot=inject)
        return np.broadcast_to(ideal.references(live), (16, m))

    progress('fit')
    checkpoint()
    result = plan_generic_gpu_mask(pack, physical_check=physical_fit,
                                   preparation_delta=prep_delta, replay=replay,
                                   spec=MaskPlanningSpec(budget_sec=deadline-time.monotonic()))
    report['candidate_diagnostics'] = result['candidate_diagnostics']
    report['pool_diagnostics'] = result['pool_diagnostics']
    report['unmasked_U_rel_med'] = result['unmasked_U_rel_med']
    frozen = result['frozen']
    if frozen is None:
        raise GpuPreflightError('S1-BERT-MASK-CPU-FAIL', result)
    groups = frozen['mask_groups']
    signatures = {}
    for row in baseline:
        site = row['agent_node']
        signatures[site] = (by_node[mapping[site]].op_id, row['emitter_input_level'], len(row['earth_consumers']))
    observed = {site for site, bound in zip(sites, influence.max(axis=0), strict=True) if bound > 0}
    verified_fitted = len(frozen['sites'])
    masked = _propagate_bert_mask_groups(groups, eligible, signatures, observed,
                                        physical_check, checkpoint=checkpoint)
    frozen.update(expected_boots=len(sites), sites=sorted(masked), physical_changes=physical_check(masked),
                  baseline_input_levels={str(row['agent_node']): row['emitter_input_level'] for row in baseline},
                  fit_sites_count=fit_size, verified_fitted_sites_count=verified_fitted,
                  homologous_sibling_sites_count=len(masked)-verified_fitted,
                  total_masked_sites_count=len(masked), **coverage)
    vectors, levels = [], []
    for group in groups:
        group['sites'].sort()
        raw_levels = {frozen['physical_changes'][str(site)]['input_level']+1 for site in group['sites']}
        for level in sorted(raw_levels | {profile.boot['output_level']}):
            vectors.append(group['mask'])
            levels.append(level)
    report['encode_rounding'] = check_mask_encode_rounding(vectors, profile.spec, levels)
    checkpoint()
    write_json(args.output/'bert-layer0-mask-v3.json', frozen)
    progress('frozen', verified_fitted_sites_count=verified_fitted,
             homologous_sibling_sites_count=len(masked)-verified_fitted, total_masked_sites_count=len(masked))


def prepare_qwen(args, report):
    from ..models.mapped_info import load_component_mapped_weights
    from .qwen_archive_recover import MODEL, metadata

    graph, source = metadata(args.qwen_assets)
    is_head = args.component == 'qwen-head'
    segment = graph.head if is_head else graph.layers[0]
    component = parse(print_program(replace(segment.program, name=args.component.replace('-', '_'))))
    profile = PoseidonGpuProfile()
    approximation = frozen_table(component)
    report.update(source_member=source['source_member'], authorized_samples_read=0,
                  ciphertext_policy=qwen_sample_policy(), compile_audited=False)
    with load_component_mapped_weights(args.qwen_assets/MODEL, segment) as weights:
        ffns = [op for op in component.ops if op.kind == 'linear' and
                isinstance(op.attrs['w'], WeightRef) and weights[op.attrs['w'].name].shape[0] == 4864]
        if not is_head and not ffns:
            raise GpuPreflightError('S0-REPACK-MISMATCH', 'Expected the frozen 4864-wide Qwen FFN')
        repacked, structural = _structural(component, weights, approximation, profile,
                                            [4096]*37+[384] if is_head else None)
        report.update(structure=structural, ffn_projections=len(ffns),
                      mapped_weight_bytes=sum(value.nbytes for value in weights.values()))
        write_json(args.report, report)
        plan_path = args.output/(args.component+'-b1-refresh-plan.json')
        measure_qwen_component(repacked, weights, approximation, profile, report,
                               layer=not is_head, plan_path=plan_path, segment=segment)


def measure_qwen_component(program, weights, approximation, profile, report, *, layer,
                           plan_path=None, segment=None):
    """Plan and replay a mapped GPU component with the P3 streaming kernels."""
    from ..backends.cost_dag import CostDag
    from ..backends.dag import DagBackend
    from ..backends.refresh import RefreshBackend
    from ..backends.streaming_count import StreamingCountBackend
    from ..kernels.compact_linear import compact_transformer_projections
    from ..lower import lower
    from . import qwen_layered_structure as layered
    from .qwen_component_cost import already_scoped_lowering
    from .qwen_layer_native_probe import logical_mask_backend
    from .qwen_prefill_compile import _planner_namespace, _projection_backend_scope

    class StreamingDag(DagBackend):
        const = StreamingCountBackend.const

    if layer:
        passthrough = tuple(op.outputs[0] for param in program.params[1:] for op in program.ops
                            if op.kind == 'pack' and op.inputs == (param.name,))
        if len(passthrough) != 2 or program.outputs[1:] != passthrough:
            raise ValueError('Qwen layer requires the original two read-only mask aliases')
    adapter = logical_mask_backend if layer else lambda cls: cls
    plan_program = _planner_namespace(dag_class=adapter(CostDag))['plan_program']
    count_class = adapter(StreamingCountBackend)
    live_class = adapter(StreamingDag)
    if segment is not None:
        layered.source_binding(segment)
        scoped = replace(segment, program=program)
        scoped = replace(scoped, _source=layered._source_record(scoped))
        replay_lower = already_scoped_lowering(layered.SegmentLowering(scoped, weights))
    else:
        def replay_lower(active):
            return lower(program, weights, active, frozen_approximations=approximation)

    def projection_supported(backend):
        inner = backend.inner if isinstance(backend, RefreshBackend) else backend
        return isinstance(inner, (CostDag, StreamingCountBackend, StreamingDag))

    with _projection_backend_scope(predicate=projection_supported), compact_transformer_projections():
        started = time.monotonic()
        plan, dag, placement = plan_program(program, weights, profile=profile.name,
                                            frontend_normalize=True, frozen_approximations=approximation)
        report.update(planning_s=time.monotonic()-started, plan_boots=plan['boots'],
                      plan_timing=plan.get('timing'), placement=plan['placement'])
        del dag, placement
        gc.collect()
        if plan_path is not None:
            write_json(plan_path, plan)
        inner = count_class(profile.slots, boot_out_level=profile.boot['output_level'])
        active = RefreshBackend(inner, policy='plan', plan=plan, **plan['levels'])
        started = time.monotonic()
        replay_lower(active)
        stats = inner.stats()
        if (active.stats()['boots'] != plan['boots'] or stats['counts']['boot'] != plan['boots']
                or inner._constant_objects):
            raise ValueError('Streaming Qwen replay differs from its 8192-slot Agent plan')
        report.update(streaming_replay_s=time.monotonic()-started, op_counts=stats,
                      verified_readonly_aliases=list(passthrough) if layer else [])
        del inner, active
        stats['max_live_ciphertexts'] = live_ciphertext_bound(program, weights, approximation, plan,
                                                            dag_class=live_class)
    report['checks'] = dict(boot=check_boot_level_contract(plan, profile.spec),
                            resources=check_vram_and_storage_budget(op_counts=stats))
    return report


def check_a800(hecate, runner, directory):
    """Run on the designated host before starting any model compile or pilot."""
    if not all(path.is_file() and path.stat().st_mode & 0o111 for path in (hecate, runner)):
        raise GpuPreflightError('BLOCKED_A800_UNAVAILABLE', 'The two locked executables are required')
    try:
        rows = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=uuid,name,memory.free', '--format=csv,noheader,nounits'],
            text=True).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GpuPreflightError('BLOCKED_A800_UNAVAILABLE', 'The designated GPU is unreachable') from exc
    devices = [(uuid.strip(), int(memory.strip())) for uuid, name, memory in
               (row.split(',') for row in rows) if 'A800' in name]
    selected = [device for device in devices if device[0].lower().endswith('87c49')]
    if len(selected) != 1:
        raise GpuPreflightError('BLOCKED_A800_UNAVAILABLE', 'The designated UUID 87c49 was not found')
    uuid, free_mib = selected[0]
    disk = shutil.disk_usage(directory).free
    check_vram_and_storage_budget(free_vram_bytes=free_mib*2**20, free_disk_bytes=disk)
    return dict(uuid=uuid, free_vram_mib=free_mib, free_disk_bytes=disk)


def compile_audited(package, weights, hecate, runner, output, *, frozen_mask=None, baseline=None):
    """Build one model with the locked host tools and check the original Agent Boot census."""
    from ..export.gpu_preflight import check_rescale_coalesce_compat
    from ..export.poseidon_gpu_fixture import check_generic_mask_op_budget

    host = check_a800(hecate, runner, output.parent)
    if (frozen_mask is None) != (baseline is None):
        raise ValueError('Masked compilation requires the compiled baseline')
    trace = output.with_name(output.name+'-trace')
    trace_args = [sys.executable, '-B', str(package/'trace_model.py'),
                  '--weights', str(weights), '--output-dir', str(trace)]
    if frozen_mask is not None:
        trace_args.extend(['--plan-generic-mask', str(frozen_mask), '--real-mask-baseline-audit',
                           str(baseline/'agent_boot_audit.json')])
    compile_argv = _read(package/'config/compile_argv.json')
    check_rescale_coalesce_compat(compile_argv)

    def compiled_plan(directory):
        audit = _read(directory/'agent_boot_audit.json')
        path = directory/audit['plan']
        prefix = path.name.removesuffix('.runtime-plan.json')
        return audit, _read(path), directory/(prefix+'.memory.json'), directory/(prefix+'.bundle')

    try:
        subprocess.run(trace_args, check=True)
        subprocess.run([sys.executable, '-B', str(package/'compile_model.py'),
                        '--hecate-opt', str(hecate), '--input', str(trace/'trace_model.mlir.gz'),
                        '--output-dir', str(output)], check=True)
        audit, plan, memory, bundle = compiled_plan(output)
        plan['memory_report'] = _read(memory)
        spec = _read(package/'config/operator-spec.json')
        boot = check_boot_level_contract(plan, spec)
        if len(audit['boots']) != boot['boots']:
            raise ValueError('RuntimePlan and Agent Boot audit counts differ')
        resources = check_vram_and_storage_budget(
            runtime_plan=plan, bundle_dir=bundle, free_vram_bytes=host['free_vram_mib']*2**20,
            free_disk_bytes=host['free_disk_bytes'])
        comparison = None
        if frozen_mask is not None:
            old_audit, old_plan, _, _ = compiled_plan(baseline)
            comparison = check_generic_mask_op_budget(old_plan, plan, old_audit, audit)
            if not comparison['passed']:
                raise ValueError('Generic mask exceeded its compiled operation or Boot edge budget')
            check_rescale_coalesce_compat(compile_argv, base_plan=old_plan, cand_plan=plan,
                                         masked_sites=len(audit['masked_boot_sites']))
    except GpuPreflightError:
        raise
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise GpuPreflightError('BLOCKED_COMPILE_AUDIT', str(exc)) from exc
    return dict(host=host, boot=boot, resources=resources, comparison=comparison,
                op_count=sum(step['kind'] == 'compute'
                             for phase in ('initialization', 'execution', 'finalization')
                             for step in plan[phase]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=('bert-layer0', 'qwen-head', 'qwen-layer0'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--bert-finalist', type=Path)
    parser.add_argument('--bert-weights', type=Path)
    parser.add_argument('--bert-calibration', type=Path)
    parser.add_argument('--bert-package', type=Path)
    parser.add_argument('--bert-base-trace', type=Path)
    parser.add_argument('--mask-budget', type=float, default=300.)
    parser.add_argument('--qwen-assets', type=Path)
    parser.add_argument('--qwen-plan-only', action='store_true')
    parser.add_argument('--compiled-package', type=Path)
    parser.add_argument('--package-weights', type=Path)
    parser.add_argument('--hecate-opt', type=Path)
    parser.add_argument('--runner', type=Path)
    parser.add_argument('--frozen-mask', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args(argv)
    if args.qwen_plan_only and (args.component != 'qwen-head' or args.compiled_package):
        parser.error('The structure-only fallback is for the uncompiled Qwen head')
    is_bert = args.component == 'bert-layer0'
    if args.bert_package and (not is_bert or not args.bert_base_trace
                              or not 0 < args.mask_budget <= 300. or args.compiled_package):
        parser.error('BERT mask planning needs the existing CPU base trace and a budget in (0,300]')
    if args.compiled_package:
        if args.component == 'qwen-layer0' or not all((args.package_weights, args.hecate_opt, args.runner)):
            parser.error('Compile only an admitted BERT or Qwen head package with both locked tools')
    else:
        if is_bert and not all((args.bert_finalist, args.bert_weights, args.bert_calibration)):
            parser.error('BERT requires the saved finalist, frozen weights and authorized calibration')
        if not is_bert and args.qwen_assets is None:
            parser.error('Qwen requires the local P3 component artifacts')
    if args.report.exists():
        parser.error('Use a new report path')
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(component=args.component, status='running')
    started = time.monotonic()
    passed = ('COMPILE_AUDIT_PASS' if args.compiled_package else 'CPU_MASK_TRACE_PASS' if args.bert_package
              else 'STRUCTURE_PLAN_ONLY' if args.qwen_plan_only else 'CPU_PREFLIGHT_PASS')
    try:
        if args.compiled_package:
            compiled = args.output/('compiled-masked' if args.frozen_mask else 'compiled-base')
            report.update(compile_audited(args.compiled_package, args.package_weights, args.hecate_opt,
                                          args.runner, compiled, frozen_mask=args.frozen_mask,
                                          baseline=args.baseline))
        elif args.bert_package:
            plan_bert_mask(args, report)
            package = args.bert_package
            trace = args.output/'b5-bert-masked-trace'
            base = args.bert_base_trace/'agent_boot_trace.json'
            mask = args.output/'bert-layer0-mask-v3.json'
            subprocess.run([sys.executable, '-B', str(package/'trace_model.py'),
                            '--weights', str(package.parent/'weights/bert_layer0.npz'),
                            '--output-dir', str(trace), '--real-mask-baseline-audit', str(base),
                            '--plan-generic-mask', str(mask)], check=True)
            keys = ('agent_node', 'earth_input', 'earth_consumers')
            old, new = (_read(path) for path in (base, trace/'agent_boot_trace.json'))
            if len(old) != 3080 or len(new) != len(old) or any(
                    left[key] != right[key] for left, right in zip(old, new) for key in keys):
                raise ValueError('The masked BERT trace changed its original Boot edges')
            frozen = _read(mask)
            changes = frozen['physical_changes']
            changed = 0
            for left, right in zip(old, new):
                site = str(left['agent_node'])
                original_level = frozen['baseline_input_levels'][site]
                masked_level = changes.get(site, {}).get('input_level', original_level)
                if (left['emitter_input_level'] != original_level
                        or right['emitter_input_level'] != masked_level):
                    raise ValueError(f'Boot {site} emitter input level differs from the frozen plan')
                changed += int(original_level != masked_level)
            report['verified_boot_edges'] = len(old)
            report['verified_emitter_input_levels'] = len(old)
            report['changed_emitter_input_levels'] = changed
        else:
            (prepare_bert if is_bert else prepare_qwen)(args, report)
        report['status'] = passed
    except GpuPreflightError as exc:
        report.update(status=exc.code, detail=exc.detail)
    except TimeoutError as exc:
        report.update(status='S1-BERT-MASK-CPU-FAIL', detail=str(exc), timed_out=True,
                      candidate_diagnostics=getattr(exc, 'candidate_diagnostics',
                                                    report.get('candidate_diagnostics', [])),
                      pool_diagnostics=getattr(exc, 'pool_diagnostics', report.get('pool_diagnostics', [])))
    except subprocess.CalledProcessError as exc:
        report.update(status='BLOCKED_COMPILE_AUDIT', detail=str(exc))
    except (OSError, ValueError, RuntimeError, PlanError, BackendError, KeyError) as exc:
        report.update(status='CPU_PREPARATION_BLOCKED', detail=f'{type(exc).__name__}: {exc}')
    finally:
        report.update(wall_s=time.monotonic()-started, peak_rss_bytes=_cpu_peak())
        write_json(args.report, report)
    return int(report['status'] != passed)


if __name__ == '__main__':
    raise SystemExit(main())
