"""R28b launcher, full FFN reconstruction, and evidence contract tests."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.experiments import r28b_dzeshell_bert_l0_eval as eval_r28b
from arranger.runners import slurm_a800


class DzeshellBertTests(unittest.TestCase):
    def test_t1_single_gpu_command_and_unpinned_allocation(self):
        cfg = slurm_a800.SlurmA800Config()
        self.assertEqual(
            slurm_a800.build_srun_command(cfg, ["python", "-m", "app"]),
            ["srun", "-p", "dzagexclu12", "-N", "1", "-n", "1", "-c", "8", "--gres=gpu:1",
             "-t", "00:45:00", "--job-name", "arranger-a800", "python", "-m", "app"],
        )
        with self.assertRaises(ValueError):
            slurm_a800.build_srun_command(slurm_a800.SlurmA800Config(cpus_per_task=9), ["python"])
        uuid = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.object(slurm_a800.subprocess, "check_output", return_value=f"NVIDIA A800, {uuid}\n"):
            result = slurm_a800.resolve_slurm_environment(dict(
                SLURM_JOB_ID="6889456", SLURM_NODELIST="gpu19", SLURM_JOB_PARTITION="dzagexclu12",
                CUDA_VISIBLE_DEVICES="3",
            ))
        self.assertEqual((result["job"], result["node"], result["gpu_uuid"]), ("6889456", "gpu19", uuid))

    def test_t2_ffn_complete_and_shared_template(self):
        from arranger.dsl.parser import parse
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze
        from arranger.export.gpu import PoseidonGpuProfile, repack_program
        from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
        from arranger.transformer_tensor import run
        from test_r19f_xavg_int_atten import bind_runtime_plan

        source = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def tiny_ffn(x: Cipher[1,8,8]):
    h = pack(x, layout="token")
    u = linear(h, w=W["w1"], b=W["b1"], algo="bsgs")
    g = act(u, fn="gelu", method="cheb", deg=15, domain=(-2.,2.))
    y = linear(g, w=W["w2"], algo="bsgs")
    return y
'''
        mat = np.arange(192, dtype=np.float64).reshape(24, 8)
        full = dict(w1=(mat % 13 - 6) * .013, b1=(np.arange(24) - 12) * .011,
                    w2=(mat.T % 19 - 9) * .009)
        x = (np.arange(64, dtype=np.float64).reshape(1, 8, 8) % 11 - 5) / 12.
        shards = []
        for i in range(3):
            span = slice(i * 8, (i + 1) * 8)
            shards.append(dict(w1=full["w1"][span], b1=full["b1"][span], w2=full["w2"][:, span]))
        p = parse(source)
        results = [run(p, weights, dict(x=x), act_mode="exact") for weights in shards]
        np.testing.assert_allclose(eval_r28b._ffn_sum(results), run(p, full, dict(x=x), act_mode="exact"),
                                   atol=1e-12, rtol=0)
        options = eval_r28b.prior.TEMPLATE
        frozen_source, _, table = _freeze(source)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = repack_program(frozen_source, shards[0], table, root / "base", scale_mode="s2c_q50p25",
                                  token_layout="multi_feature", calibration_inputs=dict(x=x))
            weights = [root / f"s{i}.npz" for i in range(3)]
            for path, shard in zip(weights, shards, strict=True):
                np.savez(path, **shard)
            captures = [capture_package_template(base, path, **options) for path in weights]
            signature = captures[0]["structure_signature"]
            self.assertEqual({record["structure_signature"] for record in captures}, {signature})
            trace = root / "trace"
            subprocess.run([sys.executable, "-B", str(base / "trace_model.py"), "--weights", str(weights[0]),
                            "--output-dir", str(trace), "--rotation-policy", "direct", "--s2c-lazy-rescale",
                            "--s2c-alap-levels"], capture_output=True, check=True)
            plan = root / "toy.runtime-plan.json"
            profile = PoseidonGpuProfile("s2c_q50p25")
            eval_r28b.write(plan, bind_runtime_plan(trace / "trace_model.mlir.gz", root / "lowered.mlir", profile))
            for i in (1, 2):
                rebound = rebind_compiled_template(plan, signature, base, weights[i], root / f"rebound{i}",
                                                   audit=True, **options)
                self.assertEqual(rebound["structure_signature"], signature)

    def test_t3_summary_includes_measured_s2_and_checks_evidence(self):
        ev = eval_r28b
        arms, selection = {}, {}
        times = (5200., 220., 490., 850., 220.)
        for arm, time in zip(ev.ARMS, times, strict=True):
            boots = ev.prior.BOOT_COUNTS[arm]
            selection[arm] = dict(graph=(boots, 0, 0, 0, 7, 0), encodes=10, template_signature="fixed")
            arms[arm] = {}
            for index, (name, _, _) in enumerate(ev.INSTANCES[arm]):
                compilation = dict(bundle_id=f"{arm}/{name}", boot_count=boots, encode_count=10,
                                   hecate_opt_invocations=int(index == 0))
                if index == 0:
                    compilation["total_compile_and_audit_s"] = 12.
                else:
                    compilation.update(rebind_and_audit_wall_s=3., structure_signature="fixed",
                                       boot_contract_match=True)
                run = dict(online_execution_ms=1100. if name == "l0_s2" else time,
                           native_boot_instructions=boots, host_boot_instructions=0,
                           secret_key_assisted_refresh=False, boot_trace_passed=True, rotation_keys=7,
                           original_tolerance_passed=arm == ev.LINEAR, allocated_peak_bytes=2**30,
                           rel_max_imag=1e-6, **dict.fromkeys(ev.prior.L2, 1e-6),
                           **dict.fromkeys(ev.prior.COSINE, 1.))
                arms[arm][name] = dict(compilation=compilation,
                                       runs={tag: dict(run) for tag in ev.prior.REP4_TAGS})
        baseline = dict(online_ms=9893.507776, core_attn_ms=5497., qkv_ms=586.,
                        o_res_ln1_ms=584., ffn_ms=2972., ln2_ms=254.)
        reconstruction = {tag: dict(passed=True) for tag in ev.prior.REP4_TAGS}
        result = ev.stage_verdict(arms, selection, baseline, reconstruction)
        self.assertEqual(result["status"], "R28B_A800_COMPLETE")
        self.assertEqual(result["cross_cluster"]["arms"][ev.FFN]["r28b_ms"], 2800.)
        self.assertEqual(result["cross_cluster"]["r28b_online_ms"], 9370.)
        self.assertEqual(result["cross_cluster"]["r27a_online_ms"], baseline["online_ms"])
        self.assertEqual((result["samples"], result["native_boots"], result["zero_compile_rebindings"]),
                         (36, 124, 4))
        for duplicates in (False, True):
            damaged = deepcopy(arms)
            if duplicates:
                damaged[ev.FFN]["l0_s2"]["compilation"]["bundle_id"] = damaged[ev.FFN]["l0_s0"]["compilation"]["bundle_id"]
            else:
                del damaged[ev.FFN]["l0_s2"]
            with self.assertRaises(ValueError):
                ev.stage_verdict(damaged, selection, baseline, reconstruction)

    def test_t4_import_protects_remote_entry(self):
        rule = "import sys, arranger.runners.slurm_a800, arranger.experiments.r28b_dzeshell_bert_l0_eval\n"
        rule += "assert not {'torch','transformers','arranger.export.gpu','arranger.transformer_tensor'} & sys.modules.keys()"
        subprocess.run([sys.executable, "-B", "-c", rule], check=True, timeout=30)

    def test_t5_resume_reuses_seven_instances_and_rebuilds_only_the_interrupted_tail(self):
        from arranger.experiments import r26b_bert_base_t128_eval as device

        ev = eval_r28b
        with TemporaryDirectory() as directory, patch.dict(os.environ, LD_LIBRARY_PATH="existing"):
            root = Path(directory)
            cli = ["--root", directory, "--runner", sys.executable, "--hecate-opt", sys.executable, "--resume"]
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as launch:
                self.assertEqual(ev.main(["launch_a800", "--time-limit", "01:00:00", *cli]), 0)
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index("-t") + 1], "01:00:00")
                self.assertIn("--resume", command[command.index("a800"):])

            binary = Path(sys.executable)
            info = ev.validate_toolchain_binaries(binary, binary)
            ev.write(root / "toolchain-smoke/result.json",
                     dict(toolchain=info, loaded_libraries=True, binary_rebuilds=0))
            ev.write(root / "stage/r27a-baseline.json", {})
            selection = {arm: dict(lazy_mulcc_mode=ev.MODES[arm]) for arm in ev.ARMS}
            saved = {}
            decoded = dict(slots_per_output=2, outputs=[dict(real=[1, 2], imaginary=[0, 0])] * 3)
            for arm in ev.ARMS[:-1]:
                saved[arm] = {}
                for index, (name, _, _) in enumerate(ev.INSTANCES[arm]):
                    target = root / "a800-evidence" / arm / name
                    meta = dict(bundle_id=f"{arm}-{name}", boot_count=ev.prior.BOOT_COUNTS[arm])
                    ev.write(target / "compilation.json", meta)
                    if name == "l0_s2":
                        ev.write(target / "stale.json", {})
                        continue
                    if index == 0:
                        ev.write(target / "compiled/base.bundle/manifest.json", dict(bundle_id=meta["bundle_id"]))
                    for tag in ev.prior.REP4_TAGS:
                        ev.write(target / tag / "decoded.json", decoded)
                    saved[arm][name] = dict(compilation=meta, runs={t: dict(checked=True) for t in ev.prior.REP4_TAGS})
            summary = root / "a800-summary.json"
            ev.write(summary, dict(job="6898081", partition="dzagexclu12", profile=ev.prior.BOOT_PROFILE, arms=saved))

            def plan_evidence(path, arm, expected):
                meta = ev.read(path.parent / "compilation.json")
                plan = dict(plaintext_bundle=dict(id=meta["bundle_id"]))
                return path / "base.runtime-plan.json", plan, dict(boot_count=meta["boot_count"]), {}

            def rebind(stage, arm, name, package, target, expected, template):
                self.assertEqual((arm, name), (ev.FFN, "l0_s2"))
                self.assertEqual(template[0].parents[1].name, "l0_s0")
                self.assertEqual(template[-1], saved[ev.FFN]["l0_s0"]["compilation"])
                self.assertEqual(list(target.iterdir()), [])
                return "rebound"

            env = dict(job="6899999", partition="dzagexclu12", device="0", gpu_uuid="test-gpu")
            with (patch.object(ev, "_selection", return_value=selection),
                  patch.object(ev, "resolve_slurm_environment", return_value=env),
                  patch.object(ev.prior, "SLOTS", 2), patch.object(device, "_settle"),
                  patch.object(ev.prior, "_plan_evidence", side_effect=plan_evidence),
                  patch.object(ev.prior, "_compile", return_value="compiled") as compile_arm,
                  patch.object(ev, "_rebind", side_effect=rebind) as rebound,
                  patch.object(ev.prior, "_run_device", return_value=dict(fresh=True)) as execute,
                  patch.object(ev, "_reconstruct_a800", return_value={}) as reconstruct,
                  patch.object(ev, "stage_verdict", return_value=dict(status="test")) as verdict,
                  patch.object(subprocess, "run", side_effect=AssertionError("unexpected smoke"))):
                self.assertEqual(ev.main(["a800", *cli]), 0)
            self.assertTrue(os.environ["LD_LIBRARY_PATH"].endswith("lib64:existing"))
            self.assertEqual(compile_arm.call_count, 1)
            self.assertEqual(compile_arm.call_args.args[2], ev.LN2)
            self.assertEqual(rebound.call_count, 1)
            self.assertEqual([c.args[2:4] for c in execute.call_args_list],
                             [(ev.FFN, "l0_s2"), (ev.LN2, "layer_0")])
            result = ev.read(summary)
            self.assertEqual(result["job_ids"], ["6898081", "6899999"])
            self.assertEqual(result["slurm_jobs_created"], 2)
            for arm, entries in saved.items():
                for name, row in entries.items():
                    self.assertEqual(result["arms"][arm][name], row)
            self.assertEqual(sum(map(len, result["arms"].values())), 9)
            reconstruct.assert_called_once_with(root / "stage", root)
            self.assertEqual(verdict.call_args.args[0], result["arms"])
