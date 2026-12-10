"""Directed R26c checks for fused rotations, deferred products, and evidence."""

from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.experiments import r26c_bert_base_t128_eval as ev
from arranger.kernels import transformer as tr
from arranger.kernels.layout import MultiTokenLayout, unpack_sequence
from test_r26a_bert_base_t128 import _attention_source, _wave
from test_r26b_bert_base_t128 import _attention


class R26cTests(unittest.TestCase):
    def test_t1_fused_rotation_offsets_and_attention_counts(self):
        slots = 128
        source = _wave((slots,), 17)
        backend = MockBackend(slots)
        backend.bind([source])
        ciphertext = backend.input(0)
        for giant, baby, radix in ((41, -3, 4), (12, 5, 3), (-27, 0, 7)):
            table = tr._rot_table_fused(ciphertext, 13, giant, baby, radix)
            for i, value in enumerate(table):
                s, offset = divmod(i, radix)
                np.testing.assert_array_equal(value.value, np.roll(source, -(s * giant + offset * baby)))
        layout = MultiTokenLayout(32768, 128, 768, 256)
        counter = CountBackend(32768)
        kernel = tr._multi_matmul_chunked
        score, packed, v = _attention(counter, kernel, layout, 12, 64)
        kernel(counter, score, packed, v, layout, False, 12, 12, None, 'all', 64)
        counts = counter.stats()['counts']
        self.assertEqual(counts['mul_cc'], 768)
        self.assertLessEqual(counts['rot'], 1500)
        self.assertGreaterEqual(6561 / counts['rot'], 4.3)

    def test_t2_deferred_mulcc_modes_and_ideal_replay(self):
        from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
        from arranger.export.gpu import PoseidonGpuProfile
        from arranger.export.poseidon_gpu_scale import emit
        from arranger.manage.greedy import RecordingBackend

        profile = PoseidonGpuProfile('s2c_q50p25')
        graph = RecordingBackend(profile.slots)
        x, y, z, w = [graph.input(i) for i in range(4)]
        graph.output([x*y + -(x*.75*z) + z*w])
        inputs = [_wave((profile.slots,), period) for period in (13, 17, 23, 31)]
        results = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ('default', 'off', *ev.LAZY_MODES):
                trace = root/f'{mode}.mlir.gz'
                summary = {}
                args = {} if mode == 'default' else dict(s2c_lazy_mulcc=mode, s2c_lazy_mulcc_summary=summary)
                emit(graph, trace, profile.spec, name='probe', locations={}, multiply_levels=3,
                     scale_mode='s2c_q50p25', rns_moduli=profile.q_primes, **args)
                tape = _trace_instructions(trace)
                results[mode] = _replay_trace(tape, inputs)[0], Counter(op for _, op, _, _ in tape[0])
                with gzip.open(trace, 'rt') as stream:
                    code = stream.read()
                if mode == 'default':
                    baseline = code
                elif mode == 'off':
                    self.assertEqual(code, baseline)
                else:
                    saved = summary['mulcc_deferred'] - summary['lazy_mulcc_roots']
                    self.assertGreater(saved, 0)
                    expected = 3 if mode == 'relin_rescale' else 2
                    for op in ('addcc', 'modswitchc'):
                        self.assertTrue(any(f'{expected} * 80 *' in line.split('->')[1]
                                            for line in code.splitlines() if f'"ckks.{op}"' in line))
                    previous = results['off'][1]
                    actual = results[mode][1]
                    self.assertEqual(previous['rescalec'] - actual['rescalec'], saved)
                    self.assertEqual(previous['relinearize'] - actual['relinearize'],
                                     saved if mode == 'relin_rescale' else 0)
                    np.testing.assert_allclose(results[mode][0], results['off'][0], atol=1e-12, rtol=0)

    def test_t3_zero_boot_linear_and_fused_template_binding(self):
        from arranger.dsl.parser import parse
        from arranger.experiments.r19a_s2c_gpu_eval import _trace_instructions
        from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
        from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
        from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import build_rebind_package
        from arranger.experiments import r26a_bert_base_t128_eval as previous
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze
        from arranger.export.gpu import PoseidonGpuProfile, repack_program
        from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
        from arranger.kernels.layout import pack_sequence
        from arranger.lower import pack_inputs
        from arranger.transformer_tensor import run
        from test_r19f_xavg_int_atten import bind_runtime_plan

        attention = previous._source(previous.ARM_ATTN)
        core = parse(ev._module_source(ev.ARM_CORE_ATTN, attention, None))
        fused_program = parse(ev._module_source(ev.ARM_FUSED, attention, None))
        self.assertNotEqual(core.name, fused_program.name)

        linear = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def linear(x: Cipher[1,128,256]):
    h = pack(x, layout="token")
    y = linear(h, w=W["w"], b=W["b"], algo="bsgs")
    return y
'''
        fused = _attention_source(128, 512, 8, 8).replace('    return y\n', '''    o = linear(y, w=W["w"], b=W["b"], algo="bsgs")
    r = add(o, p)
    z = layernorm(r, w=W["g"], b=W["b"], eps=1e-12, rsqrt_method="remez", rsqrt_domain=(0.0001,0.03), rsqrt_deg=7, rsqrt_fit="relative")
    return z
''')
        general = dict(w=_wave((256, 256), 17)*.01, b=_wave((256,), 19)*.01)
        src = {'x': _wave((1, 128, 256), 37)*.1}
        profile = PoseidonGpuProfile('s2c_q50p25')
        mode = dict(ev.TEMPLATE, s2c_lazy_mulcc='relin_rescale')
        for name, source, weights, sample, width in (
                ('linear', linear, general, src, 256),
                ('fused', fused, dict(w=_wave((512, 512), 17)*.01, b=_wave((512,), 19)*.01,
                                      g=np.linspace(.9, 1.1, 512)),
                 dict(x=_wave((1, 128, 512), 37)*.1,
                      mask=(np.arange(128)[None, :] < 64).astype(float)), 512)):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, base_program, table = _freeze(source)
                package = repack_program(source, weights, table, root/'repack',
                                         scale_mode='s2c_q50p25', token_layout='multi_token',
                                         calibration_inputs=sample)
                original_weights, = (package.parent/'weights').glob('*.npz')
                modified = {key: value * .9 for key, value in weights.items()}
                target_weights = root/'target.npz'
                np.savez(target_weights, **modified)
                trace = root/'trace'
                result = subprocess.run([sys.executable, '-B', str(package/'trace_model.py'),
                                         '--weights', str(original_weights), '--output-dir', str(trace),
                                         '--rotation-policy', 'direct', '--s2c-lazy-rescale', '--s2c-alap-levels',
                                         '--s2c-lazy-mulcc', 'relin_rescale'], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                base = capture_package_template(package, original_weights, **mode)
                target = build_rebind_package(package, source, table, root/'target')
                rebound = capture_package_template(target, target_weights, **mode)
                self.assertEqual(base['structure_signature'], rebound['structure_signature'])
                self.assertEqual(base['earth_boots'], rebound['earth_boots'])
                mlir = trace/'trace_model.mlir.gz'
                compiled = root/'test.runtime-plan.json'
                compiled.write_text(json.dumps(bind_runtime_plan(mlir, root/'lowered.mlir', profile)))
                report = rebind_compiled_template(compiled, base['structure_signature'], target, target_weights,
                                                  root/'rebound', audit=True, **mode)
                self.assertEqual(report['structure_signature'], rebound['structure_signature'])
                self.assertTrue((root/'rebound/runtime-plan-only-audit.json').is_file())
                tape = _rebind_ideal_tape(_trace_instructions(mlir), base['encode_payloads'], rebound['encode_payloads'])
                deployed = parse((package/'program.ptdsl').read_text())
                inputs = [row[0] for row in pack_inputs(deployed, [sample[p.name] for p in deployed.params])]
                expected = run(base_program, modified, sample, point_evaluator=_table_evaluator(table))[0]
                layout = MultiTokenLayout(32768, 128, width, 256)
                refs = np.stack(pack_sequence(expected, layout))
                rows = ev._replay(tape, [(inputs, refs)]*4, root/'samples')
                self.assertTrue(all(row['math_pass'] and row['max_abs_error'] <= 1e-12 for row in rows.values()))
                if name == 'linear':
                    self.assertTrue(all(row['sites'] == row['max_boot_peak'] == 0 for row in rows.values()))
                else:
                    self.assertTrue(base['earth_boots'])
                    self.assertGreater(ev.read(trace/'s2c_lazy_mulcc_summary.json')['mulcc_rescales_eliminated'], 0)

    def test_t4_four_arm_evidence_and_boundaries(self):
        from arranger.experiments.r26b_bert_base_t128_eval import _compare_verdict

        arms, selected = {}, {}
        for arm, boots, wall in zip(ev.ARMS, (19, 26, 0, 1), (5600., 6500., 570., 120.), strict=True):
            selected[arm] = dict(graph=(boots, 1, 1, 1, 4, boots), encodes=10, template_signature='locked')
            arms[arm] = {}
            for i, (name, _, _) in enumerate(ev.INSTANCES[arm]):
                compilation = dict(bundle_id=f'{arm}/{name}', hecate_opt_invocations=int(i == 0),
                                   boot_count=boots, encode_count=10)
                compilation.update(dict(total_compile_and_audit_s=15.) if i == 0 else
                                   dict(rebind_and_audit_wall_s=2., structure_signature='locked',
                                        changed_blobs=10, boot_contract_match=True))
                sample = dict(native_boot_instructions=boots, host_boot_instructions=0, rotation_keys=4,
                              secret_key_assisted_refresh=False, boot_trace_passed=True,
                              online_execution_ms=wall, allocated_peak_bytes=2**30,
                              max_abs_imag=.0001, rel_max_imag=.0001, original_tolerance_passed=boots == 0,
                              **dict.fromkeys(ev.L2, .0001), **dict.fromkeys(ev.COSINE, .99999))
                arms[arm][name] = dict(compilation=compilation, runs={tag: dict(sample) for tag in ev.REP4_TAGS})
        verdict = ev.stage_verdict(arms, selected, 'relin_rescale')
        self.assertEqual(verdict['status'], 'R26C_A800_COMPLETE')
        self.assertEqual((verdict['samples'], verdict['native_boots'], verdict['zero_compile_rebindings']), (36, 368, 5))
        self.assertEqual(verdict['original_tolerance_passed_count'], 12)
        self.assertEqual(verdict['formal_security'], 'NOT_MET')
        shifted = deepcopy(arms)
        for run in shifted[ev.ARM_CORE_ATTN]['layer_0']['runs'].values():
            run['online_execution_ms'] = 6000.
        self.assertEqual(ev.stage_verdict(shifted, selected, 'relin_rescale')['status'], 'R26C_A800_COMPLETE_PARTIAL')
        self.assertEqual(ev.stage_verdict(shifted, selected, 'rescale_only')['status'], 'R26C_A800_COMPLETE')
        for run in shifted[ev.ARM_FUSED]['layer_0']['runs'].values():
            run['online_execution_ms'] = 7800.
        result = ev.stage_verdict(shifted, selected, 'rescale_only')
        self.assertTrue(result['gates'][ev.ARM_FUSED]['online'])
        self.assertFalse(result['comparison']['r26c']['passed'])
        for key, value in (('hecate_opt_invocations', 1),
                           ('bundle_id', arms[ev.ARM_LINEAR]['l0_q']['compilation']['bundle_id'])):
            altered = deepcopy(arms)
            altered[ev.ARM_LINEAR]['l0_k']['compilation'][key] = value
            with self.assertRaises(ValueError):
                ev.stage_verdict(altered, selected, 'relin_rescale')
        altered = deepcopy(verdict)
        altered['summaries'][ev.ARM_CORE_ATTN]['min_cosine'] += 1e-15
        self.assertTrue(_compare_verdict(verdict, altered))
        altered['summaries'][ev.ARM_CORE_ATTN]['min_cosine'] += 1e-9
        self.assertFalse(_compare_verdict(verdict, altered))
        self.assertFalse(_compare_verdict(verdict, dict(verdict, zero_compile_rebindings=4)))

    def test_t5_lazy_import_cli_and_probe_fallback(self):
        source = f'''import sys, {ev.__name__}
assert not {{'torch', 'transformers', 'arranger.export.gpu', 'arranger.transformer_tensor'}} & sys.modules.keys()
'''
        subprocess.run([sys.executable, '-B', '-c', source], check=True)
        for command in ('mac', 'a800', 'verify_a800'):
            proc = subprocess.run([sys.executable, '-B', '-m', ev.__name__, command], capture_output=True)
            self.assertEqual(proc.returncode, 2)
        with TemporaryDirectory() as tmp:
            for code, mode in ((0, 'relin_rescale'), (1, 'rescale_only')):
                with patch.object(ev.subprocess, 'run', return_value=subprocess.CompletedProcess([], code)) as run:
                    directory = Path(tmp)/str(code)
                    report = ev._probe_3poly(Path('hecate-opt'), directory)
                    self.assertEqual(report['mode'], mode)
                    self.assertEqual(report['exit_code'], code)
                    self.assertEqual(run.call_args.kwargs['timeout'], 1)
                    self.assertIn('"ckks.addcc"', (directory/'3poly-add.mlir').read_text())


if __name__ == '__main__':
    unittest.main()
