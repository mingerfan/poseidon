"""R21a numerical equivalence, template binding, and stage admission."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r21a_offline_gen_and_template_compile_eval as ev
from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import _emit
from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import compact_softmax_program
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.gpu_preflight import frozen_plain_forward
from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
from arranger.export.transformer_package import points
from arranger.lower import pack_inputs
from arranger.manage.greedy import RecordingBackend
from arranger.plan import PlanError, _record_candidate, collect_boot_sensitivities, collect_calibration_peaks
from test_r19f_xavg_int_atten import CNN, bind_runtime_plan, cnn_fixture
from test_r20e_bert_packed_attn_and_softmax import MINI, wave


PROFILE = PoseidonGpuProfile('s2c_q50p25')


def _mini():
    program = parse(MINI.replace('arbitrary_projection', 'mini.weight'))
    weights = {'mini.weight': np.eye(32, dtype=float) + wave((32, 32), 43)*.15}
    samples = dict(x=wave((1, 8, 32), 19),
                   key_mask=np.array([[1, 1, 1, 0, 1, 1, 0, 1.]], dtype=float))
    program, table, _ = compact_softmax_program(program, weights, points(program), samples)
    return program, weights, table, samples


def _replay_bundle(plan, bundle, inputs):
    manifest = read(bundle/'manifest.json')
    contents = {row['content']: row for row in manifest['blobs']}
    values = dict(zip(plan['external_inputs'], inputs, strict=True))
    with (bundle/'data.bin').open('rb') as pack:
        for step in plan['initialization']:
            span = contents[step['payload']['content']]
            pack.seek(span['offset'])
            values[step['output']] = np.frombuffer(pack.read(span['byte_length']), dtype='<f8')
    for step in plan['execution']:
        args = [values[arg] for arg in step['inputs']]
        op = step['op']
        if op in ('mul_cp', 'mulcc'):
            value = np.multiply(*args)
        elif op in ('addcp', 'add_cc'):
            value = np.add(*args)
        elif op == 'rotate':
            value = np.roll(args[0], -step['attrs']['steps'])
        elif op == 'negatec':
            value = -args[0]
        elif op in ('relinearize', 'mod_switch', 'rescale', 'boot'):
            value = args[0]
        else:
            raise ValueError(op)
        values[step['output']] = value
    return np.stack([values[value] for value in plan['final_outputs']])


class R21aTest(unittest.TestCase):
    def test_t1_fast_calibration_peaks_exact_and_period_guard(self):
        mini, weights, table, sample = _mini()
        cnn = parse(CNN.replace('slots=16384', 'slots=32768'))
        cw, ct, cs = cnn_fixture()
        fixtures = ((mini, weights, table, sample, True, 'standard'),
                    (cnn, cw, ct, cs, False, 'factorized'))
        for program, bindings, coefficients, seed, normalize, schedule in fixtures:
            settings = dict(frozen_approximations=coefficients, conv_schedule=schedule)
            inner, recorder, _, _ = _record_candidate(program, bindings, PROFILE.name, normalize,
                                                       coefficients, True, None, conv_schedule=schedule)
            packed = pack_inputs(program, [seed[param.name] for param in program.params])
            samples = [np.repeat(row, 5, axis=0) for row in packed]
            samples[0] *= np.linspace(.80, 1.20, 5)[:, None]
            expected = ev._calibration_reference(program, bindings, samples, recorder, inner, **settings)
            for batch in (1, 4, 8):
                with self.subTest(program=program.name, batch=batch):
                    actual = collect_calibration_peaks(program, bindings, samples, recorder=recorder, inner=inner,
                                                       batch_size=batch, **settings)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            if program is cnn:
                site = recorder.calls[0][1]
                valid = [np.concatenate((row[:, :16384], row[:, :16384]), axis=1) for row in samples]
                kwargs = dict(recorder=recorder, inner=inner, period_checks={site: 2}, **settings)
                collect_calibration_peaks(program, bindings, valid, **kwargs)
                valid[0][4, 16384] += 1
                with self.assertRaisesRegex(PlanError, f'Calibration sample 4 violates the static period at Boot {site}'):
                    collect_calibration_peaks(program, bindings, valid, **kwargs)
                with self.assertRaises(ValueError):
                    collect_calibration_peaks(program, bindings, valid, batch_size=0, **kwargs)

    def test_t2_suffix_dirty_batched_sensitivity_equivalence(self):
        slots = 32
        graph = RecordingBackend(slots)
        a, b = graph.input(0), graph.input(1)
        first = (a*b+a.rotate(1)).bootstrap()
        second = (first*first-b.rotate(3)).bootstrap()
        unused = (b+a).bootstrap()
        graph.output([first * second + b, a.rotate(-9) + b, second])
        data = [np.linspace(-.2, .4, slots), np.linspace(.5, -.1, slots)]
        sites = [14, 38, 45]
        expected = ev._sensitivity_reference(graph, sites, data)
        actual = collect_boot_sensitivities(graph, sites, data)
        for key in sites:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-12, rtol=0)
        self.assertEqual(actual[45], (0.0, 0.0))
        for eps in (0, np.inf, -1, np.nan):
            with self.assertRaises(ValueError):
                collect_boot_sensitivities(graph, sites, data, eps=eps)
        for bad in ([], [14, 14, 45]):
            with self.assertRaises(ValueError):
                collect_boot_sensitivities(graph, bad, data)
        with self.assertRaises(ValueError):
            collect_boot_sensitivities(graph, sites, [data[0], np.full(slots, np.nan)])
        empty = RecordingBackend(slots)
        empty.output([empty.input(0)*2])
        self.assertEqual(collect_boot_sensitivities(empty, [], data[:1]), {})
        zero = RecordingBackend(slots)
        zero.output([zero.input(0).bootstrap()*0])
        self.assertEqual(collect_boot_sensitivities(zero, [1], data[:1]), {1: (0.0, 0.0)})
        self.assertEqual(unused.nid, next(n.id for n in reversed(graph.nodes) if n.kind == 'bootstrap'))

    def test_t3_template_capture_rebind_audit_and_mismatch_guard(self):
        program, weights, table, sample = _mini()
        source = print_program(replace(program, header=replace(program.header, slots=16384)))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = repack_program(source, weights, table, root/'export', scale_mode='s2c_q50p25',
                                     token_layout='multi_token', boot_atten_mode='xavg_sens',
                                     boot_range_cap=.36, atten_noise_weight=.05, calibration_inputs=sample)
            original = package.parent/'weights/r20e_probe.npz'
            changed = root/'changed.npz'
            target_weights = ev.synthesize_layer1_weights(weights)
            np.savez(changed, **target_weights)
            trace = _emit(package, original, root/'trace', ev.BERT_RELEASE_NODUMP)
            plan = bind_runtime_plan(trace, root/'lowered.mlir', PROFILE)
            compiled = root/'test.runtime-plan.json'
            write(compiled, plan)
            capture = capture_package_template(package, original)
            self.assertTrue(capture['earth_boots'])
            self.assertTrue(any(a.get('atten_factor', 1) > 1 for a in capture['earth_boots']))
            self.assertEqual(capture['structure_signature'], capture_package_template(package, changed)['structure_signature'])
            rebound = rebind_compiled_template(compiled, capture['structure_signature'], package, changed, root/'rebound')
            rp, bundle = read(rebound['plan_path']), rebound['bundle_dir']
            manifest = read(bundle/'manifest.json')
            self.assertEqual(manifest['bundle_format_version'], 2)
            digest = 'sha256:' + hashlib.sha256((bundle/'manifest.json').read_bytes()).hexdigest()
            self.assertEqual(rp['plaintext_bundle']['manifest_sha256'], digest)
            offset = 0
            for row in manifest['blobs']:
                self.assertEqual(row['offset'], offset)
                offset += row['byte_length']
            self.assertEqual(offset, manifest['pack_byte_length'])
            self.assertEqual(offset, (bundle/'data.bin').stat().st_size)
            audit = read(root/'rebound/runtime-plan-only-audit.json')
            self.assertEqual(audit['boot_count'], len(capture['earth_boots']))
            repacked = parse((package/'program.ptdsl').read_text())
            actual = _replay_bundle(rp, bundle, _sample_inputs(repacked, sample))
            _, expected, _ = frozen_plain_forward(repacked, target_weights, table, sample)
            np.testing.assert_allclose(actual, np.stack([row[0] for row in expected]), atol=1e-12, rtol=0)
            for signature, policy in (('invalid', 'direct'), (capture['structure_signature'], 'naf_pow2')):
                with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, 'structure differs'):
                    rebind_compiled_template(compiled, signature, package, changed, root/'reject',
                                             rotation_policy=policy)
                self.assertFalse((root/'reject').exists())
            bad_plan = package/'config/refresh_plan.json'
            config = read(bad_plan)
            key = next(iter(config['boot_atten_factors']))
            config['boot_atten_factors'][key] *= 2
            config['boot_atten_k'][key] = (config['boot_atten_factors'][key]-1).bit_length()
            bad_plan.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'structure differs'):
                rebind_compiled_template(compiled, capture['structure_signature'], package, changed, root/'reject')
            self.assertFalse((root/'reject').exists())

    def test_t4_r21a_mac_gate_and_stage_verdict(self):
        original = {'a.weight': np.array([1., .1]), 'a.bias': np.array([0.]), 'running': np.array([1], dtype=int)}
        grown = ev.synthesize_layer1_weights(original)
        for key, expected in (('a.weight', [.96, .096]), ('a.bias', [.005]), ('running', [1.])):
            np.testing.assert_array_equal(grown[key], expected)
            np.testing.assert_array_equal(grown[key], ev.synthesize_layer1_weights(original)[key])
            self.assertFalse(np.shares_memory(grown[key], original[key]))
            self.assertEqual(grown[key].dtype, np.dtype('float64'))
        offline = {}
        for name, (boots, muls, scales, rotates, keys, attenuation) in ev.GRAPH.items():
            offline[name] = dict(boots=boots, ops=dict(mulcc=muls, rescalec=scales, rotatec=rotates), sumM=attenuation,
                                 historical_structure_match=True,
                                 rotation_summary=dict(distinct_offsets=keys), repack_wall_s=5.,
                                 peak_rss_bytes=4*2**30, equivalence=dict(peak_max_difference=0.,
                                                                         sensitivity_max_difference=1e-12))
        samples = {tag: dict(max_math_error=1e-12, max_boot_peak=.59, sites_over_0p90=0,
                             plain_vs_layer0_rel_l2=.051, approx_vs_exact={'all': 2.1e-3}) for tag in ev.BERT_TAGS}
        offline['bert-layer0'].update(layer0=samples, layer1=samples, changed_blobs=2000,
                                      template_signature='abc', layer1_signature='abc')
        self.assertTrue(all(all(g.values()) for g in ev.mac_gate(offline).values()))
        offline['bert-layer0']['changed_blobs'] = 1799
        self.assertFalse(ev.mac_gate(offline)['bert-layer0']['template'])
        models = {arm: dict(compilation=dict(runtime_plan_only_audit_passed=True, full_ir_audit_passed=True,
                                             total_compile_and_audit_s=s, rebind_and_audit_wall_s=3.9,
                                             hecate_opt_invocations=int(i != 2)))
                  for i, (arm, s) in enumerate(zip(ev.ARMS, (20., 19., 0.), strict=True))}
        for arm in ev.ARMS[1:]:
            models[arm]['runs'] = {tag: dict(native_boot_instructions=14, rotation_keys=78, boot_trace_passed=True,
                                            ciphertext_vs_layer0_plain_rel_l2=.051) for tag in ev.BERT_TAGS}
            models[arm]['summary'] = dict(formal_security='NOT_MET', online_execution_ms=dict(median=1799),
                                          tier2=dict(passed=True), heldout_vs_exact_rel_l2_median=1.9e-3,
                                          max_abs_imag=2.5e-4)
        self.assertEqual(ev.stage_verdict(models, offline), 'R21A_FULL_PASS')
        base, _, changed = (models[arm] for arm in ev.ARMS)
        changed['runs']['cal_0']['ciphertext_vs_layer0_plain_rel_l2'] = .049
        self.assertEqual(ev.stage_verdict(models, offline), 'R21A_A800_COMPLETE_PARTIAL')
        changed['runs']['cal_0']['ciphertext_vs_layer0_plain_rel_l2'] = .051
        base['compilation']['total_compile_and_audit_s'] = 19.4
        self.assertEqual(ev.stage_verdict(models, offline), 'R21A_A800_COMPLETE_PARTIAL')
        changed['summary']['formal_security'] = 'PASS'
        with self.assertRaisesRegex(ValueError, 'Formal security'):
            ev.stage_verdict(models, offline)
