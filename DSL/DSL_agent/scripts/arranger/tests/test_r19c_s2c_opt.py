"""R19c padding, weighted placement, and same-level S2C reductions."""

from collections import Counter
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.dsl.parser import parse
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
from arranger.experiments.r19c_s2c_precision_speed_eval import LOW_AMPLITUDES, _eligible_cases, _sweep_cap
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_scale import emit, make_rescale_normalization
from arranger.kernels.transformer import _safe_domain_pad, linear
from arranger.kernels.layout import multi_token_layout, pack_sequence
from arranger.manage.greedy import RecordingBackend
from arranger.plan import express, plan_program, verify_program
from arranger.stage_plan import labels, model_for, simulate, stage_cut
import test_r19b_multi_token


PROFILE = PoseidonGpuProfile('s2c_v4')
SOURCE = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def r19c_probe(x: Cipher[1,2,4]):
    v0 = pack(x, layout="token")
''' + ''.join(f'    v{i} = act(v{i - 1}, fn="square", method="exact")\n' for i in range(1, 13)) + '    return v12\n'
FROZEN = {f'v{i}': dict(fn='square', method='exact', op_id=i) for i in range(1, 13)}


class R19cS2cOptTest(unittest.TestCase):
    def test_t1_safe_domain_padding_and_replays(self):
        for lo, hi, value in ((-0.25, 2.0, 0.0), (1.335, 15.07, 2.02175), (0.93, 7.28, 1.2475),
                              (0.0035, 1.0, 0.950175), (-12.0, -3.0, -3.45)):
            actual = _safe_domain_pad((lo, hi))
            self.assertTrue(lo < actual < hi)
            self.assertAlmostEqual(actual, value, places=12)
        compact = test_r19b_multi_token.R19bMultiTokenTest()
        compact.test_t3_parallel_activation_normalization_and_domains()
        compact.test_t4_attention_one_and_multiple_groups()

    def test_t2_attenuation_changes_cuts_and_replays(self):
        program = parse(SOURCE.replace('slots=16384', 'slots=32768').replace('l_max=5, boot_out_level=5',
                                                                          'l_max=23, boot_out_level=23'))
        _, graph, _, recorder = plan_program(program, {}, profile=PROFILE.name, keep_recorder=True)
        stages = labels(graph, recorder)
        model = model_for(PROFILE.name)
        plain, _ = stage_cut(graph, stages, model, node_peaks=[0.6] * len(graph.kind))
        peaks = [6.0 if node in plain.boot_nodes else 0.6 for node in range(len(graph.kind))]
        baseline, _ = stage_cut(graph, stages, model, node_peaks=peaks)
        explicit_zero, _ = stage_cut(graph, stages, model_for(PROFILE.name, atten_noise_weight=0.0),
                                     node_peaks=peaks)
        self.assertEqual(baseline.refreshed_uses, explicit_zero.refreshed_uses)
        self.assertEqual(baseline.latency_us, explicit_zero.latency_us)
        weighted = replace(model, atten_noise_weight=0.05)
        selected, stats = stage_cut(graph, stages, weighted, node_peaks=peaks)
        self.assertNotEqual(selected.boot_nodes, baseline.boot_nodes)
        def factor(nodes):
            return sum(16 if peaks[key] == 6.0 else 2 for key in nodes)
        self.assertLess(factor(selected.boot_nodes), factor(baseline.boot_nodes))
        self.assertIsNotNone(simulate(graph, selected.refreshed_uses, weighted, node_peaks=peaks))
        expected = selected.latency_us + weighted.atten_noise_weight * weighted.boot_us * (factor(selected.boot_nodes) - selected.boots)
        self.assertTrue(math.isclose(stats['objective_us'], expected, rel_tol=1e-9, abs_tol=1e-3))
        plan = express(graph, recorder, selected, profile=PROFILE.name, node_peaks=peaks)
        replay = verify_program(program, {}, plan, profile=PROFILE.name)
        self.assertEqual(set(replay['boot_input_levels'].values()), {5})

    def test_t3_repack_custom_cap_and_noise_weight(self):
        with TemporaryDirectory() as root:
            package = repack_program(SOURCE, {}, FROZEN, Path(root)/'export', scale_mode='s2c_v4',
                                     calibration_inputs={'x': np.ones((1, 2, 4))},
                                     boot_range_cap=0.72, atten_noise_weight=0.05)
            levels = json.loads((package/'config/refresh_plan.json').read_text())['levels']
            self.assertEqual(levels['boot_range_cap'], 0.72)
            self.assertEqual(levels['atten_noise_weight'], 0.05)
            for cap in (0.0, 0.951, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    repack_program(SOURCE, {}, FROZEN, Path(root)/'invalid', scale_mode='s2c_v4', boot_range_cap=cap)

    def test_t4_lazy_fusion_and_boundary_types(self):
        n = PROFILE.slots
        for transformer in (False, True):
            graph = RecordingBackend(n)
            x = graph.input(0)
            if transformer:
                layout = multi_token_layout(n, 2, 4)
                matrix = np.arange(1, 17, dtype=float).reshape(4, 4) / 64
                (value,), _ = linear(graph, [x], layout, matrix, n1=4)
                inputs = pack_sequence(np.arange(8).reshape(2, 4) / 8, layout)
                graph.output([value.bootstrap()])
            else:
                a, b, c = x * 0.125, x.rotate(1) * 0.25, x * 0.0625
                split = a - b
                value = split + c
                inputs = [np.linspace(-0.5, 0.5, n)]
                graph.output([value.bootstrap() + split.rotate(1)])
            site, = [node.id for node in graph.nodes if node.kind == 'bootstrap']
            summary, seen, outputs, types = {}, [], [], []
            with TemporaryDirectory() as folder:
                for lazy in (False, True):
                    trace = Path(folder)/f'{lazy}.mlir.gz'
                    levels = {}
                    emit(graph, trace, PROFILE.spec, name='r19c', locations={site: 'poseidon_agent_boot_0'},
                         multiply_levels=3, scale_mode='s2c_v4', rns_moduli=PROFILE.q_primes,
                         boot_input_levels=levels, s2c_lazy_rescale=lazy, s2c_lazy_rescale_summary=summary)
                    seen.append(levels)
                    operations = _trace_instructions(trace)
                    outputs.append(_replay_trace(operations, inputs)[0])
                    counts = Counter(op for _, op, *_ in operations[0])
                    with gzip.open(trace, 'rt') as stream:
                        for line in stream:
                            if '"ckks.rescalec"' in line:
                                (a, scale, l_in), (_, target, l_out) = [tuple(map(int, m)) for m in re.findall(
                                    r'poly<(\d+) \* (\d+) \* (\d+)>', line)]
                                make_rescale_normalization(PROFILE.q_primes[:l_in + 1], 2.0**scale,
                                                           l_in - l_out, 2.0**target)
                            elif line.startswith('    return '):
                                types.append(line.split(' : ', 1)[1])
                    if not lazy:
                        eager = counts['rescalec']
                self.assertGreater(summary['rescales_eliminated'], 0)
                self.assertEqual(eager - counts['rescalec'], summary['rescales_eliminated'])
            self.assertEqual(seen, [{site: 5}, {site: 5}])
            self.assertEqual(types[0], types[1])
            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-12, rtol=0)

    def test_t5_client_cli_and_evidence_fields(self):
        source = (Path(__file__).resolve().parents[1]/'runners/poseidon_s2c_plan_runner.cpp').read_text()
        for token in ('--fixtures', '--reports', '--decodeds', '--traces', '--amplitude-sweep',
                      'shared_setup_ms', 'shared_init_ms', 'median_ms', 'rms_complex',
                      'slots_above_1e-3', 'q_primes', 'p_primes', 'max_eval_key_log2_pq'):
            self.assertIn(f'"{token}"', source)

    def test_downward_cap_uses_largest_point_within_ten_percent(self):
        points = [dict(amplitude=a, rms_complex=a*error, rel_rms=error, rel_max=error,
                       max_abs_real=a*error, max_abs_imag=0.0)
                  for a, error in zip(LOW_AMPLITUDES, [0.001, 0.3, 0.2, 0.10, 0.109, 0.111, 0.15])]
        cap, best, ratios = _sweep_cap({'points': points})
        self.assertEqual(cap, 0.24)
        self.assertAlmostEqual(best, 0.10)
        self.assertAlmostEqual(ratios[0.03], 0.001)
        points[3]['rel_rms'] = 0.01
        with self.assertRaisesRegex(ValueError, 'Invalid relative error'):
            _sweep_cap({'points': points})

    def test_admission_checks_all_samples_and_ranks_ties(self):
        cap = 0.24
        def row(weight, boots, power, samples):
            return dict(cap=cap, atten_noise_weight=weight, boots=boots, sum_2_pow_k=power,
                        samples={tag: {'max_boot_peak': value} for tag, value in samples.items()})

        heldout = dict(heldout_short=0.3, heldout_mid=0.32, heldout_long=1.35 * cap)
        candidates = [row(0.0, 79, 200, heldout), row(0.02, 78, 200, heldout), row(0.05, 78, 200, heldout),
                      row(0.0, 81, 100, heldout), row(0.02, 70, 90, dict(heldout, heldout_mid=0.33)),
                      row(0.05, 60, 80, {'heldout_short': 0.3})]
        self.assertEqual(_eligible_cases(candidates, 'bert-layer0', cap),
                         [candidates[1], candidates[2], candidates[0]])
        candidates = [row(0.0, 96, 100, {'train:0': 1.35 * cap}), row(0.02, 96, 90, {'train:0': 0.33}),
                      row(0.05, 97, 90, {'train:0': 0.3})]
        self.assertEqual(_eligible_cases(candidates, 'resnet20', cap), candidates[:1])


if __name__ == '__main__':
    unittest.main()
