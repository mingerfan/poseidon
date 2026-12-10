"""Deterministic fixtures for static replica periods and integer Boot restoration."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.dsl.parser import parse
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.experiments.r19c_s2c_precision_speed_eval import _trace
from arranger.experiments.r19f_xavg_int_atten_and_resnet20_eval import (
    _two_pass_summary, choose_r19f_candidate,
)
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import emit
from arranger.kernels.poly import cheb_fit
from arranger.manage.greedy import RecordingBackend
from arranger.plan import _record_candidate, collect_static_periods, s2c_integer_attenuation
from test_r19d_s2c_ladder_and_relmax import bind_test_plan
from test_r19e_conv_opt_and_lazy_prune import deterministic


Q43 = PoseidonGpuProfile('s2c_v4')
CNN = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def xavg_probe(x: Cipher[1,3,32,32]):
    packed = pack(x, layout="mux")
    first = conv2d(packed, w=W["w1"], stride=(1,1), pad=(1,1))
    activated = act(first, fn="relu", method="cheb", deg=127, domain=(-2.0,2.0))
    second = conv2d(activated, w=W["w2"], stride=(2,2), pad=(1,1))
    sx = slice(activated, axis=2, start=0, step=2)
    sy = slice(sx, axis=3, start=0, step=2)
    skip = pad(sy, pads=(0,0,0,0,8,8))
    merged = add(second, skip)
    pooled = mean(merged, axis=(2,3), keepdim=False)
    logits = linear(pooled, w=W["w3"])
    return logits
'''


def cnn_fixture():
    weights = dict(w1=deterministic((16, 3, 3, 3), divisor=128),
                   w2=deterministic((32, 16, 3, 3), divisor=256),
                   w3=deterministic((3, 32), divisor=64))
    frozen = {'activated': dict(fn='relu', method='cheb', op_id=2, deg=127, domain=[-2., 2.],
                                coefficients=cheb_fit('relu', 127, -2., 2.).tolist())}
    return weights, frozen, {'x': deterministic((1, 3, 32, 32))}


def bind_runtime_plan(trace, lowered, profile):
    """Bind fixture ValueIds and normalize their operator names as in a real RuntimePlan."""
    runtime = bind_test_plan(trace, lowered, profile)
    tape = _trace_instructions(trace)
    names = {'rotatec': 'rotate', 'rescalec': 'rescale', 'modswitchc': 'mod_switch', 'mulcp': 'mul_cp'}
    for step in runtime['execution']:
        original = step['op']
        if original in names:
            step['op'] = names[original]
        if original == 'rotatec':
            step['attrs'] = dict(steps=tape[0][step['ordinal']][3])
    return runtime


class XavgTest(unittest.TestCase):
    def test_t1_s2c_integer_attenuation(self):
        self.assertEqual(s2c_integer_attenuation(.1, .1, 8), (1, 1))
        for period in (1, 2, 4, 8):
            for peak in (.101, .23, .34, .89, 1.0, 12.17):
                factor, xavg = s2c_integer_attenuation(peak, .1, period)
                self.assertEqual(xavg, period)
                self.assertEqual(factor % period, 0)
                self.assertLessEqual(peak / factor, .1)
                self.assertTrue(factor == period or peak / (factor - period) > .1)
        for args in ((-1, .1, 1), (float('nan'), .1, 1), (1, 0, 1), (1, .96, 1),
                     (1, .1, 3), (1, .1, True), (2**28, .1, 1), (1, 1e-300, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                s2c_integer_attenuation(*args)

    def test_t2_xavg_and_binary_addition_chain_emission_and_audit(self):
        slots = Q43.slots
        graph = RecordingBackend(slots)
        graph.output([graph.input(0).bootstrap()])
        site = graph.nodes[0].id
        for period, factor in ((1, 3), (2, 6), (2, 10), (8, 24), (4, 44), (8, 48), (8, 64)):
            with self.subTest(period=period, factor=factor), TemporaryDirectory() as tmp:
                root = Path(tmp)
                trace = root/'trace.mlir.gz'
                emit(graph, trace, Q43.spec, name='xavg_test', locations={site:'poseidon_agent_boot_0'},
                     multiply_levels=3, scale_mode='s2c_v4', rns_moduli=Q43.q_primes,
                     boot_atten_factors={0:factor}, boot_xavg_p={0:period})
                tape = _trace_instructions(trace)
                period_block = slots // period
                boot_idx = next(i for i, (_, op, _, _) in enumerate(tape[0]) if op == 'bootstrapc')
                post = tape[0][boot_idx+1:]
                offsets = [arg for _, op, _, arg in post if op == 'rotatec']
                self.assertEqual(offsets, [period_block*(1 << i) for i in range(period.bit_length()-1)])
                q = factor // period
                self.assertEqual(sum(op == 'addcc' for _, op, _, _ in post),
                                 period.bit_length()-1 + q.bit_length()-1 + q.bit_count()-1)
                self.assertTrue(all(np.array_equal(v, np.full(slots, 1.0/factor)) for v in tape[1].values()))
                packed = np.tile(deterministic((period_block,)), period)
                actual, _ = _replay_trace(tape, [packed])
                np.testing.assert_allclose(actual[0], packed, atol=1e-12, rtol=0)

                # The input model vector above remains deterministic. Draw only
                # the Gaussian residual injected at the mock Boot output.
                noise = np.random.default_rng(19).normal(scale=1e-5, size=slots)
                step = period_block
                averaged = noise
                spike = np.zeros(slots)
                spike[0] = 1e-4
                for _ in offsets:
                    averaged = averaged + np.roll(averaged, -step)
                    spike = spike + np.roll(spike, -step)
                    step *= 2
                if period > 1:
                    self.assertLess(np.std(averaged*q), np.std(noise*factor))
                self.assertAlmostEqual((spike*q).max(), 1e-4*factor/period)

                row = dict(agent_node=0, external_input_index=0, emitter_input_level=5,
                           atten_k=(factor-1).bit_length(), atten_factor=factor, atten_xavg=period)
                if period > 1:
                    row['atten_block'] = period_block
                rows = [row]
                lowered = root/'lowered.mlir'
                runtime = bind_runtime_plan(trace, lowered, Q43)
                bundle = root/'test.bundle'
                both = (audit_plan(lowered, runtime, Q43.spec, rows),
                        audit_runtime_plan_only(runtime, Q43.spec, rows, bundle=bundle)['boots'])
                self.assertTrue(all(b[0]['atten_factor'] == factor and b[0]['atten_xavg'] == period for b in both))
                lowered_text = lowered.read_text()
                for i, (_, op, _, arg) in enumerate(tape[0]):
                    if op != 'rotatec':
                        continue
                    changed = deepcopy(runtime)
                    step = next(s for s in changed['execution'] if s['ordinal'] == i)
                    step['attrs']['steps'] = arg + 1
                    lowered.write_text(lowered_text.replace(f'offset = array<i64: {arg}>',
                                                            f'offset = array<i64: {arg+1}>', 1))
                    with self.assertRaises(ValueError):
                        audit_plan(lowered, changed, Q43.spec, rows)
                    with self.assertRaises(ValueError):
                        audit_runtime_plan_only(changed, Q43.spec, rows, bundle=bundle)
                removed = next(step for step in reversed(runtime['execution']) if step['op'] == 'add_cc')
                changed = deepcopy(runtime)
                changed['execution'] = [step for step in changed['execution'] if step['ordinal'] != removed['ordinal']]
                removed_value = tape[0][removed['ordinal']][0]
                lowered.write_text(''.join(line for line in lowered_text.splitlines(keepends=True)
                                           if not line.lstrip().startswith(removed_value + ' =')))
                with self.assertRaises(ValueError):
                    audit_plan(lowered, changed, Q43.spec, rows)
                with self.assertRaises(ValueError):
                    audit_runtime_plan_only(changed, Q43.spec, rows, bundle=bundle)
                lowered.write_text(lowered_text)
                data = bundle/'data.bin'
                with data.open('r+b') as stream:
                    stream.write(struct.pack('<d', 1.0/factor + .001))
                with self.assertRaisesRegex(ValueError, 'wrapper scalar'):
                    audit_plan(lowered, runtime, Q43.spec, rows)
                with self.assertRaisesRegex(ValueError, 'wrapper scalar'):
                    audit_runtime_plan_only(runtime, Q43.spec, rows, bundle=bundle)

        with self.subTest(transport='shared bundle encodings'), TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = RecordingBackend(slots)
            inputs = [graph.input(i) for i in range(3)]
            graph.output([value.bootstrap() for value in inputs])
            factors = (6, 6, 10)
            trace = root/'transfer.mlir.gz'
            emit(graph, trace, Q43.spec, name='xavg_transfer',
                 locations={node.id:f'poseidon_agent_boot_{node.id}' for node in graph.nodes},
                 multiply_levels=3, scale_mode='s2c_v4', rns_moduli=Q43.q_primes,
                 boot_atten_factors=dict(enumerate(factors)), boot_xavg_p=dict.fromkeys(range(3), 2))
            runtime = bind_runtime_plan(trace, root/'lowered.mlir', Q43)
            rows = [dict(agent_node=i, emitter_input_level=5, atten_factor=factor, atten_xavg=2)
                    for i, factor in enumerate(factors)]
            values = {row['id']:row for row in runtime['values']}
            next_id = len(values)

            def transfer(step_list, index, sources):
                nonlocal next_id
                destinations = list(range(next_id, next_id+len(sources)))
                next_id += len(sources)
                for source, destination in zip(sources, destinations, strict=True):
                    row = dict(values[str(source)], id=str(destination))
                    values[str(destination)] = row
                    runtime['values'].append(row)
                step_list.insert(index, dict(kind='transfer', inputs=sources, outputs=destinations))
                return destinations

            multiplications = [step for step in runtime['execution'] if step['op'] == 'mul_cp']
            first, repeated, last = [step['inputs'][1] for step in multiplications]
            self.assertEqual(repeated, first)
            self.assertNotEqual(first, last)
            moved_last, moved_first = transfer(runtime['initialization'], len(runtime['initialization']),
                                               [last, first])
            for step in multiplications:
                step['inputs'][1] = moved_first if step['inputs'][1] == first else moved_last
            boot = next(step for step in runtime['execution'] if step['op'] == 'boot')
            boot['inputs'] = transfer(runtime['execution'], runtime['execution'].index(boot), boot['inputs'])
            bundle = root/'test.bundle'
            audit = audit_runtime_plan_only(runtime, Q43.spec, rows, bundle=bundle)
            self.assertEqual([row['atten_factor'] for row in audit['boots']], list(factors))
            multiplications[-1]['inputs'][1] = moved_first
            with self.assertRaisesRegex(ValueError, 'Conflicting Boot attenuation for shared bundle encoding'):
                audit_runtime_plan_only(runtime, Q43.spec, rows, bundle=bundle)

    def test_t3_static_period_propagation_cnn_and_token(self):
        weights, frozen, _ = cnn_fixture()
        program = parse(CNN.replace('slots=16384', 'slots=32768'))
        expected = {'first':2, 'activated':2, 'second':4, 'skip':4, 'merged':4, 'pooled':1, 'logits':1}
        for index, op in enumerate(program.ops):
            name, = op.outputs
            if name not in expected:
                continue
            with self.subTest(output=name):
                part = replace(program, ops=program.ops[:index+1], outputs=(name,))
                inner, recorder, _, _ = _record_candidate(part, weights, Q43.name, False, frozen, True, None,
                                                           conv_schedule='factorized')
                periods = collect_static_periods(part, weights, recorder=recorder, inner=inner, profile=Q43.name,
                                                frozen_approximations=frozen, conv_schedule='factorized')
                self.assertEqual(periods[recorder.output_nodes[0]], expected[name])
        token = parse('''@fhe.program(slots=32768, refresh="agent", placement="program-plan", l_max=23, boot_out_level=23)
def token_probe(x: Cipher[1,2,4]):
    packed = pack(x, layout="multi_token")
    output = act(packed, fn="square", method="exact")
    return output
''')
        self.assertTrue(all(period == 1 for period in collect_static_periods(token, {}, profile=Q43.name)))

    def test_t4_repack_xavg_int_standalone_package(self):
        weights, frozen, sample = cnn_fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root/'input.npy', sample['x'], allow_pickle=False)
            results = {}
            for mode in ('pow2', 'xavg_int'):
                base = root/mode
                package = repack_program(CNN, weights, frozen, base/'export',
                                         scale_mode='s2c_v4', conv_schedule='factorized',
                                         boot_atten_mode=mode, boot_range_cap=.025, calibration_inputs=sample)
                plan = read(package/'config/refresh_plan.json')
                self.assertEqual(plan['source'], 'arranger.lower; package call sequence identical')
                weights_path = package.parent/'weights/xavg_probe.npz'
                subprocess.run([sys.executable, '-B', str(package/'run_numpy.py'), '--weights', str(weights_path),
                                '--inputs', str(root/'input.npy'), '--output', str(base/'out.npy')], check=True)
                trace = _trace(package, weights_path, base/'trace', lazy=True, rotation='direct')
                rows = read(trace.parent/'agent_boot_trace.json')
                lowered = base/'lowered.mlir'
                runtime = bind_runtime_plan(trace, lowered, Q43)
                self.assertEqual(len(audit_plan(lowered, runtime, Q43.spec, rows)), plan['boots'])
                self.assertEqual(audit_runtime_plan_only(runtime, Q43.spec, rows,
                                                       bundle=base/'test.bundle')['boot_count'], plan['boots'])
                if mode == 'xavg_int':
                    xavg = [r for r in rows if r.get('atten_xavg', 1) > 1]
                    self.assertTrue(xavg)
                    for row in xavg:
                        self.assertEqual(row['atten_block'], Q43.slots // row['atten_xavg'])
                        self.assertEqual(row['atten_factor'] % row['atten_xavg'], 0)
                        self.assertEqual(row['atten_factor'], plan['boot_atten_factors'][str(row['agent_node'])])
                program = parse((package/'program.ptdsl').read_text())
                tape = _trace_instructions(trace)
                output, _ = _replay_trace(tape, _sample_inputs(program, sample))
                results[mode] = (output, np.load(base/'out.npy', allow_pickle=False),
                                 {arg for _, op, _, arg in tape[0] if op == 'rotatec'})
            old, new = results['pow2'], results['xavg_int']
            for first, second in zip(old[:2], new[:2], strict=True):
                np.testing.assert_allclose(first, second, atol=1e-12, rtol=0)
            self.assertFalse(new[2] - old[2])

    def test_t5_candidate_selection_and_two_pass_summary(self):
        def candidate(boots, factor, weight, *, cap=.10, passed=True):
            return dict(boots=boots, sum_atten_factor=factor, atten_noise_weight=weight,
                        cap=cap, gates=dict(all=passed))

        best = candidate(25, 404, .02)
        rows = [candidate(24, 500, 0), best, candidate(25, 404, .05), candidate(26, 300, .05),
                candidate(25, 100, .05, cap=.12), candidate(24, 200, 0, passed=False)]
        self.assertIs(choose_r19f_candidate(rows, cap=.10), best)
        first = dict(shared_setup_ms=100, shared_init_ms=200, online_execution_ms=4300,
                     max_abs_real=.006, max_abs_imag=9e-6, first_boot_ms=350)
        second = dict(shared_setup_ms=100, shared_init_ms=200, online_execution_ms=3800,
                      max_abs_real=.005, max_abs_imag=8e-6, first_boot_ms=31)
        summary = _two_pass_summary([first, second])
        self.assertEqual([summary[k]['online_execution_ms'] for k in ('pass1','pass2')], [4300,3800])
        self.assertEqual([summary[k]['first_boot_ms'] for k in ('pass1','pass2')], [350,31])
        self.assertEqual(summary['max_abs_real'], .006)
        with self.assertRaises(ValueError):
            _two_pass_summary([first, dict(second, shared_init_ms=201)])


if __name__ == '__main__':
    unittest.main()
