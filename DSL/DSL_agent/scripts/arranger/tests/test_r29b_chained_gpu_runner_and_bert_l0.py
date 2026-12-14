"""Directed R29b checks; no model assets, Slurm, or native binaries needed."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from arranger import stage_plan
from arranger.experiments import r29b_bert_l0_chained_e2e_eval as ev


def _graph(chain=None):
    dag = SimpleNamespace(kind=[], args=[], _outputs=[])
    labels = []

    def add(kind, depth, *args):
        labels.append((depth, 0, 0))
        dag.kind.append(kind)
        dag.args.append(args)
        return len(labels)-1

    if chain is not None:
        t = add('input', -1)
        for i in range(chain):
            t = add('mul_cc', i, t, t)
        outputs = [t]
    else:
        projected = [add('input', -1) for _ in range(3)]
        for i in range(3):
            projected = [add('mul_cp', i, x) for x in projected]
        centered = [add('sub', 3, x, projected[0]) for x in projected]
        sq = [add('mul_cc', 4, x, x) for x in projected]
        total = add('add', 4, add('add', 4, *sq[:2]), sq[2])
        inv = add('mul_cp', 5, total)
        for i in range(5):
            inv = add('mul_cc', 6+i, inv, inv)
        outputs = [add('mul_cc', 11, inv, x) for x in centered]
    dag._outputs = [SimpleNamespace(nid=v) for v in outputs]
    model = stage_plan.model_for('poseidon_gpu32768_s2c_q50p25', boot_range_cap=.30, atten_noise_weight=.05)
    baseline = stage_plan.stage_cut(dag, labels, model, max_depth=chain or 11)[0]
    return stage_plan.candidates(dag, None, baseline, model, node_labels=labels, node_peaks=[.1]*len(labels))


def _evidence():
    builds = {}
    for arm in ev.ARMS:
        for i, name in enumerate(ev.NAMES[arm]):
            key = ev.prior._label(arm, name)
            builds[key] = dict(hecate_opt_invocations=int(i == 0), bundle_id=key,
                               boot_contract_match=True, boot_count=ev.BOOTS[arm])
    row = dict(native_boot_instructions=1, host_boot_instructions=0, secret_key_assisted_refresh=False,
               boot_trace_passed=True, allocated_peak_bytes=31*2**30, rel_max_imag=1e-6, online_execution_ms=410.,
               original_tolerance_passed=False, **{k: 1e-4 for k in ev.prior.L2})
    row.update({k.replace('relative_l2', 'cosine'): .9999 for k in ev.prior.L2})
    single = {tag: row.copy() for tag in ev.TAGS}
    row.update(native_boot_instructions=50, internal_boot_instructions=32, boundary_boot_instructions=18,
               intermediate_decryptions=0, allocated_peak_bytes=65*2**30, online_execution_ms=10200., rotation_keys=113)
    return builds, single, {tag: row.copy() for tag in ev.TAGS}


class R29bTests(unittest.TestCase):
    def test_t1_single_cut_bypass(self):
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze
        from arranger.export.gpu import _gpu_program, PoseidonGpuProfile
        from arranger.plan import plan_program

        found = _graph()
        self.assertEqual(stage_plan.select(found), 'stage-cut+bypass')
        self.assertEqual(found['stage-cut']['boots'], 3)
        self.assertEqual(found['stage-cut+bypass']['placement'].boot_nodes, [19])
        self.assertLess(found['stage-cut+bypass']['objective_us'], found['stage-cut']['objective_us'])
        for chain in (4, 23):
            original = _graph(chain)
            self.assertNotIn('stage-cut+bypass', original)
            self.assertEqual(original['stage-cut']['boots'], 0 if chain == 4 else 2)
            self.assertEqual(original['stage-cut']['boots'], original['stage-cut+prune']['boots'])
        src, _, table = _freeze(ev.prev._source(ev.O_LN1, (.5, 6.)))
        program = _gpu_program(src, PoseidonGpuProfile('s2c_q50p25'), token_layout='token')[1]
        weights = {'o.w': np.sin(np.arange(768*768).reshape(768, 768))*.001, 'o.b': np.arange(768)*.001,
                   'ln1.w': np.ones(768), 'ln1.b': np.zeros(768)}
        x = np.cos(np.arange(128*768).reshape(1, 128, 768)*.125)
        plan, _, _ = plan_program(program, weights, frozen_approximations=table,
                                  profile='poseidon_gpu32768_s2c_q50p25', boot_range_cap=.30,
                                  atten_noise_weight=.05, calibration_inputs=dict(ctx=x, res=x))
        self.assertEqual((plan['placement'], plan['boots']), ('stage-cut+bypass', 1))
        pairs = plan['candidates']
        self.assertEqual(pairs['stage-cut']['boots'], 3)
        self.assertLess(pairs['stage-cut+bypass']['objective_us'], pairs['stage-cut']['objective_us'])

    def test_t2_boundary_identity_and_signatures(self):
        from arranger.backends import MockBackend
        from arranger.dsl.parser import parse
        from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
        from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze, _l2
        from arranger.export.gpu import repack_program
        from arranger.export.template_reuse import capture_package_template
        from arranger.lower import lower, pack_inputs

        x = np.sin(np.arange(64).reshape(1, 8, 8))
        w = np.cos(np.arange(64).reshape(8, 8))*.12
        b = np.arange(8)*.025
        for ctx, v in ((8., .20), (.19, 9.)):
            k = ev.boundary_shifts(dict(q=6., k=7., v=v, ctx=ctx, h1=12., ffn=48.))
            self.assertGreaterEqual(k['v']-k['ctx'], 0)
            qkv, shards = [], []
            for i, name in enumerate('qkv'):
                q = ev.fold(ev.LINEAR, 'l0_'+name, dict(w=w+i, b=b-i), k)
                qkv.append(q)
                value = x@q['w'].T + q['b']
                value = np.ldexp(value, k[name]-(k['ctx'] if name == 'v' else 0))
                ref = x@(w+i).T + b-i
                if name == 'v':
                    value = np.ldexp(w@value, k['ctx'])
                    ref = w@ref
                np.testing.assert_allclose(value, ref, atol=1e-12, rtol=0)
                shards.append(ev.fold(ev.FFN, f'l0_s{i}', {'w1': w, 'ffn.w2': w+i}, k))
            ln = ev.fold(ev.O_LN1, 'layer_0', {'ln1.w': w, 'ln1.b': b}, k)
            np.testing.assert_allclose(np.ldexp(x*ln['ln1.w']+ln['ln1.b'], k['h1']), x*w+b, atol=1e-12, rtol=0)
            for i, row in enumerate(shards):
                np.testing.assert_array_equal(row['ffn.w2'], w+i)
        for rows, body in ((qkv, 'y = linear(h, w=W["w"], b=W["b"], algo="bsgs")'),
                           (shards, 'u = linear(h, w=W["w1"], algo="bsgs")\n'
                            '    a = act(u, fn="gelu", method="cheb", deg=15, domain=(-2.0, 2.0))\n'
                            '    y = linear(a, w=W["ffn.w2"], algo="bsgs")')):
            src, _, table = _freeze(f'''{ev.prev.HEADER}
def tiny(x: Cipher[1,8,8]):
    h = pack(x, layout="token")
    {body}
    return y
''')
            with TemporaryDirectory() as directory:
                root = Path(directory)
                folded = ev.fold_ffn_gelu(table, k['ffn']) if rows is shards else table
                base = repack_program(src, rows[0], folded, root/'pkg', scale_mode='s2c_q50p25',
                                      token_layout='multi_feature', calibration_inputs=dict(x=x))
                signatures = set()
                for i, row in enumerate(rows):
                    path = root/f'{i}.npz'
                    np.savez(path, **row)
                    signatures.add(capture_package_template(base, path, **ev.prior.TEMPLATE)['structure_signature'])
                self.assertEqual(len(signatures), 1)
                if rows is shards:
                    key, = table
                    np.testing.assert_array_equal(np.ldexp(folded[key]['coefficients'], k['ffn']),
                                                  table[key]['coefficients'])
                    program = parse((base/'program.ptdsl').read_text())
                    slots = [row[0] for row in pack_inputs(program, [x])]

                    def evaluate(row, coeffs):
                        backend = MockBackend(program.header.slots)
                        backend.bind(slots)
                        outputs, _ = lower(program, row, backend, frozen_approximations=coeffs)
                        return np.stack([out.value for out in outputs])

                    reference = [evaluate(row, table) for row in rows]
                    scaled = [evaluate(row, folded) for row in rows]
                    np.testing.assert_allclose(np.ldexp(sum(scaled), k['ffn']), sum(reference),
                                               atol=1e-12, rtol=0)
                    trace = root/'trace'
                    subprocess.run([sys.executable, '-B', str(base/'trace_model.py'), '--weights',
                                    str(root/'0.npz'), '--output-dir', str(trace), '--s2c-lazy-rescale',
                                    '--s2c-alap-levels', '--rotation-policy', 'direct'], check=True)
                    tape = _trace_instructions(trace/'trace_model.mlir.gz')
                    actual, _ = _replay_trace(tape, slots)
                    np.testing.assert_allclose(np.ldexp(actual, k['ffn']), reference[0], atol=1e-12, rtol=0)
                    _quantize_trace(tape)
                    self.assertLessEqual(_l2(_replay_trace(tape, slots)[0], scaled[0]), 1e-3)

    def test_t3_device_chain_contract(self):
        source = (Path(ev.__file__).parents[1]/'runners/poseidon_s2c_plan_runner.cpp').read_text()
        for word in ('--chain', '--amplitude-sweep', '--dump-operator-spec', '--fixtures', '--rotation-limit',
                     'kind == "plan"', 'kind == "sum"', 'kind == "refresh"', 'intermediate_decryptions',
                     'boundary_boot_instructions', 'internal_boot_instructions', 'session.reset();',
                     'session->run_device(', 'api.compute(add, {cur, cur})', 'api.compute(boot, {value})'):
            self.assertIn(word, source)
        body = source.split(' run_device(', 1)[1].split('Json initialization_timing', 1)[0]
        for word in ('CommKind::Transfer', 'bind(action->outputs', 'bypassed.contains', 'api_.validate_value'):
            self.assertIn(word, body)
        chain = source.split(' run_chain(', 1)[1].split('void run_sweep(', 1)[0]
        self.assertNotIn('decryptor.decrypt', chain)
        self.assertNotIn('host_output(', chain)
        self.assertIn('BootImplementation::Native', chain)
        paths = {(a, n): (a, n) for a in ev.ARMS for n in ev.NAMES[a]}
        stages = ev.chain_stages(dict(q=5, k=5, v=4, ctx=4, h1=8, ffn=8), paths)
        self.assertEqual(Counter(s['kind'] for s in stages), dict(plan=9, refresh=5, sum=1))
        live = set(ev._triple('x')+['mask_0'])
        for s in stages:
            self.assertTrue(set(s.get('inputs', sum(s.get('terms', []), []))) <= live)
            live.update(s['outputs'])
            for key in s['release']:
                live.remove(key)
        self.assertEqual(live, set(ev._triple('y')))
        self.assertEqual(sum(len(s['inputs']) for s in stages if s['kind']=='refresh'), 18)

    def test_t4_fail_closed(self):
        import json
        evidence = json.loads(json.dumps(_evidence()))
        result = ev.stage_verdict(*evidence)
        self.assertEqual(result['status'], 'R29B_A800_COMPLETE')
        self.assertEqual((result['standalone']['native_boots'], result['chain']['native_boots']), (4, 200))
        for field, value in [('intermediate_decryptions', 1), ('host_boot_instructions', 1),
                             ('internal_boot_instructions', 31), ('boundary_boot_instructions', 17),
                             ('native_boot_instructions', 49)]:
            bad = deepcopy(evidence)
            bad[2]['p10'][field] = value
            with self.assertRaises(ValueError):
                ev.stage_verdict(*bad)
        bad = deepcopy(evidence)
        a, b = list(bad[0].values())[:2]
        a['bundle_id'] = b['bundle_id']
        with self.assertRaises(ValueError):
            ev.stage_verdict(*bad)
        for which, field, value in [(2, 'online_execution_ms', 10501.), (2, 'allocated_peak_bytes', 69*2**30),
                                    (1, 'allocated_peak_bytes', 33*2**30)]:
            bad = deepcopy(evidence)
            for row in bad[which].values():
                row[field] = value
            self.assertEqual(ev.stage_verdict(*bad)['status'], 'R29B_A800_COMPLETE_PARTIAL')
        bad[2]['p35']['approx_all_cosine'] = .998
        self.assertEqual(ev.stage_verdict(*bad)['status'], 'R29B_A800_FAILED')

    def test_t5_import_boundary(self):
        code = f'import sys; import {ev.__name__}; print(sorted(set(sys.modules) & ' \
               '{"torch","transformers","arranger.export.gpu","arranger.transformer_tensor"}))'
        self.assertEqual(subprocess.check_output([sys.executable, '-B', '-c', code], text=True).strip(), '[]')


if __name__ == '__main__':
    unittest.main()
