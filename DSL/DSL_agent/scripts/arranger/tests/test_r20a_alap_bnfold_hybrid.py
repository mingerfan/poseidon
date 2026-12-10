"""Verify the fixed-S40 level pass, convolution folding and hybrid rotations."""

from collections import Counter
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import MockBackend
from arranger.dsl.parser import parse
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import decompose_rotation_naf, emit, plan_s2c_alap_levels
from arranger.kernels import conv
from arranger.kernels.layout import mux_layout, pack_mux
from arranger.kernels.poly import cheb_fit
from arranger.manage.greedy import RecordingBackend
from test_r19e_conv_opt_and_lazy_prune import deterministic
from test_r19f_xavg_int_atten import bind_runtime_plan


Q43 = PoseidonGpuProfile('s2c_v4')
SLOTS = Q43.slots


def _emit(graph, path, **kwargs):
    return emit(graph, path, Q43.spec, name='r20a', multiply_levels=3,
                scale_mode='s2c_v4', rns_moduli=Q43.q_primes, **kwargs)


def _ideal(path, inputs):
    return _replay_trace(_trace_instructions(path), inputs)[0]


def _gpu_types(path):
    import gzip

    pattern = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)".*-> tensor<1x!ckks.poly<\d+ \* (\d+) \* (\d+)>>')
    with gzip.open(path, 'rt') as stream:
        return {m[1]: (m[2], int(m[4]), int(m[3])) for line in stream if (m := pattern.match(line))}


def _audit(trace, directory, rows, *, transfer=False):
    directory.mkdir()
    lowered = directory/'lowered.mlir'
    runtime = bind_runtime_plan(trace, lowered, Q43)
    bundle = directory/'test.bundle'
    full = audit_plan(lowered, runtime, Q43.spec, rows)
    if transfer:
        types = {row['id']: row for row in runtime['values']}
        sources = {step['output'] for step in runtime['initialization']}
        placed = runtime['execution']
        plain_moves = {}
        for operation in placed:
            if operation['op'] != 'mul_cp' or operation['inputs'][1] not in sources:
                continue
            plain_id = operation['inputs'][1]
            if plain_id not in plain_moves:
                device_id = str(len(runtime['values']))
                plain_moves[plain_id] = device_id
                runtime['values'].append(dict(types[plain_id], id=device_id))
            operation['inputs'][1] = plain_moves[plain_id]
        runtime['initialization'].append(dict(kind='transfer', inputs=list(plain_moves),
                                              outputs=list(plain_moves.values())))
    independent = audit_runtime_plan_only(runtime, Q43.spec, rows, bundle=bundle)['boots']
    return full, independent


class R20aTest(unittest.TestCase):
    def test_t1_bn_scale_fold_mask_deduplication(self):
        layout = mux_layout(1024, 8, 8, 8, 1)
        weights = deterministic((8, 8, 3, 3), modulus=19)
        x = pack_mux(deterministic((8, 8, 8)), layout)
        scales = (np.arange(1., 9.) / 16, np.arange(9., 17.) / 16)

        def forward(factorized, scale):
            mock = MockBackend(layout.n)
            mock.bind([x])
            y, _ = conv.conv2d_mux(mock, mock.input(0), layout, weights,
                                  stride=1, scale=scale, factorized=factorized)
            return y.value

        for scale in (*scales, np.array([0., *scales[0][1:]])):
            np.testing.assert_allclose(forward(True, scale), forward(False, scale), atol=1e-12, rtol=0)

        bucket = conv._bucket_mux_group

        def record(*, folded):
            backend = RecordingBackend(layout.n)
            value = backend.input(0)
            masks = []
            for weights_for_layer, scale in zip((weights, weights * 0.75), scales, strict=True):
                def capture(b, B, lin, lout, group, active, output_grid, step4_scale, buckets):
                    self.assertIsNone(step4_scale)
                    start = len(b.nodes)
                    bucket(b, B, lin, lout, group, active, output_grid, None if folded else scale, buckets)
                    masks.extend(node.data for node in b.nodes[start:] if node.kind == 'constant')

                with patch.object(conv, '_bucket_mux_group', capture):
                    value, _ = conv.conv2d_mux(backend, value, layout, weights_for_layer, stride=1,
                                               scale=scale if folded else None, factorized=True)
            return Counter(node.kind for node in backend.nodes if node.kind != 'constant'), masks, len(backend._constants)

        before, _, before_constants = record(folded=False)
        after, masks, after_constants = record(folded=True)
        self.assertEqual(before, after)
        self.assertLess(after_constants, before_constants)
        self.assertTrue(masks)
        self.assertTrue(all(np.all((mask == 0) | (mask == 1)) for mask in masks))

    def test_t2_plan_s2c_alap_levels_and_lazy_interaction(self):
        graph = RecordingBackend(SLOTS)
        x = graph.input(0)
        branch = x.rotate(1)
        boot = branch.bootstrap()
        short = branch.rotate(4)
        deep = branch * branch
        deep = deep * deep
        red = x * graph.const(np.full(SLOTS, 0.25)) + x.rotate(2) * graph.const(np.full(SLOTS, 0.5))
        graph.output([boot, short, deep, red])
        locations = {branch.nid: 'poseidon_agent_value_0', boot.nid: 'poseidon_agent_boot_0'}
        factor = {0: 6}
        xavg = {0: 2}
        req, summary = plan_s2c_alap_levels(graph, input_level=23, minimum_level=5,
                                           log_q=list(map(math.log2, Q43.q_primes)), multiply_levels=3,
                                           locations=locations, boot_atten_factors=factor)
        eager = {-1: 23}
        for node in graph.nodes:
            if node.kind == 'constant':
                continue
            inputs = [eager[arg] for arg in node.args if arg in eager]
            drop = (2 if len(inputs) == 1 else 3) if node.kind == 'mul' else 0
            eager[node.id] = 23 if node.kind == 'bootstrap' else min(inputs) - drop
        self.assertTrue(all(level <= eager[nid] for nid, level in req.items()))
        self.assertEqual((req[branch.nid], req[short.nid]), (11, 5))
        self.assertLess(summary['avg_rotate_level_after'], summary['avg_rotate_level_before'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root/'eager.mlir.gz', root/'alap.mlir.gz']
            summaries = [{}, {}]
            for alap, path, lazy in zip((False, True), paths, summaries, strict=True):
                _emit(graph, path, locations=locations, s2c_lazy_rescale=True,
                      boot_atten_factors=factor, boot_xavg_p=xavg, s2c_alap_levels=alap,
                      s2c_lazy_rescale_summary=lazy)
            self.assertGreater(summaries[1]['rescales_eliminated'], 0)
            inputs = [np.tile(deterministic((SLOTS // 2,)), 2)]
            np.testing.assert_allclose(_ideal(paths[1], inputs), _ideal(paths[0], inputs), atol=1e-12, rtol=0)
            early, late = map(_gpu_types, paths)
            self.assertLess(max(v[1] for v in late.values() if v[0] == 'encode'),
                            max(v[1] for v in early.values() if v[0] == 'encode'))
            instructions = _trace_instructions(paths[1])[0]
            position, = [i for i, row in enumerate(instructions) if row[1] == 'bootstrapc']
            boot_out, _, (boot_in,), _ = instructions[position]
            _, _, (product,), _ = instructions[position-1]
            self.assertEqual((late[product], late[boot_in], late[boot_out]),
                             (('mulcp', 7, 68), ('rescalec', 5, 40), ('bootstrapc', 23, 40)))
            for row in instructions[position+1:position+5]:
                self.assertEqual(late[row[0]][1:], (23, 40))
            rows = [dict(agent_node=0, emitter_input_level=5, atten_factor=6, atten_xavg=2, atten_block=SLOTS//2)]
            self.assertEqual(tuple(map(len, _audit(paths[1], root/'audit', rows, transfer=True))), (1, 1))
            for mode in ('waterline', 's2c_ladder'):
                profile = PoseidonGpuProfile('s2c_ladder' if mode == 's2c_ladder' else 'waterline')
                with self.assertRaisesRegex(ValueError, 'fixed S40'):
                    emit(graph, root/'invalid', profile.spec, name='invalid', locations=locations,
                         multiply_levels=3, scale_mode=mode, rns_moduli=getattr(profile, 'q_primes', None),
                         s2c_alap_levels=True)

    def test_t3_hybrid_rotation_policy(self):
        graph = RecordingBackend(SLOTS)
        x = graph.input(0)
        boot = x.bootstrap()
        offsets = [3]*5 + [7]*3 + list(range(11, 37, 2))
        graph.output([boot, *(x.rotate(step) for step in offsets)])
        locations = {boot.nid: 'poseidon_agent_boot_0'}
        rows = [dict(agent_node=0, external_input_index=0, emitter_input_level=5,
                     atten_factor=8, atten_xavg=4, atten_block=SLOTS//4)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            xvec = np.tile(deterministic((SLOTS//4,)), 4)
            summaries = {}
            for policy, minimum in (('direct', 4), ('naf_pow2', 4), ('hybrid', 3), ('hybrid', 4)):
                tag = f'{policy}-{minimum}'
                path = root/f'{tag}.mlir.gz'
                summary = summaries[tag] = {}
                _emit(graph, path, locations=locations, boot_atten_factors={0:8}, boot_xavg_p={0:4},
                      rotation_policy=policy, rotation_min_uses=minimum, rotation_summary=summary)
                if policy == 'direct':
                    reference = _ideal(path, [xvec])
                if policy != 'hybrid':
                    continue
                rotates = [row[3] for row in _trace_instructions(path)[0] if row[1] == 'rotatec']
                counts = Counter(offsets)
                expected = [SLOTS//4, SLOTS//2]
                for offset in offsets:
                    expected.extend((offset,) if counts[offset] >= minimum else decompose_rotation_naf(offset, SLOTS))
                self.assertEqual(rotates, expected)
                self.assertEqual(summary['hybrid_direct_count'], sum(count >= minimum for count in counts.values()))
                self.assertLess(summary['distinct_offsets'], summaries['direct-4']['distinct_offsets'])
                self.assertLess(summary['total_rotates'], summaries['naf_pow2-4']['total_rotates'])
                np.testing.assert_allclose(_ideal(path, [xvec]), reference, atol=1e-12, rtol=0)
                self.assertEqual(tuple(map(len, _audit(path, root/tag, rows))), (1, 1))
            for minimum in (1, 4.0, True):
                with self.assertRaisesRegex(ValueError, 'rotation_min_uses'):
                    _emit(graph, root/'invalid', locations=locations, rotation_policy='hybrid', rotation_min_uses=minimum)

    def test_t4_repack_standalone_alap_bnfold_hybrid_dual_audit(self):
        source = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def alap_cnn(x: Cipher[1,3,32,32]):
    packed = pack(x, layout="mux")
    first = conv2d(packed, w=W["w1"], bn="bn1", stride=(1,1), pad=(1,1))
    a = act(first, fn="relu", method="cheb", deg=127, domain=(-2.0,2.0))
    second = conv2d(a, w=W["w2"], bn="bn2", stride=(1,1), pad=(1,1))
    b = act(second, fn="relu", method="cheb", deg=127, domain=(-2.0,2.0))
    return b
'''
        weights = dict(w1=deterministic((16,3,3,3), divisor=256), w2=deterministic((16,16,3,3), divisor=512))
        for i, bn in enumerate(('bn1', 'bn2'), 1):
            weights.update({f'{bn}.weight': np.linspace(0.9, 1.2, 16)*i, f'{bn}.bias': np.zeros(16),
                            f'{bn}.running_mean': np.zeros(16), f'{bn}.running_var': np.ones(16)})
        table = {name: dict(fn='relu', method='cheb', op_id=index, deg=127, domain=[-2., 2.],
                            coefficients=cheb_fit('relu', 127, -2., 2.).tolist())
                 for name, index in (('a', 2), ('b', 4))}
        inputs = {'x': deterministic((1,3,32,32))}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = repack_program(source, weights, table, root/'export', scale_mode='s2c_v4',
                                     calibration_inputs=inputs, boot_range_cap=0.05,
                                     conv_schedule='factorized', boot_atten_mode='xavg_int')
            program = parse((package/'program.ptdsl').read_text())
            packed = _sample_inputs(program, inputs)
            weights_path = package.parent/'weights'/f'{program.name}.npz'
            variants = ((), ('--s2c-alap-levels',),
                        ('--s2c-alap-levels', '--rotation-policy', 'hybrid', '--rotation-min-uses', '2'))
            for i, args in enumerate(variants):
                trace_dir = root/f'trace-{i}'
                subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights_path),
                                '--output-dir', str(trace_dir), '--s2c-lazy-rescale', *args], check=True)
                trace = trace_dir/'trace_model.mlir.gz'
                rows = read(trace_dir/'agent_boot_trace.json')
                self.assertTrue(any(row.get('atten_factor', 1) > 1 and row.get('atten_xavg', 1) > 1 for row in rows))
                self.assertEqual(tuple(map(len, _audit(trace, root/f'audit-{i}', rows))), (len(rows), len(rows)))
                if i == 0:
                    baseline = _ideal(trace, packed)
                    base_encodes = sum(op[0] == 'encode' for op in _gpu_types(trace).values())
                else:
                    summary = read(trace_dir/'s2c_alap_summary.json')
                    self.assertLess(summary['emitted_encodes'], base_encodes)
                    self.assertLess(summary['avg_rotate_level_after'], summary['avg_rotate_level_before'])
                    np.testing.assert_allclose(_ideal(trace, packed), baseline, atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
