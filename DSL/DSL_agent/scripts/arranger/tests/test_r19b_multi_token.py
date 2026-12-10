"""R19b compact layout and transformer arithmetic acceptance checks."""

import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends.mock import MockBackend
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan
from arranger.kernels import transformer as tr
from arranger.kernels.layout import (FlatLayout, KernelError, MultiScoreLayout, TokenLayout, layout_from_record,
                                     layout_record, multi_token_layout, pack_flat, pack_sequence, unpack_sequence)


def bind(backend, arrays):
    backend.bind(arrays)
    return [backend.input(i) for i in range(len(arrays))]


def decoded(values, layout):
    return unpack_sequence([value.value for value in values], layout)


def wave(shape, period):
    return ((np.arange(np.prod(shape), dtype=np.float64).reshape(shape) % period) - period // 2) / (period * 2)


def audit_emitted_probe(trace, lowered, rows):
    """Bind test RuntimePlan IDs to the actual emitted SSA, locations and types."""
    profile = PoseidonGpuProfile('s2c_v4')
    op_pattern = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)"\(([^)]*)\)')
    kind = re.compile(r'poly<(\d+) \* (\d+) \* (\d+)>')
    ids = {'%arg0': '0'}
    values = [dict(id='0', components=2, scale_log2=40, level=23)]
    boots = []
    final = []
    with gzip.open(trace, 'rt') as raw, lowered.open('w') as bound:
        for line in raw:
            match = op_pattern.match(line)
            if match:
                out, op, args = match.groups()
                identifier = ids[out] = str(len(ids))
                components, scale, level = map(int, kind.findall(line)[-1])
                values.append(dict(id=identifier, components=components, scale_log2=scale, level=level))
                left, right = line.rsplit(' : (', 1)
                line = f'{left} {{runtime.value_id = {identifier} : i64}} : ({right}'
                if op == 'bootstrapc':
                    boots.append(dict(kind='compute', op='boot', inputs=[ids[args]], output=identifier,
                                      ordinal=len(boots), place=dict(kind='device', rank=0, index=0),
                                      attrs=dict(implementation='native', operator_profile=profile.boot_id,
                                                 target_level=23, target_scale_log2=40, target_components=2)))
            elif line.startswith('    return '):
                final = [ids[arg] for arg in re.findall(r'%c\d+', line)]
            bound.write(line)
    plan = dict(format_version=2, external_inputs=['0'], final_outputs=final, values=values,
                initialization=[], execution=boots, finalization=[],
                target=dict(target_id=profile.spec['target_id'], world_size=1, device_counts=[1]))
    return audit_plan(lowered, plan, profile.spec, rows)


class R19bMultiTokenTest(unittest.TestCase):
    def test_t1_pack_roundtrip_and_padding(self):
        for n, length, width, stride in ((32, 2, 4, 8), (32, 5, 9, 8), (128, 1, 1, None)):
            layout = multi_token_layout(n, length, width, stride=stride)
            source = wave((length, width), 11)
            self.assertEqual(layout_from_record(layout_record(layout)), layout)
            packed = pack_sequence(source, layout)
            np.testing.assert_array_equal(unpack_sequence(packed, layout), source)
            self.assertEqual(len(packed), layout.token_groups * layout.feature_chunks)
            if n == 32 and length == 2:
                packed[0][-1] = 1.0
                with self.assertRaisesRegex(KernelError, 'padding must be zero'):
                    unpack_sequence(packed, layout)
        for n in (512, 128):
            score = MultiScoreLayout(n, 5, 2, 5, 32, 8)
            source = wave((2, 5, 5), 13)
            self.assertEqual(layout_from_record(layout_record(score)), score)
            np.testing.assert_array_equal(unpack_sequence(pack_sequence(source, score), score), source)

    def test_t2_rectangular_and_narrowing_linear(self):
        cases = ((4, 2, 8, 32), (5, 3, 8, 32), (13, 19, 16, 64),
                 (128, 128, 256, 2048), (128, 512, 256, 2048),
                 (512, 128, 256, 2048), (512, 512, 256, 2048))
        for I, O, stride, n in cases:
            with self.subTest(I=I, O=O, stride=stride):
                X, W, bias = wave((5, I), 31), wave((O, I), 37), wave((O,), 11)
                outputs = []
                for layout in (TokenLayout(n, len(X), I), multi_token_layout(n, len(X), I, stride=stride)):
                    backend = MockBackend(n)
                    output, lay = tr.linear(backend, bind(backend, pack_sequence(X, layout)), layout, W, bias)
                    outputs.append(decoded(output, lay))
                np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-12, rtol=0)
                np.testing.assert_allclose(outputs[1], X @ W.T + bias, atol=1e-12, rtol=0)

    def test_t3_parallel_activation_normalization_and_domains(self):
        rsqrt = dict(fn='rsqrt', method='newton', domain=(0.004, 0.8), deg0=3, iters=2)
        act = dict(fn='gelu', method='cheb', domain=(-2.0, 2.0), deg=10)
        for size in (5, 8, 13):
            for rms in (False, True):
                source = wave((5, size), 23)
                weight, bias = np.full(size, 0.75), wave((size,), 11)
                outputs = []
                for layout in (TokenLayout(128, 5, size), multi_token_layout(128, 5, size, stride=16)):
                    backend = MockBackend(layout.n)
                    domains = []
                    def observe(value, unused, attrs):
                        domains.append((value.value.min(), value.value.max()))
                    normalized, out = tr.normalize(backend, bind(backend, pack_sequence(source, layout)), layout,
                                                   weight, bias, 0.015, rsqrt, rms=rms, observe=observe)
                    outputs.append(decoded(tr.activation(backend, normalized, out, act), out))
                    if not isinstance(layout, TokenLayout):
                        self.assertTrue(all(0.004 <= lo <= hi <= 0.8 for lo, hi in domains))
                np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-12, rtol=0)

    def test_t4_attention_one_and_multiple_groups(self):
        length, heads, dh, stride = 24, 2, 32, 128
        with_mask = FlatLayout(8192, length)
        wave_q = wave((length, heads * dh), 113) * 0.1
        wave_k = wave((length, heads * dh), 107) * 0.1
        wave_v = wave((length, heads * dh), 103)
        exp = dict(fn='exp', method='cheb', deg=8, domain=(-0.5, 0.5))
        inv = dict(fn='inv', method='newton', deg0=15, iters=2, domain=(0.05, 1.2), fit='relative')
        step_inv = dict(fn='inv', method='newton', deg0=15, iters=2, domain=(0.02, 1.0), fit='relative')
        for short in (3, 8, 22):
            results = []
            for n, compact in ((8192, False), (8192, True), (2048, True)):
                with self.subTest(active=short, n=n, compact=compact):
                    layout = (multi_token_layout(n, length, heads * dh, stride=stride) if compact
                              else TokenLayout(n, length, heads * dh))
                    mask_layout = FlatLayout(n, with_mask.size)
                    arrays = [pack_sequence(x, layout) for x in (wave_q, wave_k, wave_v)]
                    mask = pack_flat((np.arange(length) < short).astype(float), mask_layout)
                    backend = MockBackend(n)
                    q, k, v, m = np.cumsum([len(x) for x in arrays] + [1])
                    bound = bind(backend, sum(arrays, []) + [mask])
                    score, score_layout = tr.matmul(backend, bound[:q], layout, bound[q:k], layout,
                                                    transpose_b=True, heads=heads, kv_heads=heads, scale=0.5)
                    p, score_layout = tr.softmax(backend, score, score_layout, exp, inv, mask=bound[v:m],
                                                  mask_layout=mask_layout, shift=0.15, inv_scale=24,
                                                  steps=1, step_inv=step_inv)
                    output, out = tr.matmul(backend, p, score_layout, bound[k:v], layout,
                                             transpose_b=False, heads=heads, kv_heads=heads)
                    results.append(decoded(output, out))
            np.testing.assert_allclose(results[1], results[0], atol=1e-12, rtol=0)
            np.testing.assert_allclose(results[2], results[0], atol=1e-12, rtol=0)

    def test_t5_independent_s2c_package_trace(self):
        lines = ['@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)',
                 'def r19b_probe(x: Cipher[1,2,4]):', '    v0 = pack(x, layout="token")']
        lines.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, 9))
        source = '\n'.join([*lines, '    return v8', ''])
        frozen = {f'v{i}': dict(fn='square', method='exact', op_id=i) for i in range(1, 9)}
        with TemporaryDirectory() as root:
            root = Path(root)
            package = repack_program(source, {}, frozen, root/'export', scale_mode='s2c_v4',
                                     token_layout='multi_token', calibration_inputs={'x': np.full((1, 2, 4), 0.5)})
            trace = root/'trace'
            subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights',
                            str(package.parent/'weights/r19b_probe.npz'), '--output-dir', str(trace),
                            '--rotation-policy', 'naf_pow2'], check=True, capture_output=True)
            interface = json.loads((package/'interfaces/default.json').read_text())
            self.assertEqual(interface['inputs'][0]['layout']['kind'], 'multi_token')
            self.assertEqual(interface['outputs'][0]['ciphertexts'], [0])
            plan = json.loads((package/'config/refresh_plan.json').read_text())
            boot_rows = json.loads((trace/'agent_boot_trace.json').read_text())
            self.assertGreater(plan['boots'], 0)
            self.assertEqual(len(boot_rows), plan['boots'])
            self.assertTrue(all(row['emitter_input_level'] == 5 for row in boot_rows))
            self.assertFalse(any(row.get('atten_k') for row in boot_rows))
            audited = audit_emitted_probe(trace/'trace_model.mlir.gz', root/'lowered.mlir', boot_rows)
            self.assertEqual({row['agent_node'] for row in audited}, {row['agent_node'] for row in boot_rows})


if __name__ == '__main__':
    unittest.main()
