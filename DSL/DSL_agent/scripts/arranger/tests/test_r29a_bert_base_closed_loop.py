"""R29a full-ring layout transitions and closed-loop evidence checks."""

from collections import Counter
from copy import deepcopy
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.experiments import r29a_bert_base_closed_loop_eval as ev
from arranger.kernels import transformer as tr
from arranger.kernels.layout import KernelError, MultiTokenLayout, pack_sequence, unpack_sequence
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.transformer_tensor import polynomial, run


def wave(shape, k):
    return np.sin(np.arange(np.prod(shape)).reshape(shape) * (.17*k) + k)


def _projection(length, to_token):
    stride = 2 * length
    layout = 'multi_feature' if to_token else 'multi_token'
    linear = 'linear({}, w=W["w"], b=W["b"], algo="bsgs")'
    relayout = 'relayout({}, layout="' + ('multi_token' if to_token else 'multi_feature') + f'", gap={stride})'
    first, last = (linear, relayout) if to_token else (relayout, linear)
    return f'''@fhe.program(slots={length*stride})
def proj_{length}_{int(to_token)}(x: Cipher[1,{length},{stride}]):
    h = pack(x, layout="{layout}", gap={stride})
    a = {first.format('h')}
    y = {last.format('a')}
    return y
'''


def _fixture():
    base = dict(status='R28B_A800_COMPLETE_PARTIAL', node='gpu9', partition='dzagexclu12', gpu_uuid='device',
                profile=ev.prior.BOOT_PROFILE, ffn_reconstruction_passed=True, samples=36, native_boots=124,
                native_boots_per_layer=31, arms={}, summaries={}, cross_cluster=dict(r28b_online_ms=9000))
    for arm, instances in ev.old.INSTANCES.items():
        base['arms'][arm], base['summaries'][arm] = {}, {}
        for name, _, _ in instances:
            base['arms'][arm][name] = dict(compilation=dict(bundle_id=f'old-{arm}-{name}'))
            base['summaries'][arm][name] = dict(online_median_ms=1000., allocated_peak_bytes=40*2**30,
                                                native_boots_per_sample=ev.prior.BOOT_COUNTS[arm])
    arms, selection = {}, {}
    for arm, names in ev.INSTANCES.items():
        arms[arm] = {}
        boots, keys = int(arm == ev.O_LN1), ev.COUNTS[arm][3]
        selection[arm] = dict(graph=[boots, 0, 0, 0, keys, 0], encodes=100, template_signature=arm)
        for i, name in enumerate(names):
            meta = dict(bundle_id=f'new-{arm}-{name}', hecate_opt_invocations=int(i == 0), boot_count=boots,
                        encode_count=100, structure_signature=arm, boot_contract_match=True)
            row = dict(native_boot_instructions=boots, host_boot_instructions=0, secret_key_assisted_refresh=False,
                       boot_trace_passed=True, rotation_keys=keys, online_execution_ms=500., rel_max_imag=1e-7,
                       allocated_peak_bytes=20*2**30, original_tolerance_passed=False,
                       **{k: 1e-6 for k in ev.prior.L2})
            arms[arm][name] = dict(compilation=meta, runs={tag: row.copy() for tag in ev.TAGS})
    return json.loads(json.dumps([arms, selection, base]))


class R29aTests(unittest.TestCase):
    def test_t1_bit_swap_precision_and_counts(self):
        for length, stride in ((128, 256), (32, 32)):
            n = length*stride
            feature = MultiTokenLayout(n, length, stride, stride, feature_major=True)
            x = wave((length, stride), 7)
            roll = length != stride
            source = x[:, tr.feature_roll_permutation(stride, stride)] if roll else x
            b = MockBackend(n)
            b.bind(pack_sequence(source, feature))
            xs = [b.input(0)]
            self.assertIs(tr.relayout_feature_token(b, xs, feature, target_feature_major=True)[0], xs)
            if roll:
                with self.assertRaises(KernelError):
                    tr.relayout_feature_token(b, xs, feature, target_feature_major=False)
            ys, token = tr.relayout_feature_token(b, xs, feature, target_feature_major=False, roll_absorbed=roll)
            np.testing.assert_allclose(unpack_sequence([ys[0].value], token), x, atol=1e-13, rtol=0)
            back, _ = tr.relayout_feature_token(b, ys, token, target_feature_major=True, roll_absorbed=roll)
            np.testing.assert_allclose(back[0].value, xs[0].value, atol=1e-13, rtol=0)
        b = CountBackend(32768)
        tr.relayout_feature_token(b, [b.input(0)], MultiTokenLayout(32768, 128, 256, 256, feature_major=True),
                                  target_feature_major=False, roll_absorbed=True)
        stats = b.stats()
        ops = stats['counts']
        self.assertEqual((ops['rot'], ops['mul_cp'], ops.get('mul_cc', 0), len(stats['rot_steps']),
                          stats['max_total_depth']), (17, 46, 0, 16, 2))
        for bad in ((256, 2), (256, 6), (255, 256), (257, 256)):
            with self.assertRaises(KernelError):
                tr.feature_roll_permutation(*bad)

    def test_t2_linear_roll_three_paths(self):
        from arranger.export.package import export_package
        from arranger.incremental_cost import IncrementalCostEngine, _lower_with_statement_cache

        for length in (32, 128):
            width = 2*length
            x = wave((1, length, width), 3)
            original = dict(w=wave((width, width), 11)/width, b=wave((width,), 13))
            expected = x @ original['w'].T + original['b']
            for to_token in (True, False):
                with self.subTest(length=length, to_token=to_token), TemporaryDirectory() as tmp:
                    source = _projection(length, to_token)
                    program = parse(source)
                    weights = {k: a.copy() for k, a in original.items()}
                    for arr in weights.values():
                        arr.setflags(write=False)
                    np.testing.assert_allclose(run(program, weights, x), expected, atol=1e-12, rtol=0)
                    mock = MockBackend(width*length, batch=1)
                    mock.bind(pack_inputs(program, [x]))
                    _, layouts = lower(program, weights, mock)
                    self.assertEqual(layouts[0].feature_major, not to_token)
                    np.testing.assert_allclose(decode_outputs(mock.outputs, layouts)[0], expected, atol=1e-12, rtol=0)
                    engine = IncrementalCostEngine()
                    inc = MockBackend(width*length, batch=1)
                    inc.bind(pack_inputs(program, [x]))
                    _lower_with_statement_cache(program, weights, inc, engine, None, None, True, None,
                                                'standard', Counter(), [])
                    np.testing.assert_allclose(decode_outputs(inc.outputs, layouts)[0], expected, atol=1e-12, rtol=0)
                    first = engine.summarize_program(program, weights)
                    repeat = engine.summarize_program(program, weights)
                    self.assertEqual(first['op_counts'], repeat['op_counts'])
                    self.assertGreater(repeat['statement_hits'], 0)
                    package = export_package(source, program, weights, Path(tmp))
                    with np.load(Path(tmp) / 'weights' / f'{program.name}.npz', allow_pickle=False) as stored:
                        for key, arr in original.items():
                            np.testing.assert_array_equal(stored[key], arr)
                        sys.path.insert(0, str(package))
                        try:
                            runtime = importlib.import_module(program.name + '.runtime')
                            result, = runtime.run_numpy(dict(stored), [x])
                        finally:
                            sys.path.pop(0)
                            for key in tuple(sys.modules):
                                if key == program.name or key.startswith(program.name + '.'):
                                    sys.modules.pop(key)
                    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)

    def test_t3_mini_layer_raw_slots(self):
        n, length, width = 128, 8, 32
        x = wave((length, width), 4)
        feature = MultiTokenLayout(n, length, width, 16, feature_major=True)
        backend = MockBackend(n)
        backend.bind(pack_sequence(x, feature))
        residual = [backend.input(i) for i in range(2)]
        projections = [wave((width, width), seed)*.025 for seed in (1, 2, 3, 4)]
        packed = []
        for w in projections[:3]:
            y, lay = tr.linear(backend, residual, feature, w, roll_out=True)
            result, token = tr.relayout_feature_token(backend, y, lay, target_feature_major=False, roll_absorbed=True)
            packed.append(result)
        heads = dict(heads=4, kv_heads=4)
        scores, score = tr.matmul(backend, packed[0], token, packed[1], token, transpose_b=True, scale=.25, **heads)
        exp = dict(fn='exp', method='cheb', deg=7, domain=(-1., 1.))
        inv = dict(fn='inv', method='remez', fit='relative', deg=7, domain=(6., 10.))
        norm = dict(fn='rsqrt', method='remez', fit='relative', deg=9, domain=(.2, 1.6))
        act = dict(fn='gelu', method='cheb', deg=7, domain=(-1., 1.))
        probs, score = tr.softmax(backend, scores, score, exp, inv)
        ctx, token = tr.matmul(backend, probs, score, packed[2], token, transpose_b=False, **heads)
        z, lay = tr.relayout_feature_token(backend, ctx, token, target_feature_major=True, roll_absorbed=True)
        z, lay = tr.linear(backend, z, lay, projections[3], roll_in=True)
        h, lay = tr.normalize(backend, [v+r for v, r in zip(z, residual)], lay, None, None, 1e-5, norm)
        w1, w2 = wave((32, width), 7)*.02, wave((width, 32), 9)*.02
        bias = .01*wave((width,), 5)
        parts = []
        for i in range(2):
            sl = slice(i*16, (i+1)*16)
            hidden, hf = tr.linear(backend, h, lay, w1[sl])
            active = tr.activation(backend, hidden, hf, act)
            part, _ = tr.linear(backend, active, hf, w2[:, sl])
            parts.append(part)
        bias_slots = pack_sequence(np.tile(bias, (length, 1)), lay)
        combined = [a+b+backend.const(c)+r for a,b,c,r in zip(*parts, bias_slots, h, strict=True)]
        result, out = tr.normalize(backend, combined, lay, None, None, 1e-5, norm)

        def ln(data):
            centered = data - data.mean(-1, keepdims=True)
            return centered * polynomial(np.mean(centered**2, axis=-1, keepdims=True)+1e-5, norm)

        q, k, v = [(x @ w.T).reshape(length, 4, 8).transpose(1, 0, 2) for w in projections[:3]]
        e = polynomial((q @ k.transpose(0, 2, 1))*.25, exp)
        ctx = ((e * polynomial(e.sum(-1, keepdims=True), inv)) @ v).transpose(1, 0, 2).reshape(x.shape)
        y = ln(x + ctx @ projections[3].T)
        ref = ln(y + polynomial(y @ w1.T, act) @ w2.T + bias)
        np.testing.assert_allclose(unpack_sequence([v.value for v in result], out), ref, atol=1e-12, rtol=0)

    def test_t4_bias_once_and_verdict(self):
        p = parse(ev._source(ev.LN2, (.02, .6)).replace('slots=16384', 'slots=32768'))
        weights = {'ln2.w': np.ones(768), 'ln2.b': wave((768,), 8)*.03, 'ffn.b2': wave((768,), 7)*.1}
        rows = [wave((1, 128, 768), i)*.25 for i in (1, 2, 3, 5)]
        mock = MockBackend(32768, batch=1)
        packed = pack_inputs(p, rows)
        self.assertEqual(len(packed), 12)
        mock.bind(packed)
        _, layouts = lower(p, weights, mock)
        actual, = decode_outputs(mock.outputs, layouts)
        norm = dict(fn='rsqrt', method='remez', domain=(.02, .60), deg=15, fit='relative')
        for copies in (0, 1, 2):
            r = sum(rows) + copies*weights['ffn.b2']
            z = r - r.mean(axis=-1, keepdims=True)
            ref = z*polynomial((z*z).mean(axis=-1, keepdims=True)+1e-12, norm) + weights['ln2.b']
            if copies == 1:
                np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
            else:
                self.assertGreater(float(np.max(np.abs(ref-actual))), 1e-3)
        arms, selection, base = _fixture()
        passed = ev.stage_verdict(arms, selection, base)
        self.assertEqual(passed['status'], 'R29A_A800_COMPLETE')
        self.assertEqual(passed['closed_loop']['r29a_online_ms'], 6500.)
        self.assertEqual((passed['samples'], passed['native_boots'], passed['native_boots_per_layer']), (20, 4, 32))
        for collision in ('old-core_attn-layer_0', 'new-linear768_to_token-l0_k'):
            bad = deepcopy(arms)
            bad[ev.LINEAR]['l0_q']['compilation']['bundle_id'] = collision
            with self.assertRaises(ValueError):
                ev.stage_verdict(bad, selection, base)
        bad = deepcopy(arms)
        del bad[ev.O_LN1]['layer_0']['runs'][ev.TAGS[0]]
        with self.assertRaises(ValueError):
            ev.stage_verdict(bad, selection, base)
        for row in arms[ev.O_LN1]['layer_0']['runs'].values():
            row['allocated_peak_bytes'] = 33*2**30
        self.assertEqual(ev.stage_verdict(arms, selection, base)['status'], 'R29A_A800_COMPLETE_PARTIAL')
        del base['summaries'][ev.old.FFN]['l0_s2']
        with self.assertRaises(ValueError):
            ev.stage_verdict(arms, selection, base)

    def test_t5_import_guard(self):
        script = f"""import sys
import {ev.__name__}
for name in ('torch', 'transformers', 'arranger.export.gpu', 'arranger.transformer_tensor'):
    if name in sys.modules:
        raise RuntimeError(name)
"""
        subprocess.run([sys.executable, '-B', '-c', script], check=True)


if __name__ == '__main__':
    unittest.main()
