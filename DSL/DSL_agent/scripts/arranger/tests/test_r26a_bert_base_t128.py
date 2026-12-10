"""Directed full-ring attention, package, and evaluation checks."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.export.gpu import PoseidonGpuProfile, _with_multi_token_packs, repack_program
from arranger.kernels import transformer as tr
from arranger.kernels.layout import (
    FlatLayout, KernelError, MultiScoreLayout, MultiTokenLayout, layout_from_record,
    layout_record, pack_flat, pack_sequence, unpack_sequence,
)


def _attention_source(length, width, heads, kv_heads, *, slots=16384):
    return f'''@fhe.program(slots={slots}, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def r26a_attention(x: Cipher[1,{length},{width}], mask: Mask[1,{length}]):
    p = pack(x, layout="token")
    m = pack(mask, layout="flat", gap=1)
    s = matmul(p, p, transpose_b=True, heads={heads}, kv_heads={kv_heads}, scale=0.125)
    a = softmax(s, keep="all", mask=m, steps=0, exp_method="cheb", exp_domain=(-0.5,0.5), exp_deg=11, inv_method="remez", inv_domain=(0.01,2.0), inv_deg=15, inv_fit="relative", inv_scale={float(length)})
    y = matmul(a, p, transpose_b=False, heads={heads}, kv_heads={kv_heads})
    return y
'''


def _wave(shape, period):
    return (np.arange(np.prod(shape), dtype=np.float64).reshape(shape) % period - period // 2) / (2 * period)


class R26aTests(unittest.TestCase):
    def test_t1_multiscore_chunks_and_roundtrip(self):
        for slots, length, heads, stride in ((32768, 128, 12, 256), (512, 16, 8, 32)):
            with self.subTest(length=length):
                layout = MultiScoreLayout(slots, length, heads, length, stride, length, head_step=2)
                self.assertEqual(layout.heads_per_ct, 2)
                self.assertEqual(layout.head_chunks, heads//2)
                indices = [layout.head_indices(i).tolist() for i in range(layout.head_chunks)]
                self.assertEqual(indices[:2], [[0, 2], [1, 3]])
                self.assertEqual(sorted(sum(indices, [])), list(range(heads)))
                score = _wave((heads, length, length), 19)
                self.assertEqual(layout_from_record(layout_record(layout)), layout)
                np.testing.assert_array_equal(unpack_sequence(pack_sequence(score, layout), layout), score)
                batched = np.stack([pack_sequence(score, layout), pack_sequence(-score, layout)], axis=1)
                np.testing.assert_array_equal(unpack_sequence(batched, layout), [score, -score])
        legacy = MultiScoreLayout(512, 16, 2, 16, 32, 16)
        self.assertNotIn('head_step', layout_record(legacy))
        self.assertEqual(layout_from_record(layout_record(legacy)), legacy)
        for head_stride, step in ((24, 1), (16, 0), (16, 3)):
            with self.assertRaises(KernelError):
                MultiScoreLayout(512, 16, 8, 16, 32, head_stride, head_step=step)

    def test_t2_full_block_linear_and_chunked_attention(self):
        for width, outputs, stride, slots, old_count, new_count in (
                (5, 3, 8, 32, 9, 9), (13, 19, 16, 64, 71, 43), (256, 256, 128, 2048, 2032, 1020)):
            with self.subTest(linear=(width, outputs, stride)):
                length = slots//stride
                layout = MultiTokenLayout(slots, length, width, stride)
                x = _wave((length, width), 31)
                weights = (1 + np.arange(outputs*width).reshape(outputs, width) % 19) / (19*width)
                bias = np.linspace(-.1, .1, outputs)
                backend = CountBackend(slots)
                tr.linear(backend, [backend.input(i) for i in range(len(layout.blocks))], layout, weights, bias)
                count = backend.stats()['counts']['mul_cp']
                self.assertEqual(count, new_count)
                if width == 256:
                    self.assertGreaterEqual(old_count/count, 1.95)
                backend = MockBackend(slots)
                backend.bind(pack_sequence(x, layout))
                ys, out = tr.linear(backend, [backend.input(i) for i in range(len(layout.blocks))],
                                    layout, weights, bias)
                np.testing.assert_allclose(unpack_sequence([v.value for v in ys], out),
                                           x @ weights.T + bias, atol=1e-12, rtol=0)

        slots, length, stride = 512, 16, 32
        exp = dict(fn='exp', method='cheb', deg=11, domain=(-1., 1.))
        inv = dict(fn='inv', method='remez', deg=15, domain=(.01, 2.), fit='relative')
        for heads, dh in ((8, 8), (4, 16)):
            layout = MultiTokenLayout(slots, length, heads*dh, stride)
            q, k, v = (_wave((length, heads*dh), period) for period in (19, 23, 29))
            mask_layout = FlatLayout(slots, length)
            mask = (np.arange(length) < 12).astype(float)
            for keep in ('all', 'causal'):
                with self.subTest(attention=(heads, dh, keep)):
                    inputs = [pack_sequence(x, layout) for x in (q, k, v)]
                    backend = MockBackend(slots)
                    backend.bind([*sum(inputs, []), pack_flat(mask, mask_layout)])
                    count = len(layout.blocks)
                    q_ct, k_ct, v_ct = ([backend.input(start+i) for i in range(count)]
                                       for start in (0, count, 2*count))
                    m = [backend.input(3*count)]
                    scores, sl = tr.matmul(backend, q_ct, layout, k_ct, layout, transpose_b=True,
                                           heads=heads, kv_heads=heads, scale=.5, keep=keep)
                    self.assertEqual(sl.head_step, 16//dh)
                    with patch.object(tr, '_multi_attention_mask', wraps=tr._multi_attention_mask) as apply_mask:
                        probabilities, _ = tr.softmax(backend, scores, sl, exp, inv, keep=keep, mask=m,
                                                      mask_layout=mask_layout, steps=1, step_inv=inv, exact=True)
                        self.assertEqual(apply_mask.call_count, 1)
                    result, ol = tr.matmul(backend, probabilities, sl, v_ct, layout, transpose_b=False,
                                           heads=heads, kv_heads=heads, keep=keep)
                    qh, kh, vh = (x.reshape(length, heads, dh).transpose(1, 0, 2) for x in (q, k, v))
                    valid = mask.astype(bool)
                    if keep == 'causal':
                        valid = valid & np.tri(length, dtype=bool)
                    e = np.exp(.5 * (qh @ kh.swapaxes(-2, -1))) * valid
                    expected = ((e/e.sum(axis=-1, keepdims=True)) @ vh).transpose(1, 0, 2).reshape(v.shape)
                    np.testing.assert_allclose(unpack_sequence([r.value for r in result], ol),
                                               expected, atol=1e-12, rtol=0)

    def test_t3_dense_selection_and_existing_gaps(self):
        for length, width, heads, kv_heads, gap in ((128, 768, 12, 12, 256), (32, 896, 14, 2, 1),
                                                   (32, 128, 2, 2, 1), (127, 768, 12, 12, 1)):
            with self.subTest(shape=(length, width, heads, kv_heads)):
                source = _attention_source(length, width, heads, kv_heads, slots=32768)
                pack = _with_multi_token_packs(parse(source)).ops[0]
                self.assertEqual((pack.attrs['layout'], pack.attrs['gap']), ('multi_token', gap))
        source = _attention_source(128, 768, 12, 12, slots=32768)
        ffn_only = parse('\n'.join(source.splitlines()[:3]+['    return p','']))
        self.assertEqual(_with_multi_token_packs(ffn_only).ops[0].attrs['gap'], 256)

    def test_t4_standalone_export_trace_and_template_rebind(self):
        from arranger.dsl.printer import print_program
        from arranger.experiments.r14m2b_gpu_pilot import frozen_table
        from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
        from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
        from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
        from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import build_rebind_package
        from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
        from arranger.lower import pack_inputs
        from arranger.transformer_tensor import run
        from test_r19f_xavg_int_atten import bind_runtime_plan

        template = dict(rotation_policy='hybrid', rotation_min_uses=8,
                        s2c_lazy_rescale=True, s2c_alap_levels=True)
        source = print_program(parse(_attention_source(128, 512, 8, 8)))
        program = parse(source)
        table = frozen_table(program)
        sample = dict(x=_wave((1, 128, 512), 41)*.1, mask=(np.arange(128)[None, :] < 64).astype(float))
        with TemporaryDirectory() as name:
            root = Path(name)
            package = repack_program(source, {}, table, root/'source', scale_mode='s2c_q50p25',
                                     token_layout='multi_token', calibration_inputs=sample)
            weights, = (package.parent/'weights').glob('*.npz')
            deployed = parse((package/'program.ptdsl').read_text())
            self.assertEqual(deployed.ops[0].attrs['gap'], 256)
            trace = root/'trace'
            subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
                            '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels',
                            '--rotation-policy', 'hybrid', '--rotation-min-uses', '8'],
                           check=True, capture_output=True, text=True)
            target = build_rebind_package(package, source, table, root/'target')
            baseline = capture_package_template(package, weights, **template)
            captured = capture_package_template(target, weights, **template)
            self.assertEqual(baseline['structure_signature'], captured['structure_signature'])
            mlir = trace/'trace_model.mlir.gz'
            runtime = bind_runtime_plan(mlir, root/'lowered.mlir', PoseidonGpuProfile('s2c_q50p25'))
            compiled = root/'test.runtime-plan.json'
            import json
            compiled.write_text(json.dumps(runtime))
            report = rebind_compiled_template(compiled, baseline['structure_signature'], target, weights,
                                              root/'rebound', audit=True, **template)
            self.assertEqual(report['structure_signature'], captured['structure_signature'])
            self.assertTrue((root/'rebound/runtime-plan-only-audit.json').is_file())
            tape = _rebind_ideal_tape(_trace_instructions(mlir), baseline['encode_payloads'], captured['encode_payloads'])
            packed = [row[0] for row in pack_inputs(deployed, [sample[p.name] for p in deployed.params])]
            result, _ = _replay_trace(tape, packed)
            observed = unpack_sequence(result, MultiTokenLayout(32768, 128, 512, 256))
            reference = run(program, {}, sample, point_evaluator=_table_evaluator(table))[0]
            np.testing.assert_allclose(observed, reference, atol=1e-12, rtol=0)

    def test_t5_verdict_and_lazy_entry(self):
        from arranger.experiments import r26a_bert_base_t128_eval as ev

        arms, selection = {}, {}
        for arm, boots, keys in ((ev.ARM_CORE_ATTN, 25, 65), (ev.ARM_O_LN1, 1, 40), (ev.ARM_FFN256, 1, 40)):
            selection[arm] = dict(graph=(boots, 1, 1, 1, keys, 1),
                                  template_signature='locked', encodes=10)
            sample = dict(native_boot_instructions=boots, host_boot_instructions=0, rotation_keys=keys,
                          secret_key_assisted_refresh=False, boot_trace_passed=True, online_execution_ms=1000.,
                          max_abs_imag=1e-4, rel_max_imag=1e-5, allocated_peak_bytes=1024,
                          original_tolerance_passed=False, **dict.fromkeys(ev.L2, .0001),
                          **dict.fromkeys(ev.COSINE, 1.))
            arms[arm] = {}
            for index, (name, _, _) in enumerate(ev.INSTANCES[arm]):
                meta = dict(bundle_id=f'{arm}-{name}', boot_count=boots, encode_count=10,
                            hecate_opt_invocations=int(index == 0))
                meta.update(dict(total_compile_and_audit_s=3.) if index == 0 else
                            dict(rebind_and_audit_wall_s=1., structure_signature='locked',
                                 changed_blobs=9, boot_contract_match=True))
                arms[arm][name] = dict(compilation=meta, runs={tag: dict(sample) for tag in ev.REP4_TAGS})
        result = ev.stage_verdict(arms, selection)
        self.assertEqual(result['status'], 'R26A_A800_COMPLETE')
        self.assertEqual((result['samples'], result['native_boots']), (28, 220))
        self.assertEqual(result['zero_compile_rebindings'], 4)
        self.assertEqual(result['comparison']['r26a']['native_boots'], 41)
        self.assertEqual(result['original_tolerance_passed_count'], 0)
        self.assertEqual(result['formal_security'], 'NOT_MET')
        changed = deepcopy(arms)
        changed[ev.ARM_CORE_ATTN]['layer_0']['runs']['p10']['max_abs_imag'] = .02
        self.assertEqual(ev.stage_verdict(changed, selection)['status'], 'R26A_A800_COMPLETE_PARTIAL')
        for key, value in (('hecate_opt_invocations', 1), ('bundle_id', arms[ev.ARM_CORE_ATTN]['layer_0']['compilation']['bundle_id'])):
            changed = deepcopy(arms)
            changed[ev.ARM_CORE_ATTN]['layer_1']['compilation'][key] = value
            with self.assertRaises(ValueError):
                ev.stage_verdict(changed, selection)
        script = f'''import sys, {ev.__name__}
assert not {{'torch', 'transformers', 'arranger.export.gpu', 'arranger.transformer_tensor'}} & sys.modules.keys()
'''
        subprocess.run([sys.executable, '-B', '-c', script], check=True)
        for mode in ('mac', 'a800', 'verify_a800'):
            result = subprocess.run([sys.executable, '-B', '-m', ev.__name__, mode], capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_t6_lossless_periodic_constant_tape(self):
        from arranger import plan

        slots = 32768
        self.assertTrue(np.signbit(plan._compact_constant(np.full(slots, -0.), slots)))
        patterned = np.linspace(-1., 1., 256)
        patterned[1:3] = [0., -0.]
        dense = np.tile(patterned, 128)
        constant = plan._compact_constant(dense, slots)
        self.assertIsInstance(constant, plan._PeriodicConst)
        self.assertFalse(constant.tile.flags.writeable)
        self.assertEqual(plan._constant_period(constant, slots), 128)
        self.assertEqual(plan._constant_period(np.asarray(-0.), slots), slots)
        np.testing.assert_array_equal(np.signbit((-constant).tile), np.signbit(-patterned))
        nonperiodic = dense.copy()
        nonperiodic[-1] += 1.
        self.assertIsInstance(plan._compact_constant(nonperiodic, slots), np.ndarray)
        mixed_zero = np.tile([0., -0.], slots//2)
        self.assertEqual(plan._compact_constant(mixed_zero, slots).period, slots//2)
        batch = np.stack((dense, -dense))
        for op in (np.add, np.subtract, np.multiply):
            for a, b in ((constant, batch), (batch, constant)):
                expected = op(dense, batch) if a is constant else op(batch, dense)
                actual = plan._apply_const_op(op, a, b)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
                out = batch.copy()
                left, right = (constant, out) if a is constant else (out, constant)
                self.assertIs(plan._apply_const_op(op, left, right, out=out), out)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(np.signbit(out), np.signbit(expected))

        program = parse('''@fhe.program(slots=32768, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def periodic_linear(x: Cipher[1,128,8]):
    h = pack(x, layout="multi_token", gap=256)
    y = linear(h, w=W["w"], b=W["b"], algo="bsgs")
    z = act(y, fn="gelu", method="cheb", deg=3, domain=(-2.0,2.0))
    return z
''')
        weights = {'w': _wave((8, 8), 11), 'b': _wave((8,), 5)}
        layout = MultiTokenLayout(slots, 128, 8, 256)
        packed = [row[None, :] for row in pack_sequence(_wave((128, 8), 13), layout)]
        inner, recorder, _, _ = plan._record_candidate(program, weights, 'qwen48', True, None, True, None)
        tape = plan._record_calibration(program, weights, None, 'standard')
        expanded = replace(tape, constants={
            nid: np.tile(c.tile, c.period) if isinstance(c, plan._PeriodicConst) else np.full(slots, c)
            if isinstance(c, float) else c for nid, c in tape.constants.items()})
        compressed_bytes = sum(c.tile.nbytes if isinstance(c, plan._PeriodicConst) else
                               c.nbytes if isinstance(c, np.ndarray) else 8 for c in tape.constants.values())
        self.assertLessEqual(64*compressed_bytes, sum(c.nbytes for c in expanded.constants.values()))
        options = dict(recorder=recorder, inner=inner)
        self.assertEqual(plan.collect_calibration_peaks(program, weights, packed, recorded_tape=tape, **options),
                         plan.collect_calibration_peaks(program, weights, packed, recorded_tape=expanded, **options))
        self.assertEqual(plan.collect_static_periods(program, weights, recorded_tape=tape, **options),
                         plan.collect_static_periods(program, weights, recorded_tape=expanded, **options))
        placement = {'substitutions': [(1, 0, 1)], 'outputs': [], 'boots': 1}
        compact_boot, boot_sites = plan._splice_planned_boots_into_tape(tape, placement)
        expanded_boot = replace(compact_boot, constants=expanded.constants)
        one_sample = [row[0] for row in packed]
        self.assertEqual(plan.collect_boot_sensitivities(compact_boot, boot_sites, one_sample),
                         plan.collect_boot_sensitivities(expanded_boot, boot_sites, one_sample))
