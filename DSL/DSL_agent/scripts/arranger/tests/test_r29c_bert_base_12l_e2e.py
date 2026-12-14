"""R29c offline contracts. No model assets, GPU or network needed."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.experiments import r29c_bert_base_12l_e2e_eval as ev


class ChainTests(unittest.TestCase):
    def test_t1_fused_client(self):
        src = (Path(ev.__file__).parents[1]/'runners/poseidon_s2c_plan_runner.cpp').read_text()
        for word in ('prepare_plaintext_async(*desc_.at(dev_id), raw, fhegpu::PrepareBackend::Gpu)',
                     'std::deque<PoseidonGpuValue> inflight', 'kMaxInflight = 16', 'api_.collect_completed()',
                     'api_.synchronize(inflight.front())', 'gpu_encode_calls', 'gpu_raw_h2d_ms',
                     'stage.value("unlink_bundle_after", false)', 'std::vector<int> doublings',
                     'counts.is_array()', 'counts.size() != inputs.size()', 'count(counts)', 'k < doublings[j]',
                     'multi || chain', 'fused.skip_ordinals.contains(ins.ordinal)', 'dev.components != 1'):
            self.assertIn(word, src)
        self.assertGreaterEqual(src.count('find_gpu_fused_encodes('), 3)
        chain = src.split(' run_chain(', 1)[1].split('void run_sweep(', 1)[0]
        self.assertLess(chain.index('session->initialize'), chain.index('std::filesystem::remove'))
        self.assertNotIn('decryptor.decrypt', chain)

    def test_t2_frozen_head(self):
        from arranger.backends import MockBackend
        from arranger.dsl.parser import parse
        from arranger.dsl.typecheck import check
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze
        from arranger.export.gpu import repack_program
        from arranger.lower import lower, pack_inputs

        rng = np.random.default_rng(29)
        d = 8
        x = rng.uniform(-.5, .5, (1, 128, d))
        w = ev.pad_classifier(*(rng.uniform(-.1, .1, shape)
                                for shape in ((d, d), (d,), (2, d), (2,))))
        source, cpu, frozen = _freeze(ev.cls_source((-2., 2.), d))
        self.assertTrue(check(cpu, {k: v.shape for k, v in w.items()}).ok)
        poly, = frozen.values()
        self.assertEqual((poly['fn'], poly['deg'], len(poly['coefficients'])), ('tanh', 127, 128))
        with TemporaryDirectory() as tmp:
            pkg = repack_program(source, w, frozen, Path(tmp)/'cls', calibration_inputs={'x': x}, **ev.OPTIONS)
            plan = ev.read(pkg/'config/refresh_plan.json')
            self.assertTrue(1 <= ev.check_refresh(plan, head_width=d) <= 3)
            program = parse((pkg/'program.ptdsl').read_text())
            backend = MockBackend(program.header.slots)
            backend.bind([row[0] for row in pack_inputs(program, [x])])
            out, _ = lower(program, w, backend, frozen_approximations=frozen)
            self.assertEqual(len(out), 1)
            p = x[0, 0] @ w['pooler.w'].T + w['pooler.b']
            t = np.polynomial.chebyshev.chebval(p/2, poly['coefficients'])
            ref = t @ w['cls.w'][:2].T + w['cls.b'][:2]
            np.testing.assert_allclose(out[0].value[[0, 128]], ref, atol=1e-12, rtol=1e-12)
            self.assertEqual(out[0].value[256], 0.)

    def test_t3_lifetimes(self):
        shifts = [dict(q=5, k=6, v=4, ctx=4, h1=8, ffn=8, out=3) for _ in range(12)]
        stages = ev.chain_stages(shifts)
        self.assertEqual(Counter(s['kind'] for s in stages), dict(plan=109, sum=12, refresh=60))
        live = set(ev._three('x')+['mask_0'])
        seen, ids = live.copy(), set()
        for s in stages:
            self.assertTrue(set(s.get('inputs', sum(s.get('terms', []), []))) <= live)
            if s['name'].startswith('refresh_qkv_l'):
                self.assertEqual(s['doublings'], [5]*3+[6]*3+[0]*3)
            if s['name'].startswith('core_attn/'):
                self.assertIn('mask_0', s['inputs'])
            if 'mask_0' in s['release']:
                self.assertEqual(s['name'], 'core_attn/layer_11')
            if s['kind'] == 'plan':
                self.assertTrue(s['unlink_bundle_after'])
                ids.add(s['bundle_id'])
            for key in s['release']:
                live.remove(key)
            self.assertFalse(seen.intersection(s['outputs']))
            seen.update(s['outputs'])
            live.update(s['outputs'])
        self.assertEqual(live, {'logits_0'})
        self.assertEqual(len(ids), 109)
        self.assertEqual(sum(len(s['inputs']) for s in stages if s['kind'] == 'refresh'), 252)
        short = ev.chain_stages(shifts, layer0_only=True)
        self.assertEqual((len(short), short[-1]['name']), (14, 'res_ln2_chained/layer_0'))
        self.assertFalse(any(s.get('unlink_bundle_after') for s in short))
        self.assertEqual(ev.TEMPLATE_LIMIT, 2 * 2**30)
        self.assertEqual(ev.WORK_LIMIT, 3 * 2**30)
        stages[3]['doublings'].pop()
        with self.assertRaises(ValueError):
            ev._check_liveness(stages)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root/'compiled/t05'
            with ev._transit(root, template) as source:
                self.assertEqual(source, root/'compile-tmp/t05')
                (source/'data.bin').touch()
                with self.assertRaises(FileExistsError), ev._transit(root, root/'compiled/t06'):
                    self.fail('Concurrent template transit')
            self.assertTrue((template/'data.bin').is_file())
            self.assertFalse((root/'compile-tmp').exists())
            with self.assertRaisesRegex(ValueError, 'audit'), ev._transit(root, root/'compiled/t06'):
                raise ValueError('audit')
            self.assertFalse((root/'compile-tmp').exists())

    def test_t4_balanced(self):
        from arranger.experiments.r26a_bert_base_t128_eval import _rep4
        mask = np.arange(128) < (1 + np.arange(256)[:, None] % 128)
        labels = (np.arange(256) % 3 == 0).astype(int)
        rows = ev.select_heldout16(mask, labels)
        self.assertEqual(rows, ev.select_heldout16(mask, labels))
        self.assertEqual([r['tag'] for r in rows], list(ev.TAGS))
        self.assertEqual([r['position'] for r in rows[:4]], [r['position'] for r in _rep4(mask)])
        self.assertEqual(Counter(r['label'] for r in rows), {0: 8, 1: 8})
        self.assertEqual(len({r['position'] for r in rows if 0 <= r['position'] < 256}), 16)

    def test_t5_outcomes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu = dict(shared_init_ms=10., worst_J=0.)
            gpu = dict(shared_init_ms=2., gpu_encode_calls=2, encode_count=2, gpu_encode_ms=.1, worst_J=.05)

            def decode(mode, tag, real=0., imag=0.):
                ev.write(root/'a800-evidence'/mode/tag/'decoded.json',
                         dict(outputs=[dict(real=[real, 0.], imaginary=[0., imag])]))

            for tag in ev.TAGS[:4]:
                decode('cpu', tag)
                decode('gpu', tag)
            last = ev.TAGS[3]
            decode('gpu', last, 1e-6, 1e-5)
            self.assertEqual(ev._compare_encoding(root, cpu, gpu),
                             dict(max_abs=1e-5, max_abs_real=1e-6, worst_J_diff=.05, gate=True))
            for key, value in (('worst_J', .051), ('gpu_encode_calls', 1), ('gpu_encode_ms', 0.),
                               ('shared_init_ms', 10.)):
                with self.subTest(key=key):
                    self.assertFalse(ev._compare_encoding(root, cpu, {**gpu, key: value})['gate'])
            for real, imag in ((1e-5, 0.), (0., 1e-5)):
                decode('gpu', last, real, imag)
                self.assertEqual(ev._compare_encoding(root, cpu, gpu),
                                 dict(max_abs=1e-5, max_abs_real=real, worst_J_diff=.05, gate=True))
            for real, imag in ((1.01e-5, 0.), (0., 1.01e-5)):
                decode('gpu', last, real, imag)
                self.assertFalse(ev._compare_encoding(root, cpu, gpu)['gate'])
            for real, imag, passed in ((3e-6, 4e-6, True), (-4e-6, 3e-6, True), (8e-6, 8e-6, False)):
                ev.write(root/'a800-evidence'/'gpu'/last/'decoded.json',
                         dict(outputs=[dict(real=[0., real], imaginary=[0., imag])]))
                comparison = ev._compare_encoding(root, cpu, gpu)
                self.assertAlmostEqual(comparison['max_abs'], abs(complex(real, imag)), places=15)
                self.assertEqual(comparison['gate'], passed)

        def node(partition, name, allocated):
            return (f'NodeName={name} State=MIXED Partitions={partition} Gres=gpu:NVIDIAA80080GBPCIeLC:8 '
                    f'CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=16,gres/gpu={allocated}\n')
        for priority, partition in enumerate((*ev.CLUSTERS, 'dzagexclu12'), 1):
            sw = node('dzagexclu12', 'gpu9', 7 if priority == 1 else 8)
            sw += node('dzagnormal', 'gpu1', 3 if priority <= 2 else 8)
            east = node('qdagnormal', 'gpu2', 1 if priority <= 3 else 8)
            choice = ev.choose_queue(sw, east)
            self.assertEqual((choice['priority'], choice['partition']), (priority, partition))
            self.assertEqual(ev.choose_queue(sw), choice if priority < 3 else None)
            measured = dict(choice, gpu_name='NVIDIA A800-SXM4-80GB', device='1', gpu_uuid='GPU-test')
            ev._validate_device(measured, choice)
            with self.assertRaises(ValueError):
                ev._validate_device(dict(measured, node='other'), choice)
        m = dict(formal_security='NOT_MET', intermediate_decryptions=0, host_boot_instructions=0,
                 secret_key_assisted_refresh=False, decoded=16, boot_trace_passed=True, native_boots=8800,
                 expected_boots=8800, rotation_keys_complete=True, gpu_encode_calls=1100, encode_count=1100,
                 bundle_ids=109, compilations=24, rebindings=85, exact_agreement=15, approx_agreement=15,
                 approx_l2_median=.05, exact_l2_median=.15, peak_gib=72, shared_init_ms=1800000,
                 online_median_ms=180000)
        self.assertEqual(ev.stage_verdict(m), 'R29C_A800_COMPLETE')
        self.assertEqual(ev.stage_verdict(dict(m, peak_gib=73)), 'R29C_A800_COMPLETE_PARTIAL')
        for changes in (dict(peak_gib=73, shared_init_ms=1800001), dict(exact_agreement=14),
                        dict(approx_l2_median=.051)):
            self.assertEqual(ev.stage_verdict({**m, **changes}), 'R29C_A800_FAILED')
        for key, value in (('intermediate_decryptions', 1), ('gpu_encode_calls', 0), ('native_boots', 8799),
                           ('boot_trace_passed', False), ('rotation_keys_complete', False),
                           ('formal_security', 'PASS'), ('secret_key_assisted_refresh', True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ev.stage_verdict({**m, key: value})


if __name__ == '__main__':
    unittest.main()
