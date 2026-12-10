"""Generic masks, compression, emission, and checkpointed ideal derivatives."""

from types import SimpleNamespace
import unittest

import numpy as np

from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.generic_gpu_mask import (
    build_partitioned_l1_mask, build_qwen_vocab_screen_seeds, check_compression_distortion,
    select_gram_svd_rank,
)
from arranger.export.poseidon_gpu_boot import normalize_real_mask_plan
from arranger.export.poseidon_gpu_scale import _Emitter, _Value
from arranger.export.poseidon_gpu_sensitivity import (
    SensitivityUnavailable, checkpointed_ideal_sensitivity, ideal_sensitivity,
)
from arranger.kernels.layout import ScoreLayout, TokenLayout


class GenericMaskTests(unittest.TestCase):
    def test_partitioned_l1_mask_balances_both_active_subspace_and_full_slots(self):
        token = TokenLayout(8192, 8, 128)
        score = ScoreLayout(8192, 8, 4, 32)
        partitions = (
            [np.arange(token.D), np.arange(token.D, token.n)],
            [np.arange(h * score.Lk, (h + 1) * score.Lk) for h in range(score.H)]
            + [np.arange(score.H * score.Lk, score.n)],
        )
        rows = np.random.default_rng(1100).normal(size=(2, 3, token.n))
        for parts in partitions:
            mask, detail = build_partitioned_l1_mask(
                dict(enumerate(rows)), [0, 1], np.ones(3), {0: 1., 1: 1.},
                slot_partitions=parts, sweeps=2,
            )
            self.assertEqual(mask.sum(), 0)
            self.assertTrue(all(mask[part].sum() == 0 for part in parts))
            self.assertLess(detail['final_energy'], detail['initial_energy'])
            self.assertTrue(np.all(np.diff(detail['energy_history']) <= 0))

    def test_data_driven_gram_svd_rank_and_compression_distortion_check(self):
        gradients = np.broadcast_to(np.eye(20).reshape(4, 1, 5, 20), (4, 3, 5, 20))
        result = select_gram_svd_rank(gradients, np.ones(4), ('short', 'short', 'long', 'long'))
        self.assertEqual(result['rank'], 17)
        self.assertGreaterEqual(np.median(result['retained'][:, result['rank'] - 1]), .85)
        full = {str(i): {b: dict(U_rel=float(i), **{'P-Site_Q95': float(i)})
                         for b in ('short', 'long')} for i in range(1, 7)}
        self.assertTrue(check_compression_distortion(full, full, [1.])['passed'])
        distorted = {key: dict(row, long=dict(row['long'], U_rel=10. - float(key)))
                     for key, row in full.items()}
        self.assertEqual(check_compression_distortion(distorted, full, [1.])['status'],
                         'S3-COMPRESSION-DISTORTION')

    def test_generic_mask_schema_v3_multi_group_emit_and_v1_v2_compat(self):
        spec = PoseidonGpuProfile().spec
        vector = [1., -1., 1., -1.]
        for size in range(1, 5):
            names = ['shared'] if size == 1 else [f'g{i}' for i in range(size)]
            groups = [dict(group_id=name, sites=[i + 1], mask=vector) for i, name in enumerate(names)]
            plan = dict(schema_version=3, expected_boots=7, sites=list(range(1, size + 1)),
                        mask_groups=groups, baseline_input_levels={str(i): 6 for i in range(1, 8)})
            normalized = normalize_real_mask_plan(plan, 4, expected_boots=7)
            emitter = _Emitter(spec, 4, 3, mask_groups=normalized['mask_groups'])
            for site in plan['sites']:
                emitter.lower(SimpleNamespace(kind='bootstrap'), [_Value(f'%x{site}', 6, 40, 2)],
                              f'poseidon_agent_boot_{site}')
            self.assertEqual(list(emitter.constants),
                             ['poseidon_boot_slot_mask' if name == 'shared' else
                              f'poseidon_boot_slot_mask_{name}' for name in names])
            with self.assertRaises(ValueError):
                normalize_real_mask_plan(plan, 4, expected_boots=6)
        baseline = {str(i): 6 for i in range(62)}
        legacy = dict(sites=[1], mask=vector, baseline_input_levels=baseline)
        self.assertEqual(normalize_real_mask_plan(legacy, 4)['schema_version'], 1)
        dual = dict(schema_version=2, family='dual_group_l1', sites=[1, 2],
                    mask_groups=[dict(group_id=name, sites=[i], mask=vector)
                                 for name, i in (('a', 1), ('b', 2))],
                    baseline_input_levels=baseline, cpu_metrics_vs_c1={}, physical_changes={})
        self.assertEqual(normalize_real_mask_plan(dual, 4, expected_boots=7)['schema_version'], 2)

    def test_qwen_vocab_screen_seeds_cover_top16_and_all_38_blocks(self):
        logits = np.arange(151936, dtype=float)
        result = build_qwen_vocab_screen_seeds(logits)
        self.assertEqual(result['top_m'], list(range(151935, 151919, -1)))
        self.assertEqual(result['block_sentinels'], list(range(4095, 151935, 4096)) + [151935])
        self.assertEqual(len(result['block_sentinels']), 38)
        self.assertEqual(result['margin_top12'], 1.)
        self.assertEqual(set(result['indices']), set(result['top_m']) | set(result['block_sentinels']))

    def test_checkpointed_sensitivity_matches_exact_under_memory_cap(self):
        def node(i, kind, *args, **attrs):
            return SimpleNamespace(id=i, kind=kind, args=args, attrs=attrs, data=None)

        nodes = [node(0, 'mul', -1, -1), node(1, 'rotate', 0, offset=[2]),
                 node(2, 'add', 0, 1), node(3, 'mul', 2, 1), node(4, 'bootstrap', 3)]
        graph = SimpleNamespace(slots=32, nodes=nodes, _inputs=[None], _outputs=[SimpleNamespace(nid=4)])
        inputs = [np.linspace(.25, .75, 32)[None, :]]
        coords = [(0, index) for index in range(16)]
        old = ideal_sensitivity(graph, inputs, coords, checkpoint=lambda: None)
        cap = 16 * 32 * 8
        actual = checkpointed_ideal_sensitivity(graph, inputs, coords, checkpoint=lambda: None,
                                                checkpoint_stride=2, max_vector_bytes=cap)
        self.assertLessEqual(actual.peak_vector_bytes, cap)
        self.assertEqual(old.influence.keys(), actual.influence.keys())
        np.testing.assert_allclose(list(old.influence.values()),
                                   [actual.influence[key] for key in old.influence], rtol=0, atol=1e-12)
        with self.assertRaises(SensitivityUnavailable):
            checkpointed_ideal_sensitivity(graph, inputs, coords, checkpoint=lambda: None, max_vector_bytes=1)
