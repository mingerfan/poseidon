"""Exact cost reuse for bounded Agent tuning."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.cost import POSEIDON_GPU_PROFILE, PROFILES, estimate, estimate_fast
from arranger.dsl.parser import parse
from arranger.examples.shapes import mlp_weight_shapes
from arranger.plan import plan_program, record_dag
from arranger.search_budget import SearchBudget, SearchTimeout
from arranger.stage_plan import labels, model_for, stage_cut
from arranger.tests.test_e5a_plan import MLP
from arranger.tests.test_e5b_placement import PLAN


def case(source=MLP):
    weights = {name: np.linspace(-.1, .1, num=int(np.prod(shape))).reshape(shape)
               for name, shape in mlp_weight_shapes().items()}
    for value in weights.values():
        value.flags.writeable = False
    return parse(source.format(header=PLAN)), weights


def semantic_estimate(result):
    del result["refresh_plan"]["timing"]
    for row in result["refresh_plan"]["candidates"].values():
        for key in ("seconds", "dp_s", "total_s", "prune_s", "node_visits", "scans", "trials", "node_steps"):
            row.pop(key, None)
    return result


class ExactPlacementReuse(unittest.TestCase):
    def test_depth_to_full_reuses_lowering_without_replacing_the_full_search(self):
        program, weights = case()
        profile = POSEIDON_GPU_PROFILE
        expected = estimate_fast(program, weights, profile=profile)
        budget = SearchBudget(clock=lambda: 0)
        with budget.scoped(full_search=False):
            proxy = estimate_fast(program, weights, profile=profile)
        with budget.scoped():
            full = estimate_fast(program, weights, profile=profile)
        self.assertEqual(proxy["refresh_plan"]["search_mode"], "depth-dp-only")
        self.assertFalse(proxy["placement_exact"])
        self.assertTrue(full["placement_exact"])
        self.assertEqual(budget.counts["lowering_cache_hits"], 1)
        self.assertEqual(budget.counts["placement_cache_misses"], 2)
        self.assertEqual(full["refresh_plan"]["timing"]["lower_s"], 0)
        self.assertEqual(semantic_estimate(full), semantic_estimate(expected))

    def test_reused_placement_keeps_source_locations_and_weight_rebinding_relowers(self):
        program, weights = case()
        moved, _ = case("\n"+MLP)
        profile = POSEIDON_GPU_PROFILE
        budget = SearchBudget(clock=lambda: 0)
        with budget.scoped():
            first = estimate_fast(program, weights, profile=profile)
            second = estimate_fast(moved, weights, profile=profile)
            changed = weights["fc1.weight"].copy()
            changed.flags.writeable = False
            weights["fc1.weight"] = changed
            third = estimate_fast(moved, weights, profile=profile)
            changed.flags.writeable = True
            estimate_fast(moved, weights, profile=profile)
        self.assertEqual(budget.counts["lowering_cache_misses"], 3)
        self.assertEqual(budget.counts["lowering_cache_hits"], 0)
        self.assertEqual(budget.counts["placement_cache_hits"], 3)
        self.assertEqual(first["latency_pred_us"], second["latency_pred_us"])
        self.assertEqual(first["hotspots"][0]["line"]+1, second["hotspots"][0]["line"])
        self.assertEqual(semantic_estimate(second), semantic_estimate(third))

    def test_qwen_profile_fallback_replays_its_explicit_depth_plan(self):
        program, weights = case()
        with patch.dict(PROFILES["qwen48"], boot_normalization_levels=1):
            with SearchBudget(clock=lambda: 0).scoped():
                result = estimate(program, weights, profile="qwen48", frontend_normalize=True)
            declared = replace(program, header=replace(program.header, placement="depth-dp-plan"))
            reference = estimate(declared, weights, profile="qwen48", frontend_normalize=True)
        plan = result["refresh_plan"]
        self.assertEqual(plan["search_mode"], "depth-dp-profile-fallback")
        self.assertEqual(set(plan["candidates"]), {"depth-dp"})
        self.assertEqual(result["boot_nodes"], reference["boot_nodes"])
        self.assertEqual(plan["replay"]["boots"], result["boots_pred"])
        self.assertGreater(plan["timing"]["normalization_s"], 0)
        self.assertEqual(plan["timing"]["replay_s"], plan["replay"]["apply_s"])

    def test_expired_request_stops_before_using_placement_cache(self):
        program, weights = case()
        now = [0]
        budget = SearchBudget(clock=lambda: now[0])
        with budget.scoped(deadline=1):
            plan_program(program, weights, profile=POSEIDON_GPU_PROFILE)
            now[0] = 1
            with self.assertRaises(SearchTimeout):
                plan_program(program, weights, profile=POSEIDON_GPU_PROFILE)
        self.assertEqual(budget.counts["placement_cache_hits"], 0)

    def test_cache_disabled_control_preserves_plan(self):
        program, weights = case()
        profile = POSEIDON_GPU_PROFILE
        budget = SearchBudget(clock=lambda: 0, reuse=False)
        with budget.scoped():
            first = estimate_fast(program, weights, profile=profile)
            second = estimate_fast(program, weights, profile=profile)
        self.assertEqual(semantic_estimate(first), semantic_estimate(second))
        self.assertFalse(budget.lowering_cache)
        self.assertFalse(budget.placement_cache)
        self.assertFalse(budget.row_cache)

    def test_exact_compiler_depth_estimate_reuses_the_normalized_dag(self):
        program, weights = case()
        program = replace(program, header=replace(program.header, refresh="compiler", placement="depth-dp"))
        profile = "qwen48"
        expected = estimate_fast(program, weights, profile=profile, frontend_normalize=True)
        budget = SearchBudget(clock=lambda: 0)
        with budget.scoped(full_search=False):
            estimate_fast(program, weights, profile=profile, frontend_normalize=True)
        with budget.scoped():
            actual = estimate_fast(program, weights, profile=profile, frontend_normalize=True)
        self.assertEqual(budget.counts["lowering_cache_hits"], 1)
        self.assertEqual(budget.counts["placement_cache_hits"], 1)
        timing = actual.pop("planning_timing")
        self.assertEqual(timing["lower_s"], 0)
        self.assertEqual(timing["normalization_s"], 0)
        self.assertEqual(actual, expected)

    def test_unchanged_stage_transition_survives_a_local_graph_edit(self):
        def record(backend, *, changed):
            x = backend.input(0)
            backend.op_context = 1
            source = (x+x)+x if changed else x+x
            backend.op_context = 2
            products = [source.rotate(step)*.25 for step in range(1, 49)]
            backend.op_context = 3
            backend.output([product*product for product in products])

        def graph(changed):
            dag, recorder, _ = record_dag(lambda backend: record(backend, changed=changed), 64,
                                          frontend_normalize=False)
            return dag, labels(dag, recorder)

        original, edited = graph(False), graph(True)
        model = model_for(POSEIDON_GPU_PROFILE)
        expected, stats = stage_cut(*edited, model)
        budget = SearchBudget(clock=lambda: 0)
        with budget.scoped():
            stage_cut(*original, model)
            previous_hits = budget.counts["stage_row_cache_hits"]
            actual, reused = stage_cut(*edited, model)
        self.assertGreater(budget.counts["stage_row_cache_hits"], previous_hits)
        self.assertEqual(actual, expected)
        self.assertEqual(reused["node_steps"], stats["node_steps"])


if __name__ == "__main__":
    unittest.main()
