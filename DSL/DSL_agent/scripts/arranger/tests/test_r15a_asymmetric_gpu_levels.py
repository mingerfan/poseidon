from collections import OrderedDict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends.refresh import RefreshBackend
from arranger.cost import POSEIDON_GPU_PROFILE, PROFILES, depth_dp_estimate, load_latency
from arranger.dsl.parser import parse
from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.gpu_preflight import GpuPreflightError, check_boot_level_contract
from arranger.export.poseidon_gpu_scale import _Emitter, _Value
from arranger.lower import lower
from arranger.manage.greedy import RecordingBackend
from arranger.plan import PLAN_FORMAT, express, levels, plan_program, record_dag
from arranger.stage_plan import _stage_rows, as_placement, labels, model_for, prune, simulate, stage_cut


GPU = POSEIDON_GPU_PROFILE


class TrackingRefresh(RefreshBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.boot_inputs = {}

    def _planned(self, x, node):
        if node not in self._planned_cache:
            self.boot_inputs[node] = x.level
        return super()._planned(x, node)


def emitter_levels(recorded):
    emitter = _Emitter(PoseidonGpuProfile().spec, recorded.slots, 3)
    emitter.boot_input_levels = {}
    values = {-i-1: _Value(f'%arg{i}', 22, 40, 2) for i in range(len(recorded._inputs))}
    for node in recorded.nodes:
        if node.kind == 'constant':
            values[node.id] = node.const_key, node.data
        else:
            values[node.id] = emitter.lower(node, [values[arg] for arg in node.args], None)
    return values, list(emitter.boot_input_levels.values())


class AsymmetricGpuLevelsTests(unittest.TestCase):
    def test_chain_levels_and_latency_match_placement_replay_and_emitter(self):
        model = model_for(GPU)
        for count, cipher in ((18, False), (7, True)):
            with self.subTest(cipher=cipher):
                def run(backend):
                    chain = [backend.input(0)]
                    for i in range(count):
                        backend.op_context = i
                        prev = chain[-1]
                        chain.append(prev*(prev if cipher else .5))
                    backend.output(chain[-1:])
                    return chain

                dag, recorder, _ = record_dag(run, 8192, frontend_normalize=True, profile=GPU)
                depth = depth_dp_estimate(dag, GPU)
                cut, _ = stage_cut(dag, labels(dag, recorder), model)
                pruned, _ = prune(dag, cut, model)
                for placement in (depth, cut, pruned):
                    plan = express(dag, recorder, placement, profile=GPU)
                    recorded = RecordingBackend(8192)
                    active = TrackingRefresh(recorded, policy='plan', plan=plan, latency_table=model.table,
                                             **plan['levels'])
                    chain = run(active)
                    seen, boot_levels = emitter_levels(recorded)
                    physical, _ = simulate(dag, placement.refreshed_uses, model)
                    self.assertEqual(physical, [value.level for value in chain])
                    self.assertEqual(physical, [seen[value.value.nid].level for value in chain])
                    self.assertEqual(boot_levels, list(active.boot_inputs.values()))
                    self.assertEqual(bool(plan['boots']), cipher)
                    self.assertAlmostEqual(active.stats()['latency_us'], placement.latency_us, places=5)

                recorded = RecordingBackend(8192)
                lazy = RefreshBackend(recorded, latency_table=model.table, **levels(GPU))
                chain = run(lazy)
                seen, boot_levels = emitter_levels(recorded)
                self.assertEqual([seen[value.value.nid].level for value in chain], [value.level for value in chain])
                self.assertEqual(len(boot_levels), int(cipher))
                self.assertAlmostEqual(lazy.stats()['latency_us'], depth.latency_us, places=5)

    def test_boot_output_and_original_input_need_one_alignment_level(self):
        model = model_for(GPU)
        for count in (17, 18):
            with self.subTest(count=count):
                def run(backend):
                    x = backend.input(0)
                    squared = x*x
                    joined = squared+x
                    chain = [x, squared, joined]
                    for _ in range(count):
                        chain.append(chain[-1]*.5)
                    backend.output(chain[-1:])
                    return chain

                dag, recorder, _ = record_dag(run, 8192, frontend_normalize=True, profile=GPU)
                refreshed = {1: [2]}
                if count == 18:
                    self.assertIsNone(simulate(dag, refreshed, model))
                    refreshed[19] = [20]
                placement = as_placement(dag, refreshed, model, cuts=[], max_depth=count+4)
                plan = express(dag, recorder, placement, profile=GPU)
                inner = RecordingBackend(8192)
                active = TrackingRefresh(inner, policy='plan', plan=plan, latency_table=model.table, **plan['levels'])
                chain = run(active)
                physical, latency = simulate(dag, refreshed, model)
                seen, boot_levels = emitter_levels(inner)
                self.assertEqual(physical[2], 21)
                self.assertEqual(physical, [seen[v.value.nid].level for v in chain])
                self.assertEqual(physical, [v.level for v in chain])
                self.assertEqual(boot_levels, [19] if count == 17 else [19, 4])
                self.assertEqual(boot_levels, list(active.boot_inputs.values()))
                self.assertEqual(latency[2], model.op_latency('add', 2, 22, align_drop=1))
                self.assertEqual(physical[-1], 4 if count == 17 else 21)

    def test_mixed_convolution_and_attention_reduce_boots(self):
        header = '@fhe.program(slots=8192, refresh="agent", placement="program-plan", l_max=22, boot_out_level=22)\n'
        conv = '''def conv_probe(x: Cipher[1,2,32,32]):
    a = pack(x, layout="mux")
    p = conv2d(a, w=W["w"], stride=(1,1), pad=(0,0))
    p2 = conv2d(p, w=W["w"], stride=(1,1), pad=(0,0))
    p3 = conv2d(p2, w=W["w"], stride=(1,1), pad=(0,0))
    q = act(p3, fn="silu", method="cheb", deg=31, domain=(-1.0,1.0))
    o = add(q, a)
    return o
'''
        attention = '''def attention_probe(x: Cipher[1,4,4]):
    a = pack(x, layout="token")
    b = linear(a, w=W["w"], algo="bsgs")
    c = linear(b, w=W["w"], algo="bsgs")
    d = linear(c, w=W["w"], algo="bsgs")
    e = matmul(d, d, algo="diag", transpose_b=True, heads=1, kv_heads=1)
    f = matmul(e, d, algo="diag", transpose_b=False, heads=1, kv_heads=1)
    g = linear(f, w=W["w"], algo="bsgs")
    o = add(g, a)
    return o
'''
        for source, weight in ((conv, np.full((2, 2, 1, 1), .125)), (attention, np.full((4, 4), .125))):
            with self.subTest(source=source.splitlines()[0]):
                program = parse(header+source)
                weights = {'w': weight}
                old = dict(PROFILES[GPU], mul_cp_levels=3, boot_align_drop=0)
                with patch.dict(PROFILES, {GPU: old}):
                    old_plan, _, _ = plan_program(program, weights, profile=GPU)
                plan, _, _ = plan_program(program, weights, profile=GPU)
                self.assertLess(plan['boots'], old_plan['boots'])
                recorded = RecordingBackend(8192)
                active = TrackingRefresh(recorded, policy='plan', plan=plan, **plan['levels'])
                lower(program, weights, active)
                _, physical = emitter_levels(recorded)
                self.assertEqual(physical, list(active.boot_inputs.values()))
                self.assertTrue(all(4 <= level <= 49 for level in physical))

    def test_legacy_levels_and_plan_replay(self):
        self.assertEqual(levels('qwen48'), {'input_level': 5, 'boot_in_level': 1, 'boot_out_level': 5})
        historical = {'input_level': 22, 'boot_in_level': 4, 'boot_out_level': 22, 'mul_levels': 3}
        plan = {'format': PLAN_FORMAT, 'calls': 3, 'boots': 0, 'substitutions': [],
                'outputs': [], 'dead': [], 'levels': historical}
        active = RefreshBackend(RecordingBackend(8192), policy='plan', plan=plan, **historical)
        x = active.input(0)
        result = (x*.5)*.5
        active.output([result])
        self.assertEqual(result.level, 16)

    def test_stage_rows_separate_profiles_and_operand_scale_origins(self):
        budget = SimpleNamespace(reuse=True, row_cache=OrderedDict())
        groups = [list(range(2, 34))]
        kind = ['input', 'input']+['add']*32
        args = [(), ()]+[(0, 1)]*32
        uses = [1]*34
        new = model_for(GPU)
        old = type(new)(new.table, 22, 4, 22, 3, 3, 0)
        left = _stage_rows(budget, groups, kind, args, uses, old)[0][1]
        right = _stage_rows(budget, groups, kind, args, uses, new, [True, False])[0][1]
        same_level = _stage_rows(budget, groups, kind, args, uses, new, [True, True])[0][1]
        self.assertIsNot(left, right)
        self.assertIsNot(right, same_level)
        self.assertIs(_stage_rows(budget, groups, kind, args, uses, new, [True, False])[0][1], right)

    def test_boot_level_contract_accepts_old_and_new_symbolic_plans(self):
        spec = PoseidonGpuProfile().spec
        new = levels(GPU)
        old = {key: new[key] for key in ('input_level', 'boot_in_level', 'boot_out_level', 'mul_levels')}
        self.assertEqual(check_boot_level_contract(dict(boots=2, levels=old), spec)['mul_cp_levels'], 3)
        self.assertEqual(check_boot_level_contract(dict(boots=2, levels=new), spec)['boot_align_drop'], 1)
        for invalid in (dict(new, mul_cp_levels=2), dict(new, input_level=3), dict(new, boot_align_drop=2)):
            with self.assertRaises(GpuPreflightError) as ctx:
                check_boot_level_contract(dict(boots=2, levels=invalid), spec)
            self.assertEqual(ctx.exception.code, 'S0-BOOT-LEVEL-CONTRACT')

    def test_mixed_square_chain_does_not_overshoot_cut(self):
        from arranger.experiments.r14m2b_gpu_pilot import frozen_table
        from arranger.export.gpu import _gpu_program

        source = ('@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)\n'
                  'def transformer_probe(x: Cipher[1,2,4]):\n'
                  '    v0 = pack(x, layout="token")\n')
        source += ''.join(f'    v{i} = act(v{i-1}, fn="square", method="exact")\n' for i in range(1, 13))
        source += '    return v12\n'
        _, program = _gpu_program(source, PoseidonGpuProfile())
        approximation = frozen_table(program)

        def run(backend):
            lower(program, {}, backend, frozen_approximations=approximation)

        dag, recorder, _ = record_dag(run, 8192, frontend_normalize=True, profile=GPU)
        self.assertEqual(dag.kind.count('mul_cc'), 24)
        self.assertEqual(dag.kind.count('mul_cp'), 24)
        old = {key: value for key, value in PROFILES[GPU].items()
               if key not in ('mul_cp_levels', 'boot_align_drop')}
        with patch.dict(PROFILES, {GPU: old}):
            old_depth = depth_dp_estimate(dag, GPU)
        depth = depth_dp_estimate(dag, GPU)
        self.assertLess(depth.boots, old_depth.boots)
        plan, _, _ = plan_program(program, {}, profile=GPU, frozen_approximations=approximation)
        for candidate in (express(dag, recorder, depth, profile=GPU), plan):
            recorded = RecordingBackend(8192)
            active = TrackingRefresh(recorded, policy='plan', plan=candidate, **candidate['levels'])
            run(active)
            values, emitted = emitter_levels(recorded)
            self.assertGreaterEqual(active.stats()['min_level'], 4)
            self.assertGreaterEqual(min(value.level for value in values.values() if isinstance(value, _Value)), 4)
            self.assertEqual(len(emitted), candidate['boots'])
            self.assertEqual(emitted, list(active.boot_inputs.values()))
            self.assertTrue(all(4 <= level <= 49 for level in emitted))
