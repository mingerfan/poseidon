"""R15b unit and integration tests of the native scale and range contracts."""

from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends.refresh import RefreshBackend
from arranger.cost import POSEIDON_GPU_NATIVE_PROFILE as NATIVE, POSEIDON_GPU_PROFILE as LEGACY, PROFILES
from arranger.dsl.parser import parse
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
from arranger.export.gpu_preflight import GpuPreflightError, check_boot_level_contract
from arranger.export.poseidon_gpu_boot import audit_plan, boot_locations
from arranger.export.poseidon_gpu_scale import _Emitter, _Value, emit
from arranger.kernels.poly import cheb_eval
from arranger.manage.greedy import RecordingBackend
from arranger.plan import PlanError, collect_calibration_peaks, express, levels, plan_program, record_dag
from arranger.stage_plan import StageOrderError, _simulate_native, as_placement, labels, model_for, stage_cut

HEADER = '@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)\n'
PROFILE = PoseidonGpuProfile('native')


def square_source(depth):
    lines = ['def scale_probe(x: Cipher[1,2,4]):', '    v0 = pack(x, layout="token")']
    lines.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, depth+1))
    return HEADER + '\n'.join((*lines, f'    return v{depth}')) + '\n'


def chain(active, count, *, cipher=True, bypass=False):
    x = active.input(0)
    values = [x]
    if bypass:
        values.append(x.rotate(1))
    y = x
    for i in range(count):
        active.op_context = i
        y = y*(y if cipher else 0.99)
        values.append(y)
    if bypass:
        y = y + values[1]
        values.append(y)
    active.output([y])
    return values


def physical_values(recorded, locations, attenuation):
    emitter = _Emitter(PROFILE.spec, recorded.slots, 3, scale_mode='native', boot_atten_k=attenuation)
    emitter.boot_input_levels = {}
    values = {-i-1: _Value(f'%arg{i}', 22, 40, 2) for i in range(len(recorded._inputs))}
    for node in recorded.nodes:
        if node.kind == 'constant':
            values[node.id] = node.const_key, node.data
        else:
            values[node.id] = emitter.lower(node, [values[i] for i in node.args], locations.get(node.id))
    return values, emitter


def mocked_compilation(root, source, rows):
    """Bind emitted CKKS SSA operations and payloads to mocked placed value IDs."""
    operation = re.compile(r'^\s*(%c(\d+)) = "(ckks\.\w+)"\(([^)]*)\)')
    dtype = re.compile(r'!ckks\.poly<(\d+) \* \d+ \* (\d+)>')
    types, boot_steps, encodes, placed, blobs = {}, [], [], [], []
    payloads = {}
    disk = bytearray()
    boot = PROFILE.boot
    for line in source.splitlines():
        if line.startswith('#p'):
            name, data = line.split(' = dense<', 1)
            data = data.split('>', 1)[0]
            if data == '1.0':
                payloads[name] = np.ones(8192, dtype='<f8').tobytes()
            else:
                payloads[name] = bytes.fromhex(data[3:-1])
        match = operation.match(line)
        if match is None:
            continue
        name, suffix, kind, operands = match.groups()
        identifier = int(suffix)+1
        index = line.index('runtime.scale_log2 = ') + len('runtime.scale_log2 = ')
        scale = float(line[index:].split(' ', 1)[0])
        comp, level = dtype.findall(line)[-1]
        types[identifier] = dict(id=identifier, level=int(level), scale_log2=scale, components=int(comp))
        line = line.replace('{runtime.scale_log2', f'{{dist.logical_id = {identifier} : i64, runtime.scale_log2', 1)
        placed.append(line)
        if kind == 'ckks.encode':
            symbol = re.search(r'payload = (#p\d+)', line)[1]
            raw = payloads[symbol]
            content = f'constant-{identifier}'
            blobs.append(dict(content=content, offset=len(disk), byte_length=len(raw)))
            disk.extend(raw)
            encodes.append(dict(kind='prepare_plaintext', output=identifier,
                                payload=dict(kind='bundle', content=content)))
        if kind == 'ckks.bootstrapc':
            boot_steps.append(dict(kind='compute', op='boot', ordinal=len(boot_steps),
                                   inputs=[int(operands[2:])+1], output=identifier,
                                   place=dict(kind='device', rank=0, index=0),
                                   attrs=dict(implementation='native', operator_profile=boot['profile_id'],
                                              target_level=22, target_scale_log2=45, target_components=2)))
    assert len(boot_steps) == len(rows)
    bundle = root/'plan.bundle'
    bundle.mkdir()
    (bundle/'manifest.json').write_text(json.dumps(dict(blobs=blobs)))
    (bundle/'data.bin').write_bytes(disk)
    lowered = root/'lowered.mlir'
    lowered.write_text('\n'.join(placed)+'\n')
    runtime = dict(target=dict(target_id=PROFILE.spec['target_id'], world_size=1, device_counts=[1]),
                   values=list(types.values()), external_inputs=[0], final_outputs=[],
                   initialization=encodes, execution=boot_steps, finalization=[])
    return lowered, runtime, blobs


class NativeScaleTests(unittest.TestCase):
    def setUp(self):
        self.model = model_for(NATIVE)
        self.scale = self.model.scale_model

    def test_t1_mode_and_encoding(self):
        s = self.scale
        for left, right, mode, drops in (
                ((22, 40), (22, 40), 'native', 1),
                ((22, 50), (22, 50), 'native', 2),
                ((22, 40), (20, 50), 'prelift_native', 2),
                ((22, 40), (22, 50), 'unit', 3)):
            choice = s.plan_mul_cc(*left, *right)
            self.assertEqual((choice[0], choice[3]), (mode, drops))
            self.assertTrue(40 <= choice[2] <= 54)
        for scale in (40, 45, 50, 54):
            self.assertGreaterEqual(s.plan_mul_cp(22, scale)[3], 24.9)
        self.assertIsNone(s.plan_boot_align(5, 50.0, atten_k=2))
        aligned = s.plan_boot_align(6, 50.0, atten_k=2)
        self.assertEqual(aligned[:3], (4, 40.0, 2))
        self.assertGreaterEqual(aligned[3], 20.0)
        self.assertTrue(s.unit_ok(aligned[3], atten_k=2))
        self.assertEqual([s.boot_atten_k(p) for p in (.85, 1.2, 12.17, 226.66, 60000)],
                         [0, 1, 4, 8, None])
        self.assertIsNone(s.boot_atten_k(math.nextafter(math.ldexp(.9, 16), math.inf)))
        self.assertEqual(s.boot_atten_k(math.ldexp(.9, 16)), 16)
        for value in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                s.boot_atten_k(value)
        emission = _Emitter(PROFILE.spec, 8192, 3, scale_mode='native')
        operand = _Value('%x', 13, 40.36303801064001, 2)
        product = emission.operation('mulcc', (operand, operand), 13, 2*operand.scale, components=3)
        relin = emission.operation('relinearize', (product,), 13, product.scale)
        self.assertEqual((product.type_scale, relin.type_scale), (80, 80))
        self.assertEqual(product.scale, 80.72607602128002)

    def check_three_ends(self, fn, damp):
        dag, recorder, _ = record_dag(fn, 8192, frontend_normalize=False, profile=NATIVE)
        peaks = [1.25]*len(dag.kind) if damp else None
        placement, _ = stage_cut(dag, labels(dag, recorder), self.model, node_peaks=peaks)
        plan = express(dag, recorder, placement, profile=NATIVE, node_peaks=peaks)
        recorded = RecordingBackend(8192)
        picked = []
        class TrackingRefresh(RefreshBackend):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.seen = {}

            def input(self, index):
                value = super().input(index)
                self.seen[self._seq-1] = value
                return value

            def _binary(self, *args):
                value = super()._binary(*args)
                self.seen[self._seq-1] = value
                return value

            def _unary(self, *args):
                seq = self._seq
                value = super()._unary(*args)
                if self._seq > seq:
                    self.seen[seq] = value
                return value

        active = TrackingRefresh(recorded, policy='plan', plan=plan, latency_table=self.model.table,
                                 on_planned_boot=picked.append, **plan['levels'])
        fn(active)
        locations, _ = boot_locations(recorded, picked, plan)
        physical, emitter = physical_values(recorded, locations, {int(n): k for n, k in plan['boot_atten_k'].items()})
        level, scale, _, boot_types = _simulate_native(dag, placement.refreshed_uses, self.model, node_peaks=peaks)
        for i, value in active.seen.items():
            node = recorder.calls[i][1]
            seen = physical[value.value.nid]
            self.assertEqual((level[node], scale[node]), (value.level, value.scale))
            self.assertEqual((seen.level, seen.scale), (value.level, value.scale))
        self.assertAlmostEqual(active.stats()['latency_us'], placement.latency_us, places=5)
        self.assertEqual({node: ty[0] for node, ty in boot_types.items()}, active.planned_boot_input_levels)
        self.assertEqual(list(active.planned_boot_input_levels.values()), list(emitter.boot_input_levels.values()))
        self.assertTrue(all(ty[1] in (40.0, 45.0) for ty in boot_types.values()))
        for value in recorded._outputs:
            self.assertIn(self.scale.plan_output_align(physical[value.nid].level, physical[value.nid].scale)[1],
                          (40.0, 45.0))
        return placement

    def test_t2_three_ends_match_square_and_chebyshev(self):
        def polynomial(active):
            x = active.input(0)
            active.op_context = 1
            y = cheb_eval(active, x, np.linspace(.25, .5, 32))
            active.output([y])
            return [x]

        for damp in (False, True):
            self.check_three_ends(lambda b: chain(b, 24), damp)
            self.check_three_ends(polynomial, damp)

    def test_t3_rotated_input_bypasses_cut(self):
        p = self.check_three_ends(lambda b: chain(b, 26, cipher=False, bypass=True), False)
        self.assertGreater(p.boots, 0)
        self.assertNotIn(1, p.boot_nodes)

    def test_t4_illegal_live_cut_and_recovery(self):
        def run(active):
            return chain(active, 20, cipher=False)
        dag, recorder, _ = record_dag(run, 8192, frontend_normalize=False, profile=NATIVE)
        labels_ = labels(dag, recorder)
        self.assertIsNone(self.scale.plan_boot_align(5, 50.02, atten_k=2))
        self.assertIsNone(self.scale.plan_boot_align(4, 40, atten_k=2))
        baseline, _ = stage_cut(dag, labels_, self.model)
        bad = baseline.boot_nodes[0]
        peaks = [0.0]*len(dag.kind)
        peaks[bad] = 60000.0
        bypass, _ = stage_cut(dag, labels_, self.model, node_peaks=peaks)
        self.assertNotIn(bad, bypass.boot_nodes)
        with self.assertRaises(PlanError):
            express(dag, recorder, baseline, profile=NATIVE, node_peaks=peaks)
        with self.assertRaises(StageOrderError):
            stage_cut(dag, labels_, self.model, node_peaks=[60000.0]*len(dag.kind))

    def test_t5_peak_tape_handles_cse_and_sub(self):
        program = SimpleNamespace(header=SimpleNamespace(slots=8192))
        left = np.vstack([np.full(8192, .25), np.full(8192, .5)])
        right = np.vstack([np.full(8192, .75), np.full(8192, .125)])

        def run(backend):
            a, b = backend.input(0), backend.input(1)
            p, q = a-b, a-b
            backend.output([p+q])

        for normalized in (False, True):
            with self.subTest(normalized=normalized):
                dag, recorder, _ = record_dag(run, 8192, frontend_normalize=normalized, profile=NATIVE)
                with patch('arranger.lower.lower', side_effect=lambda p, w, b, **kw: run(b)):
                    observed = collect_calibration_peaks(program, {}, [left, right], recorder=recorder, inner=dag)
                    with self.assertRaises(ValueError):
                        collect_calibration_peaks(program, {}, [left*np.nan, right], recorder=recorder, inner=dag)
                first, second = [], iter((left, right))
                for kind, args in zip(dag.kind, dag.args):
                    if kind == 'input':
                        value = next(second)
                    elif kind == 'neg':
                        value = -first[args[0]]
                    elif kind == 'sub':
                        value = first[args[0]]-first[args[1]]
                    else:
                        value = first[args[0]]+first[args[1]]
                    first.append(value)
                self.assertEqual(observed, [float(np.max(np.abs(v))) for v in first])

    def test_t6_export_and_wrapper_audit(self):
        source = square_source(29)
        calibration = {'x': np.ones((1, 2, 4))}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            package = repack_program(source, {}, frozen_table(parse(source)), root/'export',
                                     scale_mode='native', calibration_inputs=calibration)
            trace = root/'trace'
            result = subprocess.run([sys.executable, '-B', str(package/'trace_model.py'),
                                     '--weights', str(package.parent/'weights/scale_probe.npz'),
                                     '--output-dir', str(trace)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with gzip.open(trace/'trace_model.mlir.gz', 'rt') as stream:
                text = stream.read()
            rows = json.loads((trace/'agent_boot_trace.json').read_text())
            self.assertTrue(any(row.get('atten_k') for row in rows))
            placed, runtime, blobs = mocked_compilation(root, text, rows)
            accepted = audit_plan(placed, runtime, PROFILE.spec, rows)
            self.assertEqual([r.get('atten_k') for r in accepted], [r.get('atten_k') for r in rows])
            original = placed.read_text()
            placed.write_text(original.replace('poseidon_agent_atten_post_', 'invalid_', 1))
            with self.assertRaisesRegex(ValueError, 'restoration'):
                audit_plan(placed, runtime, PROFILE.spec, rows)
            placed.write_text(re.sub(r'poseidon_agent_value_\d+', 'invalid_', original))
            with self.assertRaisesRegex(ValueError, 'selected operand'):
                audit_plan(placed, runtime, PROFILE.spec, rows)
            placed.write_text(original)
            data = root/'plan.bundle/data.bin'
            with data.open('r+b') as stream:
                stream.write(b'\0' * sum(blob['byte_length'] for blob in blobs))
            with self.assertRaisesRegex(ValueError, 'wrapper scalar'):
                audit_plan(placed, runtime, PROFILE.spec, rows)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            recorded = RecordingBackend(8192)
            x = recorded.input(0)
            raw = x*x
            boot = raw.bootstrap()
            recorded.output([boot])
            trace = root/'unit.mlir.gz'
            aligned = {}
            emit(recorded, trace, PROFILE.spec, name='unit', multiply_levels=3,
                 locations={raw.nid: 'poseidon_agent_value_7', boot.nid: 'poseidon_agent_boot_7'},
                 scale_mode='native', boot_scale_aligned=aligned)
            self.assertEqual(aligned, {boot.nid: 2})
            with gzip.open(trace, 'rt') as stream:
                text = stream.read()
            rows = [dict(agent_node=7, boot_scale_align=True, earth_input=f'%v{raw.nid}')]
            placed, runtime, _ = mocked_compilation(root, text, rows)
            self.assertTrue(audit_plan(placed, runtime, PROFILE.spec, rows)[0]['boot_scale_align'])

    def test_t7_ideal_arithmetic_and_range(self):
        recorded = RecordingBackend(8192)
        source = recorded.input(0)*.5
        boot = source.bootstrap()
        recorded.output([boot])
        ordered = {boot.nid: 'poseidon_agent_boot_1', source.nid: 'poseidon_agent_value_1'}
        _, emitter = physical_values(recorded, ordered, {1: 2})
        self.assertTrue(any('poseidon_agent_atten_pre_1' in line for line in emitter.lines))
        self.assertEqual(sum('poseidon_agent_atten_post_1' in line for line in emitter.lines), 2)
        actual = np.linspace(-2.5, 2.5, 8192)
        attenuated = np.ldexp(actual, -2)
        self.assertLessEqual(np.max(np.abs(attenuated)), .9)
        np.testing.assert_array_equal(np.ldexp(attenuated, 2), actual)

    def test_t8_native_reduces_boot_count_on_cnn_and_attention(self):
        conv = ['def conv_probe(x: Cipher[1,2,32,32]):', '    p0 = pack(x, layout="mux")']
        for i in range(1, 7):
            conv.append(f'    c{i} = conv2d(p{i-1}, w=W["w"], stride=(1,1), pad=(0,0))')
            conv.append(f'    p{i} = act(c{i}, fn="silu", method="cheb", deg=31, domain=(-1.0,1.0))')
        conv.append('    return p6')
        attention = ['def attn_probe(x: Cipher[1,4,4]):', '    a0 = pack(x, layout="token")']
        attention.extend([
            '    scores = matmul(a0, a0, algo="diag", transpose_b=True, heads=1, kv_heads=1)',
            '    p = softmax(scores, axis=-1, steps=1, keep="all", exp_method="cheb", '
            'exp_domain=(-1.,1.), exp_deg=7, inv_method="newton", inv_domain=(.01,3.), '
            'inv_deg0=7, inv_iters=2, step_inv_method="newton", step_inv_domain=(.01,3.), '
            'step_inv_deg0=7, step_inv_iters=2)',
            '    a1 = matmul(p, a0, algo="diag", transpose_b=False, heads=1, kv_heads=1)',
            '    return a1',
        ])
        for body, weights in ((conv, {'w': np.full((2, 2, 1, 1), .125)}), (attention, {})):
            _, program = _gpu_program(HEADER+'\n'.join(body)+'\n', PROFILE)
            new = plan_program(program, weights, profile=NATIVE)[0]
            old = plan_program(program, weights, profile=LEGACY)[0]
            self.assertLess(new['boots'], old['boots'], program.name)

    def test_t9_native_contract_validation(self):
        plan = dict(boots=1, levels=levels(NATIVE))
        self.assertTrue(check_boot_level_contract(plan, PROFILE.spec)['passed'])
        plan['boot_atten_k'] = {'1': 2}
        self.assertTrue(check_boot_level_contract(plan, PROFILE.spec)['passed'])
        for key, value in [('scale_mode', 'invalid'), ('rns_moduli', []), ('boot_scale_log2', 40)]:
            malformed = deepcopy(plan)
            malformed['levels'][key] = value
            with self.assertRaisesRegex(GpuPreflightError, 'S0-BOOT-LEVEL-CONTRACT'):
                check_boot_level_contract(malformed, PROFILE.spec)
        with self.assertRaisesRegex(GpuPreflightError, 'S0-BOOT-LEVEL-CONTRACT'):
            check_boot_level_contract(dict(plan, boot_atten_k={'1': 17}), PROFILE.spec)

    def test_t10_legacy_defaults_are_unchanged(self):
        expected = dict(input_level=22, boot_in_level=4, boot_out_level=22, mul_levels=3,
                        mul_cp_levels=1, boot_align_drop=1)
        self.assertEqual(levels(LEGACY), expected)
        self.assertEqual(PROFILES[LEGACY], dict(expected, boot_normalization_levels=0,
                                               limits=dict(const_bytes=4*2**30, rot_keys=None),
                                               boot_input_bound=None, boot_abs_error=None))
        self.assertEqual(PoseidonGpuProfile().name, LEGACY)
        self.assertIsNone(_Emitter(PoseidonGpuProfile().spec, 8192, 3).scale_model)
        self.assertIsNone(_Emitter(PROFILE.spec, 8192, 3, scale_mode='waterline').scale_model)
