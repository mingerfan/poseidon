"""R17a contract, compile option and independent audit acceptance tests."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import arranger.pipeline as pipeline
import arranger.pipeline_config as config_module
from arranger.dsl.parser import parse
from arranger.experiments.r17a_release_compile_eval import audit_terms, mode_a_fixture
from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import emit
from arranger.export.templates import compile_model
from arranger.manage.greedy import RecordingBackend
from arranger.pipeline import ModularPipeline
from arranger.pipeline_config import PipelineConfig
from arranger.tests.test_r15b_native_gpu_scale import mocked_compilation, square_source


class ModularPipelineTests(unittest.TestCase):
    def test_t1_config_round_trip_and_validation(self):
        default = PipelineConfig.default()
        default.validate()
        self.assertEqual(PipelineConfig.from_json(default.to_json()), default)
        changed = default.with_overrides(['compile_run.compile_profile=release',
                                          'compile_run.reserve_bytes=4096', 'refresh.boot_range_limit=0.75'])
        self.assertEqual(changed.compile_run.reserve_bytes, 4096)
        self.assertEqual(changed.refresh.boot_range_limit, .75)
        self.assertEqual(changed.compile_run.compile_profile, 'release')
        for settings in (['refresh.planner=external_compiler', 'refresh.boot_range_guard=false'],
                         ['compile_run.plan_format=binary'], ['refresh.native_scale=false'],
                         ['refresh.boot_range_limit=1.01'], ['compile_run.reserve_bytes=true'],
                         ['refresh.boot_range_guard="false"'], ['intake.mode=invalid']):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                default.with_overrides(settings)

    def test_t2_mode_a_with_plain_model(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertEqual(mode_a_fixture(output), ['intake', 'synthesis'])
            bundle = output/'synthesis'
            for name in ('program.ptdsl', 'approximations.json', 'calibration_summary.json', 'stage-contract.json'):
                self.assertTrue((bundle/name).is_file())
            self.assertEqual(parse((bundle/'program.ptdsl').read_text()).name, 'SmallClassifier')
            execution = json.loads((output/'pipeline-provenance.json').read_text())
            self.assertEqual([stage['stage'] for stage in execution['stages']], ['intake','synthesis'])
            self.assertFalse(any((output/stage).exists() for stage in ('refresh','emit','compile')))

    def test_t3_mode_b_and_range_ablation(self):
        source = square_source(29)
        calibration = {'x': np.ones((1, 2, 4))}
        base = PipelineConfig.default()
        options = (['refresh.planner=agent_waterline', 'refresh.native_scale=false'], [],
                   ['refresh.boot_range_guard=false'])
        with TemporaryDirectory() as directory:
            plans = []
            for i, changes in enumerate(options):
                output = Path(directory)/str(i)
                result = ModularPipeline(base.with_overrides(changes)).run(
                    output_dir=output, start_from='refresh', stop_after='refresh',
                    inputs={'program_text': source, 'approximations': pipeline._approximation_table(parse(source))},
                    calibration_inputs=calibration)
                self.assertEqual(list(result), ['refresh'])
                plans.append(result['refresh'].refresh_plan)
            self.assertLess(plans[1]['boots'], plans[0]['boots'])
            self.assertTrue(plans[1]['boot_atten_k'])
            self.assertEqual(plans[2]['boot_atten_k'], {})

    def test_t4_external_compiler_exports_source(self):
        config = PipelineConfig.default().with_overrides(
            ['intake.mode=external_ptdsl','synthesis.mode=off','refresh.planner=external_compiler',
             'refresh.boot_range_guard=false','emit.emitter=hecate_py'])
        source = '''@fhe.program(slots=8192)
def external_probe(x: Cipher[1,4]):
    p = pack(x, layout="flat")
    y = act(p, fn="square", method="exact")
    return y
'''
        with TemporaryDirectory() as directory:
            result = ModularPipeline(config).run(output_dir=directory, stop_after='emit',
                inputs={'program_text':source, 'approximations':pipeline._approximation_table(parse(source))})
            self.assertIsNone(result['refresh'].refresh_plan)
            self.assertIsNone(result['refresh'].boots)
            package = result['emit'].package_dir
            self.assertTrue((package/'external_probe/model.py').is_file())
            self.assertFalse((package/'config/refresh_plan.json').exists())
            self.assertEqual(parse((package/'program.ptdsl').read_text()).header.refresh, 'compiler')
            root = Path(directory)
            config_path = root/'config.json'
            config_path.write_text(config.to_json())
            cut_in = root/'emit-only'
            subprocess.run([sys.executable, '-B', '-m', 'arranger.pipeline', '--config', str(config_path),
                            '--start-from', 'emit', '--stop-after', 'emit', '--output', str(cut_in),
                            '--contract', str(root/'refresh/contract.json')], check=True)
            self.assertTrue((cut_in/'emit/contract.json').is_file())

    def test_t5_compile_templates(self):
        profile = PoseidonGpuProfile()
        baseline = profile.compile_template()
        self.assertEqual(baseline, profile.compile_template(compile_profile='debug_verify', plan_format='json'))
        self.assertEqual(baseline[:4], ['{hecate_opt}','{input}','--ckks-to-runtime-plan',
                                       '--ckks-config={package}/config/compiler-config.json'])
        self.assertIn('--mlir-disable-threading', baseline)
        self.assertIn('--verify-each', baseline)
        self.assertIn('--mlir-print-debuginfo', baseline)
        release = profile.compile_template(compile_profile='release')
        self.assertEqual(release, [flag for flag in baseline if flag not in ('--mlir-disable-threading','--verify-each')])
        variant = profile.compile_template(compile_profile='release', plan_format='binary', reserve_bytes=4096,
                                           elide_large_attrs=True, omit_debuginfo=True)
        for flag in ('--runtime-plan-format=binary','--runtime-plan-reserve-bytes=4096',
                     '--mlir-elide-elementsattrs-if-larger=16', '{output_dir}/lowered.mlir'):
            self.assertIn(flag, variant)
        self.assertNotIn('--mlir-print-debuginfo', variant)
        with self.assertRaises(ValueError):
            profile.compile_template(reserve_bytes=0)

    def test_t6_compile_script_on_frozen_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config').mkdir()
            (root/'config/compile_argv.json').write_text(json.dumps(PoseidonGpuProfile().compile_template()))
            script = root/'compile_model.py'
            shutil.copyfile(compile_model.__file__, script)
            command = [sys.executable,'-B',str(script),'--hecate-opt','hecate-opt',
                       '--input','input.mlir.gz','--output-dir',str(root/'compiled'),'--dry-run']
            release = json.loads(subprocess.check_output(command+['--compile-profile','release','--reserve-bytes','4096'],
                                                        text=True))
            self.assertNotIn('--verify-each', release)
            self.assertIn('--runtime-plan-reserve-bytes=4096', release)
            binary = json.loads(subprocess.check_output(command+['--plan-format','binary','--audit','off'], text=True))
            self.assertIn('--runtime-plan-format=binary', binary)
            failure = subprocess.run(command+['--plan-format','binary','--audit','full'], capture_output=True, text=True)
            self.assertEqual(failure.returncode, 2)
            self.assertIn('requires --audit off', failure.stderr)
            self.assertFalse((root/'compiled').exists())

    def test_t7_independent_boot_contract_and_tampering(self):
        profile = PoseidonGpuProfile('native')
        graph = RecordingBackend(8192)
        x = graph.input(0)
        a, b = x*.5, x*.75
        u, v = a.bootstrap(), b.bootstrap()
        graph.output([u+v])
        locations = {a.nid:'poseidon_agent_value_11', b.nid:'poseidon_agent_value_12',
                     u.nid:'poseidon_agent_boot_11', v.nid:'poseidon_agent_boot_12'}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'raw.mlir.gz'
            levels = {}
            emit(graph, path, profile.spec, name='probe', multiply_levels=3, locations=locations,
                 scale_mode='native', boot_atten_k={12:3}, boot_input_levels=levels)
            trace = [dict(agent_node=node, earth_input=f'%v{source.nid}', emitter_input_level=level, atten_k=k)
                     for (node, source, k), level in zip(((11,a,0),(12,b,3)), levels.values(), strict=True)]
            with gzip.open(path, 'rt') as text:
                lowered, plan, _ = mocked_compilation(root, text.read(), trace)
            for i, step in enumerate(plan['execution']):
                step['ordinal'] = 20-i
            for line in lowered.read_text().splitlines():
                match = re.match(r'^\s*%c(\d+) = "ckks.addcc"\(%c(\d+), %c(\d+)\)', line)
                if match:
                    output, first, second = (int(g)+1 for g in match.groups())
                    plan['execution'].append(dict(kind='compute', op='add_cc', output=output, inputs=[first,second]))
            full = audit_plan(lowered, plan, profile.spec, trace)
            independent = audit_runtime_plan_only(plan, profile.spec, trace, native_scale_log2=40.0)
            self.assertEqual(audit_terms(full), audit_terms(independent['boots']))
            self.assertEqual([row['atten_k'] for row in independent['boots']], [3,0])
            self.assertEqual([row['ordinal'] for row in independent['boots']], [19,20])
            for case in ('level','scale','chain','census'):
                with self.subTest(case=case), self.assertRaises(ValueError):
                    alternative, earth = deepcopy(plan), deepcopy(trace)
                    source = next(row for row in alternative['values'] if row['id']==alternative['execution'][0]['inputs'][0])
                    if case == 'level':
                        source['level'] = 3
                    elif case == 'scale':
                        source['scale_log2'] = 39.0
                    elif case == 'chain':
                        target = next(row for row in alternative['execution'] if row['op']=='add_cc' and
                                      row['inputs'][0]==row['inputs'][1])
                        target['inputs'][1] = -1
                    else:
                        earth[0]['emitter_input_level'] -= 1
                    audit_runtime_plan_only(alternative, profile.spec, earth, native_scale_log2=40.0)

    def test_t8_model_neutral_and_unimplemented_cost_engine(self):
        for module in (pipeline,config_module):
            self.assertIsNone(re.search(r'resnet|\bbert\b|qwen2', Path(module.__file__).read_text(), re.I))
        config = PipelineConfig.default().with_overrides(['synthesis.cost_engine=incremental_summary'])
        with TemporaryDirectory() as directory:
            plans = [ModularPipeline(cfg).run(output_dir=Path(directory)/mode, start_from='refresh',
                     stop_after='refresh', inputs={'program_text':square_source(1)})['refresh'].refresh_plan
                     for mode, cfg in [('full', PipelineConfig.default()), ('incremental', config)]]
            for name in ('boots', 'cuts', 'boot_atten_k'):
                self.assertEqual(plans[0].get(name), plans[1].get(name))
