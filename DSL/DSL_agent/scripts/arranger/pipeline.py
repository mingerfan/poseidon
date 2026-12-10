"""Compose PT-Agent stages and exchange their contracts with external compilers."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .pipeline_config import PipelineConfig


STAGES = ('intake', 'synthesis', 'lowering', 'refresh', 'emit', 'compile')


@dataclass(frozen=True)
class IntakeContract:
    model_name: str
    source_kind: str
    program_text: str | None
    weights_path: Path | None
    approximations_path: Path | None
    calibration_summary: dict | None
    metadata: dict


@dataclass(frozen=True)
class SynthesisContract:
    model_name: str
    program_text: str
    approximations: dict
    calibration_summary: dict | None
    provenance: dict


@dataclass(frozen=True)
class LoweringContract:
    program_text: str
    approximations: dict
    slots: int
    profile_name: str
    op_counts: dict
    node_count: int
    stage_count: int


@dataclass(frozen=True)
class RefreshContract:
    planner: str
    profile_name: str
    boots: int | None
    cuts: int | None
    native_scale: bool
    boot_range_guard: bool
    refresh_plan: dict | None


@dataclass(frozen=True)
class EmitContract:
    emitter: str
    package_dir: Path | None
    trace_dir: Path | None
    trace_mlir: Path | None
    boot_trace_json: Path | None


@dataclass(frozen=True)
class CompileContract:
    compile_profile: str
    plan_format: str
    audit_mode: str
    output_dir: Path
    runtime_plan_path: Path | None
    bundle_path: Path | None
    audit_path: Path | None
    compile_seconds: float
    audit_seconds: float


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def _read_json(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value


def _weights(value):
    if isinstance(value, (str, Path)):
        import numpy as np
        with np.load(value, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    return {} if value is None else value


def _program_source(inputs):
    from .dsl.parser import parse
    source = inputs.get('program_text')
    if source is None:
        source = Path(inputs['program']).read_text()
    return parse(source), source


def _profile(config):
    from .cost import POSEIDON_GPU_NATIVE_PROFILE, POSEIDON_GPU_PROFILE
    return {'agent_native': POSEIDON_GPU_NATIVE_PROFILE, 'agent_waterline': POSEIDON_GPU_PROFILE,
            'external_compiler': 'qwen48'}[config.refresh.planner]


def _approximation_table(program):
    from .export.transformer_package import entry, points
    result = points(program)
    for op in program.ops:
        if op.kind in ('act', 'maxpool'):
            result[op.outputs[0]] = entry(dict(fn='relu', **{k: v for k, v in op.attrs.items() if k != 'fn'})
                                          if op.kind == 'maxpool' else op.attrs, op)
    return result


def write_synthesis_bundle(contract, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'program.ptdsl').write_text(contract.program_text)
    _json(output_dir/'approximations.json', contract.approximations)
    _json(output_dir/'calibration_summary.json', contract.calibration_summary)
    _json(output_dir/'stage-contract.json', dict(
        model_name=contract.model_name, program='program.ptdsl', approximations='approximations.json',
        calibration_summary='calibration_summary.json', provenance=contract.provenance))


class C1IntakeComponent:
    def run(self, config, inputs, output, calibration):
        mode = config.intake.mode
        weights_path = inputs.get('weights')
        if mode == 'external_ptdsl':
            program, text = _program_source(inputs)
            return IntakeContract(program.name, mode, text, weights_path, inputs.get('approximations'),
                                  inputs.get('calibration_summary'), {})
        from .analyzer import calibrate
        from .data.samples import read
        from .intake.probe import import_model, import_torch
        from .models.info import source_kind

        original, samples = inputs['model'], inputs['samples']
        if isinstance(samples, (str, Path)):
            samples = read(samples)
        if not isinstance(original, (str, Path)) and mode == 'torch':
            imported = import_torch(original, samples, name=type(original).__name__,
                                    source=type(original).__name__, split=inputs.get('split'))
        else:
            if source_kind(original) != mode or (mode == 'hf' and not Path(original).is_dir()):
                raise ValueError('Intake source differs from the configured local model type')
            imported = import_model(original, samples)
        graph = imported.info.graph
        graph_path = output/'graph'
        graph.save(graph_path)
        if calibration is None:
            calibration, _ = imported.samples.get('calibration')
        summary = calibrate(graph, calibration)
        return IntakeContract(graph.name, mode, None, graph_path/'weights.npz', None, summary,
                              {'graph_path': str(graph_path)})


class C2SynthesisComponent:
    def run(self, config, contract, output, *, tuning_model_dir=None):
        from .dsl.parser import parse
        from .intake.graph import Graph
        from .planners.rule import plan

        if config.synthesis.mode == 'off':
            if contract.program_text is None:
                raise ValueError('Synthesis off requires an external PT-DSL program')
            text = contract.program_text
        else:
            graph = Graph.load(contract.metadata['graph_path'])
            text = plan(graph, contract.calibration_summary)
            if config.synthesis.mode == 'fast_tune':
                from .experiments.fast_tune_saved import run
                from .search_budget import SearchBudget
                if tuning_model_dir is None:
                    raise ValueError('Fast tuning requires a prepared internal model directory')
                output.mkdir(parents=True, exist_ok=True)
                source = output/'rule.ptdsl'
                source.write_text(text)
                budget = SearchBudget(schedule='r14m2', artifacts=output,
                                      packed_validation=config.synthesis.validator != 'tensor')
                args = argparse.Namespace(session=None, program=source, model_dir=Path(tuning_model_dir),
                                          prompt_version=None, tune_rule=None, profile='qwen48',
                                          engine_profile='mock' if config.synthesis.validator == 'packed_mock' else 'tensor')
                result = run(args, budget)
                finalist = output/'model-candidate.json'
                if not finalist.is_file():
                    raise ValueError(f'Fast tuning did not verify a candidate: {result.get("status")}')
                text = _read_json(finalist)['source']
        table = _read_json(contract.approximations_path)
        if table is None:
            table = _approximation_table(parse(text))
        result = SynthesisContract(contract.model_name, text, table, contract.calibration_summary,
                                   {'source_kind': contract.source_kind, 'mode': config.synthesis.mode})
        write_synthesis_bundle(result, output)
        return result


def _prepare_program(config, source):
    from .dsl.parser import parse
    from .dsl.printer import print_program
    from .export.gpu import PoseidonGpuProfile, _gpu_program

    program = parse(source)
    if config.refresh.planner == 'external_compiler':
        if program.header.refresh != 'compiler':
            program = replace(program, header=replace(program.header, refresh='compiler', placement='depth-dp',
                                                      l_max=None, boot_out_level=None))
            source = print_program(program)
        return source, parse(source)
    profile = PoseidonGpuProfile('native' if config.refresh.native_scale else 'waterline')
    if program.header.refresh != 'agent' or program.header.placement != 'program-plan':
        program = replace(program, header=replace(program.header, refresh='agent', placement='program-plan',
                                                  l_max=5, boot_out_level=5))
        source = print_program(program)
    return _gpu_program(source, profile)


class C3LoweringComponent:
    def run(self, config, contract, weights):
        from .dsl.parser import parse
        from .dsl.printer import print_program
        from .export.gpu import _with_multi_token_packs
        from .lower import lower
        from .plan import record_dag
        from .transformer_lower import uses_transformer

        program = parse(contract.program_text)
        overrides = {}
        if config.lowering.layout == 'multi_token':
            program = _with_multi_token_packs(program)
        elif config.lowering.layout != 'auto':
            overrides['pack'] = {'layout': config.lowering.layout}
        if config.lowering.conv_algo != 'mpcb':
            overrides['conv2d'] = {'algo': config.lowering.conv_algo}
        if overrides:
            program = replace(program, ops=tuple(replace(op, attrs=dict(op.attrs, **overrides[op.kind]))
                                                   if op.kind in overrides else op for op in program.ops))
        source = print_program(program) if overrides or config.lowering.layout == 'multi_token' else contract.program_text
        text, program = _prepare_program(config, source)
        graph, recorder, _ = record_dag(
            lambda active: lower(program, weights, active, frozen_approximations=contract.approximations),
            program.header.slots, frontend_normalize=uses_transformer(program), profile=_profile(config))
        return LoweringContract(text, contract.approximations, program.header.slots, _profile(config),
                                dict(Counter(graph.kind)), len(graph.kind),
                                len(set(recorder.node_stage)))


class C4RefreshComponent:
    def run(self, config, contract, weights, calibration_inputs, *, cost_engine=None):
        from .dsl.parser import parse
        from .plan import plan_program

        refresh = config.refresh
        profile = contract.profile_name
        if refresh.planner == 'external_compiler':
            return RefreshContract(refresh.planner, profile, None, None, refresh.native_scale, False, None)
        calibration = calibration_inputs if refresh.native_scale and refresh.boot_range_guard else None
        program = parse(contract.program_text)
        cap = refresh.boot_range_limit if refresh.native_scale and refresh.boot_range_guard else None
        if config.synthesis.cost_engine == 'incremental_summary':
            if cost_engine is None:
                from .incremental_cost import IncrementalCostEngine

                cost_engine = IncrementalCostEngine()
            plan, graph, placement, stats = cost_engine.evaluate_program(
                program, weights, profile=profile, frozen_approximations=contract.approximations,
                calibration_inputs=calibration, boot_range_cap=cap)
            plan['incremental_cost'] = asdict(stats)
        else:
            plan, graph, placement = plan_program(program, weights, profile=profile,
                                                  frozen_approximations=contract.approximations,
                                                  calibration_inputs=calibration, boot_range_cap=cap)
        if refresh.boot_slot_mask == 'fused_atten':
            if not refresh.native_scale:
                raise ValueError('Fused attenuation requires native refresh')
            from .stage_plan import model_for, select_feasible_fused_mask_sites
            sites = select_feasible_fused_mask_sites(
                graph, placement.refreshed_uses, model_for(profile, boot_range_cap=cap), plan['boot_atten_k'])
            plan['fused_atten_mask_sites'] = sorted(sites)
        return RefreshContract(refresh.planner, profile, plan['boots'], len(plan['cuts']),
                               refresh.native_scale, refresh.boot_range_guard, plan)


def _trace(package, weights_path, directory, *, bytecode=False, mask=False, rotation_policy='direct',
           fused_sites=None):
    command = [sys.executable, str(package/'trace_model.py'), '--weights', str(weights_path),
               '--output-dir', str(directory)]
    if bytecode:
        command.append('--bytecode')
    if mask:
        command.append('--boot-slot-mask')
    if rotation_policy != 'direct':
        command.extend(('--rotation-policy', rotation_policy))
    if fused_sites is not None:
        command.extend(('--fused-atten-mask-sites', str(fused_sites)))
    subprocess.run(command, check=True, stdout=sys.stderr)
    return directory / _read_json(directory/'signature.json')['mlir']


class C5EmitComponent:
    def run(self, config, contract, output, *, program_text, approximations, weights, calibration):
        from .dsl.parser import parse
        from .export.gpu import PoseidonGpuProfile
        from .export.package import export_package

        emit = config.emit
        gpu = emit.emitter == 'ckks_mlir_native'
        bytecode = emit.ir_encoding == 'bytecode_external_weights'
        trace = output/'trace'
        profile = PoseidonGpuProfile('native' if config.refresh.native_scale else 'waterline') if gpu else None
        program = parse(program_text)
        package = export_package(program_text, program, weights, output,
                                 gpu_profile=profile, frozen_approximations=approximations,
                                 calibration_inputs=calibration if gpu and contract.native_scale and contract.boot_range_guard else None,
                                 boot_range_cap=(config.refresh.boot_range_limit if
                                                 gpu and contract.native_scale and contract.boot_range_guard else None))
        weights_path = output/'weights'/f'{program.name}.npz'
        plan_path = package/'config/refresh_plan.json'
        if gpu and contract.refresh_plan is not None:
            exported = _read_json(plan_path)
            chosen = contract.refresh_plan
            if any(json.loads(json.dumps(chosen.get(key))) != exported.get(key)
                   for key in ('cuts', 'substitutions', 'outputs', 'boot_atten_k')):
                from .plan import _Package, verify
                with _Package(package) as loaded:
                    bound = loaded.weights_module.load(weights_path)
                    replay = verify(lambda active: loaded.runtime.invoke(active.inner, bound, active=active),
                                    program.header.slots, chosen, profile=profile.name)
                _json(plan_path, dict(chosen, replay=replay))
        if emit.emitter == 'hecate_py':
            return EmitContract(emit.emitter, package, None, None, None)
        if gpu and bytecode:
            raise ValueError('Native GPU trace requires CKKS text with Agent Boot tags')
        fused_sites = None
        if config.refresh.boot_slot_mask == 'fused_atten':
            if not gpu or contract.refresh_plan is None:
                raise ValueError('Fused attenuation requires an Agent-planned native GPU trace')
            fused_sites = output/'fused-mask-sites.json'
            _json(fused_sites, {'sites': contract.refresh_plan['fused_atten_mask_sites']})
        if emit.emitter == 'earth_mlir' and not bytecode:
            import importlib
            from .plan import _Package

            trace.mkdir()
            with _Package(package) as loaded:
                manager = importlib.import_module(program.name + '.core.manage')
                bound = loaded.weights_module.load(weights_path)
                recorded = manager.RecordingBackend(program.header.slots)
                loaded.runtime.invoke(recorded, bound)
                specs = _read_json(package/'config/management.json')
                path = manager.emit_raw(recorded, trace/'raw.earth.mlir', specs['profile'], name=program.name)
            return EmitContract(emit.emitter, package, trace, Path(path), None)
        path = _trace(package, weights_path, trace, bytecode=bytecode,
                      mask=config.refresh.boot_slot_mask == 'standalone', fused_sites=fused_sites,
                      rotation_policy='naf_pow2' if gpu and config.compile_run.rot_key_policy == 'binary' else 'direct')
        boot_trace = trace/'agent_boot_trace.json' if gpu else None
        return EmitContract(emit.emitter, package, trace, path, boot_trace)


class C6CompileComponent:
    def run(self, config, contract, output, hecate_opt):
        from .export.templates.compile_model import package_argv, run_compilation

        if hecate_opt is None or contract.package_dir is None:
            raise ValueError('Compilation requires an exported package and --hecate-opt')
        package = Path(contract.package_dir)
        trace = contract.trace_mlir
        if trace is None:
            name = _read_json(package/'config/model.json')['name']
            trace = _trace(package, package.parent/'weights'/f'{name}.npz', output.parent/'compile-trace',
                           bytecode=config.emit.ir_encoding == 'bytecode_external_weights')
        opts = config.compile_run
        argv = package_argv(package, Path(hecate_opt), Path(trace), output, compile_profile=opts.compile_profile,
                            plan_format=opts.plan_format, reserve_bytes=opts.reserve_bytes,
                            elide_large_attrs=opts.elide_large_attrs, omit_debuginfo=opts.audit != 'full')
        sys.path.insert(0, str(package))
        try:
            code, compile_s, audit_s = run_compilation(package, Path(trace), output, argv, audit=opts.audit)
        finally:
            sys.path.pop(0)
        if code:
            raise subprocess.CalledProcessError(code, argv)
        audit = output/'agent_boot_audit.json'
        return CompileContract(opts.compile_profile, opts.plan_format, opts.audit, output,
                               next(output.glob('*.runtime-plan.*'), None), next(output.glob('*.bundle'), None),
                               audit if audit.is_file() else None, compile_s, audit_s)


class ModularPipeline:
    def __init__(self, config: PipelineConfig, *, cost_engine=None):
        config.validate()
        self.config = config
        self.cost_engine = cost_engine

    def run(self, *, output_dir, start_from='intake', stop_after='compile', inputs=None,
            weights=None, calibration_inputs=None, hecate_opt=None):
        start, stop = STAGES.index(start_from), STAGES.index(stop_after)
        if start > stop:
            raise ValueError('start_from must precede or equal stop_after')
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        config = self.config
        data = {} if inputs is None else dict(inputs)
        if weights is not None:
            data['weights'] = weights
        weights = data.get('weights')
        contract = data.get('contract')
        lowered = data.get('lowering_contract')
        refresh_dir = None
        if isinstance(contract, IntakeContract) and weights is None:
            weights = contract.weights_path
        if start_from == 'refresh' and isinstance(contract, LoweringContract):
            lowered, contract = contract, None
        if start_from in ('refresh', 'emit'):
            weights = _weights(weights)
        contracts, records = {}, []
        for stage in STAGES[start:stop+1]:
            destination = output/stage
            clock = perf_counter()
            if stage == 'intake':
                contract = C1IntakeComponent().run(config, data, destination, calibration_inputs)
                if weights is None:
                    weights = contract.weights_path
            elif stage == 'synthesis':
                if contract is None:
                    program, source = _program_source(data)
                    contract = IntakeContract(program.name, 'external_ptdsl', source, weights,
                                              data.get('approximations'), data.get('calibration_summary'), {})
                contract = C2SynthesisComponent().run(config, contract, destination,
                                                       tuning_model_dir=data.get('tuning_model_dir'))
            elif stage == 'lowering':
                if contract is None:
                    program, source = _program_source(data)
                    contract = SynthesisContract(program.name, source, _read_json(data.get('approximations')) or {},
                                                 data.get('calibration_summary'), {})
                weights = _weights(weights)
                lowered = contract = C3LoweringComponent().run(config, contract, weights)
            elif stage == 'refresh':
                if lowered is None:
                    _, source = _program_source(data)
                    text, program = _prepare_program(config, source)
                    lowered = LoweringContract(text, _read_json(data.get('approximations')) or {},
                                               program.header.slots, _profile(config), {}, 0, 0)
                if self.cost_engine is None and config.synthesis.cost_engine == 'incremental_summary':
                    from .incremental_cost import IncrementalCostEngine

                    self.cost_engine = IncrementalCostEngine()
                contract = C4RefreshComponent().run(config, lowered, weights, calibration_inputs,
                                                    cost_engine=self.cost_engine)
                destination.mkdir(parents=True, exist_ok=True)
                (destination/'program.ptdsl').write_text(lowered.program_text)
                _json(destination/'approximations.json', lowered.approximations)
                refresh_dir = destination
            elif stage == 'emit':
                if not isinstance(contract, RefreshContract):
                    raise ValueError('Emit cut-in requires a RefreshContract')
                if refresh_dir is None:
                    _, text = _program_source(data)
                    approximations = _read_json(data.get('approximations')) or {}
                else:
                    text = (refresh_dir/'program.ptdsl').read_text()
                    approximations = _read_json(refresh_dir/'approximations.json')
                contract = C5EmitComponent().run(config, contract, destination, program_text=text,
                                                approximations=approximations, weights=weights,
                                                calibration=calibration_inputs)
            else:
                if contract is None:
                    raise ValueError('Compile cut-in requires an EmitContract')
                contract = C6CompileComponent().run(config, contract, destination, hecate_opt)
            elapsed = perf_counter() - clock
            destination.mkdir(parents=True, exist_ok=True)
            contract_path = destination/'contract.json'
            _json(contract_path, asdict(contract))
            artifacts = {item.name: str(destination/item.name) for item in destination.iterdir()
                         if item != contract_path}
            artifacts.update({item.name: str(getattr(contract, item.name)) for item in fields(contract)
                              if isinstance(getattr(contract, item.name), Path)})
            records.append(dict(stage=stage, seconds=elapsed, contract=str(contract_path), artifacts=artifacts))
            contracts[stage] = contract
        _json(output/'pipeline-provenance.json', dict(config=config.to_dict(), start_from=start_from,
                                                     stop_after=stop_after, stages=records))
        return contracts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--set', action='append', default=[], dest='overrides')
    parser.add_argument('--start-from', choices=STAGES, default='intake')
    parser.add_argument('--stop-after', choices=STAGES, default='compile')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--program', type=Path)
    parser.add_argument('--approximations', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--hecate-opt', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--samples', type=Path)
    parser.add_argument('--calibration-inputs', type=Path)
    parser.add_argument('--contract', type=Path)
    args = parser.parse_args(argv)
    config = PipelineConfig.default() if args.config is None else PipelineConfig.from_json(args.config)
    config = config.with_overrides(args.overrides)
    data = {key: getattr(args, key) for key in ('program', 'approximations', 'model', 'samples') if getattr(args, key) is not None}
    if args.contract is not None:
        contract_type = (None, IntakeContract, SynthesisContract, LoweringContract,
                         RefreshContract, EmitContract)[STAGES.index(args.start_from)]
        if contract_type is None:
            parser.error('Intake has no preceding contract')
        data['contract'] = contract_type(**_read_json(args.contract))
        if args.start_from == 'emit':
            data.setdefault('program', args.contract.parent/'program.ptdsl')
            data.setdefault('approximations', args.contract.parent/'approximations.json')
    ModularPipeline(config).run(output_dir=args.output, start_from=args.start_from, stop_after=args.stop_after,
                                inputs=data, weights=args.weights, hecate_opt=args.hecate_opt,
                                calibration_inputs=_weights(args.calibration_inputs) if args.calibration_inputs else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
