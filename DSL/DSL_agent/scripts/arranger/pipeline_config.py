"""Serializable settings for the six PT-Agent pipeline stages."""

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class IntakeConfig:
    mode: str = 'torch'


@dataclass(frozen=True)
class SynthesisConfig:
    mode: str = 'rule'
    llm_role: str = 'off'
    validator: str = 'hybrid'
    cost_engine: str = 'full_dag'


@dataclass(frozen=True)
class LoweringConfig:
    layout: str = 'auto'
    conv_algo: str = 'mpcb'


@dataclass(frozen=True)
class RefreshConfig:
    planner: str = 'agent_native'
    native_scale: bool = True
    boot_range_guard: bool = True
    boot_range_limit: float = 0.90
    boot_slot_mask: str = 'off'


@dataclass(frozen=True)
class EmitConfig:
    emitter: str = 'ckks_mlir_native'
    ir_encoding: str = 'text'


@dataclass(frozen=True)
class CompileRunConfig:
    compile_profile: str = 'debug_verify'
    plan_format: str = 'json'
    audit: str = 'full'
    elide_large_attrs: bool = False
    reserve_bytes: int | None = None
    rot_key_policy: str = 'binary'
    bundle_io: str = 'resident'
    security_gate: str = 'diagnostic'


_CHOICES = {
    'intake.mode': ('torch', 'onnx', 'hf', 'external_ptdsl'),
    'synthesis.mode': ('rule', 'fast_tune', 'off'),
    'synthesis.llm_role': ('off', 'macro_only', 'intake_and_macro'),
    'synthesis.validator': ('tensor', 'packed_mock', 'hybrid'),
    'synthesis.cost_engine': ('full_dag', 'incremental_summary'),
    'lowering.layout': ('auto', 'mux', 'token', 'multi_token'),
    'lowering.conv_algo': ('mpcb', 'bsgs', 'compact'),
    'refresh.planner': ('agent_native', 'agent_waterline', 'external_compiler'),
    'refresh.boot_slot_mask': ('off', 'fused_atten', 'standalone'),
    'emit.emitter': ('ckks_mlir_native', 'earth_mlir', 'hecate_py'),
    'emit.ir_encoding': ('text', 'bytecode_external_weights'),
    'compile_run.compile_profile': ('debug_verify', 'release'),
    'compile_run.plan_format': ('json', 'binary'),
    'compile_run.audit': ('full', 'runtime_plan_only', 'off'),
    'compile_run.rot_key_policy': ('binary', 'direct'),
    'compile_run.bundle_io': ('resident', 'local', 'stream'),
    'compile_run.security_gate': ('diagnostic', 'tc128_strict'),
}


@dataclass(frozen=True)
class PipelineConfig:
    intake: IntakeConfig = field(default_factory=IntakeConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    lowering: LoweringConfig = field(default_factory=LoweringConfig)
    refresh: RefreshConfig = field(default_factory=RefreshConfig)
    emit: EmitConfig = field(default_factory=EmitConfig)
    compile_run: CompileRunConfig = field(default_factory=CompileRunConfig)

    @classmethod
    def default(cls):
        return cls()

    def validate(self):
        for section in fields(self):
            values = getattr(self, section.name)
            if not isinstance(values, section.type):
                raise ValueError(f'{section.name} must be a {section.type.__name__}')
            for option in fields(values):
                name = f'{section.name}.{option.name}'
                value = getattr(values, option.name)
                if name in _CHOICES and value not in _CHOICES[name]:
                    raise ValueError(f'{name} must be one of {_CHOICES[name]}')
                if option.type is bool and type(value) is not bool:
                    raise ValueError(f'{name} must be a boolean')
        limit = self.refresh.boot_range_limit
        if type(limit) not in (float, int) or not 0.0 < limit <= 1.0 or not math.isfinite(limit):
            raise ValueError('refresh.boot_range_limit must be finite and in (0, 1]')
        reserve = self.compile_run.reserve_bytes
        if reserve is not None and (type(reserve) is not int or reserve <= 0):
            raise ValueError('compile_run.reserve_bytes must be a positive integer or null')
        refresh = self.refresh
        if refresh.planner == 'agent_native' and not refresh.native_scale:
            raise ValueError('agent_native requires native_scale=true')
        if refresh.planner == 'agent_waterline' and refresh.native_scale:
            raise ValueError('agent_waterline requires native_scale=false')
        if refresh.planner == 'external_compiler' and (
                refresh.boot_range_guard or self.emit.emitter == 'ckks_mlir_native'):
            raise ValueError('external_compiler requires an external emitter and boot_range_guard=false')
        if self.compile_run.plan_format == 'binary' and self.compile_run.audit != 'off':
            raise ValueError('binary RuntimePlan requires audit=off')

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('Expected a configuration object')
        sections = {section.name: section.type for section in fields(cls)}
        if data.keys() - sections.keys():
            raise ValueError(f'Unknown configuration sections {sorted(data.keys() - sections.keys())}')
        result = {}
        for name, values in data.items():
            if not isinstance(values, dict):
                raise ValueError(f'{name} must be an object')
            try:
                result[name] = sections[name](**values)
            except TypeError as exc:
                raise ValueError(f'Invalid options in {name}: {exc}') from exc
        config = cls(**result)
        config.validate()
        return config

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_json(cls, source):
        return cls.from_dict(json.loads(source.read_text() if isinstance(source, Path) else source))

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2) + '\n'

    def apply_overrides(self, pairs):
        data = self.to_dict()
        for path, value in pairs:
            section, dot, key = path.partition('.')
            if not dot or section not in data or key not in data[section]:
                raise ValueError(f'Unknown configuration option {path}')
            if path not in _CHOICES and isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError as exc:
                    raise ValueError(f'Invalid value for {path}: {value}') from exc
            data[section][key] = value
        return self.from_dict(data)

    def with_overrides(self, overrides: Iterable[str]):
        pairs = []
        for override in overrides:
            path, equals, value = override.partition('=')
            if not equals:
                raise ValueError(f'Expected section.field=value: {override}')
            pairs.append((path, value))
        return self.apply_overrides(pairs)
