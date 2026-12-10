"""Capture and rebind compiled S2C plans for layers with identical structure."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .poseidon_gpu_boot import audit_runtime_plan_only, boot_locations
from .poseidon_gpu_scale import capture_s2c_template


def _read(path):
    return json.loads(path.read_text())


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def record_package_graph(package_dir, weights_path) -> tuple[object, list[int], dict, dict, dict, tuple[int, ...]]:
    """Record one trusted export and restore any previously loaded package."""
    package = Path(package_dir).resolve()
    config_dir = package/'config'
    config = _read(config_dir/'model.json')
    plan = _read(config_dir/'refresh_plan.json')
    spec = _read(config_dir/'operator-spec.json')
    moduli_file = config_dir/'moduli.json'
    moduli = tuple(_read(moduli_file)['q_primes'] if moduli_file.is_file() else spec['context']['rns_moduli'])
    name = config['name']

    def belongs(key):
        return key == name or key.startswith(name + '.')

    previous = {key: sys.modules.pop(key) for key in tuple(sys.modules) if belongs(key)}
    path_entry = str(package)
    sys.path.insert(0, path_entry)
    try:
        runtime = importlib.import_module(name + '.runtime')
        manager = importlib.import_module(name + '.core.manage')
        weights = importlib.import_module(name + '.weights').load(weights_path)
        recorded = manager.RecordingBackend(config['slots'])
        boot_nodes = []
        runtime.invoke(recorded, weights, on_planned_boot=boot_nodes.append)
    finally:
        sys.path.remove(path_entry)
        for key in tuple(sys.modules):
            if belongs(key):
                del sys.modules[key]
        sys.modules.update(previous)
    return recorded, boot_nodes, plan, spec, config, moduli


def capture_package_template(package_dir, weights_path, *, rotation_policy='direct', rotation_min_uses=4,
                             s2c_lazy_rescale=True, s2c_alap_levels=True, s2c_lazy_mulcc='off') -> dict:
    """Capture the same instruction and Boot contracts as the disk trace."""
    started = perf_counter()
    recorded, nodes, plan, spec, config, moduli = record_package_graph(package_dir, weights_path)
    locations, earth_boots = boot_locations(recorded, nodes, plan, include_consumers=True)
    atten_k = {int(site): int(k) for site, k in plan.get('boot_atten_k', {}).items()}
    atten_factors = {int(site): int(m) for site, m in plan.get('boot_atten_factors', {}).items()}
    xavg = {int(site): int(p) for site, p in plan.get('boot_xavg_p', {}).items()}
    input_levels, scale_aligned, rotation, lazy, alap = {}, {}, {}, {}, {}
    captured = capture_s2c_template(
        recorded, spec, name=config['name'], locations=locations, multiply_levels=plan['levels']['mul_levels'],
        scale_mode=plan['levels']['scale_mode'], rns_moduli=moduli, boot_atten_k=atten_k,
        boot_atten_factors=atten_factors, boot_xavg_p=xavg, rotation_policy=rotation_policy,
        rotation_min_uses=rotation_min_uses, s2c_lazy_rescale=s2c_lazy_rescale, s2c_alap_levels=s2c_alap_levels,
        boot_input_levels=input_levels, boot_scale_aligned=scale_aligned, rotation_summary=rotation,
        s2c_lazy_rescale_summary=lazy, s2c_alap_summary=alap, s2c_lazy_mulcc=s2c_lazy_mulcc)
    replay = plan['replay']
    for row, (nid, level) in zip(earth_boots, input_levels.items(), strict=True):
        site = row['agent_node']
        if (replay['boot_input_levels'][str(site)] != level
                or replay['boot_input_scales'][str(site)] != spec['context']['default_scale_log2']):
            raise ValueError(f'S2C emission differs from the independent Boot replay at {site}')
        row['emitter_input_level'] = level
        if nid in scale_aligned:
            row['boot_scale_align'] = True
        if k := atten_k.get(site):
            row['atten_k'] = k
        if site in atten_factors:
            row['atten_factor'] = atten_factors[site]
            row['atten_xavg'] = xavg.get(site, 1)
            if row['atten_xavg'] > 1:
                row['atten_block'] = config['slots'] // row['atten_xavg']
    return dict(captured, earth_boots=earth_boots, spec=spec, plan=plan, config=config,
                rotation_summary=rotation, alap_summary=alap, lazy_summary=lazy,
                capture_wall_s=perf_counter()-started)


def rebind_compiled_template(template_plan_path, template_signature, target_package_dir, target_weights_path,
                             output_dir, *, bundle_id=None, rotation_policy='direct', rotation_min_uses=4,
                             s2c_lazy_rescale=True, s2c_alap_levels=True, s2c_lazy_mulcc='off', audit=True) -> dict:
    """Publish the original RuntimePlan structure with a freshly packed plaintext bundle."""
    started = perf_counter()
    template_path, output = Path(template_plan_path), Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    captured = capture_package_template(target_package_dir, target_weights_path, rotation_policy=rotation_policy,
                                        rotation_min_uses=rotation_min_uses, s2c_lazy_rescale=s2c_lazy_rescale,
                                        s2c_alap_levels=s2c_alap_levels, s2c_lazy_mulcc=s2c_lazy_mulcc)
    if captured['structure_signature'] != template_signature:
        raise ValueError('Target layer structure differs from compiled template')
    plan = deepcopy(_read(template_path))
    steps = [step for phase in ('initialization', 'execution') for step in plan[phase]
             if step.get('kind') == 'encode']
    if (len(steps) != captured['encode_count']
            or any(step.get('payload', {}).get('kind') != 'bundle' for step in steps)):
        raise ValueError('Compiled template must bind exactly one packed encode per emitted payload')

    stem = template_path.name.removesuffix('.runtime-plan.json')
    bundle_name = stem + '.bundle'
    packed_at = perf_counter()
    with TemporaryDirectory(prefix='.r21a-rebind-', dir=output.parent) as temporary:
        pending = Path(temporary)/output.name
        pending.mkdir()
        bundle = pending/bundle_name
        bundle.mkdir()
        blobs, seen, offset = [], set(), 0
        with (bundle/'data.bin').open('wb', buffering=8*2**20) as binary:
            for step, payload in zip(steps, captured['encode_payloads'], strict=True):
                raw = memoryview(payload).cast('B')
                content = 'sha256:' + hashlib.sha256(raw).hexdigest()
                if content not in seen:
                    binary.write(raw)
                    blobs.append(dict(content=content, offset=offset, byte_length=len(raw)))
                    offset += len(raw)
                    seen.add(content)
                step['payload']['content'] = content
        manifest = dict(bundle_format_version=2, bundle_id=bundle_id or f'{stem}-rebound-plaintexts',
                        version=1, pack_byte_length=offset, blobs=blobs)
        manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode('utf-8')
        (bundle/'manifest.json').write_bytes(manifest_bytes)
        plan['plaintext_bundle'] = dict(id=manifest['bundle_id'], version=1,
                                        manifest_sha256='sha256:' + hashlib.sha256(manifest_bytes).hexdigest())
        _write(pending/template_path.name, plan)
        _write(pending/'agent_boot_trace.json', captured['earth_boots'])
        audit_at = perf_counter()
        audit_s = 0.0
        if audit:
            report = audit_runtime_plan_only(
                plan, captured['spec'], captured['earth_boots'],
                native_scale_log2=captured['spec']['context']['default_scale_log2'], bundle=bundle)
            _write(pending/'runtime-plan-only-audit.json', report)
            audit_s = perf_counter()-audit_at
        pending.rename(output)
    return dict(plan_path=output/template_path.name, bundle_dir=output/bundle_name,
                structure_signature=captured['structure_signature'], encode_count=len(steps), unique_blobs=len(blobs),
                bundle_bytes=offset, boot_count=len(captured['earth_boots']), capture_s=captured['capture_wall_s'],
                bundle_write_s=audit_at-packed_at, audit_s=audit_s, rebind_and_audit_wall_s=perf_counter()-started)
