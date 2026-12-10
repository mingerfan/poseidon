"""Export the package graph, or inspect its interface without a native import."""

import argparse
from functools import partial
import importlib
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent


def _gpu_physical_policy(recorded, spec, options):
    from poseidon_gpu_search import search

    if 'PT_AGENT_SEARCH_STARTED' not in os.environ:
        deadline = time.monotonic() + 30

        def checkpoint():
            if time.monotonic() >= deadline:
                raise TimeoutError('GPU physical search deadline reached')

        try:
            return search(recorded, spec, **options, checkpoint=checkpoint), None, None
        except TimeoutError:
            return None, None, 'exploration_deadline'

    from arranger.planners.search_selector import rank_actions
    from arranger.search_budget import SearchTimeout, budget_from_env, check_deadline

    budget = budget_from_env('gpu')
    client = None
    provider_budget = os.environ.get('PT_AGENT_SEARCH_LLM_BUDGET_PATH')
    if provider_budget and budget.llm_mode != 'rules':
        from arranger.llm import LLMClient
        call_limit = int(os.environ.get('PT_AGENT_SEARCH_LLM_CALL_LIMIT', '450'))
        client = LLMClient(Path(provider_budget), max_total_calls=call_limit, reasoning_effort='none', max_tokens=4096)
    with budget.scoped(deadline=budget.gpu_exploration):
        try:
            result = search(recorded, spec, **options, ranker=partial(rank_actions, client=client),
                            checkpoint=check_deadline)
        except SearchTimeout:
            return None, budget, 'exploration_deadline'
    return result, budget, None


def _gpu_output_slots(signature, slots):
    coordinates = []
    for entry in signature['outputs']:
        for block in entry['blocks']:
            layout = block['layout']
            if layout['kind'] != 'flat' or layout['n'] != slots:
                raise ValueError('GPU sensitivity requires flat exported output blocks')
            coordinates.extend((block['ciphertext'], i) for i in range(layout['size']))
    return coordinates


def _gpu_compiler_coalesces_rescales(argv):
    # The selected Native CKKS-to-RuntimePlan pipeline has coalescing on
    # unless its explicit compiler option disables the pass.
    disabled = ('--runtime-plan-coalesce-rescales=false', '--runtime-plan-coalesce-rescales=0')
    return '--ckks-to-runtime-plan' in argv and not any(argument.lower() in disabled for argument in argv)


def _bind_generic_mask(plan, baseline, evidence, slots):
    from poseidon_gpu_boot import normalize_real_mask_plan

    if plan.get('schema_version') != 3:
        raise ValueError('A generic Transformer mask requires schema_version=3')
    frozen = normalize_real_mask_plan(plan, slots, expected_boots=len(evidence))
    sources = {row['agent_node']: row for row in baseline}
    current = {row['agent_node']: row for row in evidence}
    if (len(sources) != len(baseline) or len(current) != len(evidence)
            or sources.keys() != current.keys() or not set(frozen['sites']) <= current.keys()):
        raise ValueError('The generic mask must use the exact frozen Boot census')
    required = ('earth_input', 'earth_consumers')
    for site, row in current.items():
        if any(field not in row or field not in sources[site] or row[field] != sources[site][field]
               for field in required):
            raise ValueError('The generic mask changed a Boot source or consumer')
    levels = {str(site): row['input_level'] if 'input_level' in row else row['emitter_input_level']
              for site, row in sources.items()}
    if frozen.get('baseline_input_levels', levels) != levels:
        raise ValueError('Generic mask baseline levels differ from the audited baseline')
    frozen['baseline_input_levels'] = levels
    frozen = normalize_real_mask_plan(frozen, slots, expected_boots=len(evidence))
    changes = frozen.get('physical_changes', {})
    if not isinstance(changes, dict) or not changes.keys() <= levels.keys():
        raise ValueError('Generic masks only allow explicit per-Boot physical changes')
    for group in frozen['mask_groups']:
        for site in group['sites']:
            current[site].update(slot_mask=True, mask_group_id=group['group_id'])
    return frozen, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bytecode", action="store_true")
    parser.add_argument("--mode", choices=("compiler", "managed"), default="compiler")
    parser.add_argument('--hecate-opt', type=Path)
    parser.add_argument('--boot-slot-mask', action='store_true',
                        help='Mask slots around each existing native Poseidon GPU Boot')
    parser.add_argument('--boot-slot-mask-per-site', action='store_true',
                        help='Use a different fixed balanced mask at each Agent Boot site')
    parser.add_argument('--fused-atten-mask-sites', type=Path)
    parser.add_argument('--fused-atten-mask-per-site', action='store_true')
    parser.add_argument('--rotation-policy', choices=('direct', 'naf_pow2', 'hybrid'), default='direct')
    parser.add_argument('--rotation-min-uses', type=int, default=4)
    parser.add_argument('--s2c-lazy-rescale', action='store_true', help='Accumulate same-level S2C plaintext products before rescaling')
    parser.add_argument('--s2c-lazy-mulcc', choices=('off', 'relin_rescale', 'rescale_only'), default='off')
    parser.add_argument('--s2c-alap-levels', action='store_true')
    parser.add_argument('--gpu-physical-search', action='store_true',
                        help='Estimate bounded Q and scale alternatives on the fixed Agent Boot plan')
    parser.add_argument('--gpu-sensitivity-fixture', type=Path,
                        help='One raw plaintext input sample for GPU candidate ranking (.npy or .npz)')
    parser.add_argument('--gpu-scale-region', choices=('observe-v2', 'v2'),
                        help='Mark the frozen ResNet20 v2 region or apply its joint scale plan')
    parser.add_argument('--boot-gain-candidate', choices=('none', 'a1_unmasked_b1', 'a2_unmasked_b2'),
                        default='none')
    parser.add_argument('--gain-baseline-plan', type=Path)
    parser.add_argument('--gain-baseline-audit', type=Path)
    parser.add_argument('--boot-input-peaks', type=Path)
    parser.add_argument('--boot-input-scale-plan', type=Path)
    parser.add_argument('--plan-real-candidate', type=Path,
                        help='Emit the shared mask and physical plan frozen by the CPU-2 gate')
    parser.add_argument('--plan-generic-mask', type=Path, help='Emit a frozen schema-v3 GPU mask')
    parser.add_argument('--real-mask-baseline-audit', type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config/model.json").read_text())
    signature = json.loads((ROOT/"interfaces/default.json").read_text())
    approximations = json.loads((ROOT/"config/approximations.json").read_text())
    if args.plan:
        signature["approximations"] = {name: {key: value for key, value in item.items()
                                            if key != "coefficients"} for name, item in approximations.items()}
        print(json.dumps(signature, indent=2))
        return
    if args.weights is None or args.output_dir is None:
        parser.error("--weights and --output-dir are required unless --plan")
    if args.output_dir.exists():
        parser.error("Use a new output directory; existing artifacts are preserved")
    gpu = (ROOT/'poseidon_gpu_boot.py').is_file()
    if args.s2c_lazy_rescale and (not gpu or config.get('scale_mode') not in ('s2c_v4', 's2c_ladder')):
        parser.error('--s2c-lazy-rescale requires an S2C GPU export')
    if args.s2c_alap_levels and (not gpu or config.get('scale_mode') not in ('s2c_v4', 's2c_q50p25')):
        parser.error('--s2c-alap-levels requires a fixed S40 S2C GPU export')
    if args.s2c_lazy_mulcc != 'off' and (not gpu or config.get('scale_mode') not in ('s2c_v4', 's2c_q50p25')):
        parser.error('--s2c-lazy-mulcc requires a fixed S40 S2C GPU export')
    if not gpu and (args.fused_atten_mask_sites or args.fused_atten_mask_per_site or args.rotation_policy != 'direct'):
        parser.error('Fused attenuation masks and NAF rotations require a Poseidon GPU export')
    if args.fused_atten_mask_per_site and not args.fused_atten_mask_sites:
        parser.error('Per-site fused masks require --fused-atten-mask-sites')
    fused_sites = ()
    if args.fused_atten_mask_sites:
        if any((args.boot_slot_mask, args.plan_real_candidate, args.plan_generic_mask,
                args.boot_input_scale_plan, args.boot_gain_candidate != 'none', args.gpu_physical_search,
                args.gpu_scale_region)):
            parser.error('Fused attenuation is exclusive with other GPU Boot wrappers and physical search')
        fused_sites = json.loads(args.fused_atten_mask_sites.read_text())
        if isinstance(fused_sites, dict):
            fused_sites = fused_sites.get('sites')
        if (not isinstance(fused_sites, list) or any(type(site) is not int or site < 0 for site in fused_sites)
                or len(set(fused_sites)) != len(fused_sites)):
            parser.error('Expected a JSON list of distinct nonnegative Agent Boot sites')
        fused_sites = frozenset(fused_sites)
    if args.boot_slot_mask and not gpu:
        parser.error('--boot-slot-mask requires a Poseidon GPU export')
    if args.boot_slot_mask_per_site and not args.boot_slot_mask:
        parser.error('--boot-slot-mask-per-site requires --boot-slot-mask')
    if args.gpu_physical_search and not gpu:
        parser.error('--gpu-physical-search requires a Poseidon GPU export')
    if args.gpu_sensitivity_fixture is not None and not args.gpu_physical_search:
        parser.error('--gpu-sensitivity-fixture requires --gpu-physical-search')
    if args.gpu_scale_region and (not gpu or config['name'] != 'resnet20' or args.gpu_physical_search):
        parser.error('--gpu-scale-region requires the frozen ResNet20 GPU export on its own')
    gain_requested = args.boot_gain_candidate != 'none'
    if args.plan_generic_mask and (not gpu or not args.real_mask_baseline_audit or any((
            args.plan_real_candidate, args.gpu_scale_region, args.boot_slot_mask,
            args.gpu_physical_search, args.boot_input_scale_plan, gain_requested))):
        parser.error('Generic masks require a GPU baseline audit and no other physical policy')
    if gain_requested and (args.gpu_scale_region != 'v2' or args.boot_slot_mask
                           or not all((args.gain_baseline_plan, args.gain_baseline_audit,
                                       args.boot_input_peaks)) or args.boot_input_scale_plan):
        parser.error('The unmasked gain candidate requires v2, its baseline plan and audit, and Mock peaks')
    if args.boot_input_scale_plan and (args.gpu_scale_region != 'v2' or args.boot_slot_mask):
        parser.error('The S45 input probe uses the unmasked v2 graph')
    if args.plan_real_candidate and (args.gpu_scale_region != 'v2' or args.boot_slot_mask
                                     or gain_requested or args.boot_input_scale_plan
                                     or not args.real_mask_baseline_audit):
        parser.error('A frozen real-error mask requires v2 and its unmasked baseline audit')
    if gpu and (args.mode != 'compiler' or args.bytecode):
        parser.error('Poseidon GPU tracing requires CKKS text with Agent Boot locations')
    if gpu:
        from poseidon_gpu_boot import boot_locations, normalize_real_mask_plan
        from poseidon_gpu_scale import PER_SITE_SLOT_MASK_POLICY, emit
        runtime = importlib.import_module(config['name']+'.runtime')
        manager = importlib.import_module(config['name']+'.core.manage')
        weights = importlib.import_module(config['name']+'.weights').load(args.weights)
        spec = json.loads((ROOT/'config/operator-spec.json').read_text())
        recorded = manager.RecordingBackend(config['slots'])
        nodes = []
        runtime.invoke(recorded, weights, on_planned_boot=nodes.append)
        plan = runtime.refresh_plan()
        scale_mode = plan['levels'].get('scale_mode', 'waterline')
        boot_atten_k = {int(node): int(k) for node, k in plan.get('boot_atten_k', {}).items()}
        boot_atten_factors = {int(node): int(factor) for node, factor in plan.get('boot_atten_factors', {}).items()}
        boot_xavg_p = {int(node): int(period) for node, period in plan.get('boot_xavg_p', {}).items()}
        locations, evidence = boot_locations(recorded, nodes, plan, include_consumers=True)
        for row in evidence:
            if row['agent_node'] in fused_sites:
                row['fused_atten_mask'] = True
                if args.fused_atten_mask_per_site:
                    row['slot_mask_policy'] = PER_SITE_SLOT_MASK_POLICY
        if args.boot_slot_mask:
            for row in evidence:
                row['slot_mask'] = True
                if args.boot_slot_mask_per_site:
                    row['slot_mask_policy'] = PER_SITE_SLOT_MASK_POLICY
        options = dict(locations=locations, multiply_levels=plan['levels']['mul_levels'],
                       boot_slot_mask=args.boot_slot_mask,
                       boot_slot_mask_per_site=args.boot_slot_mask_per_site, scale_mode=scale_mode)
        if scale_mode in ('s2c_v4', 's2c_ladder'):
            options['rns_moduli'] = json.loads((ROOT/'config/moduli.json').read_text())['q_primes']
        reductions = regional_report = None
        gain_plan = input_scale_plan = allowed_changes = None
        real_mask = None
        compare_emitter_levels = False
        if args.plan_generic_mask:
            baseline = json.loads(args.real_mask_baseline_audit.read_text())
            compare_emitter_levels = isinstance(baseline, list)
            real_mask, allowed_changes = _bind_generic_mask(
                json.loads(args.plan_generic_mask.read_text()),
                baseline['boots'] if isinstance(baseline, dict) else baseline, evidence, config['slots'])
            options['mask_groups'] = real_mask['mask_groups']
        if args.gpu_scale_region:
            from poseidon_gpu_search import plan_resnet20_v2
            if (approximations['v2']['method'], approximations['v2']['deg']) != ('cheb', 31):
                raise ValueError('Expected the frozen Chebyshev activation for v2')
            started = time.monotonic()
            options['locations'], reductions, groups = plan_resnet20_v2(
                recorded, spec, **options, apply=args.gpu_scale_region == 'v2')
            regional_report = dict(region='v2', mode=args.gpu_scale_region, reductions=groups,
                                   planning_seconds=time.monotonic() - started)
        if args.plan_real_candidate:
            from dataclasses import replace
            real_mask = json.loads(args.plan_real_candidate.read_text())
            normalized = normalize_real_mask_plan(real_mask,config['slots'])
            baseline = json.loads(args.real_mask_baseline_audit.read_text())['boots']
            nodes_by_site = {row['agent_node']: row for row in baseline}
            mask_group_ids = {site:group['group_id'] for group in normalized['mask_groups'] for site in group['sites']}
            masked = mask_group_ids.keys()
            if (len(evidence) != 62 or not masked or not masked <= nodes_by_site.keys()
                    or set(nodes_by_site) != {row['agent_node'] for row in evidence}):
                raise ValueError('The real-error plan must use the frozen set of 62 Boots')
            for row in evidence:
                before = nodes_by_site[row['agent_node']]
                if any(row[field] != before[field] for field in ('earth_input', 'earth_consumers')):
                    raise ValueError('The frozen real-error plan changed a Boot source or consumer')
                if row['agent_node'] in masked:
                    row['slot_mask'] = True
                    if normalized['schema_version']==2:
                        row['mask_group_id'] = mask_group_ids[row['agent_node']]
            allowed_changes = real_mask['physical_changes']
            shifts = {int(key): value for key, value in allowed_changes['__v2_regions__'].items()}
            if (not shifts.keys() <= {group['root'] for group in groups}
                    or any(shift != -1 for shift in shifts.values())):
                raise ValueError('Expected only one-level shifts of the frozen v2 reductions')
            for root, shift in shifts.items():
                pending = [root]
                while pending:
                    node = pending.pop()
                    reduction = reductions[node]
                    reductions[node] = replace(reduction, level=reduction.level + shift)
                    if reduction.terms > 1:
                        pending.extend(recorded.nodes[node].args)
            baseline_levels = {str(site):int(row['input_level']) for site,row in nodes_by_site.items()}
            if real_mask.get('baseline_input_levels',baseline_levels)!=baseline_levels:
                raise ValueError('Frozen mask baseline levels differ from the compiled baseline')
            real_mask['baseline_input_levels'] = baseline_levels
            normalize_real_mask_plan(real_mask,config['slots'])
            options['mask_groups'] = normalized['mask_groups']
        if gain_requested:
            from poseidon_gpu_search import plan_gain_candidate
            peaks = {int(node): peak for node, peak in
                     json.loads(args.boot_input_peaks.read_text())['mock_max_abs'].items()}
            gain_plan, reductions, allowed_changes = plan_gain_candidate(
                recorded, spec, args.boot_gain_candidate, json.loads(args.gain_baseline_plan.read_text()),
                json.loads(args.gain_baseline_audit.read_text()), peaks, reductions, groups)
            for row in evidence:
                row['gain_k'] = gain_plan.site_k[row['agent_node']]
        if args.boot_input_scale_plan:
            from poseidon_gpu_search import BOOT_INPUT_SCALE_PROBES, BootInputScalePlan
            allowed_changes = {int(node): value for node, value in
                               json.loads(args.boot_input_scale_plan.read_text()).items()}
            selected = {row['agent_node'] for row in evidence}
            if not allowed_changes or not set(allowed_changes) <= selected or any(
                    v['input_scale_log2'] not in BOOT_INPUT_SCALE_PROBES or
                    type(v['input_level']) is not int for v in allowed_changes.values()):
                raise ValueError('Expected only declared Agent Boot nodes at S45')
            input_scale_plan = BootInputScalePlan(allowed_changes)
            for row in evidence:
                if row['agent_node'] in allowed_changes:
                    row['input_scale_override'] = allowed_changes[row['agent_node']]
        policy = budget = fallback = None
        if args.gpu_physical_search:
            compiler_argv = json.loads((ROOT/'config/compile_argv.json').read_text())
            search_options = dict(options, compiler_coalesces_rescales=
                                  _gpu_compiler_coalesces_rescales(compiler_argv))
            if args.gpu_sensitivity_fixture is not None:
                inputs = runtime.load_arrays(args.gpu_sensitivity_fixture, signature['inputs'])
                search_options.update(ideal_inputs=runtime.pack_arrays(inputs),
                                      output_slots=_gpu_output_slots(signature, config['slots']))
            policy, budget, fallback = _gpu_physical_policy(recorded, spec, search_options)
        args.output_dir.mkdir(parents=True)
        boot_input_levels, boot_scale_aligned = {}, {}
        rotation_summary = {}
        lazy_summary = {} if args.s2c_lazy_rescale else None
        lazy_mulcc_summary = {} if args.s2c_lazy_mulcc != 'off' else None
        alap_summary = {} if args.s2c_alap_levels else None
        writing = partial(emit, recorded, args.output_dir/'trace_model.mlir.gz', spec,
                          name=config['name'], **options,
                          regional_reductions=reductions,
                          boot_gain_plan=gain_plan, boot_input_scale_plan=input_scale_plan,
                          boot_input_levels=boot_input_levels, boot_atten_k=boot_atten_k,
                          boot_atten_factors=boot_atten_factors, boot_xavg_p=boot_xavg_p,
                          boot_scale_aligned=boot_scale_aligned,
                          fused_atten_mask_sites=fused_sites, fused_atten_mask_per_site=args.fused_atten_mask_per_site,
                          rotation_policy=args.rotation_policy, rotation_summary=rotation_summary,
                          rotation_min_uses=args.rotation_min_uses,
                          s2c_lazy_rescale=args.s2c_lazy_rescale, s2c_lazy_rescale_summary=lazy_summary,
                          s2c_lazy_mulcc=args.s2c_lazy_mulcc, s2c_lazy_mulcc_summary=lazy_mulcc_summary,
                          s2c_alap_levels=args.s2c_alap_levels, s2c_alap_summary=alap_summary,
                          physical_search=policy if policy is not None and policy.decisions else None)
        if budget is None:
            path = writing()
        else:
            from arranger.search_budget import SearchTimeout, check_deadline
            with budget.scoped(deadline=budget.gpu_dispatch):
                try:
                    path = writing(checkpoint=check_deadline)
                except SearchTimeout:
                    raise RuntimeError('GPU trace emission expired before checkpoint publication') from None
        for row, (node_id, level) in zip(evidence, boot_input_levels.items(), strict=True):
            row['emitter_input_level'] = level
            if scale_mode in ('s2c_v4', 's2c_ladder'):
                site = str(row['agent_node'])
                replay = plan['replay']
                if (replay['boot_input_levels'][site] != level
                        or replay['boot_input_scales'][site] != spec['context']['default_scale_log2']):
                    raise ValueError(f'S2C emission differs from the independent Boot replay at {site}')
            if node_id in boot_scale_aligned:
                row['boot_scale_align'] = True
            if k := boot_atten_k.get(row['agent_node']):
                row['atten_k'] = k
            if row['agent_node'] in boot_atten_factors:
                row['atten_factor'] = boot_atten_factors[row['agent_node']]
                row['atten_xavg'] = boot_xavg_p.get(row['agent_node'], 1)
                if row['atten_xavg'] > 1:
                    row['atten_block'] = config['slots'] // row['atten_xavg']
        if compare_emitter_levels:
            for row in evidence:
                node = str(row['agent_node'])
                expected = allowed_changes.get(node, {}).get('input_level',
                            real_mask['baseline_input_levels'][node])
                if row['emitter_input_level'] != expected:
                    raise ValueError(f'Emitted Boot {node} differs from the frozen physical input level')
        (args.output_dir/'agent_boot_trace.json').write_text(json.dumps(evidence, indent=2) + '\n')
        (args.output_dir/'trace_rotation_summary.json').write_text(json.dumps(rotation_summary, indent=2) + '\n')
        if lazy_summary is not None:
            (args.output_dir/'s2c_lazy_rescale_summary.json').write_text(json.dumps(lazy_summary, indent=2) + '\n')
        if lazy_mulcc_summary is not None:
            (args.output_dir/'s2c_lazy_mulcc_summary.json').write_text(json.dumps(lazy_mulcc_summary, indent=2) + '\n')
        if alap_summary is not None:
            (args.output_dir/'s2c_alap_summary.json').write_text(json.dumps(alap_summary, indent=2) + '\n')
        if allowed_changes is not None:
            (args.output_dir/'allowed-physical-changes.json').write_text(
                json.dumps(allowed_changes, indent=2, allow_nan=False) + '\n')
        if real_mask is not None:
            (args.output_dir/'real-mask-plan.json').write_text(
                json.dumps(real_mask, indent=2, allow_nan=False) + '\n')
        signature.update(function='_hecate_'+config['name'], mlir=path.name,
                         native_export_format='ckks-agent-boot-text', native_tracing_completed=False)
        if regional_report is not None:
            report_path = args.output_dir/'regional_scale.json'
            report_path.write_text(json.dumps(regional_report, indent=2, allow_nan=False) + '\n')
            signature['regional_scale'] = report_path.name
        if args.boot_slot_mask_per_site:
            signature['slot_mask_policy'] = PER_SITE_SLOT_MASK_POLICY
        if args.gpu_physical_search:
            result = policy.summary if policy is not None else dict(baseline_fallback=True, reason=fallback)
            summary = dict(result, stage='trace_emitted', planned_boots=len(evidence),
                           compilation_completed=False, ciphertext_verified=False)
            if args.boot_slot_mask_per_site:
                summary['slot_mask_policy'] = PER_SITE_SLOT_MASK_POLICY
            if budget is not None:
                summary['llm_calls'] = budget.counts['gpu_llm_calls']
                summary['llm_seconds'] = budget.counts['gpu_llm_seconds']
            search_path = args.output_dir/'physical_search.json'
            search_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            signature['physical_search'] = search_path.name
        (args.output_dir/'signature.json').write_text(json.dumps(signature, indent=2) + '\n')
        if budget is not None:
            with budget.scoped(deadline=budget.gpu_dispatch):
                check_deadline()
                budget.save_candidate('gpu', dict(summary, trace=str(path), search=str(search_path),
                                                  signature=str(args.output_dir/'signature.json')))
        print(path)
        return
    if args.mode == 'managed':
        if args.hecate_opt is None:
            parser.error('--hecate-opt is required for managed frontend preprocessing')
        if args.bytecode:
            parser.error('managed mode emits Earth text')
        if config['refresh'] != 'compiler' or config['placement'] != 'depth-dp':
            parser.error('暂不支持：managed mode requires compiler/depth-dp')
        import inspect
        import hashlib
        import subprocess
        from types import SimpleNamespace
        runtime = importlib.import_module(config['name']+'.runtime')
        manager = importlib.import_module(config['name']+'.core.manage')
        weights = importlib.import_module(config['name']+'.weights').load(args.weights)
        management = json.loads((ROOT/'config/management.json').read_text())

        def owner():
            frame = inspect.currentframe().f_back
            try:
                while frame is not None:
                    if frame.f_code is runtime.model.forward.__code__:
                        data = management['source_lines'].get(str(frame.f_lineno))
                        return SimpleNamespace(**data) if data else None
                    frame = frame.f_back
            finally:
                del frame

        backend = manager.RecordingBackend(config['slots'], owner_resolver=owner)
        runtime.invoke(backend, weights)
        constants = {value.name:value.data for value in backend._constants.values()}
        args.output_dir.mkdir(parents=True)
        raw_metrics = {}
        raw = manager.emit_raw(backend,args.output_dir/'raw.earth.mlir',management['profile'],
                               name=config['name'],metrics=raw_metrics)
        from importlib import import_module
        streams = import_module(config['name']+'.core.manage.streams')
        substitutions = dict(hecate_opt=str(args.hecate_opt.resolve()), input=str(raw.resolve()),
                             package=str(ROOT), output_dir=str(args.output_dir.resolve()))
        command = [arg.format(**substitutions) for arg in
                   json.loads((ROOT/'config/frontend_preprocess_argv.json').read_text())]
        status = streams.run(command,cwd=args.output_dir)
        if status.returncode:
            raise subprocess.CalledProcessError(status.returncode,status.args)
        raw.unlink()
        command = [arg.format(**substitutions) for arg in
                   json.loads((ROOT/'config/frontend_structure_argv.json').read_text())]
        status = streams.run(command,cwd=args.output_dir)
        if status.returncode:
            raise subprocess.CalledProcessError(status.returncode,status.args)
        structure = streams.compress_ir(args.output_dir/'preprocessed.structure.mlir')
        shared = manager.load_graph(structure,config['slots'],constants=constants,profile=management['profile'])
        del backend
        function = manager.manage(shared, management['profile'], name=config['name'])
        manager.check(function)
        sizes = manager.constant_sizes(function)
        (args.output_dir/'constant_sizes.json').write_text(json.dumps(sizes,indent=2)+'\n')
        if sizes['estimated_cst_bytes']>8*1024**3:
            raise ValueError('Estimated .cst exceeds 8 GiB: '+str(sizes))
        emit_metrics = {}
        managed = manager.emit(function, args.output_dir/'managed.mlir', metrics=emit_metrics)
        summary = dict(function.summary(),input_dag='frontend-preprocessed')
        (args.output_dir/'management.json').write_text(json.dumps(summary, indent=2)+'\n')
        management.update(summary,mode=management['mode'])
        management_path = ROOT/'config/management.json'
        data = (json.dumps(management,indent=2)+'\n').encode()
        management_path.write_bytes(data)
        # This new package's generated descriptor is finalized at its first
        # managed trace. Keep the distribution manifest entry in sync.
        manifest_path = ROOT/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['files']['config/management.json'] = dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
        signature.update(function='_hecate_'+config['name'], mlir=managed.name,
                         native_export_format='earth-managed-text', native_tracing_completed=False,
                         management_completed=True,
                         management_emit=emit_metrics,
                         frontend_emit=raw_metrics, frontend_preprocessing_completed=True,
                         frontend_preprocess_format='bytecode-and-structure',constant_sizes=sizes,
                         weights_binding=dict(file=args.weights.name, bytes=args.weights.stat().st_size))
        (args.output_dir/'signature.json').write_text(json.dumps(signature, indent=2)+'\n')
        print(str(managed))
        return
    import hecate as hc

    runtime = importlib.import_module(config["name"]+".runtime")
    weights = importlib.import_module(config["name"]+".weights").load(args.weights)
    runtime.register(hc, weights)
    args.output_dir.mkdir(parents=True)
    if args.bytecode:
        print(hc.save(str(args.output_dir), str(args.output_dir), bytecode=True))
    else:
        print(hc.save(str(args.output_dir), str(args.output_dir)))
        streams = importlib.import_module(config['name']+'.core.manage.streams')
        text_path = streams.compress_ir(args.output_dir/'trace_model.mlir')
    signature.update(function="_hecate_"+config["name"], mlir="trace_model.mlirbc" if args.bytecode else "trace_model.mlir",
                     native_export_format="mlir-bytecode" if args.bytecode else "mlir-text",
                     native_tracing_completed=True,
                     weights_binding=dict(file=args.weights.name, bytes=args.weights.stat().st_size))
    if not args.bytecode and text_path.suffix=='.gz':
        signature['mlir'] = text_path.name
    with (args.output_dir/"signature.json").open("x") as stream:
        json.dump(signature, stream, indent=2)


if __name__ == "__main__":
    main()
