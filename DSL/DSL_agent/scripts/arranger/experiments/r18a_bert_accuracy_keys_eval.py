"""Prepare and measure the two R18a BERT Layer 0 variants."""

from pathlib import Path


LENGTH_TIERS = ((1, 12), (13, 24), (25, 40))
CAP = 0.50


def select_stratified_calibration(indices, attention_mask, *, per_tier=8):
    """Return the first authorized calibration IDs in each length tier."""
    import numpy as np

    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or np.any((indices < 0) | (indices >= 1000))
            or len(set(indices.tolist())) != len(indices)):
        raise ValueError('Expected distinct SST-2 calibration indices in 0..999')
    attention_mask = np.asarray(attention_mask)
    if (attention_mask.shape != (len(indices), LENGTH_TIERS[-1][1])
            or np.any((attention_mask != 0) & (attention_mask != 1))
            or type(per_tier) is not int or per_tier < 1):
        raise ValueError('Expected one binary attention mask per calibration index and a positive tier size')
    lengths = attention_mask.sum(axis=1)
    chosen = []
    for low, high in LENGTH_TIERS:
        tier = sorted(indices[(lengths >= low) & (lengths <= high)].tolist())
        if len(tier) < per_tier:
            raise ValueError(f'Insufficient authorized calibration inputs in length tier {low}..{high}')
        chosen.extend(tier[:per_tier])
    return chosen


def _load_json(path):
    import json
    return json.loads(Path(path).read_text())


def _write_json(path, record):
    import json
    with Path(path).open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _float_arrays(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _peak_metrics(peaks, sites, attenuation):
    import math
    guarded = {site: math.ldexp(peaks[site], -attenuation.get(site, 0)) for site in sites}
    worst = max(guarded, key=guarded.__getitem__)
    return dict(max_peak_after_attenuation=guarded[worst], worst_site=worst,
                sites_over_0p50=sum(x > .50 for x in guarded.values()),
                sites_over_0p90=sum(x > .90 for x in guarded.values()),
                sites_over_1p00=sum(x > 1.0 for x in guarded.values()))


def _emitted_replay(path, fixture, *, expected_fused=0):
    """Replay actual CKKS trace operations in ideal arithmetic and bound fused encoding error."""
    from collections import Counter
    import gzip
    import re

    import numpy as np
    from arranger.export.poseidon_gpu_boot import _mask_encoding_error

    operations = []
    uses = Counter()
    values = {f'%arg{i}':np.asarray(row['values'], dtype=np.float64)
              for i, row in enumerate(fixture['inputs'])}
    constants = {}
    tags = {}
    result_ids = ()
    operation = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)"\(([^)]*)\)')
    values_re = re.compile(r'%[a-z]+\d+')
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#p'):
                name, payload = line.split(' = dense<', 1)
                raw = payload.split('>', 1)[0]
                constants[name] = (np.frombuffer(bytes.fromhex(raw[3:-1]),dtype='<f8')
                                   if raw.startswith('"0x') else float(raw))
                continue
            match = operation.match(line)
            if match:
                out, op, args = match.groups()
                args = tuple(values_re.findall(args))
                uses.update(args)
                prop = None
                if op == 'encode':
                    name = re.search(r'payload = (#p\d+)', line)[1]
                    scale = float(re.search(r'runtime\.scale_log2 = ([^ ]+) : f64',line)[1])
                    prop = name
                    tags[out] = name, scale
                elif op == 'rotatec':
                    prop = int(re.search(r'offset = array<i64: (\d+)>',line)[1])
                elif op == 'mulcp' and 'poseidon_agent_atten_mask_pre_' in line:
                    site = int(re.search(r'poseidon_agent_atten_mask_pre_(\d+)',line)[1])
                    prop = site
                operations.append((out,op,args,prop))
            elif line.startswith('    return '):
                result_ids = tuple(values_re.findall(line.split(' : ',1)[0]))
    uses.update(result_ids)
    errors = {}
    site_errors = {}
    for out, op, args, prop in operations:
        if op == 'encode':
            value = constants[prop]
        elif op in ('mulcp','mulcc','addcp','addcc','subcc','subcp'):
            left,right = (values[key] for key in args)
            if op.startswith('mul'):
                value = left*right
            elif op.startswith('add'):
                value = left+right
            else:
                value = left-right
            if prop is not None:
                name,scale = tags[args[1]]
                identity = name,scale
                if identity not in errors:
                    errors[identity] = _mask_encoding_error(constants[name],2.0**scale)
                site_errors[prop] = errors[identity]
        elif op == 'rotatec':
            value = np.roll(values[args[0]], -prop)
        elif op == 'negatec':
            value = -values[args[0]]
        elif op in ('rescalec','modswitchc','relinearize','bootstrapc'):
            value = values[args[0]]
        else:
            raise ValueError(f'Unsupported CKKS ideal replay operation {op}')
        if uses[out]:
            values[out] = value
        for key in args:
            uses[key] -= 1
            if not uses[key]:
                del values[key]
    actual = np.array([values[key] for key in result_ids])
    expected = np.array([row['values'] for row in fixture['expected_outputs']])
    if actual.shape != expected.shape or len(site_errors) != expected_fused:
        raise ValueError('Emitted output interface or fused site count differs from its fixture')
    difference = np.abs(actual-expected)
    tolerance = 1e-12+1e-12*np.abs(expected)
    worst_pre = max(site_errors,key=site_errors.__getitem__) if site_errors else None
    return dict(passed=bool(np.all(difference <= tolerance)), max_abs_error=float(difference.max()),
                fused_pre_encoding_checks=len(site_errors), worst_fused_pre_site=worst_pre,
                max_fused_pre_encode_error=site_errors[worst_pre] if site_errors else 0.0)


def _cpu_memory():
    import resource
    import sys
    peak = max(resource.getrusage(scope).ru_maxrss for scope in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return int(peak if sys.platform == 'darwin' else 1024*peak)


def run_mac(output, assets):
    import subprocess
    import sys
    import time
    from collections import Counter
    from unittest.mock import patch

    import numpy as np
    from arranger import plan as planning
    from arranger.cost import POSEIDON_GPU_NATIVE_PROFILE
    from arranger.dsl.parser import parse
    from arranger.dsl.typecheck import referenced_weights
    from arranger.experiments.r14m2b_gpu_pilot import bert_layer0, frozen_table
    from arranger.experiments.r16a_a800_bert_pilot import TAGS, _partition
    from arranger.export.gpu import repack_program
    from arranger.export.gpu_preflight import frozen_plain_forward
    from arranger.stage_plan import _simulate_native, model_for, select_feasible_fused_mask_sites

    settings = _load_json(assets)
    cal_dir = Path(settings['calibration_dir'])
    partition = _partition(cal_dir)
    with np.load(cal_dir/'calibration.npz', allow_pickle=False) as data:
        full_mask = data['attention_mask']
        indices = select_stratified_calibration(partition['calibration'],full_mask)
        calibration_inputs = dict(inputs_embeds=data['inputs_embeds'][indices],attention_mask=full_mask[indices])
    finalist = _load_json(settings['finalist'])['source']
    layer, prelude = bert_layer0(parse(finalist))
    with np.load(settings['full_weights'],allow_pickle=False) as data:
        prelude_weights = {name:data[name] for name in referenced_weights(prelude)}
    weights = _float_arrays(settings['layer_weights'])
    approximation = _load_json(Path(settings['r16a_stage'])/'package/config/approximations.json')
    embedding, _, _ = frozen_plain_forward(prelude,prelude_weights,frozen_table(prelude),calibration_inputs)
    calibration = dict(emb=embedding[0],attention_mask=calibration_inputs['attention_mask'])
    direct_peak = planning.collect_calibration_peaks
    direct_plan = planning.plan_program
    peak_rows, recorded = [], []

    def collect(program, weights, inputs, **kwargs):
        maxima = None
        for index in range(len(indices)):
            sample = {key: value[index:index+1] for key,value in inputs.items()}
            peaks = np.asarray(direct_peak(program,weights,sample,**kwargs))
            peak_rows.append(peaks)
            maxima = peaks.copy() if maxima is None else np.maximum(maxima,peaks,out=maxima)
            if _cpu_memory() > 4*2**30:
                raise ValueError('Mac process exceeded the 4 GiB RSS ceiling')
            print(f'calibration {index+1}/{len(indices)}',flush=True)
        return maxima

    def capture(*args, **kwargs):
        proof = direct_plan(*args, **kwargs)
        recorded[:] = proof
        return proof

    started = time.monotonic()
    from arranger.dsl.printer import print_program
    with patch.object(planning,'plan_program',capture), patch.object(planning,'collect_calibration_peaks',collect):
        package = repack_program(print_program(layer),weights,approximation,output/'export',
                                 scale_mode='native',calibration_inputs=calibration,boot_range_cap=CAP)
    plan,dag,placement,recorder = recorded
    recorded.clear()
    package_weights = package.parent/'weights'/f'{layer.name}.npz'
    frozen_layer = parse((package/'program.ptdsl').read_text())
    attenuation = {int(node):k for node,k in plan['boot_atten_k'].items()}
    model = model_for(POSEIDON_GPU_NATIVE_PROFILE,boot_range_cap=CAP)
    simulated = _simulate_native(dag,placement.refreshed_uses,model,boot_atten_k=attenuation)
    if simulated is None or len(simulated[3]) != plan['boots']:
        raise ValueError('Independent physical simulation differs from the Arm 1 declared boots')
    sites = set(simulated[3])
    cal = [dict(index=i,tokens=int(m.sum()),**_peak_metrics(p,sites,attenuation))
           for i,m,p in zip(indices,calibration['attention_mask'],peak_rows,strict=True)]
    frozen = Path(settings['r16a_stage'])
    samples = _load_json(frozen/'mac-fixtures-summary.json')['samples']
    for tag in TAGS:
        sample = samples[tag]
        if ((tag == 'cal_0' and sample['index'] not in indices)
                or (tag != 'cal_0' and not 1000 <= sample['index'] < 2000)
                or sample['sample_id'] != partition['sample_ids'][sample['index']]):
            raise ValueError('R16a frozen held-out identity is outside its authorized partition')
        inputs = _float_arrays(frozen/'samples'/tag/'inputs.npz')
        peaks = direct_peak(frozen_layer,weights,inputs,recorder=recorder,inner=dag,
                            frozen_approximations=approximation)
        samples[tag].update(_peak_metrics(peaks,sites,attenuation))
    proof = dict(boots=plan['boots'],cuts=len(plan['cuts']), cap=CAP,
                 attenuation=dict(Counter(attenuation.get(site,0) for site in sites)),
                 calibration=cal,samples=samples,planning_and_export_s=time.monotonic()-started)
    _write_json(output/'guard-evidence.json',proof)
    if (plan['boots'] > 1440 or any(row['sites_over_0p50'] for row in cal)
            or any(row['sites_over_0p90'] or row['sites_over_1p00'] for tag,row in samples.items() if tag!='cal_0')):
        raise ValueError('Arm 1 Boot count or calibrated/held-out peak failed preflight')
    print('Arm 1 plateau and all three locked held-outs passed',flush=True)

    def trace(tag, fused_file=None):
        destination = output/tag
        command = [sys.executable,'-B',str(package/'trace_model.py'),'--weights',str(package_weights),
                   '--output-dir',str(destination),'--rotation-policy','naf_pow2']
        if fused_file is not None:
            command.extend(('--fused-atten-mask-sites',str(fused_file)))
        subprocess.run(command,check=True)
        rows = _load_json(destination/'agent_boot_trace.json')
        rotations = _load_json(destination/'trace_rotation_summary.json')
        return destination,rows,rotations

    arm1, base_rows, rotation = trace('arm1')
    by_id = {row['agent_node']:row for row in base_rows}
    if (set(by_id)!=sites or len(base_rows)!=len(sites) or rotation['distinct_offsets']>25
            or any(row['emitter_input_level']!=simulated[3][node][0] for node,row in by_id.items())):
        raise ValueError('Arm 1 emitter, key basis, or independent physical simulation differs')
    reference = _load_json(frozen/'samples/cal_0/fixture.json')
    ideal_arm1 = _emitted_replay(arm1/'trace_model.mlir.gz',reference)
    proof.update(rotation=rotation,arm1_ideal=ideal_arm1)
    _write_json(output/'arm1-preflight.json',proof)
    if not ideal_arm1['passed']:
        raise ValueError('Arm 1 ideal replay exceeds the original mathematical tolerance')

    mask_sites = select_feasible_fused_mask_sites(dag,placement.refreshed_uses,model,attenuation)
    fused_file = output/'fused-mask-sites.json'
    _write_json(fused_file,dict(sites=sorted(mask_sites)))
    proof['fused_sites'] = len(mask_sites)
    if mask_sites:
        second = _simulate_native(dag,placement.refreshed_uses,model,boot_atten_k=attenuation,
                                  post_boot_level_drop_sites=mask_sites)
        if second is None or set(second[3])!=sites:
            raise ValueError('Fused masks would change the Boot census or invalidate physical levels')
        arm2, rows, rotations = trace('arm2',fused_file)
        edge_fields = ('agent_node','earth_input','earth_consumers','atten_k')
        if (len(rows)!=len(base_rows) or rotations!=rotation or
                {row['agent_node'] for row in rows if row.get('fused_atten_mask')}!=mask_sites or
                any(any(row.get(key)!=by_id[row['agent_node']].get(key) for key in edge_fields)
                    or row['emitter_input_level']!=second[3][row['agent_node']][0] for row in rows)):
            raise ValueError('Arm 2 emitter changed declared Boot sources/consumers or physical outcomes')
        proof['arm2_ideal'] = _emitted_replay(arm2/'trace_model.mlir.gz',reference,expected_fused=len(mask_sites))
        _write_json(output/'arm2-physical-evidence.json',proof['arm2_ideal'])
        if not proof['arm2_ideal']['passed'] or proof['arm2_ideal']['max_fused_pre_encode_error']>5e-7:
            raise ValueError('Arm 2 ideal replay or physical pre-mask encoding exceeds the specified tolerance')
    proof['peak_rss_bytes'] = _cpu_memory()
    if proof['peak_rss_bytes']>4*2**30:
        raise ValueError('Mac 4 GiB peak memory ceiling exceeded')
    proof.update(status='R18A_MAC_PASS',package=str(package),arm1_trace=str(arm1),
                 arm2_trace=str(output/'arm2') if mask_sites else None)
    _write_json(output/'mac-summary.json',proof)
    return proof


def _runtime_waterline(log):
    import re
    pattern = (r'waterline fixed GPU0 persistent_bytes=(\d+) retained_workspace_bound=(\d+) '
               r'native_workspace_capacity=(\d+) reserve_required=(\d+) reserve_configured=(\d+)')
    match = re.search(pattern,Path(log).read_text())
    if match is None:
        return None
    names = ('persistent_bytes','retained_workspace_bound','native_workspace_capacity',
             'reserve_required','reserve_configured')
    return dict(zip(names,map(int,match.groups()),strict=True))


def run_a800(root, assets, *, resume_fixed_pool=False):
    """Use the frozen R16a evaluator, samples and tolerances inside its allocation."""
    import os
    import shutil
    import subprocess
    import sys
    from functools import partial

    import r16a_a800_bert_pilot as r16
    import r15b_a800_resnet20_eval as r15

    config = _load_json(assets)
    package = Path(config['package'])
    mac = _load_json(config['mac_summary'])
    machine_samples = Path(config['samples_dir'])
    expected_ids = _load_json(config['r16a_samples'])['samples']
    if mac['status'] != 'R18A_MAC_PASS' or any(
            mac['samples'][tag]['sample_id'] != expected_ids[tag]['sample_id'] for tag in r16.TAGS):
        raise ValueError('R18a requires the passing Mac audit and exact R16a sample IDs')
    sys.path.insert(0,str(package))
    from compile_model import package_argv, run_compilation

    r15.assert_allocation(root)
    idle = r15.gpu_snapshot()
    gpu_processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid',
                                              '--format=csv,noheader,nounits'],text=True)
    if idle['utilization_percent'] > 5 or r15.UUID in gpu_processes:
        raise RuntimeError('Expected idle A800 before R18a')
    compiler = shutil.which('hecate-opt')
    runner = shutil.which('poseidon_runtime_gpu_qwen_e2e')
    if not compiler or not runner:
        raise RuntimeError('R18a requires the existing locked compiler and GPU runner')
    compiler = Path(compiler)
    capabilities = subprocess.run([str(compiler),'--help'],check=True,capture_output=True,text=True).stdout
    (root/'hecate-help.log').write_text(capabilities)
    elide = '--mlir-elide-elementsattrs-if-larger' in capabilities
    initial_mib = 20480 if resume_fixed_pool else 1024
    os.environ.update(POSEIDON_GPU_RUNTIME_INITIAL_POOL_MB=str(initial_mib),POSEIDON_GPU_RUNTIME_MAXIMUM_POOL_MB='20480',
                      POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES=str(2*2**30))
    report = dict(status='R18A_RUNNING', job=r15.JOB, device=r15.UUID, specs_reserve_bytes=6*2**30,
                  pool_initial_mib=initial_mib, pool_max_mib=20480, preflight_gpu=idle,
                  r16a=config['baseline'], arms={}, new_slurm_jobs=0)
    r16.cleanliness = partial(r16.cleanliness, expected_boots=mac['boots'])

    if resume_fixed_pool:
        initial_summary = root/'a800-summary.json'
        initial_result = _load_json(initial_summary)
        failed_case = root/'arm1/runs/cal_0'
        memory = _load_json(failed_case/'runtime-waterline.json')
        saved = root/'failed-initial-pool'
        if (saved.exists() or initial_result['active_arm']!='arm1'
                or 'Waterline single-group baseline infeasible' not in initial_result['error']
                or (failed_case/'decoded.json').exists()
                or memory['reserve_configured'] != 6*2**30 or memory['reserve_required'] >= 6*2**30):
            raise ValueError('Fixed-pool resume requires the preserved, uncompleted Arm 1 allocation failure')
        saved.mkdir()
        failed_case.rename(saved/'cal_0')
        initial_summary.rename(saved/'a800-summary.json')
        report['initial_pool_failure'] = dict(path=str(saved), waterline=memory)

    def prepare(tag, expected_fused_count, *, reuse=False):
        traces = Path(config[tag+'_trace'])
        destination = root/tag
        compiled = destination/'compiled'
        evidence = destination/'compile-audit-summary.json'
        if reuse:
            proof = _load_json(evidence)
            seconds, audit_s = proof['compile_s'], proof['audit_s']
        else:
            print(f'{tag} compile and audit starting',flush=True)
            destination.mkdir()
            (destination/'package').symlink_to(package, target_is_directory=True)
            (destination/'samples').symlink_to(machine_samples,target_is_directory=True)
            source = traces/'trace_model.mlir.gz'
            argv = package_argv(package,compiler,source,compiled,compile_profile='release',
                                elide_large_attrs=elide)
            if '--runtime-plan-reserve-bytes=6442450944' not in argv:
                raise ValueError('The locked standard compiler must reserve 6 GiB')
            with (destination/'compile.log').open('x') as log:
                code,seconds,audit_s = run_compilation(package,source,compiled,argv,log=log)
            if code != 0:
                raise RuntimeError(f'{tag} compiler exit {code}')
        audited = _load_json(compiled/'agent_boot_audit.json')
        trace_rows = _load_json(traces/'agent_boot_trace.json')
        trace = {row['agent_node']:row for row in trace_rows}
        rows = audited['boots']
        if (len(trace)!=len(rows) or len(rows)!=mac['boots']
                or {row['agent_node'] for row in rows} != trace.keys()
                or sum(row.get('fused_atten_mask', False) for row in rows) != expected_fused_count
                or any(trace[row['agent_node']]['emitter_input_level']!=row['input_level']
                       or abs(row['input_scale_log2']-40) > 1e-6 for row in rows)):
            raise ValueError(f'{tag} compiled Boot sources, levels or masks differ')
        plan = _load_json(compiled/(r16.PREFIX+'.runtime-plan.json'))
        values = {str(value['id']):value for value in plan['values']}
        if (len(plan['final_outputs']) != 40
                or any(abs(values[str(v)]['scale_log2']-40) > 1e-6 for v in plan['final_outputs'])):
            raise ValueError(f'{tag} expected forty compiled outputs at S40')
        basis = {int(step['attrs']['steps']) % r16.SLOTS
                 for phase in ('initialization','execution','finalization') for step in plan[phase]
                 if step.get('op')=='rotate'}
        basis.discard(0)
        if basis != set(mac['rotation']['offsets']) or len(basis) > 25:
            raise ValueError(f'{tag} compiled rotation basis differs from the Mac NAF preflight')
        state = dict(compile_s=seconds, audit_s=audit_s, boots=len(rows), fused_mask_sites=expected_fused_count,
                     trace_rotation_basis=mac['rotation']['offsets'], compiled_rotation_basis=sorted(basis),
                     runs=[], security_admission='NOT_MET')
        if not reuse:
            _write_json(evidence,{key:value for key,value in state.items() if key!='runs'})
        report['arms'][tag] = state
        return destination,audited,state

    def evaluate(destination, audited, state, tag):
        print(f'{destination.name} {tag} on locked GPU',flush=True)
        runtime_dir = destination/'runs'/tag
        try:
            result = r16.run_sample(destination,tag,mac['samples'][tag],audited,state['compile_s'],runner,'resident')
        finally:
            if (runtime_dir/'runner.log').is_file():
                memory = _runtime_waterline(runtime_dir/'runner.log')
                if memory is not None:
                    memory.update(pool_initial_mib=initial_mib,pool_max_mib=20480)
                    _write_json(runtime_dir/'runtime-waterline.json',memory)
        memory_path = runtime_dir/'runtime-waterline.json'
        native = _load_json(runtime_dir/'report.json')
        keys = native['rotation_key_basis']
        waterline = _load_json(memory_path)
        expected_basis = {step % r16.SLOTS for step in mac['rotation']['offsets']}
        actual_basis = {step % r16.SLOTS for step in keys}
        result.update(rotation_basis=keys, rotation_key_count=len(keys), **waterline,
                      device_measurements=native['device_measurements'])
        _write_json(runtime_dir/'r18a-metrics.json',result)
        state['runs'].append(result)
        if (actual_basis != expected_basis or len(keys) > 25
                or waterline['reserve_required'] >= 6*2**30
                or waterline['reserve_configured'] != 6*2**30
                or not result['cleanliness']['clean']):
            raise ValueError(f'{tag} violated R18a basis, standard reserve, or clean decode contract')

    active_arm = None
    try:
        active_arm = 'arm1'
        destination,audit,state = prepare(active_arm,0,reuse=resume_fixed_pool)
        for tag in r16.TAGS:
            evaluate(destination,audit,state,tag)
        arm1 = state
        arm1.update(r16.summarize_runs(arm1['runs']))
        if mac['fused_sites']:
            active_arm = 'arm2'
            destination,audit,state = prepare(active_arm,mac['fused_sites'])
            for tag in ('cal_0','heldout_mid'):
                evaluate(destination,audit,state,tag)
            baseline = {row['tag']:row for row in arm1['runs']}
            improved = all(any(row[metric]<baseline[row['tag']][metric]
                               for metric in ('rel_l2_real_all_tokens','J')) for row in state['runs'])
            state['both_priority_samples_improved'] = improved
            if improved:
                for tag in ('heldout_short','heldout_long'):
                    evaluate(destination,audit,state,tag)
            state.update(r16.summarize_runs(state['runs']))
        report['status'] = ('R18A_TIER2_PASS' if arm1['tier2_reference']['passed']
                            else 'R18A_A800_COMPLETE_TIER2_MISS')
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        report.update(status='R18A_BLOCKED_A800',active_arm=active_arm,error=str(error))
        raise
    finally:
        _write_json(root/'a800-summary.json',report)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'a800'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--resume-fixed-pool', action='store_true')
    args = parser.parse_args(argv)
    destination = args.output if args.stage == 'mac' else args.root
    if destination is None:
        parser.error('Specify --output for Mac or --root for A800')
    destination = destination.resolve()
    destination.mkdir(parents=True,exist_ok=True)
    inputs = args.assets or destination/f'{args.stage}-inputs.json'
    if args.stage == 'mac':
        run_mac(destination,inputs)
    else:
        run_a800(destination,inputs,resume_fixed_pool=args.resume_fixed_pool)


if __name__ == '__main__':
    main()
