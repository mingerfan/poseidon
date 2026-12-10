"""Prepare a fixture for Poseidon and check decrypted slots at the Agent tolerance."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np


ROOT = Path(__file__).resolve().parent
AGENT_ATOL = 1e-5
AGENT_RTOL = 1e-4


def read(path):
    return json.loads(path.read_text())


def security_preflight(spec, report=None):
    """Check the modulus budget and report the available native security evidence."""
    context = spec['context']
    degree = context['poly_degree']
    q = context['rns_moduli']
    if spec['target_id'] != 'poseidon-ckks-gpu' or not q or any(type(p) is not int or p <= 1 for p in q):
        raise ValueError('Expected a Poseidon GPU operator spec with exact Q moduli')
    # Poseidon uses this table in CrtContext::validate for the combined Q/P
    # capacity. Q alone can reject a profile before inspecting the evaluator.
    capacity = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}.get(degree)
    q_product = math.prod(q)
    q_bits = q_product.bit_length()
    if capacity is None:
        status = 'ring_degree_outside_poseidon_tc128_table'
    elif q_bits > capacity:
        status = 'q_alone_exceeds_poseidon_tc128_capacity'
    else:
        status = 'requires_exact_p_and_native_key_security_evidence'
    boot_output_q_bits = {}
    for profile in spec.get('boot_profiles', ()):
        level = profile['output_level']
        if profile['implementation'] == 'native' and 0 <= level < len(q):
            boot_output_q_bits[profile['profile_id']] = math.prod(q[:level + 1]).bit_length()
    result = dict(status=status, native_secure_admission=False, policy='poseidon_tc128',
                  context_id=context['context_id'], poly_degree=degree, data_moduli=len(q),
                  q_product_bits=q_bits, combined_modulus_capacity_bits=capacity,
                  native_boot_output_q_product_bits=boot_output_q_bits)
    if report is None:
        return result

    runtime_context = report.get('context')
    matching_context = (isinstance(runtime_context, dict) and runtime_context.get('poly_degree') == degree
                        and report.get('actual_q_moduli') == q)
    actual_p = report.get('actual_p_moduli')
    qp_bits = None
    if (matching_context and isinstance(actual_p, list) and actual_p
            and all(type(modulus) is int and modulus > 1 for modulus in actual_p)):
        qp_bits = (q_product * math.prod(actual_p)).bit_length()
    runner_security = report.get('security_level')
    result.update(matching_runtime_context=matching_context, reported_qp_product_bits=qp_bits,
                  reported_security_level=runner_security)
    if status == 'requires_exact_p_and_native_key_security_evidence':
        if not matching_context:
            result['status'] = 'runtime_context_does_not_match_package'
        elif qp_bits is not None and qp_bits > capacity:
            result['status'] = 'q_and_p_exceed_poseidon_tc128_capacity'
        elif isinstance(runner_security, str) and runner_security.partition(';')[0].strip() == 'none':
            result['status'] = 'runtime_security_disabled'
        elif qp_bits is not None:
            result['status'] = 'requires_native_key_security_evidence'
    return result


def make_fixture(weights_file, inputs_file, reference_file):
    config = read(ROOT / 'config/model.json')
    spec = read(ROOT / 'config/operator-spec.json')
    context = spec['context']
    slots = context['poly_degree'] // 2
    if config['slots'] != slots or spec['target_id'] != 'poseidon-ckks-gpu':
        raise ValueError('Package does not match its Poseidon GPU context')
    model = config['name']
    runtime = importlib.import_module(model + '.runtime')
    weights = importlib.import_module(model + '.weights').load(weights_file)
    numpy_backend = importlib.import_module(model + '.numpy_backend')
    interface = read(ROOT / 'interfaces/default.json')
    arrays = runtime.load_arrays(inputs_file, interface['inputs'])
    inputs = runtime.pack_arrays(arrays)
    backend = numpy_backend.NumpyBackend(slots, batch=1)
    backend.bind(inputs)
    runtime.invoke(backend, weights)
    output_slots = [value.value for value in backend._outputs]
    for entry, actual, reference in zip(interface['outputs'], runtime.unpack_arrays(output_slots),
                                        runtime.load_arrays(reference_file, interface['outputs'])):
        if (actual.shape != reference.shape or not np.isfinite(reference).all()
                or not np.all(np.abs(actual - reference) <= 1e-12 + 1e-12 * np.abs(reference))):
            raise ValueError(f'Packed arithmetic differs from the frozen reference for {entry["name"]}')

    def rows(direction, arrays):
        return [{'name': f'{direction}_{index}', 'values': array[0].tolist()}
                for index, array in enumerate(arrays)]

    return dict(format_version=1, model={'name': model},
                context=dict(poly_degree=context['poly_degree'], q_moduli_bits=context['rns_moduli_log2'],
                             p_moduli_bits=[30] * 8, default_scale_log2=context['default_scale_log2']),
                # The upstream runner reads these fixed values. The check below makes the Agent decision.
                tolerances=dict(atol=0.001, rtol=AGENT_RTOL), inputs=rows('input', inputs),
                expected_outputs=rows('output', output_slots))


def check_fixture(fixture, report, decoded, audit, runtime_trace):
    if (report.get('stage') != 'complete' or report.get('host_boot_instructions') != 0
            or report.get('secret_key_assisted_refresh') is not False or len(report.get('devices', [])) != 1
            or report.get('context') != fixture['context']):
        raise ValueError('Expected a complete single-GPU Poseidon run without secret-key refresh')
    boots = report['runtime_timing']['boot_calls']
    expected_boots = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    actual_boots = Counter((row['ordinal'], row['id']) for row in runtime_trace
                           if row['event'] == 'compute' and row['op'] == 'Boot')
    if (boots != report['native_boot_instructions'] or boots != len(audit['boots'])
            or expected_boots != actual_boots):
        raise ValueError('Executed native Boot instructions differ from the audited Agent plan')
    slots = fixture['context']['poly_degree'] // 2
    references = fixture['expected_outputs']
    outputs = decoded['outputs']
    if (decoded.get('format_version') != 1 or decoded.get('slots_per_output') != slots
            or not references or len(outputs) != len(references)):
        raise ValueError('Decoded output does not match the fixture')
    max_abs_error = max_imag_error = max_scaled_error = 0.0
    bad_real = bad_imaginary = 0
    worst = None
    for reference, output in zip(references, outputs):
        if output['name'] != reference['name']:
            raise ValueError('Decoded output order differs from the fixture')
        expected = np.asarray(reference['values'], dtype=np.float64)
        real = np.asarray(output['real'], dtype=np.float64)
        imag = np.asarray(output['imaginary'], dtype=np.float64)
        if any(value.shape != (slots,) or not np.isfinite(value).all() for value in (expected, real, imag)):
            raise ValueError('Expected one finite value per physical slot')
        error = np.abs(real - expected)
        absolute_imag = np.abs(imag)
        max_abs_error = max(max_abs_error, float(np.max(error)))
        max_imag_error = max(max_imag_error, float(np.max(absolute_imag)))
        tolerance = AGENT_ATOL + AGENT_RTOL * np.abs(expected)
        normalized_real = error / tolerance
        normalized_imag = absolute_imag / AGENT_ATOL
        joint = np.maximum(normalized_real, normalized_imag)
        slot = int(np.argmax(joint))
        if worst is None or joint[slot] > worst['value']:
            worst = dict(slot=slot, output=output['name'], value=float(joint[slot]),
                         component='real' if normalized_real[slot] >= normalized_imag[slot] else 'imag')
        max_scaled_error = max(max_scaled_error, float(np.max(normalized_real)))
        bad_real += int(np.count_nonzero(error > tolerance))
        bad_imaginary += int(np.count_nonzero(absolute_imag > AGENT_ATOL))
    return dict(passed=report.get('passed') is True and bad_real == 0 and bad_imaginary == 0,
                native_boot_calls=boots,
                outputs=len(outputs), slots_per_output=slots, max_abs_error=max_abs_error,
                max_imag_error=max_imag_error, bad_real=bad_real, bad_imaginary=bad_imaginary,
                max_scaled_error=max_scaled_error,
                max_normalized_error=max(max_scaled_error, max_imag_error / AGENT_ATOL),
                J_real=max_scaled_error, J_imag=max_imag_error / AGENT_ATOL,
                worst_normalized_slot=worst,
                atol=AGENT_ATOL, rtol=AGENT_RTOL)



def _compiled_region(plan, audit):
    values = {str(value['id']): value for value in plan['values']}
    producers = {}
    consumers = defaultdict(list)
    for phase in ('initialization', 'execution', 'finalization'):
        for step in plan[phase]:
            if step['kind'] == 'compute':
                producers[str(step['output'])] = step
                for operand, identifier in enumerate(step['inputs']):
                    consumers[str(identifier)].append((step, operand))
    markers = defaultdict(set)
    for binding in audit.get('region_values', ()):
        identifier = str(binding['value_id'])
        if identifier in producers:
            markers[identifier].add(binding['node'])
    if not markers:
        raise ValueError('No region markers match compiled compute values')

    # Management immediately around a marked operation may inherit no location.
    # Include the contiguous management edges and identify them as unmarked.
    management = {'rescale', 'mod_switch', 'relinearize'}
    region = dict(markers)
    pending = list(region)
    while pending:
        identifier = pending.pop()
        adjacent = [producers[str(item)] for item in producers[identifier]['inputs'] if str(item) in producers]
        adjacent.extend(step for step, _ in consumers[identifier])
        for step in adjacent:
            output = str(step['output'])
            if step['op'] in management and output not in region:
                region[output] = set()
                pending.append(output)

    def physical(identifier):
        identifier = str(identifier)
        return dict(value_id=identifier, **{field: values[identifier][field]
                    for field in ('level', 'scale_log2', 'components')})

    operations = []
    counts = Counter()
    prime_drops = 0
    for identifier in sorted(region, key=lambda item: producers[item]['ordinal']):
        step = producers[identifier]
        inputs = [physical(value) for value in step['inputs']]
        output = physical(identifier)
        counts[step['op']] += 1
        if step['op'] == 'rescale':
            prime_drops += inputs[0]['level'] - output['level']
        operations.append(dict(ordinal=step['ordinal'], op=step['op'], nodes=sorted(region[identifier]),
                               inputs=inputs, output=output))
    boots = []
    for row in sorted(audit['boots'], key=lambda item: item['agent_node']):
        if 'earth_input' not in row or 'earth_consumers' not in row:
            raise ValueError('Region comparison requires every Boot source and logical consumer')
        output = str(row['output_id'])
        boots.append(dict(agent_node=row['agent_node'], earth_input=row['earth_input'],
                          earth_consumers=row['earth_consumers'], ordinal=row['ordinal'],
                          input=physical(row['input_id']), output=physical(output),
                          compiled_consumers=[dict(ordinal=step['ordinal'], op=step['op'], operand=operand)
                                              for step, operand in consumers[output]]))
    return dict(nodes=sorted({node for nodes in markers.values() for node in nodes}),
                op_counts=dict(counts), rescale_prime_drops=prime_drops,
                operations=operations, boots=boots)


def _audit_allowed_physical_changes(left, right, candidate_audit, baseline, candidate, allowed):
    declarations = {str(k): v for k, v in allowed.items()}
    region_shifts = declarations.pop('__v2_regions__', {})
    out_shifts = declarations.pop('__outputs__', {})
    actual = {}
    observed_nodes = set()
    for old, new in zip(left['boots'], right['boots'], strict=True):
        node = str(old['agent_node'])
        before, after = old['input'], new['input']
        observed_nodes.add(node)
        changes = {}
        if before['level'] != after['level']:
            changes['input_level'] = after['level']
        if abs(before['scale_log2'] - after['scale_log2']) > 1e-10:
            changes['input_scale_log2'] = after['scale_log2']
        if (before['components'] != after['components']
                or any(old['output'][k] != new['output'][k] for k in ('level', 'scale_log2', 'components'))):
            raise ValueError(f'Boot {node} changed a fixed component or output type')
        declared = declarations.get(node, {})
        if (declared.keys() - {'input_level', 'input_scale_log2'}
                or changes.keys() - declared.keys()
                or ('input_level' in declared and declared['input_level'] != after['level'])
                or ('input_scale_log2' in declared
                    and not math.isclose(declared['input_scale_log2'], after['scale_log2'],
                                         rel_tol=0.0, abs_tol=1e-10))):
            raise ValueError(f'Boot {node} physical input differs from its whitelist: {after}')
        if changes:
            actual[node] = changes
    if declarations.keys() - observed_nodes:
        raise ValueError('Physical whitelist includes a Boot missing from the plan')
    groups = candidate_audit.get('v2_reduction_groups', ())
    checked = {}
    for group in groups:
        root = group['root']
        states = []
        for side in (left, right):
            annotated = [op for op in side['operations'] if root in op['nodes']]
            rescale, = (op for op in annotated if op['op'] == 'rescale')
            total, = (op for op in annotated if op['op'] == 'add_cc')
            if (rescale['inputs'][0]['value_id'] != total['output']['value_id']
                    or rescale['inputs'][0]['level'] - rescale['output']['level'] != 1
                    or abs(rescale['output']['scale_log2'] - 40.0) > 1e-10):
                raise ValueError(f'v2 reduction {root} lost its single Rescale to S40')
            for leaf in group['coefficient_products']:
                coefficient, = (op for op in side['operations']
                                if op['op'] == 'mul_cp' and leaf in op['nodes'])
                if coefficient['output']['level'] != total['output']['level']:
                    raise ValueError(f'v2 reduction {root} lost its common coefficient level')
            states.append(rescale['output']['level'])
        shift = states[1] - states[0]
        if shift not in (0, -1):
            raise ValueError(f'v2 reduction {root} shifted by {shift} levels')
        if shift:
            checked[str(root)] = shift
    if {str(k): v for k, v in region_shifts.items()} != checked:
        raise ValueError(f'Observed v2 changes differ from their whitelist: {checked}')
    outputs = []
    for plan in (baseline, candidate):
        by_id = {str(v['id']): v for v in plan['values']}
        outputs.append([by_id[str(vid)] for vid in plan['final_outputs']])
    changes = {}
    for a, b in zip(*outputs, strict=True):
        if b['level'] < max(4, a['level'] - 1) or b['level'] > a['level']:
            raise ValueError('Candidate changes the physical output outside the allowed level range')
        if a['level'] != b['level']:
            changes[str(a['id'])] = b['level']
    if out_shifts != changes:
        raise ValueError(f'Observed output changes differ from their whitelist: {changes}')
    return dict(boots=actual, v2_regions=checked, outputs=changes)


def compare_compiled_plans(baseline, candidate, baseline_audit, candidate_audit, *, require_region=False,
                           allowed_physical_changes=None):
    """Compare deployed arithmetic and plaintext preparation after compilation."""
    def summarize(plan, audit):
        target = plan['target']
        if (target['target_id'], target['world_size'], target['device_counts']) != ('poseidon-ckks-gpu', 1, [1]):
            raise ValueError('Expected a single-device Poseidon GPU RuntimePlan')
        values = {str(value['id']): value for value in plan['values']}
        instructions = [step for phase in ('initialization', 'execution', 'finalization')
                        for step in plan[phase]]
        steps = [step for step in instructions if step['kind'] == 'compute']
        plaintext_preparation_calls = sum(
            step['kind'] in ('encode', 'prepare_plaintext') for step in instructions)
        counts = Counter(step['op'] for step in steps)
        actual_boots = {step['ordinal']: step for step in steps if step['op'] == 'boot'}
        recorded = sorted(audit['boots'], key=lambda row: row['ordinal'])
        if len(actual_boots) != len(recorded) or set(actual_boots) != {row['ordinal'] for row in recorded}:
            raise ValueError('Boot audit does not cover the compiled plan')
        contracts = []
        for row in recorded:
            step = actual_boots[row['ordinal']]
            if ([str(value) for value in step['inputs']] != [str(row['input_id'])]
                    or str(step['output']) != str(row['output_id'])):
                raise ValueError('Boot audit names a different compiled ciphertext')
            args = (row['input_id'], row['output_id'])
            types = [tuple(values[str(value)][field] for field in ('level', 'scale_log2', 'components'))
                     for value in args]
            contracts.append((row['agent_node'], *types, 'slot_mask_ids' in row))
        prime_drops = 0
        for step in steps:
            if step['op'] == 'rescale':
                source, = step['inputs']
                drops = values[str(source)]['level'] - values[str(step['output'])]['level']
                if drops <= 0:
                    raise ValueError('Compiled rescale has an invalid level transition')
                prime_drops += drops
        return dict(compute_calls=len(steps), native_boot_calls=counts['boot'],
                    plaintext_preparation_calls=plaintext_preparation_calls,
                    mul_cp_calls=counts['mul_cp'],mod_switch_calls=counts['mod_switch'],
                    rescale_calls=counts['rescale'], rescale_prime_drops=prime_drops), contracts

    before, old_boots = summarize(baseline, baseline_audit)
    after, new_boots = summarize(candidate, candidate_audit)
    delta = {key: after[key] - before[key] for key in before}
    result = dict(baseline=before, candidate=after, delta=delta,
                  same_boot_contracts=old_boots == new_boots,
                  rescale_work_increased=delta['rescale_calls'] > 0 or delta['rescale_prime_drops'] > 0)
    if require_region:
        left = _compiled_region(baseline, baseline_audit)
        right = _compiled_region(candidate, candidate_audit)
        placement = ('agent_node', 'earth_input', 'earth_consumers')
        left_edges = [[row[key] for key in placement] for row in left['boots']]
        right_edges = [[row[key] for key in placement] for row in right['boots']]
        if left_edges != right_edges or [row[0] for row in old_boots] != [row[0] for row in new_boots]:
            raise ValueError('Compiled plans differ in Agent Boot placement, order or logical consumers')
        if not set(left['nodes']).intersection(right['nodes']):
            raise ValueError('Compiled regions do not share a marked Agent node')
        def immediate(row):
            return Counter((consumer['op'], consumer['operand']) for consumer in row['compiled_consumers'])

        changed_consumers = [before['agent_node'] for before, after in zip(left['boots'], right['boots'])
                             if immediate(before) != immediate(after)]
        regional_delta = {key: right['op_counts'].get(key, 0) - left['op_counts'].get(key, 0)
                          for key in sorted(left['op_counts'].keys() | right['op_counts'].keys())}
        result.update(same_boot_placement=True, changed_immediate_boot_consumers=changed_consumers,
                      region=dict(baseline=left, candidate=right, op_count_delta=regional_delta))
        if allowed_physical_changes is not None:
            result['allowed_physical_changes'] = _audit_allowed_physical_changes(
                left, right, candidate_audit, baseline, candidate, allowed_physical_changes)
    return result


def check_compiled_op_budget(comparison, candidate_audit, *, family):
    delta = comparison['delta']
    masked = len(candidate_audit['masked_boot_sites'])
    shared = {'shared_orth','shared_orth_v2','shared_l1','shared_l1_multi'}
    dual = {'dual_group_orth','dual_group_l1','dual_group_l1_multi'}
    if family not in shared|dual:
        raise ValueError('Expected an audited shared or dual real mask family')
    prep_limit = 0 if family in shared else 16
    checks = dict(mask_sites=masked<=52,mul_cp=delta['mul_cp_calls']<=0,
                  rescale=delta['rescale_calls']<=0,rescale_prime_drops=delta['rescale_prime_drops']<=0,
                  native_boot=delta['native_boot_calls']==0,
                  plaintext_prep=delta['plaintext_preparation_calls']<=prep_limit)
    return dict(passed=all(checks.values()),checks=checks,masked_boot_sites=masked,
                plaintext_prep_limit=prep_limit,delta=delta)


def check_generic_mask_op_budget(base_plan, cand_plan, base_audit, cand_audit, *, max_prep_per_group=16):
    """Check the generic mask budget with the original Boot identities."""
    compared = compare_compiled_plans(base_plan, cand_plan, base_audit, cand_audit)
    fields = ('agent_node', 'earth_input', 'earth_consumers')

    def edges(audit):
        return [tuple(row[field] for field in fields)
                for row in sorted(audit['boots'], key=lambda row: row['ordinal'])]

    def counts(plan):
        return Counter(step.get('op') for phase in ('initialization', 'execution', 'finalization')
                       for step in plan[phase] if step.get('kind') == 'compute')

    old, new = counts(base_plan), counts(cand_plan)
    delta = dict(compared['delta'], mul_cc_calls=new['mul_cc']-old['mul_cc'],
                 rotate_calls=new['rotate']-old['rotate'])
    sites = cand_audit['masked_boot_sites']
    groups = cand_audit['mask_group_count']
    checks = dict(native_boot=delta['native_boot_calls'] == 0, mul_cc=delta['mul_cc_calls'] == 0,
                  rotate=delta['rotate_calls'] == 0, mul_cp=delta['mul_cp_calls'] <= 2*len(sites),
                  rescale=delta['rescale_calls'] <= 2*len(sites),
                  plaintext_prep=delta['plaintext_preparation_calls'] <= max_prep_per_group*groups,
                  source_and_consumers=edges(base_audit) == edges(cand_audit),
                  group_count=1 <= groups <= 4 and len(set(sites)) == len(sites) and bool(sites))
    return dict(passed=all(checks.values()), checks=checks, delta=delta,
                masked_boot_sites=len(sites), mask_groups=groups)


def summarize_transformer_gpu_validation(mode, base_runs, cand_runs, *, imag_base_factor=1.50,
                                         imag_abs_floor=3.5e-3, imag_p95_ceiling=1e-2):
    """Evaluate real error, imaginary error, the original tolerance and security independently."""
    if mode not in ('layer', 'component') or not base_runs or len(base_runs) != len(cand_runs):
        raise ValueError('Expected completed paired Transformer runs')
    fields = ('rel_l2_real', 'padding_max_real', 'padding_max_imag', 'online_seconds',
              'max_abs_imag', 'J_real', 'J_imag', 'J')
    for base, candidate in zip(base_runs, cand_runs, strict=True):
        if base.get('sample_id') != candidate.get('sample_id') or any(
                row.get('clean') is not True or any(
                    field not in row or not math.isfinite(row[field]) or row[field] < 0 for field in fields)
                or row['online_seconds'] <= 0 for row in (base, candidate)):
            raise ValueError('Expected matching clean runs with finite metrics')

    def stats(rows, key):
        numbers = [row[key] for row in rows]
        return dict(median=float(median(numbers)), p95=float(np.quantile(numbers, .95)), max=max(numbers))

    real_base, real_cand = (stats(rows, 'rel_l2_real') for rows in (base_runs, cand_runs))
    time_base, time_cand = (stats(rows, 'online_seconds') for rows in (base_runs, cand_runs))
    padding = {key: max(row[key] for row in cand_runs) for key in ('padding_max_real', 'padding_max_imag')}
    real_checks = dict(median=real_cand['median'] <= 1e-3, p95=real_cand['p95'] <= 2.5e-3,
                       padding=all(value < 1e-5 for value in padding.values()),
                       reduction=real_cand['median'] <= .25*real_base['median'],
                       online=time_cand['median'] <= 1.03*time_base['median'])
    checks = dict(status='PASS' if all(real_checks.values()) else 'FAIL', checks=real_checks,
                  base_rel_l2_real=real_base, candidate_rel_l2_real=real_cand,
                  base_online=time_base, candidate_online=time_cand, **padding)
    for key in ('top1_agreement', 'top5_agreement', 'rel_range_max_real'):
        if all(key in row for row in cand_runs):
            checks[key] = stats(cand_runs, key)
    imag_base, imag_cand = (stats(rows, 'max_abs_imag') for rows in (base_runs, cand_runs))
    limit = max(imag_base_factor*imag_base['median'], imag_abs_floor)
    diffs = [c['max_abs_imag']-b['max_abs_imag'] for b, c in zip(base_runs, cand_runs, strict=True)]
    imag_ok = imag_cand['median'] <= limit and imag_cand['p95'] <= imag_p95_ceiling
    original_passes = sum(max(row['J'], row['J_real'], row['J_imag']) <= 1 for row in cand_runs)
    return dict(mode=mode, tier2_real=checks,
                imag_nonexplosion=dict(status='PASS' if imag_ok else 'FAIL', base=imag_base,
                                       candidate=imag_cand, median_limit=limit, p95_limit=imag_p95_ceiling,
                                       paired_mean_difference=mean(diffs), wins=sum(x < 0 for x in diffs)),
                legacy_tolerance=dict(status='PASS' if original_passes == len(cand_runs) else 'FAIL',
                                      passed_samples=original_passes, samples=len(cand_runs),
                                      **{key: stats(cand_runs, key) for key in ('J_real', 'J_imag', 'J')}),
                security=dict(status='NOT_MET (diagnostic_profile)', combined_modulus_bits=1740,
                              tc128_capacity_bits=438))


def classify_standard_run(run_record, *, max_external_vram_growth_mib=512., min_free_vram_mib=40960.,
                          max_external_gpu_util_pct=5., expected_native_boots=62):
    timings = [run_record.get(key) for key in ('online_seconds','runtime_plan_seconds','cold_seconds')]
    completed = (run_record.get('runner_exit') in (0,1) and run_record.get('stage')=='complete'
                 and run_record.get('decoded_complete') is True
                 and run_record.get('native_boot_calls') == expected_native_boots
                 and all(isinstance(value,(int,float)) and math.isfinite(value) and value>0 for value in timings))
    before,after = run_record.get('gpu_before',{}),run_record.get('gpu_after',{})
    growth = run_record.get('gpu_external_memory_delta_mib')
    if growth is None and isinstance(before.get('processes'),dict) and isinstance(after.get('processes'),dict):
        a,b = before['processes'],after['processes']
        growth = sum(abs(b.get(pid,0)-a.get(pid,0)) for pid in a.keys()|b.keys())
    if growth is None:
        memory = before.get('memory_free_mib',-1)
        quiet_memory = (memory>=min_free_vram_mib
                        and abs(after.get('memory_free_mib',math.inf)-memory)<=max_external_vram_growth_mib)
    else:
        quiet_memory = 0<=growth<=max_external_vram_growth_mib
    clean = completed and quiet_memory and 0<=before.get('utilization_percent',math.inf)<=max_external_gpu_util_pct
    return dict(execution_completed=completed,original_tolerance_passed=bool(run_record.get('passed')),
                clean=clean,needs_retry=not clean)


def summarize_multisample_validation(ref_records, base_runs, c1_runs, cand_runs):
    """Report the Tier-2, frozen slot tolerance and security verdicts for val20."""
    refs = {row['index']:row for row in ref_records}
    if (len(ref_records)!=20 or len(refs)!=20 or any(not 9000<=index<10000 for index in refs)
            or Counter(row['label'] for row in refs.values())!=dict.fromkeys(range(10),2)):
        raise ValueError('Expected the frozen class-balanced 20-image held-out cohort')
    fields = ('rel_range_max_real','rel_l2_real','max_abs_real','max_abs_imag',
              'padding_max_real','padding_max_imag','legacy_J_real','legacy_J_imag','legacy_J',
              'online_seconds','runtime_plan_seconds','cold_seconds')
    results = {}
    for side,runs in (('Base',base_runs),('C1',c1_runs),('C3',cand_runs)):
        rows = {row['index']:row for row in runs}
        if len(runs)!=20 or refs.keys()!=rows.keys() or any(not classify_standard_run(row)['clean'] for row in runs):
            raise ValueError(f'{side} needs one complete clean run for every frozen sample')
        stats = {}
        for field in fields:
            values = np.asarray([row[field] for row in rows.values()],dtype=np.float64)
            if not np.isfinite(values).all() or np.any(values<0):
                raise ValueError(f'{side} has invalid {field} evidence')
            stats[field] = dict(median=float(np.median(values)),p95=float(np.quantile(values,.95)),
                                max=float(values.max()))
        correct_ref = sum(row['pred_ref']==row['label'] for row in refs.values())
        match = sum(rows[index]['pred_ckks']==ref['pred_ref'] for index,ref in refs.items())
        correct = sum(rows[index]['pred_ckks']==ref['label'] for index,ref in refs.items())
        results[side] = dict(stats,correct_ref=correct_ref,correct_ckks=correct,argmax_match=match,
                             accuracy_ref=correct_ref/20,accuracy_ckks=correct/20,argmax_match_rate=match/20,
                             original_tolerance_passed=all(row['legacy_J']<=1. for row in runs),
                             original_tolerance_passed_images=sum(row['legacy_J']<=1. for row in runs))
    base,old,new = (results[side] for side in ('Base','C1','C3'))
    new_relative = new['rel_range_max_real']['median']
    old_relative = old['rel_range_max_real']['median']
    wins_c1 = new_relative<=.50*old_relative if old_relative>4.e-4 else (
        new_relative<=old_relative and new['max_abs_real']['median']<old['max_abs_real']['median'])
    checks = dict(argmax=new['argmax_match']>=19,accuracy=new['correct_ckks']>=new['correct_ref']-1,
                  range_median=new_relative<=1.e-3,range_max=new['rel_range_max_real']['max']<=2.5e-3,
                  l2_median=new['rel_l2_real']['median']<=1.e-3,l2_max=new['rel_l2_real']['max']<=2.5e-3,
                  vs_base=new_relative<=.25*base['rel_range_max_real']['median'],vs_c1=wins_c1,
                  padding=all(new[field]['max']<1e-5 for field in ('padding_max_real','padding_max_imag')),
                  imaginary=new['max_abs_imag']['median']<=1.05*old['max_abs_imag']['median'],
                  online=new['online_seconds']['median']<=1.03*old['online_seconds']['median'])
    return dict(tier2_verdict='TIER2_PASS' if all(checks.values()) else 'TIER2_FAIL',tier2_checks=checks,
                original_tolerance_passed=new['original_tolerance_passed'],
                security_admission='NOT_MET (diagnostic_profile)',summary=results)


def select_confirm_cifar_indices(labels, *, per_class=5, anchor_per_class=1):
    """Select the first records per class from the fixed confirmation shard."""
    labels = np.asarray(labels)
    if labels.shape!=(1000,) or not np.isin(labels,range(10)).all():
        raise ValueError('Expected 1000 confirmation labels in the range 0..9')
    if (any(isinstance(count,bool) or not isinstance(count,(int,np.integer))
            for count in (per_class,anchor_per_class)) or not 1<=anchor_per_class<=per_class):
        raise ValueError('Expected 1 <= anchor_per_class <= per_class')
    selected = [np.flatnonzero(labels==label)[:per_class] for label in range(10)]
    if any(len(indices)!=per_class for indices in selected):
        raise ValueError('Every confirmation class needs the specified number of records')
    return dict(confirm=sorted(8000+int(index) for indices in selected for index in indices),
                anchor=sorted(8000+int(index) for indices in selected for index in indices[:anchor_per_class]))


def summarize_confirm_validation(ref_records, cand_runs, anchor_base_runs, anchor_c1_runs, *,
                                 imag_base_factor=1.50, imag_abs_floor=3.5e-3, imag_p95_ceiling=1.0e-2):
    """Evaluate a frozen candidate on confirm50 and the paired anchor10 subset."""
    refs = {row.get('index'):row for row in ref_records}
    if (len(ref_records)!=50 or len(refs)!=50 or any(type(index) is not int or not 8000<=index<9000 for index in refs)
            or Counter(row.get('label') for row in refs.values())!=dict.fromkeys(range(10),5)):
        raise ValueError('Expected the balanced 50-image confirmation cohort')

    def clean_index(runs, size, side):
        indexed = {row.get('index'):row for row in runs}
        if (len(runs)!=size or len(indexed)!=size or not indexed.keys()<=refs.keys()
                or any(not classify_standard_run(row)['clean'] for row in runs)):
            raise ValueError(f'{side} needs one complete clean run per prescribed image')
        return indexed

    full = clean_index(cand_runs,50,'C3')
    base = clean_index(anchor_base_runs,10,'Base anchor')
    c1 = clean_index(anchor_c1_runs,10,'C1 anchor')
    if base.keys()!=c1.keys() or Counter(refs[index]['label'] for index in base)!=dict.fromkeys(range(10),1):
        raise ValueError('Expected the same balanced confirmation anchors for Base and C1')
    if any('is_anchor' in row for row in ref_records) and {i for i,row in refs.items() if row.get('is_anchor') is True}!=base.keys():
        raise ValueError('Anchor runs differ from the confirmation manifest')
    cand = {index:full[index] for index in base}
    fields = ('rel_range_max_real','rel_l2_real','max_abs_real','max_abs_imag',
              'padding_max_real','padding_max_imag','legacy_J_real','legacy_J_imag','legacy_J',
              'online_seconds','runtime_plan_seconds','cold_seconds')

    def stats(rows):
        result = {}
        for key in fields:
            values = np.asarray([row.get(key) for row in rows.values()],dtype=np.float64)
            if values.shape!=(len(rows),) or not np.isfinite(values).all() or np.any(values<0.):
                raise ValueError(f'Invalid confirmation metrics for {key}')
            result[key] = dict(median=float(np.median(values)),p95=float(np.quantile(values,.95)),
                               max=float(values.max()),mean=float(values.mean()))
        disagreements = []
        correct_ref = correct_ckks = 0
        for index,row in sorted(rows.items()):
            ref = refs[index]
            old,new,label = ref.get('pred_ref'),row.get('pred_ckks'),ref['label']
            margin = ref.get('margin_ref')
            if (old not in range(10) or new not in range(10) or not isinstance(margin,(int,float))
                    or not math.isfinite(margin) or margin<0):
                raise ValueError(f'Invalid classification evidence at confirmation index {index}')
            correct_ref += old==label
            correct_ckks += new==label
            if new!=old:
                disagreements.append(dict(index=index,label=label,pred_ref=old,pred_ckks=new,
                                          margin_ref=margin,max_abs_real=row['max_abs_real']))
        count = len(rows)
        matched = count-len(disagreements)
        return dict(result,count=count,argmax_match=matched,correct_ref=correct_ref,correct_ckks=correct_ckks,
                    argmax_match_rate=matched/count,accuracy_ref=correct_ref/count,accuracy_ckks=correct_ckks/count,
                    disagreed_indices=[row['index'] for row in disagreements],disagreements=disagreements)

    confirm = stats(full)
    anchors = {side:stats(rows) for side,rows in (('Base',base),('C1',c1),('C3',cand))}
    diagnostics = {}
    for side,rows in (('Base',base),('C1',c1)):
        difference = np.array([cand[index]['max_abs_imag']-rows[index]['max_abs_imag'] for index in sorted(base)])
        average,sd = float(difference.mean()),float(difference.std(ddof=1))
        diagnostics[side] = dict(mean_diff=average,std_diff=sd,t_statistic=average/(sd/math.sqrt(len(base))) if sd else None,
                                 wins=int(np.count_nonzero(difference<0.)),pairs=len(base))
    anchors['imag_anchor_diagnostics'] = diagnostics
    real = confirm['rel_range_max_real']
    l2 = confirm['rel_l2_real']
    imag = confirm['max_abs_imag']
    imag_limit = max(imag_base_factor*anchors['Base']['max_abs_imag']['median'],imag_abs_floor)
    candidate_range = anchors['C3']['rel_range_max_real']['median']
    c1_range = anchors['C1']['rel_range_max_real']['median']
    wins_c1 = candidate_range<=.50*c1_range if c1_range>4.e-4 else (
        candidate_range<=c1_range and anchors['C3']['max_abs_real']['median']<anchors['C1']['max_abs_real']['median'])
    checks = dict(argmax=confirm['argmax_match']>=49,accuracy=confirm['correct_ckks']>=confirm['correct_ref']-1,
                  range_median=real['median']<=1.e-3,range_p95=real['p95']<=2.5e-3,range_max=real['max']<=5.e-3,
                  l2_median=l2['median']<=1.e-3,l2_p95=l2['p95']<=2.5e-3,l2_max=l2['max']<=5.e-3,
                  padding=all(confirm[key]['max']<1.e-5 for key in ('padding_max_real','padding_max_imag')),
                  imag_median=imag['median']<=imag_limit,imag_p95=imag['p95']<=imag_p95_ceiling,
                  anchor_vs_base=candidate_range<=.25*anchors['Base']['rel_range_max_real']['median'],
                  anchor_vs_c1=wins_c1,anchor_online=anchors['C3']['online_seconds']['median']<=1.03*anchors['C1']['online_seconds']['median'])
    passed_images = sum(row['legacy_J']<=1. for row in full.values())
    return dict(confirm_tier2_verdict='CONFIRM_TIER2_PASS' if all(checks.values()) else 'CONFIRM_TIER2_FAIL',
                confirm_tier2_checks=checks,original_tolerance_passed=passed_images==50,
                original_tolerance_passed_images=passed_images,security_admission='NOT_MET (diagnostic_profile)',
                confirm50=confirm,anchor10=anchors,imag_median_limit=imag_limit,imag_p95_ceiling=imag_p95_ceiling)


def summarize_paired_runs(base_runs, cand_runs, *, tol_real_abs=AGENT_ATOL,
                          tol_real_rel=AGENT_RTOL, tol_imag_abs=AGENT_ATOL,
                          real_factor=1.05, imag_factor=.50, require_median_pair_ratio=True,
                          extension_max_real_factor=None):
    if len(base_runs) != len(cand_runs) or len(base_runs) not in (3, 5):
        raise ValueError('A completed comparison requires three or five pairs')
    if tol_imag_abs != AGENT_ATOL:
        raise ValueError('Paired validation uses the frozen imaginary tolerance')
    pairs = list(zip(base_runs, cand_runs))
    for old, new in pairs:
        if any((row['atol'], row['rtol']) != (tol_real_abs, tol_real_rel) for row in (old, new)):
            raise ValueError('Paired reports use a different frozen tolerance')
    ratios = [new['max_normalized_error'] / old['max_normalized_error'] if old['max_normalized_error']
              else (math.inf if new['max_normalized_error'] else 1.) for old, new in pairs]
    wins = sum(ratio < 1 for ratio in ratios)
    stat_fields = ('max_abs_error', 'max_imag_error', 'max_normalized_error',
                   'online_seconds', 'runtime_plan_seconds', 'cold_seconds')
    stat_fields += tuple(field for field in ('J_real', 'J_imag')
                         if all(field in row for pair in pairs for row in pair))
    stats = {label: {field: dict(median=median(x[field] for x in rows),
                                mean=mean(x[field] for x in rows),
                                interval=[min(x[field] for x in rows), max(x[field] for x in rows)])
                     for field in stat_fields}
             for label, rows in (('baseline', base_runs), ('candidate', cand_runs))}
    old, new = stats['baseline'], stats['candidate']
    robust = (wins == 3 and new['max_normalized_error']['interval'][1]
              < old['max_normalized_error']['interval'][0]) if len(pairs) == 3 else (
                  wins >= 4 and max(ratios) < .75
                  and (not require_median_pair_ratio or median(ratios) <= .50))
    half = all(new[key]['median'] <= factor * old[key]['median'] for key, factor in
               (('max_normalized_error', .50), ('max_imag_error', imag_factor), ('max_abs_error', real_factor)))
    real_extension_passed = (extension_max_real_factor is None
                             or new['max_abs_error']['median']
                             <= extension_max_real_factor * old['max_abs_error']['median'])
    return dict(pairs=len(pairs), stats=stats,
                normalized_error_ratios=[ratio if math.isfinite(ratio) else None for ratio in ratios],
                needs_more_pairs=len(pairs) == 3 and (.40 < median(ratios) <= .65
                                                     or (wins < 3 and real_extension_passed)),
                half_error_passed=half and robust,
                original_tolerance_passed=all(row['passed'] for row in cand_runs),
                security_admission='NOT_MET (diagnostic_profile)')


def local_real_gate(base_real, cand_real, peak):
    """Apply the frozen absolute or baseline-relative limit at a masked Boot."""
    if any(not math.isfinite(value) or value < 0 for value in (base_real, cand_real, peak)):
        raise ValueError('Expected nonnegative finite Boot errors and a plaintext peak')
    absolute = 6.0e-5
    if base_real <= absolute:
        limit, branch = absolute, 'low_baseline_abs'
    else:
        limit = min(.50 * base_real, AGENT_ATOL + AGENT_RTOL * peak)
        branch = 'high_baseline_halved_and_tol'
    return dict(base_real=base_real, cand_real=cand_real, local_limit=limit,
                rule_branch=branch, passed=cand_real <= limit)


def reassess_step4(attribution, observed, audit):
    """Reapply Step 4 to existing observations for the same compiled candidate."""
    enabled = {str(site) for site in audit['masked_boot_sites']}
    local = observed['local']
    baseline = attribution['by_site']
    expected = {str(row['agent_node']) for row in audit['boots']}
    if (observed['native_boot_calls'] != 62 or len(expected) != 62 or set(local) != expected
            or set(baseline) != expected or not enabled
            or enabled != {site for site, row in local.items() if row['masked']}):
        raise ValueError('The observations and frozen audit must cover the same Boot sites')
    checks = {}
    for site in sorted(enabled, key=int):
        peak = baseline[site]['M']
        checks[site] = dict(plaintext_peak=peak, **local_real_gate(
            baseline[site]['max_real_abs'], local[site]['real'], peak))
    pressure = {}
    modes = ('P-Indep', 'P-Block-block', 'P-Block-stage')
    if set(observed['pressure']) != set(modes):
        raise ValueError('Expected all three observed perturbation modes')
    for name in modes:
        row = observed['pressure'][name]
        base = np.asarray(row['baseline_J'], dtype=np.float64)
        trial = np.asarray(row['candidate_J'], dtype=np.float64)
        if any(a.shape != (64,) or not np.isfinite(a).all() or np.any(a < 0)
               for a in (base, trial)):
            raise ValueError('Expected 64 complete observed perturbation pairs')
        base_p95, cand_p95 = (float(np.quantile(a, .95)) for a in (base, trial))
        wins = int(np.count_nonzero(trial < base))
        pressure[name] = dict(base_Q95=base_p95, candidate_Q95=cand_p95, wins=wins,
                              passed=cand_p95 <= .50 * base_p95 and wins >= 58)
    rejected = [int(site) for site, row in checks.items() if not row['passed']]
    legacy_exceeds = [int(site) for site, row in checks.items() if row['cand_real'] > 6.0e-5]
    increased = [int(site) for site, row in checks.items() if row['cand_real'] > row['base_real']]
    return dict(accepted=not rejected and all(row['passed'] for row in pressure.values()),
                local=checks, local_rejected=rejected, legacy_absolute_exceeds=legacy_exceeds,
                real_increased=increased, pressure=pressure)


def _read_observer_vectors(observation, slots):
    phases, outputs = {}, {}
    with (observation / 'capture.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            phases[row['ordinal'], row['phase']] = row
            if row['phase'] in ('output', 'input'):
                outputs[str(row['id'])] = row
    raw = np.memmap(observation / 'capture.f64', mode='r', dtype='<c16')

    def decode(record, expected_id):
        if (str(record['id']) != str(expected_id) or record['slots'] != slots
                or record['offset'] % 16 or record['offset'] < 0):
            raise ValueError('A captured ciphertext does not match its audited endpoint')
        offset = record['offset'] // 16
        result = raw[offset:offset + slots]
        if result.shape != (slots,) or not np.isfinite(result).all():
            raise ValueError('The observed ciphertext requires a complete finite slot vector')
        return result

    return phases, outputs, decode


def observed_boot_residuals(audit, observation, slots):
    """Read one observer capture in original logical units at every Agent Boot."""
    phases, outputs, decode = _read_observer_vectors(observation, slots)
    residuals = {}
    for row in audit['boots']:
        node, ordinal = row['agent_node'], row['ordinal']
        if node in residuals:
            raise ValueError('The audit lists the same Agent Boot twice')
        if 'mask_source_id' in row:
            source, restored = str(row['mask_source_id']), str(row['mask_restore_id'])
            before, after = decode(outputs[source], source), decode(outputs[restored], restored)
        else:
            if 'slot_mask_ids' in row or row.get('gain_k'):
                raise ValueError('Wrapped Boot attribution needs both audited logical capture endpoints')
            before = decode(phases[ordinal, 'boot_input'], row['input_id'])
            after = decode(phases[ordinal, 'output'], row['output_id'])
        residuals[node] = after - before
    if len(residuals) != 62:
        raise ValueError('Expected 62 observed Agent Boot residuals')
    return residuals


def attribute_real_logits(fixture, audit, observation, *, gradients=None):
    reference, = [np.asarray(r['values'], dtype=np.float64) for r in fixture['expected_outputs']]
    if reference.shape != (8192,) or not np.isfinite(reference).all():
        raise ValueError('Expected one frozen finite 8192-slot output')
    decoded, = read(observation / 'decoded.json')['outputs']
    actual = np.asarray(decoded['real'], dtype=np.float64)
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError('Expected one complete observed logit output')
    tolerance = AGENT_ATOL + AGENT_RTOL * np.abs(reference)
    signed_error = actual - reference
    residuals = observed_boot_residuals(audit, observation, len(reference))
    sites = {}
    for node, delta in residuals.items():
        dc = float(delta.real.mean())
        summary = dict(dc=dc, max_abs_real=float(np.max(np.abs(delta.real))),
                       max_abs_imag=float(np.max(np.abs(delta.imag))))
        if gradients is not None:
            gradient = gradients[str(node)]
            if gradient.shape != (10, len(reference)) or not np.isfinite(gradient).all():
                raise ValueError('Expected ten finite frozen gradients for each Boot')
            summary['predicted_dc_logits'] = (dc * gradient.sum(axis=1)).tolist()
            summary['predicted_spatial_logits'] = (gradient @ (delta.real - dc)).tolist()
        sites[node] = summary
    return dict(logits=[dict(slot=i, reference=float(reference[i]), denominator=float(tolerance[i]),
                             signed_real_error=float(signed_error[i]),
                             normalized_real_error=float(abs(signed_error[i]) / tolerance[i]))
                        for i in range(10)],
                worst_normalized_real_slot=int(np.argmax(np.abs(signed_error) / tolerance)),
                worst_absolute_real_slot=int(np.argmax(np.abs(signed_error))), sites=sites)


def r12_real_residual_components(activation, residual, mask=None):
    """Split one real residual using the R12 column-balanced joint fit."""
    x = np.asarray(activation, dtype=np.float64)
    y = np.asarray(residual, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected matched finite activation and residual vectors')
    columns = [np.ones_like(x), x, x ** 2, x ** 3]
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float64)
        if mask.shape != x.shape or not np.all(np.abs(mask) == 1) or mask.sum() != 0:
            raise ValueError('Expected the actual balanced sign mask')
        columns.append(mask)
    design = np.column_stack(columns)
    norms = np.linalg.norm(design, axis=0)
    active = norms > 1e-15
    scaled = np.divide(design, norms, out=np.zeros_like(design), where=active)
    fit, _, rank, singular = np.linalg.lstsq(scaled, y, rcond=1e-12)
    coefficients = np.divide(fit, norms, out=np.zeros_like(fit), where=active)
    parts = dict(Even_DC=coefficients[0] * columns[0] + coefficients[2] * columns[2],
                 Odd_1=coefficients[1] * columns[1],
                 Odd_3=coefficients[3] * columns[3],
                 MaskMod=np.zeros_like(x) if mask is None else coefficients[4] * mask,
                 Residual=y - design @ coefficients)
    reconstruction_error = float(np.max(np.abs(sum(parts.values()) - y)))
    if reconstruction_error > 1e-12:
        raise ValueError('CF-5 residual components do not reconstruct the measured residual')
    condition = float(singular[0] / singular[-1]) if rank == design.shape[1] else None
    return parts, dict(rank=int(rank), columns=design.shape[1], condition=condition,
                       coefficients=coefficients.tolist(), reconstruction_error=reconstruction_error)


def _r12_output_views(reference, error):
    error = np.asarray(error)
    re = np.abs(error.real) / (AGENT_ATOL + AGENT_RTOL * np.abs(reference))
    im = np.abs(error.imag) / AGENT_ATOL
    joint = np.maximum(re, im)
    if error.shape != reference.shape or not np.isfinite(joint).all():
        raise ValueError('Expected finite residuals in all frozen output slots')

    def describe(index):
        return dict(slot=index, signed_real=float(error[index].real),
                    signed_imag=float(error[index].imag), J_real=float(re[index]),
                    J_imag=float(im[index]), J=float(joint[index]))

    return dict(slot_2=describe(2), slot_6=describe(6), logits=[describe(i) for i in range(10)],
                worst_normalized=describe(int(joint.argmax())),
                worst_absolute=describe(int(np.abs(error).argmax())),
                worst_absolute_real=describe(int(np.abs(error.real).argmax())),
                worst_absolute_imag=describe(int(np.abs(error.imag).argmax())),
                J_real=float(re.max()), J_imag=float(im.max()), J=float(joint.max()))


def attribute_c1_residuals(reference, actual, residuals, activations, masks, replay, *,
                           wrapper_parts, quantized_output, v52, tail_output):
    """Evaluate the ordered R12 controls using an independent slot replay."""
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.complex128)
    if reference.shape != (8192,) or len(residuals) != 62 or set(residuals) != set(activations):
        raise ValueError('Expected one frozen ResNet20 output and 62 aligned Boot residuals')
    report = {}
    full = replay(residuals)
    report['CF-1'] = dict(full=_r12_output_views(reference, full-reference),
                          nonboot=_r12_output_views(reference, actual-full))
    real = {s: delta.real for s, delta in residuals.items()}
    imag = {s: 1j * delta.imag for s, delta in residuals.items()}
    real_output, imag_output = replay(real), replay(imag)
    report['CF-2'] = dict(real_only=_r12_output_views(reference, real_output-reference),
                          imag_only=_r12_output_views(reference, imag_output-reference),
                          imag_given_real=_r12_output_views(reference, full-real_output))

    def views(deltas):
        return _r12_output_views(reference, replay(deltas)-reference)

    report['CF-3'] = dict(
        DC_only=views({s: float(delta.mean()) for s, delta in real.items()}),
        ZeroMean_only=views({s: delta-delta.mean() for s, delta in real.items()}),
        Masked52_only=views({s: delta for s, delta in real.items() if s in masks}),
        Unmasked10_only=views({s: delta for s, delta in real.items() if s not in masks}),
        Boot22616_only=views({22616: real[22616]}),
    )
    leave_one_out = {}
    for site in real:
        without = replay({s: delta for s, delta in real.items() if s != site})
        leave_one_out[site] = _r12_output_views(reference, real_output-without)
    report['CF-4'] = leave_one_out

    fits = {s: r12_real_residual_components(activations[s], delta, masks.get(s))
            for s, delta in real.items()}
    parts = {key: views({s: fit[0][key] for s, fit in fits.items()})
             for key in ('Odd_1', 'Odd_3', 'Even_DC', 'MaskMod', 'Residual')}
    odd = {s: fit[0]['Odd_1'] + fit[0]['Odd_3'] for s, fit in fits.items()}
    parts['Odd_total'] = views(odd)
    parts['Odd_total_without_22616'] = views({s: delta for s, delta in odd.items() if s != 22616})
    parts['Real_without_22616'] = views({s: delta for s, delta in real.items() if s != 22616})
    report['CF-5'] = dict(parts=parts, fits={s: fit[1] for s, fit in fits.items()})

    report['CF-6'] = dict(quantized_plaintexts=_r12_output_views(reference, quantized_output-reference),
                          wrapper_sites=wrapper_parts)

    sum_single = np.zeros_like(reference, dtype=np.complex128)
    for site, delta in real.items():
        sum_single += replay({site: delta}) - reference
    report['CF-7'] = dict(
        nonlinear=_r12_output_views(reference, real_output-reference-sum_single),
        restore_main=_r12_output_views(reference, replay(residuals, cut=v52['main_id'])-reference),
        restore_skip=_r12_output_views(reference, replay(residuals, cut=v52['skip_id'])-reference),
        remaining_after_tail_replay=_r12_output_views(reference, actual-tail_output),
    )
    report['actual'] = _r12_output_views(reference, actual-reference)
    report['last_boot_dc'] = float(np.mean(real[22616]))
    j_actual, j_replayed = report['actual']['J_real'], report['CF-1']['full']['J_real']
    e2, e6 = (report['actual'][key]['signed_real'] for key in ('slot_2', 'slot_6'))
    gap2, gap6 = (abs(report['CF-1']['nonboot'][key]['signed_real']) for key in ('slot_2', 'slot_6'))
    report['replay_check'] = dict(
        j_real_relative_gap=abs(j_replayed-j_actual)/max(j_actual,1.0),
        slot_2_abs_gap=gap2, slot_6_abs_gap=gap6,
        matches=(abs(j_replayed-j_actual)/max(j_actual,1.0) <= .10 and
                 gap2 <= max(5e-4,.15*abs(e2)) and gap6 <= max(1e-3,.15*abs(e6))),
        nonboot_over_40_percent=gap2 > .40*abs(e2) or gap6 > .40*abs(e6),
    )
    return report


def r12_phase0_decision(observations, persistent, variation):
    if len(observations) != 2:
        raise ValueError('Expected two independent C1 observations')
    site = persistent['CF-4'][22616]
    dc = persistent['last_boot_dc']
    slot6 = abs(site['slot_6']['signed_real'])
    if all(row['replay_check']['nonboot_over_40_percent'] for row in observations):
        return dict(stop='S0-A', slot2_floor_flags=[], persistent_22616_dc=dc, persistent_22616_slot6=slot6)
    if abs(dc) < 1e-4 or slot6 < .008:
        return dict(stop='S0-B1', slot2_floor_flags=[], persistent_22616_dc=dc, persistent_22616_slot6=slot6)
    flags = []
    parts = persistent['CF-5']['parts']
    remaining = parts['Real_without_22616']
    rest2 = abs(remaining['slot_2']['signed_real'])
    odd2 = abs(parts['Odd_total_without_22616']['slot_2']['signed_real'])
    varied = remaining['J_real'] < .30*355.96 and variation['CF-2']['real_only']['J_real'] > .40*355.96
    coupled = any(abs(row['CF-2']['imag_only']['slot_2']['signed_real'])
                  > .60*abs(row['actual']['slot_2']['signed_real']) for row in observations)
    if varied or coupled:
        flags.append('random_or_imag_coupled')
    if rest2 > 0 and odd2 >= .60*rest2:
        flags.append('odd_order_invariant')
    return dict(stop=None, slot2_floor_flags=flags, persistent_22616_dc=dc, persistent_22616_slot6=slot6)


class _R12Replay:
    """Replay packed RuntimePlan slots with residuals on the audited logical edges."""

    _BINARY = dict(add_cc=np.add, add_cp=np.add, sub_cc=np.subtract, sub_cp=np.subtract,
                   mul_cc=np.multiply, mul_cp=np.multiply)
    _IDENTITY = {'boot', 'relinearize', 'mod_switch', 'rescale'}

    def __init__(self, plan, bundle, fixture, audit, alignment):
        self.slots = fixture['context']['poly_degree'] // 2
        self.steps = [step for phase in ('initialization', 'execution', 'finalization') for step in plan[phase]]
        self.final, = map(str, plan['final_outputs'])
        self.join = alignment['v52']
        self.bindings = alignment['boot_bindings']
        self.mask_pairs = {str(row['agent_node']): tuple(map(str,row['slot_mask_ids'])) for row in audit['boots']
                           if 'slot_mask_ids' in row}
        self.native_internal_sites = set(alignment['native_internal_sites'])
        actual_ids = {str(row['agent_node']) for row in audit['boots']}
        if set(self.bindings) != actual_ids or len(actual_ids) != 62:
            raise ValueError('Expected 62 aligned Boot sites')
        self.inputs = {str(identifier): self._vector(row['values'])
                       for identifier, row in zip(plan['external_inputs'],fixture['inputs'],strict=True)}
        manifest = read(bundle/'manifest.json')
        if plan['format_version'] != 5 or manifest['bundle_format_version'] != 2:
            raise ValueError('Expected the audited RuntimePlan and packed Float64 bundle formats')
        packed = np.memmap(bundle/'data.bin', mode='r', dtype='<f8')
        spans = {}
        for row in manifest['blobs']:
            start, size = row['offset'], row['byte_length']
            if start % 8 or start < 0 or size != self.slots*8:
                raise ValueError('Expected aligned full-slot plaintexts')
            spans[row['content']] = packed[start//8:(start+size)//8]
        self.plains = {}
        for row in self.steps:
            if row['kind'] not in ('encode','prepare_plaintext'):
                continue
            payload = row['payload']
            if payload['kind'] not in ('inline','bundle'):
                raise ValueError('Unsupported plaintext payload')
            value = payload['values'] if payload['kind'] == 'inline' else spans[payload['content']]
            self.plains[str(row['output'])] = self._vector(value)
        self.masks = {int(site): self.plains[pre] for site, (pre, _) in self.mask_pairs.items()}
        self.injection_points = {str(row['logical_output_id']):int(site) for site, row in self.bindings.items()}
        if len(self.injection_points) != 62:
            raise ValueError('Ambiguous Boot residual injection points')
        self.primal = {}
        self.ideal = self({}, record=True)
        self.activations = {int(s):self.primal[str(row['logical_input_id'])].real
                            for s, row in self.bindings.items()}
        self.quantized = self({}, plaintexts=self._quantized_plaintexts(plan,audit))

    def _vector(self, value):
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (self.slots,) or not np.isfinite(value).all():
            raise ValueError('Expected one complete finite plaintext slot vector')
        return value

    def _quantized_plaintexts(self, plan, audit):
        if __package__:
            from .poseidon_gpu_boot import _canonical_plaintext_roundtrip
        else:
            from poseidon_gpu_boot import _canonical_plaintext_roundtrip
        targets = {value for pair in self.mask_pairs.values() for value in pair}
        by_id = {str(row['output']): row for row in self.steps if row['kind']=='compute'}
        coefficients = {site for group in audit['v2_reduction_groups'] for site in group['coefficient_products']}
        matched = set()
        for row in audit['region_values']:
            node = row['node']
            op = by_id.get(str(row['value_id']))
            if node in coefficients and op and op['op']=='mul_cp':
                targets.add(str(op['inputs'][1]))
                matched.add(node)
        if len(matched) != 56 or matched != coefficients:
            raise ValueError('Missing the 56 audited v2 coefficient products')
        scale = {str(row['id']): row['scale_log2'] for row in plan['values'] if str(row['id']) in targets}
        return {key: _canonical_plaintext_roundtrip(self.plains[key],2.0**scale[key]) for key in targets}

    def __call__(self, deltas, *, cut=None, replacement=None, record=False, plaintexts=None):
        live = self.inputs.copy()
        plaintexts = {} if plaintexts is None else plaintexts
        keep = {str(row['logical_input_id']) for row in self.bindings.values()}
        keep.update(str(self.join[k]) for k in ('main_id','skip_id','output_id'))
        if record:
            self.primal.update({k:v for k,v in live.items() if k in keep})
        for row in self.steps:
            kind = row['kind']
            if kind == 'release':
                del live[str(row['value'])]
            elif kind in ('transfer','replicate'):
                source, = row['inputs']
                for out in map(str,row['outputs']):
                    live[out] = live[str(source)]
                    if record and out in keep:
                        self.primal[out] = live[out]
            elif kind in ('encode','prepare_plaintext'):
                out = str(row['output'])
                live[out] = plaintexts.get(out,self.plains[out])
            elif kind == 'compute':
                out, op = str(row['output']), row['op']
                args = [self.primal[str(v)] if str(v)==str(cut) and row['ordinal']==self.join['ordinal']
                        else live[str(v)] for v in row['inputs']]
                if op in self._BINARY:
                    value = self._BINARY[op](*args)
                elif op == 'rotate':
                    value = np.roll(args[0],-row['attrs']['steps'])
                elif op == 'negate':
                    value = -args[0]
                elif op in self._IDENTITY:
                    value = args[0]
                else:
                    raise ValueError(f'Unexpected replay operator {op}')
                if out in self.injection_points:
                    delta = deltas.get(self.injection_points[out])
                    if delta is not None:
                        value = value + delta
                if replacement is not None and out == str(self.join['output_id']):
                    value = replacement
                live[out] = value
                if record and out in keep:
                    self.primal[out] = value
            elif kind != 'fence':
                raise ValueError(f'Unexpected replay instruction {kind}')
        return live[self.final]

    def observation(self, path, audit, fixture):
        report = read(path/'report.json')
        with (path/'gpu.csv.rank0.csv').open(newline='') as stream:
            check_fixture(fixture,report,read(path/'decoded.json'),audit,csv.DictReader(stream))
        decoded, = read(path/'decoded.json')['outputs']
        actual = np.asarray(decoded['real']) + 1j*np.asarray(decoded['imaginary'])
        phases, outputs, decode = _read_observer_vectors(path,self.slots)

        def output(value):
            return decode(outputs[str(value)],value)

        wrappers, residuals = {}, {}
        for key, row in self.bindings.items():
            site = int(key)
            if site in self.masks:
                before, after = (output(row[k]) for k in ('logical_input_id','logical_output_id'))
                if site in self.native_internal_sites:
                    boot_input = decode(phases[row['ordinal'],'boot_input'],row['input_id'])
                    boot_output = output(row['output_id'])
                    mask = self.masks[site]
                    parts = dict(pre=mask * boot_input - before, native=mask * (boot_output-boot_input),
                                 post=after-mask*boot_output)
                    if np.max(np.abs(sum(parts.values())-(after-before))) > 1e-12:
                        raise ValueError('Wrapper residuals do not reconstruct the observed logical Boot')
                    wrappers[site] = parts
            else:
                before = decode(phases[row['ordinal'],'boot_input'],row['input_id'])
                after = output(row['output_id'])
            residuals[site] = after-before
        return dict(actual=actual, residuals=residuals, wrappers=wrappers,
                    joins={k:output(self.join[k]) for k in ('main_id','skip_id','output_id')})


def _r12_observation_report(plan, bundle, fixture, audit, alignment, observations):
    if len(observations) != 2:
        raise ValueError('Expected two independent C1 observations')
    replay = _R12Replay(plan,bundle,fixture,audit,alignment)
    expected, = fixture['expected_outputs']
    reference = np.asarray(expected['values'], dtype=np.float64)
    if not np.all(np.abs(replay.ideal-reference) <= 1e-12 + 1e-12*np.abs(reference)):
        raise ValueError('The ideal RuntimePlan does not reproduce the frozen reference')
    first, second = [replay.observation(path,audit,fixture) for path in observations]

    def payload(a,b,sign):
        return (a+sign*b)/2

    def combined(sign):
        actual = payload(first['actual'],second['actual'],sign)
        joins = {key:payload(first['joins'][key],second['joins'][key],sign) for key in first['joins']}
        if sign == -1:
            actual += reference
            joins = {key:value+replay.primal[str(replay.join[key])] for key,value in joins.items()}
        return dict(actual=actual,joins=joins,
                    residuals={s:payload(first['residuals'][s],second['residuals'][s],sign)
                               for s in first['residuals']},
                    wrappers={s:{k:payload(value,second['wrappers'][s][k],sign)
                                 for k,value in items.items()} for s,items in first['wrappers'].items()})

    cases = dict(C1_obs_1=first,C1_obs_2=second,persistent=combined(1),variation=combined(-1))
    results = {}
    for label, case in cases.items():
        tail = replay(case['residuals'],replacement=case['joins']['output_id'])
        wrap = {s:{key:dict(real_max=float(np.max(np.abs(error.real))),
                            imag_max=float(np.max(np.abs(error.imag))),
                            real_dc=float(np.mean(error.real)),imag_dc=float(np.mean(error.imag)))
                  for key,error in values.items()} for s,values in case['wrappers'].items()}
        results[label] = attribute_c1_residuals(
            reference,case['actual'],case['residuals'],replay.activations,replay.masks,replay,
            wrapper_parts=wrap,quantized_output=replay.quantized,v52=replay.join,tail_output=tail)
    observed = [results[name] for name in ('C1_obs_1','C1_obs_2')]
    return dict(cases=results,decision=r12_phase0_decision(observed,results['persistent'],results['variation']),
                native_boots=62,compiled_output_level=alignment['final_level'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('make')
    make.add_argument('--weights', type=Path, required=True)
    make.add_argument('--inputs', type=Path, required=True)
    make.add_argument('--reference', type=Path, required=True,
                      help='Frozen program logical output for the same input, before repacking')
    make.add_argument('--out', type=Path, required=True)
    security = commands.add_parser('security-preflight', help='Check Poseidon tc128 admission')
    security.add_argument('--report', type=Path, help='Include the actual runtime Q/P and security mode')
    compare = commands.add_parser('compare-plans', help='Compare compiled arithmetic and audited Boot contracts')
    for arg in ('baseline', 'candidate', 'baseline-audit', 'candidate-audit'):
        compare.add_argument('--' + arg, type=Path, required=True)
    compare.add_argument('--require-region', action='store_true',
                         help='Require marked regional levels/scales and unchanged logical Boot edges')
    compare.add_argument('--allowed-physical-changes', type=Path)
    check = commands.add_parser('check')
    check.add_argument('--fixture', type=Path, required=True)
    check.add_argument('--report', type=Path, required=True)
    check.add_argument('--decoded', type=Path, required=True)
    check.add_argument('--boot-audit', type=Path, required=True)
    check.add_argument('--trace', type=Path, required=True)
    check.add_argument('--require-secure', action='store_true',
                       help='Require native security admission as well as numerical validation')
    attribution = commands.add_parser('attribute-real-logits', help='Attribute audited Boot residuals to logits')
    attribution.add_argument('--fixture', type=Path, required=True)
    attribution.add_argument('--boot-audit', type=Path, required=True)
    attribution.add_argument('--observation', type=Path, required=True)
    attribution.add_argument('--gradients', type=Path, help='Optional frozen ideal gradient NPZ by Agent Boot ID')
    step4 = commands.add_parser('reassess-step4', help='Apply the baseline-stratified gate to an existing observation')
    step4.add_argument('--baseline-attribution', type=Path, required=True)
    step4.add_argument('--observed', type=Path, required=True)
    step4.add_argument('--boot-audit', type=Path, required=True)
    step4.add_argument('--out', type=Path, required=True)
    r12 = commands.add_parser('attribute-r12', help='Attribute two observations on the frozen C1 plan')
    for name in ('fixture','plan','bundle','boot-audit','alignment','out'):
        r12.add_argument('--'+name, type=Path, required=True)
    r12.add_argument('--observation', type=Path, action='append', required=True)
    args = parser.parse_args()
    if args.command == 'attribute-r12':
        result = _r12_observation_report(read(args.plan),args.bundle,read(args.fixture),
                                         read(args.boot_audit),read(args.alignment),args.observation)
        with args.out.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
        return 0
    if args.command == 'reassess-step4':
        result = reassess_step4(read(args.baseline_attribution), read(args.observed), read(args.boot_audit))
        with args.out.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        return 0 if result['accepted'] else 1
    if args.command == 'attribute-real-logits':
        fixture, audit = read(args.fixture), read(args.boot_audit)
        if args.gradients:
            with np.load(args.gradients, allow_pickle=False) as gradients:
                result = attribute_real_logits(fixture, audit, args.observation, gradients=gradients)
        else:
            result = attribute_real_logits(fixture, audit, args.observation)
        print(json.dumps(result, allow_nan=False))
        return 0
    if args.command == 'security-preflight':
        result = security_preflight(read(ROOT / 'config/operator-spec.json'),
                                    read(args.report) if args.report else None)
        print(json.dumps(result))
        return 0 if result['native_secure_admission'] else 1
    if args.command == 'compare-plans':
        if args.allowed_physical_changes and not args.require_region:
            parser.error('--allowed-physical-changes requires --require-region')
        print(json.dumps(compare_compiled_plans(read(args.baseline), read(args.candidate),
                                                read(args.baseline_audit), read(args.candidate_audit),
                                                require_region=args.require_region,
                                                allowed_physical_changes=read(args.allowed_physical_changes)
                                                if args.allowed_physical_changes else None)))
        return 0
    if args.command == 'make':
        fixture = make_fixture(args.weights, args.inputs, args.reference)
        with args.out.open('x') as stream:
            json.dump(fixture, stream, allow_nan=False)
        return 0
    report = read(args.report)
    with args.trace.open(newline='') as stream:
        result = check_fixture(read(args.fixture), report, read(args.decoded),
                               read(args.boot_audit), csv.DictReader(stream))
    if args.require_secure:
        result['security'] = security_preflight(read(ROOT / 'config/operator-spec.json'), report)
        result['numerical_passed'] = result['passed']
        result['passed'] = result['numerical_passed'] and result['security']['native_secure_admission']
    print(json.dumps(result))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
