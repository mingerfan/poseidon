"""Track each replayed Agent Boot operand through Hecate's placed MLIR and RuntimePlan."""

import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path


_OPERATION = re.compile(r'^\s*(%[\w.]+)\s*=\s*"([\w.]+)"\(([^)]*)\)')
_LOCATION = re.compile(r'\s+loc\((.*)\)\s*$')
_ALIAS = re.compile(r'^\s*(#loc\w*)\s*=\s*loc\((.*)\)\s*$')
_TAG = re.compile(r'poseidon_agent_(boot|value|mask_pre|mask_post|region|gain_pre|gain_post|gain_restore|scale_pre|atten_pre|atten_post|atten_mask_pre)_(\d+)')
_VALUE_ID = re.compile(r'(?:runtime\.value_id|dist\.logical_id)\s*=\s*(\d+)\s*:')
_ARGUMENT = re.compile(r'%arg(\d+)$')
_ROTATE_OFFSET = re.compile(r'offset\s*=\s*array<i64:\s*(\d+)>')
_SCALE_OR_TRANSPORT = {'ckks.modswitchc', 'ckks.rescalec', 'ckks.relinearize', 'dist.transfer'}
_PER_SITE_MASK_POLICY = 'per_site_seed_sequence_123'
_MASK_GROUP_ID = re.compile(r'[A-Za-z0-9_]+\Z')
_S2C_Q50_PROFILE_ID = 's2c-first-degree59-da2-q50p25'
_S2C_PROFILE_IDS = frozenset(('s2c-first-degree22-da3-q43-dnum4-real-only', _S2C_Q50_PROFILE_ID))


def _check_s2c_plan(plan, spec, values):
    profile, = spec['boot_profiles']
    if profile['profile_id'] not in _S2C_PROFILE_IDS:
        return False
    if plan.get('format_version') not in (2, 3) or 'waterline' in plan:
        raise ValueError('Expected eager S2C RuntimePlan V2 or V3')
    if any(type(values.get(str(output), {}).get('scale_log2')) is not int
           or values[str(output)]['scale_log2'] != 40 for output in plan['final_outputs']):
        raise ValueError('S2C final outputs must retain integer S40')
    return True


def _operation(line):
    match = _OPERATION.match(line)
    if match:
        output, name, operands = match.groups()
        return output, name, tuple(operands.split(', ')) if operands else ()


def boot_locations(recorded, nodes, plan, *, include_consumers=False):
    """Bind replayed node IDs to each Boot and its operand in the recorded graph."""
    planned_nodes = {row[-1] for row in plan['substitutions']} | {row[-1] for row in plan['outputs']}
    if len(nodes) != plan['boots'] or len(set(nodes)) != len(nodes) or set(nodes) != planned_nodes:
        raise ValueError('Frontend replay differs from the Agent Boot selection')
    boots = [node for node in recorded.nodes if node.kind == 'bootstrap']
    if len(boots) != len(nodes):
        raise ValueError('Earth trace changed the explicit Agent Boot count')
    consumers = {}
    if include_consumers:
        consumers = {node.id: [] for node in boots}
        for node in recorded.nodes:
            for operand, argument in enumerate(node.args):
                if argument in consumers:
                    consumers[argument].append(dict(node=node.id, operand=operand))
        for index, item in enumerate(recorded._outputs):
            if item.nid in consumers:
                consumers[item.nid].append(dict(output=index))
    tags = {}
    evidence = []
    for node, boot in zip(nodes, boots):
        if len(boot.args) != 1:
            raise ValueError('Expected exactly one operand for an Earth Boot')
        source, = boot.args
        tags.setdefault(boot.id, []).append(f'poseidon_agent_boot_{node}')
        if source < 0:
            row = dict(agent_node=node, earth_input=f'%arg{-source-1}', external_input_index=-source-1)
        else:
            row = dict(agent_node=node, earth_input=f'%v{source}')
            tags.setdefault(source, []).append(f'poseidon_agent_value_{node}')
        if include_consumers:
            row['earth_consumers'] = consumers[boot.id]
        evidence.append(row)
    return {node: '+'.join(labels) for node, labels in tags.items()}, evidence


def normalize_real_mask_plan(real_mask_plan, slots=8192, *, expected_boots=None):
    """Validate one frozen plan and return its ordered mask groups."""
    version = real_mask_plan.get('schema_version',1)
    if type(version) is not int or version not in (1,2,3):
        raise ValueError('Unsupported real mask plan schema')
    legacy = 'mask' in real_mask_plan
    grouped = 'mask_groups' in real_mask_plan
    if legacy==grouped or legacy!=(version==1):
        raise ValueError('Expected exactly the mask representation for the schema version')
    single = {'shared_l1_multi','shared_l1','shared_orth_v2'}
    dual = {'dual_group_l1_multi','dual_group_l1','dual_group_orth'}
    family = real_mask_plan.get('family','shared_orth' if legacy else None)
    if (version==2 and (not isinstance(family,str) or family not in single|dual
                       or not isinstance(real_mask_plan.get('physical_changes'),dict)
                       or not isinstance(real_mask_plan.get('cpu_metrics_vs_c1'),dict))):
        raise ValueError('Expected a schema-v2 mask family, physical changes and CPU metrics')

    def site_set(value):
        if (not isinstance(value,list) or not value or any(type(node) is not int or node<0 for node in value)
                or len(set(value))!=len(value)):
            raise ValueError('Expected a nonempty list of distinct integer mask sites')
        return set(value)

    selected = site_set(real_mask_plan.get('sites'))
    boot_count = 62
    if version==3:
        boot_count = real_mask_plan.get('expected_boots') if expected_boots is None else expected_boots
        if (type(boot_count) is not int or boot_count<len(selected)
                or real_mask_plan.get('expected_boots',boot_count)!=boot_count):
            raise ValueError('Expected the total Boot count for the schema-v3 mask plan')
    raw = ([dict(group_id='shared',sites=real_mask_plan['sites'],mask=real_mask_plan['mask'])]
           if legacy else real_mask_plan['mask_groups'])
    expected_ids = ({'a','b'} if family in dual else {'shared'}) if version<3 else None
    if not isinstance(raw,list) or (not 1<=len(raw)<=4 if version==3 else len(raw)!=len(expected_ids)):
        raise ValueError('Wrong number of groups for the real mask family')
    groups,covered,ids = [],set(),set()
    for group in raw:
        if not isinstance(group,dict):
            raise ValueError('Expected a real mask group object')
        name = group.get('group_id')
        if (not isinstance(name,str) or name in ids
                or (not _MASK_GROUP_ID.fullmatch(name) if version==3 else name not in expected_ids)):
            raise ValueError('Invalid or repeated real mask group ID')
        members = site_set(group.get('sites'))
        mask = group.get('mask')
        if (not isinstance(mask,list) or len(mask)!=slots
                or any(type(value) not in (int,float) or value not in (-1.,1.) for value in mask)
                or sum(mask)!=0):
            raise ValueError('Expected an exactly balanced full-slot mask')
        if covered & members:
            raise ValueError('Real mask groups must be disjoint')
        covered.update(members)
        ids.add(name)
        groups.append(dict(group,sites=sorted(members)))
    if covered!=selected:
        raise ValueError('Real mask groups must cover exactly the frozen sites')
    if 'baseline_input_levels' in real_mask_plan:
        levels = real_mask_plan['baseline_input_levels']
        if (not isinstance(levels,dict) or len(levels)!=boot_count
                or (version==3 and not {str(node) for node in selected}<=levels.keys())
                or any(not isinstance(node,str) or not node.isdecimal() or str(int(node))!=node
                       or type(level) is not int or not 4<=level<=49 for node,level in levels.items())):
            raise ValueError(f'Expected {boot_count} baseline input levels indexed by string Boot IDs')
    normalized = dict(real_mask_plan,schema_version=version,family=family,sites=sorted(selected),
                      mask_groups=sorted(groups,key=lambda group:group['group_id']))
    normalized.pop('mask',None)
    if version==3:
        normalized['expected_boots'] = boot_count
    return normalized


def audit_plan(lowered_path, plan, spec, earth_boots, *, region_values=None,
               allowed_physical_changes=None, real_mask_plan=None):
    """Require a one-to-one selected input, placed Boot and RuntimePlan instruction."""
    target = plan['target']
    if target['target_id'] != spec['target_id'] or target['world_size'] != 1 or target['device_counts'] != [1]:
        raise ValueError('Expected a single-device Poseidon GPU RuntimePlan')
    values = {str(value['id']): value for value in plan['values']}
    s2c = _check_s2c_plan(plan, spec, values)
    aliases, definitions, rotate_offsets = {}, {}, {}
    with lowered_path.open() as stream:
        for line in stream:
            alias = _ALIAS.match(line)
            if alias:
                aliases[alias[1]] = alias[2]
            operation = _operation(line)
            if operation:
                value, kind, operands = operation
                location = _LOCATION.search(line)
                definitions[value] = kind, operands, location[1] if location else None, set(_VALUE_ID.findall(line))
                if kind == 'ckks.rotatec' and (offset := _ROTATE_OFFSET.search(line)):
                    rotate_offsets[value] = int(offset[1])

    def markers(location):
        if location is None:
            return set()
        pending = [location]
        seen = set()
        result = set()
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                result.update((kind, int(node)) for kind, node in _TAG.findall(item))
                pending.extend(aliases[key] for key in re.findall(r'#loc\w*', item) if key in aliases)
        return result

    def value_id(value):
        argument = _ARGUMENT.fullmatch(value)
        if argument:
            return str(plan['external_inputs'][int(argument[1])])
        ids = definitions[value][3]
        if len(ids) != 1:
            raise ValueError(f'Missing or ambiguous RuntimePlan ValueId for {value}')
        return next(iter(ids))

    def producer(value):
        while value in definitions and definitions[value][0] in _SCALE_OR_TRANSPORT:
            value, = definitions[value][1]
        return value

    def mask_multiply(value, phase, node):
        kind, operands, location, _ = definitions.get(value, ('', (), None, ()))
        if kind != 'ckks.mulcp' or (phase, node) not in markers(location) or len(operands) != 2:
            raise ValueError(f'Missing {phase} at Agent Boot {node}')
        return operands

    def s2c_alignment(operand, product, plain, node, *, allow_s28):
        rescaled = operand
        while definitions[rescaled][0] in ('ckks.modswitchc', 'dist.transfer'):
            rescaled, = definitions[rescaled][1]
        if definitions[rescaled][:2] != ('ckks.rescalec', (product,)):
            raise ValueError(f'S2C Boot {node} lost its alignment Rescale')
        pt, mul, scaled = (values[value_id(x)] for x in (plain, product, rescaled))
        scales = (pt['scale_log2'], mul['scale_log2'], scaled['scale_log2'])
        is_ladder = (spec['boot_profiles'][0]['profile_id'] == _S2C_Q50_PROFILE_ID
                     and scales == (20, 70, 40))
        if (not is_ladder and not (allow_s28 and scales == (28, 68, 40))
                or pt['level'] != mul['level'] or scaled['level'] != mul['level'] - 2):
            raise ValueError(f'S2C Boot {node} has an invalid alignment scale or level')
        return pt['scale_log2']

    def integer_restoration(output, factor, xavg, slots, node):
        tag = 'atten_post', node

        def tagged(value, op, inputs):
            kind, args, location, _ = definitions[value]
            return kind == op and args == inputs and tag in markers(location)

        def closed(value, users):
            if value_id(value) in final_ids or set(consumers[value]) != users:
                raise ValueError(f'Boot {node} escapes its integer restoration')

        current = output
        step = slots // xavg
        for _ in range(xavg.bit_length() - 1):
            rotations = [user for user in set(consumers[current])
                         if tagged(user, 'ckks.rotatec', (current,)) and rotate_offsets.get(user) == step]
            if len(rotations) != 1:
                raise ValueError(f'Boot {node} has an invalid XAVG rotation')
            rotated, = rotations
            sums = [user for user in set(consumers[current])
                    if tagged(user, 'ckks.addcc', (current, rotated))]
            if len(sums) != 1:
                raise ValueError(f'Boot {node} has an invalid XAVG sum')
            nxt, = sums
            closed(current, {rotated, nxt})
            closed(rotated, {nxt})
            current, step = nxt, step * 2

        base = acc = current
        base_users = set()
        for index, bit in enumerate(bin(factor // xavg)[3:]):
            doubles = [user for user in set(consumers[acc]) if tagged(user, 'ckks.addcc', (acc, acc))]
            if len(doubles) != 1:
                raise ValueError(f'Boot {node} lost an integer restoration doubling')
            doubled, = doubles
            if index == 0:
                base_users.add(doubled)
            else:
                closed(acc, {doubled})
            acc = doubled
            if bit == '1':
                sums = [user for user in set(consumers[acc]) if tagged(user, 'ckks.addcc', (acc, base))]
                if len(sums) != 1:
                    raise ValueError(f'Boot {node} lost an integer restoration addition')
                added, = sums
                closed(acc, {added})
                base_users.add(added)
                acc = added
        if base_users:
            closed(base, base_users)
        if any(tag in markers(definitions[user][2]) for user in consumers[acc]):
            raise ValueError(f'Boot {node} has extra integer restoration operations')

    planned = {row['agent_node']: row for row in earth_boots}
    fused_sites = {node for node, row in planned.items() if row.get('fused_atten_mask')}
    fused_pre = {}
    inverse = {}
    gain_post = {}
    for value, (kind, _, location, _) in definitions.items():
        if kind == 'ckks.mulcp':
            for marker, node in markers(location):
                if marker == 'atten_mask_pre':
                    if node not in fused_sites or node in fused_pre:
                        raise ValueError(f'Unexpected or duplicate fused pre-mask at Boot {node}')
                    fused_pre[node] = value
                if node in fused_sites and marker in ('mask_pre', 'atten_pre'):
                    raise ValueError(f'Fused Boot {node} has an extra pre-multiplication')
                if marker == 'mask_post':
                    if node in inverse:
                        raise ValueError(f'Ambiguous inverse mask at Agent Boot {node}')
                    inverse[node] = value
                if marker == 'gain_post':
                    if node in gain_post:
                        raise ValueError(f'Ambiguous inverse gain at Agent Boot {node}')
                    gain_post[node] = value
    if (set(fused_pre) != fused_sites or
            set(inverse) != fused_sites | {node for node, row in planned.items() if row.get('slot_mask')}):
        raise ValueError('Placed Boot masks differ from the Agent trace')
    if set(gain_post) != {node for node, row in planned.items() if row.get('gain_k')}:
        raise ValueError('Placed inverse gains differ from the Agent trace')
    consumers = defaultdict(list)
    if inverse or gain_post or any(row.get('atten_k') or row.get('atten_factor') for row in planned.values()):
        for value, (_, operands, _, _) in definitions.items():
            for operand in operands:
                consumers[operand].append(value)
    final_ids = set(map(str, plan.get('final_outputs', ())))
    mask_pairs = {}
    fused_pairs = {}
    mask_wrappers = {}
    scalar_values = {}
    restored_outputs = {}
    placed = {}
    for output, (kind, operands, location, _) in definitions.items():
        if kind != 'ckks.bootstrapc':
            continue
        nodes = [node for kind, node in markers(location) if kind == 'boot']
        if len(nodes) != 1 or nodes[0] not in planned or nodes[0] in placed or len(operands) != 1:
            raise ValueError('Placed Boot lost its unique Agent identity')
        node, = nodes
        operand, = operands
        source = producer(operand)
        k = planned[node].get('gain_k', 0)
        if planned[node].get('input_scale_override') or planned[node].get('boot_scale_align'):
            product = source
            source, unit = mask_multiply(source, 'scale_pre', node)
            if s2c:
                s2c_alignment(operand, product, unit, node, allow_s28=False)
            scalar_values[value_id(producer(unit) if s2c else unit)] = 1.0
            source = producer(source)
        atten = planned[node].get('atten_k', 0)
        fused = node in fused_sites
        factor = planned[node].get('atten_factor')
        if factor is not None:
            slots = spec['context']['poly_degree'] // 2
            xavg = planned[node].get('atten_xavg', 1)
            if (not s2c or fused or k or node in inverse
                    or planned[node].get('boot_scale_align') or planned[node].get('input_scale_override')
                    or type(factor) is not int or not 2 <= factor <= (1 << 28)
                    or type(xavg) is not int or xavg < 1 or xavg & (xavg - 1)
                    or slots % xavg or factor % xavg
                    or (xavg > 1 and planned[node].get('atten_block') != slots // xavg)):
                raise ValueError(f'Invalid integer attenuation wrapper at Boot {node}')
            product = source
            source, plain = mask_multiply(product, 'atten_pre', node)
            scalar_values[value_id(producer(plain))] = 1.0 / factor
            pt_scale = s2c_alignment(operand, product, plain, node, allow_s28=True)
            if pt_scale != 28 or factor > (1 << pt_scale):
                raise ValueError(f'Boot {node} has an invalid integer attenuation encoding')
            source = producer(source)
            integer_restoration(output, factor, xavg, slots, node)
        elif atten:
            if (type(atten) is not int or not 1 <= atten <= (28 if s2c else 16)
                    or k or (node in inverse and not fused)
                    or planned[node].get('boot_scale_align') or planned[node].get('input_scale_override')):
                raise ValueError(f'Unexpected attenuation wrapper at Boot {node}')
            pre_kind = 'atten_mask_pre' if fused else 'atten_pre'
            if fused and (source != fused_pre[node] or definitions[operand][:2] != ('ckks.rescalec', (source,))
                          or set(consumers[source]) != {operand} or set(consumers[operand]) != {output}
                          or value_id(source) in final_ids or value_id(operand) in final_ids):
                raise ValueError(f'Boot {node} changed its exclusive fused attenuation input')
            product = source
            source, plain = mask_multiply(product, pre_kind, node)
            if not fused:
                encoded = producer(plain) if s2c else plain
                scalar_values[value_id(encoded)] = math.ldexp(1.0, -atten)
            if s2c:
                pt_scale = s2c_alignment(operand, product, plain, node, allow_s28=True)
                if atten > pt_scale:
                    raise ValueError(f'S2C Boot {node} has an inexact attenuation encoding')
            source = producer(source)
            current = output
            for _ in range(atten):
                users = set(consumers[current])
                if len(users) != 1 or value_id(current) in final_ids:
                    raise ValueError(f'Boot {node} escapes the attenuation restoration')
                user, = users
                op, args, loc, _ = definitions[user]
                if op != 'ckks.addcc' or args != (current, current) or ('atten_post', node) not in markers(loc):
                    raise ValueError(f'Boot {node} lost an attenuation restoration doubling')
                current = user
            if any(('atten_post', node) in markers(definitions[user][2]) for user in consumers[current]):
                raise ValueError(f'Boot {node} has extra attenuation restoration')
            if fused:
                post = inverse[node]
                refreshed, post_mask = mask_multiply(post, 'mask_post', node)
                users = set(consumers[post])
                if refreshed != current or set(consumers[current]) != {post} or len(users) != 1:
                    raise ValueError(f'Boot {node} changed the fused mask restoration chain')
                restored, = users
                if (definitions[restored][:2] != ('ckks.rescalec', (post,))
                        or any(value_id(value) in final_ids for value in (current, post))):
                    raise ValueError(f'Boot {node} lost its fused output Rescale')
                fused_pairs[node] = value_id(plain), value_id(post_mask), atten, value_id(restored)
        elif fused:
            raise ValueError(f'Fused Boot {node} has no attenuation')
        if k:
            if node in inverse or node not in gain_post or not 1 <= k <= 2:
                raise ValueError(f'Unexpected scalar gain at Agent Boot {node}')
            for _ in range(k):
                op, inputs, loc, _ = definitions[source]
                if op != 'ckks.addcc' or len(inputs) != 2 or inputs[0] != inputs[1] or ('gain_pre', node) not in markers(loc):
                    raise ValueError(f'Boot {node} lost its exact scalar doubling chain')
                source = producer(inputs[0])
            inverse_output = gain_post[node]
            refreshed, plain = mask_multiply(inverse_output, 'gain_post', node)
            if refreshed != output or consumers[output] != [inverse_output] or value_id(output) in final_ids:
                raise ValueError(f'Native Boot {node} escapes its inverse gain')
            restored, = consumers[inverse_output]
            if definitions[restored][0] != 'ckks.rescalec' or value_id(inverse_output) in final_ids:
                raise ValueError(f'Inverse gain at Boot {node} must have a single Rescale')
            scalar_values[value_id(plain)] = math.ldexp(1.0, -k)
            restored_outputs[node] = value_id(restored), value_id(plain)
        if node in inverse and not fused:
            raw, pre_mask = mask_multiply(source, 'mask_pre', node)
            refreshed, post_mask = mask_multiply(inverse[node], 'mask_post', node)
            if (refreshed != output or consumers[output] != [inverse[node]]
                    or value_id(output) in final_ids):
                raise ValueError(f'Inverse mask has a different Boot input at Agent node {node}')
            mask_pairs[node] = value_id(pre_mask), value_id(post_mask)
            if real_mask_plan is not None:
                restored, = consumers[inverse[node]]
                if (definitions[operand][:2] != ('ckks.rescalec', (source,))
                        or consumers[source] != [operand] or consumers[operand] != [output]
                        or definitions[restored][:2] != ('ckks.rescalec', (inverse[node],))
                        or any(value_id(v) in final_ids for v in (source, operand, inverse[node]))):
                    raise ValueError(f'Boot {node} mask does not occupy its input edge and pre-fanout output')
                mask_wrappers[node] = value_id(raw), value_id(restored)
            source = producer(raw)
        source_argument = _ARGUMENT.fullmatch(source)
        if 'external_input_index' in planned[node]:
            matches = source_argument is not None and int(source_argument[1]) == planned[node]['external_input_index']
        else:
            matches = source in definitions and ('value', node) in markers(definitions[source][2])
        if not matches:
            raise ValueError(f'Placed Boot changed the selected operand for Agent node {node}')
        placed[node] = (value_id(operand), value_id(output))

    if region_values is not None:
        region_tags = set()
        for _, _, location, ids in definitions.values():
            for kind, node in markers(location):
                if kind == 'region':
                    region_tags.update((node, identifier) for identifier in ids if identifier in values)
        region_values.extend(dict(node=node, value_id=identifier) for node, identifier in sorted(region_tags))
    per_site_masks = {node for node, row in planned.items()
                      if row.get('slot_mask_policy') == _PER_SITE_MASK_POLICY}
    if not per_site_masks <= mask_pairs.keys() | fused_pairs.keys():
        raise ValueError('Per-site Boot mask policy is missing a compiled mask pair')
    slots = spec['context']['poly_degree'] // 2 if real_mask_plan is not None or mask_pairs or scalar_values or fused_pairs else None
    expected_masks,group_ids = None,{}
    max_encode_error = 1e-6
    if real_mask_plan is not None:
        real_mask_plan = normalize_real_mask_plan(real_mask_plan,slots,expected_boots=len(planned))
        if set(real_mask_plan['sites']) != mask_pairs.keys() or len(mask_pairs) != len(mask_wrappers):
            raise ValueError('Compiled mask sites differ from the frozen CPU plan')
        if set(real_mask_plan.get('baseline_input_levels',{})) != {str(node) for node in planned}:
            raise ValueError('A frozen mask audit needs all baseline Boot input levels')
        expected_masks = {node:tuple(group['mask']) for group in real_mask_plan['mask_groups']
                          for node in group['sites']}
        group_ids = {node:group['group_id'] for group in real_mask_plan['mask_groups'] for node in group['sites']}
        if real_mask_plan['schema_version']>=2:
            max_encode_error = 5e-7
        for node,group in group_ids.items():
            recorded_group = planned[node].get('mask_group_id')
            if (recorded_group is not None or len(real_mask_plan['mask_groups'])>1) and recorded_group!=group:
                raise ValueError(f'Boot {node} trace has a different mask group')
    mask_errors = {}
    if mask_pairs or scalar_values or fused_pairs:
        mask_errors = _audit_masks(
            lowered_path, plan, mask_pairs, slots,
            per_site=per_site_masks, scalars=scalar_values,
            expected_masks_by_site=expected_masks, max_encode_error=max_encode_error, metadata=values,
            fused_pairs=fused_pairs)
    boot_steps = [step for phase in ('initialization', 'execution', 'finalization')
                  for step in plan[phase] if step.get('op') == 'boot']
    steps = {str(step['output']): step for step in boot_steps}
    if (set(placed) != set(planned) or len(boot_steps) != len(placed)
            or set(steps) != {output for _, output in placed.values()}):
        raise ValueError('RuntimePlan Boot instructions differ from the Agent selection')
    profile, = spec['boot_profiles']
    result = []
    for node, (source, output) in placed.items():
        step = steps[output]
        before, after = values[source], values[output]
        attrs = step['attrs']
        if (step['kind'] != 'compute' or list(map(str, step['inputs'])) != [source]
                or step['place'] != {'kind': 'device', 'rank': 0, 'index': 0}
                or attrs['implementation'] != 'native' or attrs['operator_profile'] != profile['profile_id']
                or not profile['input_level_min'] <= before['level'] <= profile['input_level_max']
                or before['components'] != profile['input_components']
                or not math.isfinite(before['scale_log2']) or before['scale_log2'] <= 0
                or after['level'] != attrs['target_level'] or attrs['target_level'] != profile['output_level']
                or after['scale_log2'] != attrs['target_scale_log2']
                or attrs['target_scale_log2'] != profile['output_scale_log2']
                or after['components'] != attrs['target_components']
                or attrs['target_components'] != profile['output_components']):
            raise ValueError(f'RuntimePlan Boot contract differs at Agent node {node}')
        if 'input_scale_log2' in profile and before['scale_log2'] != profile['input_scale_log2']:
            raise ValueError(f'Boot input scale differs for Agent node {node}')
        if s2c and (type(before['scale_log2']) is not int or before['scale_log2'] != 40
                    or before['level'] != 5 or after['level'] != profile['output_level'] or after['scale_log2'] != 40):
            raise ValueError(f'S2C Boot contract differs for Agent node {node}')
        changes = (allowed_physical_changes or {}).get(str(node), {})
        if ('input_level' in changes and before['level'] != changes['input_level']
                or 'input_scale_log2' in changes and
                abs(before['scale_log2'] - changes['input_scale_log2']) > 1e-10):
            raise ValueError(f'Boot {node} differs from its preregistered input type')
        entry = dict(agent_node=node, input_id=source, output_id=output, ordinal=step['ordinal'],
                     input_level=before['level'], input_scale_log2=before['scale_log2'])
        if planned[node].get('atten_k'):
            entry['atten_k'] = planned[node]['atten_k']
        if 'atten_factor' in planned[node]:
            xavg = planned[node].get('atten_xavg', 1)
            entry.update(atten_factor=planned[node]['atten_factor'], atten_xavg=xavg)
            if xavg > 1:
                entry['atten_block'] = spec['context']['poly_degree'] // 2 // xavg
        if node in fused_pairs:
            pre, post, _, restored = fused_pairs[node]
            encoded, result_type = values[post], values[restored]
            q = spec['context']['rns_moduli'][after['level']]
            if (encoded['level'] != after['level']
                    or abs(encoded['scale_log2'] - math.log2(q)) > 1e-10
                    or result_type['level'] != after['level'] - 1
                    or result_type['scale_log2'] != after['scale_log2']
                    or result_type['components'] != after['components']):
                raise ValueError(f'Fused Boot {node} has the wrong post-mask Q or scale')
            entry.update(fused_atten_mask=True, fused_mask_ids=[pre, post], mask_restore_id=restored,
                         mask_physical_encode_max_err=mask_errors[node])
        if planned[node].get('boot_scale_align'):
            entry['boot_scale_align'] = True
        if real_mask_plan is not None:
            drop = real_mask_plan['baseline_input_levels'][str(node)] - before['level']
            if not 0 <= drop <= 1 + int(node in mask_wrappers) or before['level'] < 4:
                raise ValueError(f'Compiled Boot {node} violates the frozen Q budget')
            entry['mask_plan_level_drop'] = drop
            if node in mask_wrappers:
                raw, restored = mask_wrappers[node]
                for original, result_id, plain in zip(
                        (raw, output), (source, restored), mask_pairs[node], strict=True):
                    src, dst = values[original], values[result_id]
                    q = spec['context']['rns_moduli'][src['level']]
                    if (dst['level'] != src['level'] - 1 or dst['scale_log2'] != src['scale_log2']
                            or values[plain]['level'] != src['level']
                            or abs(values[plain]['scale_log2'] - math.log2(q)) > 1e-10):
                        raise ValueError(f'Boot {node} mask does not rescale with its actual Q prime')
                entry.update(mask_source_id=raw, mask_restore_id=restored,
                             mask_physical_encode_max_err=mask_errors[node],mask_group_id=group_ids[node])
        if node in restored_outputs:
            restored, plain = restored_outputs[node]
            q = spec['context']['rns_moduli'][after['level']]
            k = planned[node]['gain_k']
            encoding = math.log2(q - q % (1 << k))
            if (values[restored]['level'] != after['level'] - 1
                    or abs(values[plain]['scale_log2'] - encoding) > 1e-10
                    or abs(values[restored]['scale_log2'] -
                           (after['scale_log2'] + encoding - math.log2(q))) > 1e-10):
                raise ValueError(f'Boot {node} inverse gain has the wrong physical scale')
            entry.update(gain_k=k, restored_output_id=restored)
        if 'earth_consumers' in planned[node]:
            entry.update(earth_input=planned[node]['earth_input'], earth_consumers=planned[node]['earth_consumers'])
        if node in mask_pairs:
            entry['slot_mask_ids'] = list(mask_pairs[node])
            if node in per_site_masks:
                entry['slot_mask_policy'] = _PER_SITE_MASK_POLICY
        result.append(entry)
    return sorted(result, key=lambda row: row['ordinal'])


def _canonical_plaintext_roundtrip(vector, scale):
    """Decode the GPU canonical embedding after coefficient rounding."""
    import numpy as np

    slots = len(vector)
    degree = 2 * slots
    indices = np.empty(slots, dtype=np.intp)
    pos = 1
    for i in range(slots):
        indices[i] = (pos - 1) // 2
        pos = pos * 5 % (2 * degree)
    spectrum = np.empty(degree, dtype=np.float64)
    spectrum[indices] = vector
    spectrum[degree - 1 - indices] = vector
    twists = np.exp(-1j * np.pi * np.arange(degree) / degree)
    unrounded = (np.fft.fft(spectrum) * twists).real * (scale / degree)
    coefficients = np.copysign(np.floor(np.abs(unrounded) + .5), unrounded)
    decoded = np.fft.ifft(coefficients * twists.conj()) * (degree / scale)
    return decoded[indices]


def _mask_encoding_error(vector, scale):
    import numpy as np

    return float(np.max(np.abs(_canonical_plaintext_roundtrip(vector, scale) - vector)))


def _audit_masks(lowered_path, plan, mask_pairs, slots, *, per_site=(), scalars=None,
                 expected_masks_by_site=None, max_encode_error=1e-6, metadata=None, fused_pairs=None,
                 bundle=None):
    content_ids = {
        str(step['output']): step['payload']['content']
        for phase in ('initialization', 'execution', 'finalization')
        for step in plan[phase] if step['kind'] in ('encode', 'prepare_plaintext')
        and step['payload']['kind'] == 'bundle'
    }
    if bundle is None:
        bundles = list(lowered_path.parent.glob('*.bundle'))
        if len(bundles) != 1:
            raise ValueError('Expected one packed bundle for the Boot masks')
        bundle, = bundles
    manifest = json.loads((bundle / 'manifest.json').read_text())
    spans = {item['content']: item for item in manifest['blobs']}
    decoded = {}
    errors = {}
    encoded_errors = {}
    with (bundle / 'data.bin').open('rb') as stream:
        def mask_values(identifier):
            content = content_ids.get(identifier)
            if content is None:
                raise ValueError(f'Boot mask {identifier} is missing from the packed plaintexts')
            if content not in decoded:
                span = spans[content]
                stream.seek(span['offset'])
                data = stream.read(span['byte_length'])
                if len(data) != slots * 8:
                    raise ValueError(f'Invalid Boot mask size for {identifier}')
                values = tuple(x for x, in struct.iter_unpack('<d', data))
                decoded[content] = values
            return decoded[content]

        distinct = []
        for node, (pre, post) in mask_pairs.items():
            sign_vector = mask_values(pre)
            if sign_vector.count(-1.0) != slots // 2 or sign_vector.count(1.0) != slots // 2:
                raise ValueError(f'Expected a balanced sign mask for {pre}')
            if sign_vector != mask_values(post):
                raise ValueError(f'Boot masks differ at Agent node {node}')
            if expected_masks_by_site is not None:
                if sign_vector != tuple(expected_masks_by_site[node]):
                    raise ValueError(f'Boot {node} has a different frozen mask')
                pair_errors = []
                for identifier in (pre, post):
                    scale = 2.0 ** metadata[identifier]['scale_log2']
                    key = content_ids[identifier],scale
                    if key not in encoded_errors:
                        encoded_errors[key] = _mask_encoding_error(sign_vector, scale)
                    pair_errors.append(encoded_errors[key])
                error = max(pair_errors)
                if error > max_encode_error:
                    raise ValueError(f'Boot {node} physical mask encoding error is {error}')
                errors[node] = error
            if node in per_site:
                if sign_vector in distinct:
                    raise ValueError(f'Reused per-site Boot mask at Agent node {node}')
                distinct.append(sign_vector)
        for identifier, expected in (scalars or {}).items():
            if any(value != expected for value in mask_values(identifier)):
                raise ValueError(f'Invalid Boot wrapper scalar {identifier}')
        for node, (pre, post, k, _) in (fused_pairs or {}).items():
            mask = mask_values(post)
            inverse = math.ldexp(1.0, -k)
            effective = mask_values(pre)
            if (mask.count(1.0) != slots // 2 or mask.count(-1.0) != slots // 2
                    or effective != tuple(value * inverse for value in mask)):
                raise ValueError(f'Fused Boot {node} does not contain a balanced inverse mask pair')
            if node in per_site:
                if mask in distinct:
                    raise ValueError(f'Reused per-site Boot mask at Agent node {node}')
                distinct.append(mask)
            scale = 2.0 ** metadata[pre]['scale_log2']
            key = content_ids[pre], scale
            if key not in encoded_errors:
                encoded_errors[key] = _mask_encoding_error(effective, scale)
            error = encoded_errors[key]
            if error > 5e-7:
                raise ValueError(f'Fused Boot {node} physical mask encoding error is {error}')
            errors[node] = error
    return errors


def audit_compile(trace_path, lowered_path, package):
    trace_evidence = json.loads((trace_path.parent / 'agent_boot_trace.json').read_text())
    plan_files = list(lowered_path.parent.glob('*.runtime-plan.json'))
    if len(plan_files) != 1:
        raise ValueError('Expected one compiled GPU RuntimePlan JSON')
    plan, = plan_files
    spec = json.loads((package / 'config/operator-spec.json').read_text())
    region_values = []
    allowed = trace_path.parent / 'allowed-physical-changes.json'
    changes = json.loads(allowed.read_text()) if allowed.exists() else None
    mask_path = trace_path.parent / 'real-mask-plan.json'
    real_mask = json.loads(mask_path.read_text()) if mask_path.exists() else None
    runtime_plan = json.loads(plan.read_text())
    boots = audit_plan(lowered_path, runtime_plan, spec, trace_evidence,
                       region_values=region_values, allowed_physical_changes=changes,
                       real_mask_plan=real_mask)
    evidence = dict(plan=plan.name, boots=boots)
    if real_mask is not None:
        slots = spec['context']['poly_degree']//2
        normalized = (normalize_real_mask_plan(real_mask, slots, expected_boots=len(boots))
                      if real_mask.get('schema_version') == 3 else normalize_real_mask_plan(real_mask, slots))
        masked = [row for row in boots if 'mask_source_id' in row]
        balances = {group['group_id']:sum(group['mask']) for group in normalized['mask_groups']}
        evidence.update(masked_boot_sites=[row['agent_node'] for row in masked],
                        unmasked_boot_sites=[row['agent_node'] for row in boots if 'mask_source_id' not in row],
                        mask_family=normalized['family'],mask_group_count=len(balances),
                        mask_group_balance_sums=balances,mask_balance_sum=sum(balances.values()),
                        mask_physical_encode_max_err=max(row['mask_physical_encode_max_err'] for row in masked),
                        mask_exclusive_pre_edge_verified=True, mask_pre_fanout_post_verified=True,
                        max_boot_total_level_drop=max(row['mask_plan_level_drop'] for row in boots))
    if region_values:
        evidence['region_values'] = region_values
    regional_plan = trace_path.parent / 'regional_scale.json'
    if regional_plan.exists():
        evidence['v2_reduction_groups'] = json.loads(regional_plan.read_text())['reductions']
    shifts = (changes or {}).get('__v2_regions__', {})
    if shifts:
        roots = {str(row['root']): row['level'] for row in evidence['v2_reduction_groups']}
        rescaled = {str(step['output']): step for step in runtime_plan['execution']
                    if step.get('op') == 'rescale'}
        levels = {str(row['id']): row['level'] for row in runtime_plan['values']}
        for root, shift in shifts.items():
            if root not in roots or shift != -1:
                raise ValueError(f'Undeclared v2 reduction shift at root {root}')
            result, = (str(row['value_id']) for row in region_values
                       if row['node'] == int(root) and str(row['value_id']) in rescaled)
            operand, = rescaled[result]['inputs']
            if (levels[result] != roots[root] + shift - 1
                    or levels[str(operand)] != roots[root] + shift):
                raise ValueError(f'Compiled v2 reduction {root} differs from its declared levels')
    with (lowered_path.parent / 'agent_boot_audit.json').open('x') as stream:
        json.dump(evidence, stream, indent=2)


def _fused_runtime_output(current, consumers, values, final_ids, profile, moduli):
    """Recognize the fused post-mask by its single-use physical contract."""
    uses = consumers.get(current, ())
    if len(uses) != 1 or current in final_ids:
        return None
    multiply, = uses
    operands = list(map(str, multiply['inputs']))
    if multiply['op'] != 'mul_cp' or len(operands) != 2 or operands[0] != current:
        return None
    product = str(multiply['output'])
    users = consumers.get(product, ())
    if len(users) != 1 or product in final_ids:
        return None
    rescale, = users
    if rescale['op'] != 'rescale' or list(map(str, rescale['inputs'])) != [product]:
        return None
    output = str(rescale['output'])
    encoded, restored = values.get(operands[1], {}), values.get(output, {})
    top = profile['output_level']
    if (encoded.get('level') != top
            or abs(encoded.get('scale_log2', math.inf) - math.log2(moduli[top])) > 1e-10
            or restored.get('level') != top - 1
            or restored.get('scale_log2') != profile['output_scale_log2']
            or restored.get('components') != profile['output_components']):
        return None
    return output


def _runtime_integer_restoration(output, consumers, values, final_ids, slots, output_level, ordinal):
    def require_type(value):
        desc = values.get(value, {})
        if (desc.get('level'), desc.get('scale_log2')) != (output_level, 40):
            raise ValueError(f'Boot step {ordinal} changes type in integer restoration')

    current, xavg, first_step, expected_step = output, 1, None, None
    while current not in final_ids and len(consumers[current]) == 2:
        rotation = next((step for step in consumers[current] if step['op'] == 'rotate'), None)
        addition = next((step for step in consumers[current] if step['op'] == 'add_cc'), None)
        if rotation is None or addition is None:
            break
        rotated = str(rotation['output'])
        inputs = list(map(str, addition['inputs']))
        if len(inputs) != 2 or set(inputs) != {current, rotated}:
            break
        step = rotation['attrs'].get('steps')
        if (list(map(str, rotation['inputs'])) != [current] or type(step) is not int
                or not 0 < step < slots or (expected_step is not None and step != expected_step)
                or rotated in final_ids or consumers[rotated] != [addition]):
            raise ValueError(f'Boot step {ordinal} has an invalid XAVG rotation')
        current = str(addition['output'])
        require_type(rotated)
        require_type(current)
        if first_step is None:
            first_step = step
        expected_step = step * 2
        xavg *= 2
        if xavg > slots:
            raise ValueError(f'Boot step {ordinal} has too many XAVG rotations')
    if xavg > 1 and (slots % xavg or first_step != slots // xavg):
        raise ValueError(f'Boot step {ordinal} has an invalid XAVG replica count')

    base = acc = current
    q = 1
    doubles = [step for step in consumers[base] if step['op'] == 'add_cc'
               and list(map(str, step['inputs'])) == [base, base]]
    if not doubles:
        return acc, xavg, q
    if len(doubles) != 1 or base in final_ids:
        raise ValueError(f'Boot step {ordinal} has an invalid first integer doubling')
    step, = doubles
    chain_users = {step['ordinal']}
    acc, q = str(step['output']), 2
    require_type(acc)
    while acc not in final_ids and len(consumers[acc]) == 1:
        step, = consumers[acc]
        if step['op'] != 'add_cc':
            break
        inputs = list(map(str, step['inputs']))
        if inputs == [acc, acc]:
            q *= 2
        elif inputs in ([acc, base], [base, acc]):
            chain_users.add(step['ordinal'])
            q += 1
        else:
            break
        acc = str(step['output'])
        require_type(acc)
        if xavg * q > (1 << 28):
            raise ValueError(f'Boot step {ordinal} has an invalid integer factor')
    if {step['ordinal'] for step in consumers[base]} != chain_users:
        raise ValueError(f'Boot step {ordinal} escapes its integer restoration')
    return acc, xavg, q


def _runtime_atten_source(value, producers, transfers, ordinal, *, skip_switch=False):
    seen = set()
    while True:
        if value in seen:
            raise ValueError(f'Boot step {ordinal} has a cycle in its attenuation input')
        seen.add(value)
        if value in transfers:
            value = transfers[value]
        elif skip_switch and producers.get(value, {}).get('op') == 'mod_switch':
            value, = map(str, producers[value]['inputs'])
        else:
            return value


def _runtime_integer_scalar(source, producers, transfers, values, ordinal):
    source = _runtime_atten_source(source, producers, transfers, ordinal, skip_switch=True)
    step = producers.get(source, {})
    if step.get('op') != 'rescale' or len(step['inputs']) != 1:
        raise ValueError(f'Boot step {ordinal} lost its integer alignment Rescale')
    rescaled = source
    product = _runtime_atten_source(str(step['inputs'][0]), producers, transfers, ordinal)
    mul = producers.get(product, {})
    if mul.get('op') != 'mul_cp' or len(mul['inputs']) != 2:
        raise ValueError(f'Boot step {ordinal} lost its integer attenuation multiply')
    plain = str(mul['inputs'][-1])
    p, m, r = (values.get(value, {}) for value in (plain, product, rescaled))
    if ((p.get('scale_log2'), m.get('scale_log2'), r.get('scale_log2')) != (28, 68, 40)
            or p.get('level') != m.get('level') or r.get('level') != m['level'] - 2):
        raise ValueError(f'Boot step {ordinal} has the wrong integer attenuation type')
    encoded = _runtime_atten_source(plain, producers, transfers, ordinal)
    producer = producers.get(encoded, {})
    if (producer.get('kind') not in ('encode', 'prepare_plaintext')
            or producer.get('payload', {}).get('kind') != 'bundle'):
        raise ValueError(f'Boot step {ordinal} attenuation plaintext {plain} has no bundle encoding')
    return encoded


def audit_runtime_plan_only(plan, spec, earth_boots, *, native_scale_log2=None, bundle=None):
    """Audit the compiled physical Boot contract without opening lowered MLIR."""
    target = plan['target']
    if target['target_id'] != spec['target_id'] or target['world_size'] != 1 or target['device_counts'] != [1]:
        raise ValueError('Expected a single-device Poseidon GPU RuntimePlan')
    profile = spec['boot_profiles'][0]
    values = {str(row['id']): row for row in plan['values']}
    s2c = _check_s2c_plan(plan, spec, values)
    integer = any('atten_factor' in row or 'atten_xavg' in row for row in earth_boots)
    if integer and not s2c:
        raise ValueError('Integer Boot attenuation requires S2C')
    slots = spec['context']['poly_degree'] // 2 if integer else None
    producers = {}
    transfers = {}
    scalars = {}
    consumers = defaultdict(list)
    boot_steps = []
    for phase in ('initialization', 'execution', 'finalization'):
        for step in plan[phase]:
            if integer and 'output' in step:
                producers[str(step['output'])] = step
            if integer and step['kind'] == 'transfer':
                for source, destination in zip(step['inputs'], step['outputs'], strict=True):
                    destination = str(destination)
                    if destination in transfers:
                        raise ValueError(f'Ambiguous attenuation transfer destination {destination}')
                    transfers[destination] = str(source)
            if step['kind'] != 'compute':
                continue
            if step['op'] == 'boot':
                boot_steps.append(step)
            for operand in set(map(str, step['inputs'])):
                consumers[operand].append(step)
    if len(boot_steps) != len(earth_boots):
        raise ValueError('RuntimePlan Boot count differs from the Agent trace')
    final_outputs = list(map(str, plan['final_outputs']))
    final_ids = set(final_outputs)
    expected_scale = 40 if s2c else (
        native_scale_log2 if native_scale_log2 is not None else profile.get('input_scale_log2'))
    fused = [row for row in earth_boots if row.get('fused_atten_mask')]
    match_levels = all('emitter_input_level' in row for row in earth_boots)
    expected_fused = Counter((row.get('emitter_input_level') if match_levels else None, row.get('atten_k', 0))
                             for row in fused)
    observed_fused = Counter()
    max_drift = 0.0
    boots = []
    for step in sorted(boot_steps, key=lambda item: item['ordinal']):
        ordinal = step['ordinal']
        inputs = list(map(str, step['inputs']))
        output = str(step['output'])
        before = values.get(inputs[0], {}) if len(inputs) == 1 else {}
        after = values.get(output, {})
        attrs = step['attrs']
        scale = before.get('scale_log2', math.nan)
        if (not before or not after or step['place'] != {'kind': 'device', 'rank': 0, 'index': 0}
                or attrs.get('implementation') != 'native' or attrs.get('operator_profile') != profile['profile_id']
                or not profile['input_level_min'] <= before.get('level', -1) <= profile['input_level_max']
                or before.get('components') != profile['input_components']
                or not math.isfinite(scale) or scale <= 0
                or any(after.get(key) != profile['output_' + key]
                       or attrs.get('target_' + key) != profile['output_' + key]
                       for key in ('level', 'scale_log2', 'components'))):
            raise ValueError(f'RuntimePlan Boot contract differs at step {ordinal}')
        drift = abs(scale - expected_scale) if expected_scale is not None else 0.0
        if (s2c and (type(scale) is not int or scale != 40
                     or before['level'] != 5 or after['level'] != profile['output_level'] or after['scale_log2'] != 40)
                or drift > 1e-6):
            raise ValueError(f'Boot input scale differs at step {ordinal}')
        max_drift = max(max_drift, drift)
        current, k = output, 0
        xavg, factor = 1, 1
        if integer:
            current, xavg, q = _runtime_integer_restoration(
                output, consumers, values, final_ids, slots, profile['output_level'], ordinal)
            factor = xavg * q
            k = (factor - 1).bit_length()
            if factor > 1:
                encoded = _runtime_integer_scalar(inputs[0], producers, transfers, values, ordinal)
                expected_scalar = 1.0 / factor
                if scalars.setdefault(encoded, expected_scalar) != expected_scalar:
                    raise ValueError(f'Conflicting Boot attenuation for shared bundle encoding {encoded}')
        while not integer and len(consumers[current]) == 1:
            user, = consumers[current]
            if user['op'] != 'add_cc' or list(map(str, user['inputs'])) != [current, current]:
                break
            if current in final_ids:
                raise ValueError(f'Boot step {ordinal} escapes its restoration chain')
            current = str(user['output'])
            k += 1
            if s2c and (values[current]['level'], values[current]['scale_log2']) != (profile['output_level'], 40):
                raise ValueError(f'S2C Boot step {ordinal} changes level or scale in its restoration')
            if k > (28 if s2c else 16):
                raise ValueError(f'Boot step {ordinal} has an invalid restoration chain')
        boots.append(dict(ordinal=ordinal, input_id=inputs[0], output_id=output, input_level=before['level'],
                          input_scale_log2=scale, output_level=after['level'], output_scale_log2=after['scale_log2'],
                          atten_k=k))
        if integer:
            boots[-1].update(atten_factor=factor, atten_xavg=xavg)
        if fused and k:
            restored = _fused_runtime_output(current, consumers, values, final_ids, profile,
                                              spec['context']['rns_moduli'])
            if restored is not None:
                boots[-1].update(fused_atten_mask=True, mask_restore_id=restored)
                observed_fused[(before['level'] if match_levels else None, k)] += 1
    if integer:
        observed = Counter((row['input_level'] if match_levels else None,
                            row['atten_factor'], row['atten_xavg']) for row in boots)
        expected = Counter((row.get('emitter_input_level') if match_levels else None,
                            row.get('atten_factor', 1 << row.get('atten_k', 0)),
                            row.get('atten_xavg', 1)) for row in earth_boots)
        same = observed == expected
    elif match_levels:
        observed = Counter((row['input_level'], row['atten_k']) for row in boots)
        expected = Counter((row['emitter_input_level'], row.get('atten_k', 0)) for row in earth_boots)
        same = observed == expected
    else:
        observed = Counter((row['input_level'], row['atten_k']) for row in boots)
        same = Counter(row['atten_k'] for row in boots) == Counter(row.get('atten_k', 0) for row in earth_boots)
    if not same:
        raise ValueError('RuntimePlan Boot level and attenuation census differs from the Agent trace')
    if observed_fused != expected_fused:
        raise ValueError('RuntimePlan fused mask post-wrapper census differs from the Agent trace')
    if scalars:
        if bundle is None:
            raise ValueError('RuntimePlan integer attenuation requires its packed plaintext bundle')
        _audit_masks(None, plan, {}, slots, scalars=scalars, bundle=Path(bundle))
    scales = [values.get(value, {}).get('scale_log2', math.nan) for value in final_outputs]
    if any(not math.isfinite(scale) or scale <= 0
           or (native_scale_log2 is not None and abs(scale - native_scale_log2) > 1e-6)
           for scale in scales):
        raise ValueError('RuntimePlan has an invalid final output scale')
    legacy_counts = Counter((row['input_level'], row['atten_k']) for row in boots) if integer else observed
    result = dict(audit_mode='runtime_plan_only', boot_count=len(boots), boots=boots, final_outputs=final_outputs,
                final_output_scale_range=[min(scales), max(scales)] if scales else [],
                max_input_scale_drift=max_drift,
                level_atten_multiset=[[level, k, count] for (level, k), count in sorted(legacy_counts.items())])
    if integer:
        result['level_atten_factor_multiset'] = [[*key, count] for key, count in sorted(observed.items())]
    return result


def audit_compile_runtime_plan_only(trace_path, output_dir, package, *, audit_path=None):
    trace_path, output_dir, package = Path(trace_path), Path(output_dir), Path(package)
    plan_files = list(output_dir.glob('*.runtime-plan.json'))
    if len(plan_files) != 1:
        raise ValueError('Expected one compiled GPU RuntimePlan JSON')
    plan_path, = plan_files
    spec = json.loads((package/'config/operator-spec.json').read_text())
    earth_boots = json.loads((trace_path.parent/'agent_boot_trace.json').read_text())
    native = any(row.get('atten_k', 0) or row.get('atten_factor', 0)
                 or row.get('boot_scale_align', False) for row in earth_boots)
    scale = spec['context']['default_scale_log2'] if native else None
    bundle = None
    if any('atten_factor' in row for row in earth_boots):
        bundles = list(output_dir.glob('*.bundle'))
        if len(bundles) != 1:
            raise ValueError('Expected one packed bundle for integer Boot attenuation')
        bundle, = bundles
    result = audit_runtime_plan_only(json.loads(plan_path.read_text()), spec, earth_boots,
                                     native_scale_log2=scale, bundle=bundle)
    result['plan'] = plan_path.name
    destination = output_dir/'agent_boot_audit.json' if audit_path is None else Path(audit_path)
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result
