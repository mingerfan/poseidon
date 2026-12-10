"""Rank local legal actions with an optional one-shot, advisory LLM call."""

import json
import math
import re

from ..search_budget import LANES, current_search


_PUBLIC = ('role', 'region', 'dependencies', 'local_cost', 'risk')
_STRUCTURE_LABELS = {'op_group': frozenset(('act', 'layernorm', 'rmsnorm', 'softmax', 'attention', 'maxpool',
                                           'gelu', 'silu', 'relu', 'linear', 'matmul', 'residual')),
                     'move_kind': frozenset(('deg', 'deg0', 'degree', 'iters', 'steps', 'inv_degree', 'relu_degree',
                                             'rsqrt_degree', 'exp_degree', 'inv_iters', 'rsqrt_iters'))}
_STRUCTURE_NUMERIC = ('layer_index', 'old_val', 'new_val', 'est_depth_saved', 'site_boots',
                      'site_latency_share', 'cal_max_u', 'cal_u_headroom', 'boot_barrier_slack',
                      'cal_sensitivity_rank')
_PUBLIC += (*_STRUCTURE_LABELS, *_STRUCTURE_NUMERIC)
_LABEL = re.compile(r'[A-Za-z0-9_./+:-]{1,64}')


def _public_value(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and _LABEL.fullmatch(value):
        return value
    if isinstance(value, (tuple, list)) and len(value) <= 16:
        clean = [_public_value(item) for item in value if not isinstance(item, (list, tuple))]
        if len(clean) == len(value) and None not in clean:
            return clean
    return None


def _messages(actions, combine):
    menu = []
    for index, action in enumerate(actions):
        item = {'id': str(index)}
        for key in _PUBLIC:
            value = action.get('public', {}).get(key)
            if key in _STRUCTURE_LABELS:
                if not isinstance(value, str) or value not in _STRUCTURE_LABELS[key]:
                    continue
            elif key in _STRUCTURE_NUMERIC and type(value) not in (int, float):
                continue
            value = _public_value(value)
            if value is not None:
                item[key] = value
        menu.append(item)
    instruction = ('Order the IDs of these legal precision-tuning actions by priority. '
                   'Return only a JSON object with a ranking array of ID strings.')
    if combine:
        instruction += ' You may include a pairs array containing up to two pairs of distinct ID strings.'
    return [dict(role='system', content=instruction),
            dict(role='user', content=json.dumps(menu, separators=(',', ':')))]


def rank_actions(actions, *, client=None, lane='model', compatible=None, limit=12):
    if lane not in LANES or not 1 <= limit <= 12:
        raise ValueError('Invalid tuning lane or action quota')
    actions = list(actions)[:limit]
    ids = [action['id'] for action in actions]
    if any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError('Actions require distinct nonempty string IDs')
    fallback = [(item,) for item in ids]
    budget = current_search()
    once = getattr(client, 'chat_once', None)
    if len(actions) < 2 or budget is None or budget.llm_mode == 'rules' or once is None:
        return fallback
    counter = f'{lane}_llm_calls'
    if budget.counts[counter] or sum(budget.counts[f'{name}_llm_calls'] for name in LANES) >= 2:
        return fallback
    started = budget.clock()
    exploration = budget.model_exploration if lane == 'model' else budget.gpu_exploration
    deadline = min(started + 12, exploration, budget.deadline)
    if deadline <= started:
        return fallback
    from ..llm import LLMError

    combine = budget.llm_mode == 'combine' and compatible is not None
    budget.counts[counter] += 1
    try:
        reply = once(_messages(actions, combine), purpose=f'fast-tune-{lane}', deadline=deadline)
        if budget.clock() >= deadline:
            return fallback
        content = reply['content']
        if len(content) > 8192:
            return fallback
        response = json.loads(content)
        if not isinstance(response, dict):
            return fallback
    except (LLMError, ValueError, KeyError, TypeError, TimeoutError):
        return fallback
    finally:
        budget.counts[f'{lane}_llm_seconds'] += budget.clock() - started

    keys = {str(index): index for index in range(len(actions))}
    ranking = response.get('ranking')
    order = [0]
    if isinstance(ranking, list):
        for key in ranking:
            if isinstance(key, str) and key in keys and keys[key] not in order:
                order.append(keys[key])
    order.extend(index for index in range(len(actions)) if index not in order)
    pairs = []
    seen_pairs = set()
    proposed = response.get('pairs')
    if combine and isinstance(proposed, list):
        for pair in proposed[:2]:
            if not isinstance(pair, list) or len(pair) != 2 or any(
                    not isinstance(key, str) or key not in keys for key in pair):
                continue
            left, right = (keys[key] for key in pair)
            if left == right or not compatible(actions[left], actions[right]):
                continue
            pair_key = frozenset((ids[left], ids[right]))
            if pair_key not in seen_pairs:
                pairs.append((ids[left], ids[right]))
                seen_pairs.add(pair_key)
    return ([(ids[0],), *pairs, *((ids[index],) for index in order[1:])])[:limit]
