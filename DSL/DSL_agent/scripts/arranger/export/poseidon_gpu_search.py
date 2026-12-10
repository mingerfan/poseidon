"""Bounded search of physical scale and rescale choices on one recorded GPU plan."""

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
import time

import numpy as np

if __package__:
    from .poseidon_gpu_scale import PER_SITE_SLOT_MASK_POLICY, ReductionScale, _Emitter, _Value
    from .poseidon_gpu_sensitivity import SensitivityUnavailable, ideal_sensitivity
else:
    from poseidon_gpu_scale import PER_SITE_SLOT_MASK_POLICY, ReductionScale, _Emitter, _Value
    from poseidon_gpu_sensitivity import SensitivityUnavailable, ideal_sensitivity


_OPERATORS = {
    'addcc': 'add_cc', 'addcp': 'add_cp', 'mulcc': 'mul_cc', 'mulcp': 'mul_cp',
    'negatec': 'negate', 'rotatec': 'rotate', 'relinearize': 'relinearize',
    'rescalec': 'rescale', 'modswitchc': 'mod_switch',
}
BOOT_GAIN_CANDIDATES = ('a1_unmasked_b1', 'a2_unmasked_b2')
BOOT_INPUT_SCALE_PROBES = (45.0,)
_PRIORITY_GAIN_SITES = (224, 312, 2266, 13775)
_REAL_MASK_BUDGETS = (16, 24, 32, 44, 52, 62)
_REAL_MASK_BLOCKS = (
    (224, 312), (310, 398),
    (1244, 1332, 1330, 1418, 2266, 2354),
    (2352, 2440, 3286, 3374, 3372, 3460, 4308, 4396),
    (4394, 4482, 5328, 5416, 5414, 5502, 6350, 6438),
    (6436, 6524, 8204, 8293, 8231, 8355, 9486, 9575, 9513, 9637),
    (10608, 10694, 11664), (11750, 12719, 12805, 13775),
    (13861, 15792, 15878, 17459, 17548, 17486, 17610),
    (18743, 18829, 19961),
    (20047, 21178, 21267, 21205, 21329, 22461, 22504, 22546, 22616),
)


@dataclass(frozen=True)
class PhysicalSearch:
    decisions: dict
    boot_inputs: dict
    outputs: dict
    summary: dict


@dataclass(frozen=True)
class HeadroomReport:
    headroom_strict: dict
    headroom_legal: dict
    direct_unaligned_add_sites: frozenset
    shifted_boots: dict


@dataclass(frozen=True)
class BootGainPlan:
    site_k: dict
    target_envelope: float
    k_max: int
    headroom: dict
    mock_max_abs: dict
    mode: str


@dataclass(frozen=True)
class BootInputScalePlan:
    site_overrides: dict
    allowed_physical_fields: tuple = ('input_level', 'input_scale_log2')


def _runtime_ciphertext_edges(plan, locations):
    levels = {str(row['id']): row['level'] for row in plan['values']
              if row['kind'] == 'ciphertext'}
    operations = {}
    uses = defaultdict(list)
    for phase in ('initialization', 'execution', 'finalization'):
        for step in plan[phase]:
            kind = step['kind']
            if kind not in ('compute', 'transfer', 'replicate'):
                continue
            args = [str(value) for value in step['inputs'] if str(value) in levels]
            outputs = [step['output']] if kind == 'compute' else step['outputs']
            for output in map(str, outputs):
                if output not in levels:
                    continue
                op = step.get('op', kind)
                operations[output] = (op, args, step['ordinal'])
                for arg in set(args):
                    uses[arg].append(output)
    entries, boot_inputs = {}, {}
    for row in locations:
        source, output = str(row['input_id']), str(row['output_id'])
        op, args, _ = operations[output]
        node = row['agent_node']
        if op != 'boot' or args != [source] or node in entries or output in boot_inputs:
            raise ValueError('Expected an audited, unique RuntimePlan Boot')
        boot_inputs[output] = node
        entry = output
        if row.get('slot_mask_ids'):
            product, = uses[entry]
            entry, = uses[product]
            if operations[product][0] != 'mul_cp' or operations[entry][0] != 'rescale':
                raise ValueError('Expected the existing inverse mask and Rescale after Boot')
        entries[node] = entry
    if {v for v, (op, _, _) in operations.items() if op == 'boot'} != boot_inputs.keys():
        raise ValueError('RuntimePlan headroom requires every native Boot audit row')
    return levels, operations, uses, entries, boot_inputs


def compute_runtime_plan_headroom(plan, locations, *, pinned_modswitches=(),
                                  l_native_min=4, max_boot_drop=1, max_output_drop=1):
    """Compute each ciphertext's minimum level over all downstream uses."""
    levels, operations, uses, entries, boot_inputs = _runtime_ciphertext_edges(plan, locations)
    outputs = set(map(str, plan['final_outputs']))
    pinned_modswitches = set(pinned_modswitches)
    needs = {}
    order = [str(value) for value in plan['external_inputs'] if str(value) in levels]
    order.extend(operations)
    for value in reversed(order):
        base_level = levels[value]
        demands = [(base_level, max(1, base_level - max_output_drop))] if value in outputs else []
        for consumer in uses[value]:
            op, _, ordinal = operations[consumer]
            if consumer in boot_inputs:
                demands.append((base_level, max(l_native_min, base_level - max_boot_drop)))
                continue
            required = needs[consumer]
            drop = base_level - levels[consumer] if (
                op == 'rescale' or op == 'mod_switch' and ordinal in pinned_modswitches) else 0
            if op == 'rescale' and drop <= 0:
                raise ValueError('RuntimePlan Rescale must discard at least one Q')
            demands.append((required[0] + drop, required[1] + drop))
        if not demands:
            # A produced but unused ciphertext has no boundary to preserve.
            demands.append((1, 1))
        needs[value] = tuple(map(max, zip(*demands)))
    direct = frozenset(node for node, value in entries.items()
                       if any(operations[c][0] in ('add_cc', 'sub_cc') for c in uses[value]))
    strict = {node: levels[value] - needs[value][0] for node, value in entries.items()}
    legal = {node: levels[value] - needs[value][1] for node, value in entries.items()}
    return HeadroomReport(strict, legal, direct, {})


def verify_joint_level_plan(plan, locations, active_sites=(), *, pinned_modswitches=(),
                            l_native_min=4, max_boot_drop=1, max_output_drop=1,
                            l_output_min=1, v2_region_outputs=None, mask_sites=(), _prepared=None):
    """Replay level changes jointly and return the exact boundary drops."""
    levels, operations, _, entries, boot_inputs = (_runtime_ciphertext_edges(plan, locations)
                                                   if _prepared is None else _prepared)
    shifted = {}
    pinned_modswitches = set(pinned_modswitches)
    active = {entries[node] for node in active_sites}
    mask_sites = set(mask_sites)
    if active and mask_sites:
        raise ValueError('The joint plan must use one Boot wrapper')
    if mask_sites:
        l_native_min = max(4, l_native_min)
        l_output_min = max(4, l_output_min)
    mask_outputs = {entries[node] for node in mask_sites}
    verified = {str(value): levels[str(value)] for value in plan['external_inputs'] if str(value) in levels}
    for value, (op, args, ordinal) in operations.items():
        if op == 'boot':
            source, = args
            node = boot_inputs[value]
            before, after = levels[source], verified[source] - (node in mask_sites)
            allowed_drop = max_boot_drop + int(node in mask_sites)
            if after < max(l_native_min, before - allowed_drop):
                raise ValueError(f'Joint plan lowers Boot {node} below its limit')
            if after != before:
                shifted[node] = {'input_level': after}
            level = levels[value]
        else:
            level = min(verified[arg] for arg in args)
            if op == 'rescale' or op == 'mod_switch' and ordinal in pinned_modswitches:
                level -= levels[args[0]] - levels[value]
            elif op == 'mod_switch':
                level = min(level, levels[value])
        if value in active or value in mask_outputs:
            level -= 1
        if level < 1:
            raise ValueError(f'Joint gain plan exhausted the Q chain at instruction {ordinal}')
        verified[value] = level
    shifted_outputs = {}
    for output in map(str, plan['final_outputs']):
        before, after = levels[output], verified[output]
        if after < max(l_output_min, before - max_output_drop):
            raise ValueError('Joint gain plan lowers a graph output below its limit')
        if after != before:
            shifted_outputs[output] = after
    if shifted_outputs:
        shifted['__outputs__'] = shifted_outputs
    group_changes = {}
    for root, output in (v2_region_outputs or {}).items():
        shift = verified[str(output)] - levels[str(output)]
        if shift not in (0, -1):
            raise ValueError(f'Frozen v2 reduction {root} would shift by {shift} levels')
        if shift:
            group_changes[root] = shift
    if v2_region_outputs is not None:
        shifted['__v2_regions__'] = group_changes
    return shifted


def build_jacobian_orthogonal_mask(grad_dict, site_set, weights_10, *, seed=1100, sweeps=5,
                                   site_dc_scales=None, imag_dc_weight=2.0, abs_weight=0.0,
                                   abs_tol_ref=None, activation_vectors=None, activation_weight=0.0):
    """Minimize the weighted logit projections while retaining exact slot balance."""
    weights = np.asarray(weights_10, dtype=np.float64)
    selected = tuple(sorted(site_set))
    if not selected or weights.shape != (10,):
        raise ValueError('The balanced mask needs selected Boots and ten logit weights')
    blocks = []
    for site in selected:
        gradient = np.asarray(grad_dict[site], dtype=np.float64)
        if gradient.shape != (10, 8192):
            raise ValueError('Each Boot needs ten gradients over 8192 slots')
        row_weights = weights if site_dc_scales is None else np.maximum(
            weights * float(site_dc_scales[site]), float(imag_dc_weight))
        if abs_weight:
            if site_dc_scales is None or abs_tol_ref is None or not 0 < abs_tol_ref:
                raise ValueError('Absolute projection weights require a DC prior and median tolerance')
            row_weights = np.maximum(row_weights, abs_weight * float(site_dc_scales[site]) / abs_tol_ref)
        blocks.append(row_weights[:, None] * gradient)
        if activation_weight and activation_vectors is not None:
            activation = np.asarray(activation_vectors[site], dtype=np.float64)
            if activation.shape != (8192,) or not np.isfinite(activation).all():
                raise ValueError('Expected one finite frozen activation per Boot slot')
            if abs(activation.mean()) > .15 or np.max(np.abs(activation)) > 1.926:
                rms = np.linalg.norm(activation) / np.sqrt(8192)
                blocks.append((activation_weight * row_weights.max() / rms * activation)[None, :])
    matrix = np.concatenate(blocks)
    if not np.isfinite(matrix).all():
        raise ValueError('The weighted logit gradients must be finite')

    # The alternating start and stable column order give the prescribed deterministic sweeps.
    mask = np.ones(8192, dtype=np.float64)
    mask[1::2] = -1.0
    projection = matrix @ mask
    magnitude = np.linalg.norm(matrix, axis=0)

    def energy(values):
        return np.max(np.abs(values)) + 0.05 * np.linalg.norm(values)

    best = energy(projection)
    for sweep in range(sweeps):
        positive = np.flatnonzero(mask > 0)
        negative = np.flatnonzero(mask < 0)
        positive = positive[np.argsort(-magnitude[positive], kind='stable')]
        negative = negative[np.argsort(-magnitude[negative], kind='stable')]
        if sweep:
            negative = np.roll(negative, sweep)
        for i, j in zip(positive, negative, strict=True):
            trial_projection = projection + 2.0 * (matrix[:, j] - matrix[:, i])
            trial_energy = energy(trial_projection)
            if trial_energy < best:
                mask[i], mask[j] = -1.0, 1.0
                projection, best = trial_projection, trial_energy
    return mask


def real_residual_dc(peaks):
    outside_guard = np.maximum(0, np.asarray(peaks, dtype=np.float64) - 1.926) / 1.926
    return 2.0e-5 * (1.0 + 10.0 * outside_guard**2)


def real_residual_dc_v2(peaks, means):
    peaks = np.asarray(peaks, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    if (peaks.shape != means.shape or not np.isfinite(peaks).all() or
            not np.isfinite(means).all() or np.any(peaks < 0)):
        raise ValueError('Expected matching finite plaintext peaks and means')
    mean_risk = 2e-5 + 1.5e-3 * np.maximum(0.0, np.abs(means) - .15)**2
    return np.maximum(real_residual_dc(peaks), mean_risk)


def real_residual_prior(peaks, *, seed=1100, slots=8192, dc_scales=None):
    """Return fixed, independently drawn spatial residuals in logical Boot order."""
    peaks = np.asarray(peaks, dtype=np.float64)
    if peaks.ndim != 1 or not np.isfinite(peaks).all() or np.any(peaks < 0) or slots < 2:
        raise ValueError('Expected nonnegative finite Boot peaks and at least two slots')
    spatial = np.random.default_rng(seed).standard_normal((len(peaks), 2, slots))
    spatial -= spatial.mean(axis=-1, keepdims=True)
    spatial /= np.sqrt(np.mean(spatial**2, axis=-1, keepdims=True))
    dc = real_residual_dc(peaks) if dc_scales is None else np.asarray(dc_scales)
    if dc.shape != peaks.shape or not np.isfinite(dc).all():
        raise ValueError('Expected one finite real DC prior per site')
    real = dc[:, None] + 5.0e-6 * spatial[:, 0]
    imag = 2.0e-5 + 2.5e-5 * spatial[:, 1]
    return real + 1j * imag


def build_slot_l1_orthogonal_mask(grad_dict, site_set, tolerance_10, site_dc_scales, *,
                                  unmasked_dc_re=None, unmasked_dc_abs=None, imag_dc_weight=2.0,
                                  lambda_im=.50, lambda_avg=.25, activation_vectors=None,
                                  activation_weight=0.0, activation_deadzone=.025,
                                  init_mask=None, sweeps=24, block_size=256, max_refreshes_per_sweep=None):
    """Minimize the unsigned DC projections of the supplied channels with balanced exchanges."""
    return _build_slot_l1_mask(
        grad_dict, site_set, tolerance_10, site_dc_scales, unmasked_dc_re=unmasked_dc_re,
        unmasked_dc_abs=unmasked_dc_abs, imag_dc_weight=imag_dc_weight,
        lambda_im=lambda_im, lambda_avg=lambda_avg, activation_vectors=activation_vectors,
        activation_weight=activation_weight, activation_deadzone=activation_deadzone,
        init_mask=init_mask, sweeps=sweeps, block_size=block_size,
        max_refreshes_per_sweep=max_refreshes_per_sweep, checkpoint=lambda: None,
    )


def _build_slot_l1_mask(grad_dict, site_set, tolerance, site_dc_scales, *,
                        unmasked_dc_re=None, unmasked_dc_abs=None, imag_dc_weight=2.0,
                        lambda_im=.50, lambda_avg=.25, activation_vectors=None,
                        activation_weight=0.0, activation_deadzone=.025, init_mask=None,
                        sweeps=24, block_size=256, max_refreshes_per_sweep=None, checkpoint):
    sites = sorted(site_set)
    tolerance = np.asarray(tolerance, dtype=np.float64)
    if not sites or tolerance.ndim != 1 or not tolerance.size or not np.isfinite(tolerance).all() or np.any(tolerance <= 0):
        raise ValueError('Expected selected Boots and positive finite tolerances for at least one channel')
    k_channels = len(tolerance)
    if not isinstance(sweeps, int) or sweeps < 0 or not isinstance(block_size, int) or block_size < 1:
        raise ValueError('Expected nonnegative sweeps and a positive block size')
    blocks = math.ceil(4096/block_size)
    if max_refreshes_per_sweep is not None:
        if type(max_refreshes_per_sweep) is not int or max_refreshes_per_sweep < 1:
            raise ValueError('Expected a positive refresh limit per sweep or None')
        blocks = min(blocks,max_refreshes_per_sweep)
    rows = np.stack([np.asarray(grad_dict[s], dtype=np.float64) for s in sites])
    scales = np.asarray([site_dc_scales[s] for s in sites], dtype=np.float64)
    if (rows.shape != (len(sites),k_channels,8192) or not np.isfinite(rows).all() or
            not np.isfinite(scales).all() or np.any(scales < 0)):
        raise ValueError('Expected finite gradients for all channels over 8192 slots and a DC scale per Boot')
    offsets = np.stack([np.zeros(k_channels) if off is None else np.asarray(off, dtype=np.float64)
                        for off in (unmasked_dc_re,unmasked_dc_abs)])
    if offsets.shape != (2,k_channels) or not np.isfinite(offsets).all() or np.any(offsets < 0):
        raise ValueError('Expected nonnegative unsigned contributions for all channels')
    norms = np.linalg.norm(rows, axis=2)
    absolute_scale = float((norms*scales[:,None]).sum(axis=0).max()) or 1.
    real_scale = float(((norms*scales[:,None]).sum(axis=0)/tolerance).max()) or 1.
    imag_scale = float((imag_dc_weight*norms.sum(axis=0)).max()) or 1.
    coefficients = np.stack((1/(real_scale*tolerance), np.full(k_channels,1/absolute_scale),
                             np.full(k_channels,imag_dc_weight/imag_scale)))
    offset = np.vstack((offsets[0]/real_scale,offsets[1]/absolute_scale,np.zeros(k_channels)))
    weights = np.array([1.,1.,lambda_im])

    mask = np.tile((1.,-1.),4096) if init_mask is None else np.array(init_mask,dtype=np.float64,copy=True)
    if mask.shape != (8192,) or np.any(np.abs(mask) != 1) or mask.sum() != 0:
        raise ValueError('Expected a balanced 8192-slot sign mask')
    columns = np.ascontiguousarray(np.moveaxis(rows,2,0))
    del rows
    flat = columns.reshape(8192,-1)
    activation_rows = []
    activation_norms = []
    if activation_vectors is not None:
        for site in sites:
            x = np.asarray(activation_vectors[site],dtype=np.float64)
            if x.shape != (8192,) or not np.isfinite(x).all():
                raise ValueError('Expected finite frozen 8192-slot activations')
            mu = abs(x.mean())
            if mu > .15 or np.max(np.abs(x)) > 1.926:
                activation_norms.append(8192*max(mu,.15))
                activation_rows.append(x)
    act_cols = (np.ascontiguousarray(np.stack(activation_rows,axis=1)/activation_norms)
                if activation_rows else np.empty((8192,0)))
    projection = (mask @ flat).reshape(len(sites),k_channels)
    activation = mask @ act_cols

    def channels(projected):
        absolute = np.abs(projected)
        real = scales @ absolute
        totals = np.stack((real,real,absolute.sum(axis=0)))
        return totals*coefficients+offset

    def energy(projected, activated):
        values = channels(projected)
        excess = np.maximum(np.abs(activated)-activation_deadzone,0.)
        return float(weights @ (values.max(axis=1)+lambda_avg*values.mean(axis=1))
                     + activation_weight*(excess@excess))

    def direction():
        values = channels(projection)
        focus = np.full((3,k_channels),lambda_avg/k_channels)
        focus[np.arange(3),np.argmax(values,axis=1)] += 1.
        factors = focus*weights[:,None]*coefficients
        row_grad = (scales[:,None]*(factors[0]+factors[1]) + factors[2])*np.sign(projection)
        act_grad = 2*activation_weight*np.maximum(np.abs(activation)-activation_deadzone,0.)*np.sign(activation)
        return flat @ row_grad.reshape(-1) + act_cols @ act_grad

    best = initial = energy(projection,activation)
    accepted = 0
    empty_rounds = used = 0

    def exchange(positive, negative, derivative=None):
        nonlocal best, projection, activation, accepted
        updates = 0
        n_neg = len(negative)
        count = min(block_size,len(positive),n_neg)
        for k,i in enumerate(positive[:count]):
            if derivative is not None and derivative[i]-derivative[negative[k]] <= 0.:
                break
            partners = (negative[k],negative[(k+n_neg//4)%n_neg],negative[(k+n_neg//2)%n_neg])
            for j in dict.fromkeys(partners):
                if not remaining[j]:
                    continue
                trial = projection+2*(columns[j]-columns[i])
                act_trial = activation+2*(act_cols[j]-act_cols[i])
                score = energy(trial,act_trial)
                if score < best:
                    mask[i],mask[j] = -1.,1.
                    projection,activation,best = trial,act_trial,score
                    remaining[i] = remaining[j] = False
                    updates += 1
                    break
        accepted += updates
        return updates

    for sweep in range(sweeps):
        if best == 0.:
            break
        used = sweep+1
        before = accepted
        remaining = np.ones(len(mask),dtype=bool)
        for _ in range(blocks):
            checkpoint()
            if best == 0.:
                break
            derivative = direction()
            positive = np.flatnonzero((mask > 0)&remaining)
            negative = np.flatnonzero((mask < 0)&remaining)
            if not len(positive) or not len(negative):
                break
            positive = positive[np.argsort(-derivative[positive],kind='stable')]
            negative = negative[np.argsort(derivative[negative],kind='stable')]
            if not exchange(positive,negative,derivative):
                exchange(positive,np.roll(negative,sweep+1))
            remaining[positive[:block_size]] = False
            remaining[negative[:block_size]] = False
        empty_rounds = empty_rounds+1 if accepted==before else 0
        if empty_rounds == 2:
            break
    # Check the reported objective and projections against the accepted final signs.
    projection = (mask @ flat).reshape(len(sites),k_channels)
    activation = mask @ act_cols
    real = scales @ np.abs(projection)
    return mask, dict(initial_energy=initial,final_energy=energy(projection,activation),
                      sweeps_used=used,swaps_accepted=accepted,
                      lag1_autocorr=float(abs(np.mean(mask*np.roll(mask,-1)))),
                      max_activation_ratio=float(np.max(np.abs(activation),initial=0.)),
                      dc_U_re=float(np.max(real/tolerance+offsets[0])),
                      dc_U_abs=float(np.max(real+offsets[1])),
                      dc_U_imag=float(imag_dc_weight*np.abs(projection).sum(axis=0).max()))


def real_residual_partitions(sites):
    sites = tuple(sites)
    if len(sites) != 62 or set(sites) != set().union(*_REAL_MASK_BLOCKS):
        raise ValueError('The stress partitions require the 62 frozen ResNet20 Boots')
    return {
        'P-Indep': tuple((site,) for site in sites),
        'P-Block-block': _REAL_MASK_BLOCKS,
        'P-Block-stage': _REAL_MASK_BLOCKS[:2] + tuple(
            sum(_REAL_MASK_BLOCKS[start:start + 3], ()) for start in (2, 5, 8)),
    }


def real_residual_signs(sites, *, seed=1100, trials=64):
    result = {}
    for mode, groups in real_residual_partitions(sites).items():
        group_index = {site: i for i, group in enumerate(groups) for site in group}
        draws = np.random.default_rng(seed).choice((-1, 1), size=(trials, len(groups), 2))
        result[mode] = draws[:, [group_index[site] for site in sites]]
    return result


def _linear_real_columns(gradients, residuals):
    return np.einsum('sij,sj->si', gradients, residuals.real, optimize=True)


def _stress_metrics(j_real, j_imag, worst_real, worst_joint, signs, projection):
    j = np.maximum(j_real, j_imag)
    ratios = []
    for columns in (worst_real, np.full(len(j), 2)):
        contributions = signs[:, :, 0] * projection[:, columns].T
        ratios.append(np.sum(np.abs(contributions), axis=1) /
                      np.maximum(np.abs(contributions.sum(axis=1)), 1e-12))
    return dict(J=j, J_real=j_real, J_imag=j_imag,
                argmax_real=worst_real, argmax_J=worst_joint,
                p95_J=float(np.quantile(j, .95)), median_J=float(np.median(j)),
                p95_J_real=float(np.quantile(j_real, .95)), median_J_real=float(np.median(j_real)),
                p95_J_imag=float(np.quantile(j_imag, .95)), median_J_imag=float(np.median(j_imag)),
                kappa_re_worst_median=float(np.median(ratios[0])),
                kappa_re_slot2_median=float(np.median(ratios[1])),
                kappa_re_worst_p95=float(np.quantile(ratios[0], .95)),
                kappa_re_slot2_p95=float(np.quantile(ratios[1], .95)))


def run_plaintext_dual_stress_mc(gradients, reference, residuals, signs, *,
                                 replay=None, tail_gradient=None, checkpoint=lambda: None,
                                 per_slot_metrics=False):
    """Score paired stress draws. Exact replay returns full output slots for each batch."""
    tolerance = 1e-5 + 1e-4 * np.abs(reference)
    projection = _linear_real_columns(gradients, residuals)
    u_re = float(np.max(np.sum(np.abs(projection[:, :10]), axis=0) / tolerance[:10]))
    imag_projection = np.einsum('sij,sj->si', gradients, residuals.imag, optimize=True)
    extended = {}
    result = {}
    for mode, draws in signs.items():
        checkpoint()
        if replay is None:
            real = np.abs(draws[:, :, 0] @ projection) / tolerance[:projection.shape[1]]
            imag = np.abs(draws[:, :, 1] @ imag_projection) / 1e-5
        else:
            decoded = replay(residuals, draws, checkpoint)
            if decoded.shape != (len(draws), len(reference)) or not np.isfinite(decoded).all():
                raise ValueError('Expected a full finite plaintext result for every stress draw')
            delta = decoded - reference
            real = np.abs(delta.real) / tolerance
            imag = np.abs(delta.imag) / 1e-5
        worst_real = real.argmax(axis=1)
        j_real = real[np.arange(len(draws)), worst_real]
        joint = np.maximum(real, imag)
        worst_joint = joint.argmax(axis=1)
        # The final layout clears padding in the frozen replay. A different layout may
        # still supply its extra gradients without changing the ten-logit bound.
        extra_slots = sorted(set(worst_real) - set(range(projection.shape[1])))
        if extra_slots:
            if tail_gradient is None:
                raise ValueError('The worst real slot needs a plaintext gradient')
            for slot in extra_slots:
                if slot not in extended:
                    extended[slot] = np.einsum('sd,sd->s', tail_gradient(slot), residuals.real)
            columns = list(range(projection.shape[1])) + extra_slots
            compact = np.column_stack([projection, *[extended[slot] for slot in extra_slots]])
            compact_indices = np.array([columns.index(slot) for slot in worst_real])
            score = _stress_metrics(j_real, imag.max(axis=1), compact_indices, worst_joint, draws, compact)
            score['argmax_real'] = worst_real
        else:
            score = _stress_metrics(j_real, imag.max(axis=1), worst_real, worst_joint, draws, projection)
        if per_slot_metrics:
            max_real = (real*tolerance[:real.shape[1]]).max(axis=1)
            score.update(max_real=max_real, p95_max_real=float(np.quantile(max_real,.95)),
                         p95_real_by_slot=np.quantile(real[:,:10],.95,axis=0),
                         padding_within_tol=None if replay is None else bool(
                             np.all(real[:,10:] * tolerance[10:] < 1e-5)
                             and np.all(imag[:,10:] < 1.0)))
        result[mode] = score
    metrics = dict(U_re=u_re,modes=result)
    if per_slot_metrics:
        metrics['U_abs'] = float(np.max(np.sum(np.abs(projection[:,:10]),axis=0)))
    return metrics


def _real_residual_gate(baseline, candidate):
    baseline_bound = baseline['U_re']
    checks = {}
    for mode, new in candidate['modes'].items():
        old = baseline['modes'][mode]
        wins = int(np.count_nonzero(new['J'] < old['J']))
        checks[mode] = dict(
            joint_p95=new['p95_J'] <= .5 * old['p95_J'],
            joint_median=new['median_J'] <= .5 * old['median_J'],
            real_p95=new['p95_J_real'] <= .5 * old['p95_J_real'],
            wins=wins >= 58,
            wins_count=wins,
            kappa=(new['median_J_real'] <= .25 * old['median_J_real'] or
                   new['kappa_re_worst_median'] <= max(2.5, 1.25 * old['kappa_re_worst_median'])),
        )
    passed = candidate['U_re'] <= .5 * baseline_bound and all(
        all(value for key, value in check.items() if key != 'wins_count') for check in checks.values())
    return passed, checks


def _real_mask_top_three(sites, selected, gradients, tolerance, residuals, masked, signs):
    """Rank singleton gains by the real P95 decrease against the common baseline."""
    before = _linear_real_columns(gradients, residuals) / tolerance[:gradients.shape[1]]
    after = _linear_real_columns(gradients, masked) / tolerance[:gradients.shape[1]]
    draw = signs['P-Indep'][:, :, 0]
    baseline = draw @ before
    gains = []
    for i, site in enumerate(sites):
        if site in selected:
            point = baseline + draw[:, i, None] * (after[i] - before[i])
            p95 = np.quantile(np.max(np.abs(point), axis=1), .95)
            gains.append((float(p95), site))
    return [site for _, site in sorted(gains)[:3]]


def _r12_stress_gate(baseline, c1, candidate):
    bounds = dict(
        normalized=candidate['U_re'] <= min(.70*c1['U_re'],.25*baseline['U_re']),
        absolute=candidate['U_abs'] <= min(.45*c1['U_abs'],.25*baseline['U_abs']),
    )
    checks = {}
    for mode, new in candidate['modes'].items():
        old = c1['modes'][mode]
        base = baseline['modes'][mode]
        slot_limits = np.maximum(1.15*old['p95_real_by_slot'],.25*old['p95_J_real'])
        regression = np.flatnonzero(new['p95_real_by_slot'] > slot_limits).tolist()
        real_wins = int(np.count_nonzero(new['J_real'] < old['J_real']))
        abs_wins = int(np.count_nonzero(new['max_real'] < old['max_real']))
        base_wins = int(np.count_nonzero(new['J'] < base['J']))
        failures = []
        if new['p95_J_real'] > .65*old['p95_J_real'] or real_wins < 58:
            failures.append('normalized_real')
        if new['p95_max_real'] > .45*old['p95_max_real'] or abs_wins < 58:
            failures.append('absolute_real')
        if base_wins < 60:
            failures.append('base_wins')
        if new['p95_J_imag'] > 1.05*old['p95_J_imag'] or new['median_J_imag'] > 1.05*old['median_J_imag']:
            failures.append('imaginary')
        if regression:
            failures.append('slot_migration')
        if new['padding_within_tol'] is False:
            failures.append('padding')
        if (new['median_J_real'] >= .5*old['median_J_real'] and
                new['kappa_re_worst_median'] > max(2.5,1.25*old['kappa_re_worst_median'])):
            failures.append('cancellation')
        checks[mode] = dict(failures=failures,regressed_slots=regression,real_wins=real_wins,
                            absolute_wins=abs_wins,base_wins=base_wins)
    return dict(passed=all(bounds.values()) and all(not row['failures'] for row in checks.values()),
                bounds=bounds,modes=checks)


def _r13b_dc_trials(gradients, tolerance, dc, mask, signs):
    projection = _linear_real_columns(gradients,dc[:,None]*mask)
    return {mode:np.max(np.abs(draws[:,:,0] @ projection)/tolerance,axis=1)
            for mode,draws in signs.items()}


def _r13b_stress_gate(baseline, c1, candidate, c1_dc, candidate_dc, sigma_sp_2):
    gate = _r12_stress_gate(baseline,c1,candidate)
    q95_sp_floor = 1.96*sigma_sp_2
    median_limit = 1.65*sigma_sp_2
    for mode,row in gate['modes'].items():
        old = c1['modes'][mode]
        new = candidate['modes'][mode]
        old_dc = c1_dc[mode]
        new_dc = candidate_dc[mode]
        c1_dc_p95 = float(np.quantile(old_dc,.95))
        dc_p95 = float(np.quantile(new_dc,.95))
        dc_limit = .50*c1_dc_p95
        dc_wins = int(np.count_nonzero(new_dc<old_dc))
        dc_passed = dc_p95<=dc_limit and dc_wins>=58
        row['dc'] = dict(p95=dc_p95,c1_p95=c1_dc_p95,p95_limit=dc_limit,
                         real_wins=dc_wins,passed=dc_passed)

        stage = mode=='P-Block-stage'
        tail = old['J_real']>=150.
        n_tail = int(np.count_nonzero(tail))
        w_tail = int(np.count_nonzero(tail & (new['J_real']<old['J_real'])))
        tail_fraction = w_tail/n_tail if n_tail else None
        use_tail = n_tail >= (8 if stage else 1)
        min_fraction = .85 if stage else .80
        tail_passed = (tail_fraction>=min_fraction if use_tail else
                       new['median_J_real']<=median_limit)
        p95_limit = .65*old['p95_J_real']
        if stage:
            p95_limit = max(p95_limit,1.65*q95_sp_floor)
        checks = dict(p95=new['p95_J_real']<=p95_limit,tail_or_median=tail_passed)
        if stage:
            checks['kappa'] = new['kappa_re_worst_median']<=4.
        else:
            checks['real_wins'] = row['real_wins']>=42
        replay_passed = all(checks.values())
        row['tail'] = dict(n_tail=n_tail,w_tail=w_tail,fraction=tail_fraction,
                           min_fraction=min_fraction,use_tail=use_tail,median_limit=median_limit,
                           p95_limit=p95_limit,checks=checks,passed=replay_passed)
        if 'normalized_real' in row['failures']:
            row['failures'].remove('normalized_real')
        if not dc_passed or not replay_passed:
            row['failures'].append('normalized_real')
    gate['passed'] = all(gate['bounds'].values()) and all(not row['failures'] for row in gate['modes'].values())
    return gate


def _r13_decompose(d, z, selected, expected, tolerance, sites, *, padding_verified):
    total = d+z
    overlap = np.abs(d)+np.abs(z)-np.abs(total)
    unmasked_dc = np.abs(d[~selected]).sum(axis=0)
    masked_dc = np.abs(d[selected]).sum(axis=0)
    space = np.abs(z).sum(axis=0)
    triangle = unmasked_dc+masked_dc+space
    overlap_sum = overlap.sum(axis=0)
    combined = np.abs(total).sum(axis=0)
    normalized = combined/tolerance
    fixed_lower = np.abs(total[~selected]).sum(axis=0)
    reverse = np.maximum(fixed_lower,np.abs(unmasked_dc+masked_dc-space))
    exact_site = float(np.max(np.abs(np.abs(total)-(np.abs(d)+np.abs(z)-overlap))))
    exact_slot = float(np.max(np.abs(combined-(triangle-overlap_sum))))
    if (exact_site > 1e-15 or overlap.min() < -1e-15 or exact_slot > 1e-12
            or np.any(reverse > combined+1e-12)):
        raise ValueError('The D3 unsigned decomposition failed its reconstruction checks')
    table = dict(tol=tolerance,unmasked_dc_l1=unmasked_dc,masked_dc_l1=masked_dc,
                 spatial_fixed_l1=space,triangle_sum_l1=triangle,same_site_overlap_l1=overlap_sum,
                 r12_combined_l1=combined,triangle_sum_norm=triangle/tolerance,
                 same_site_overlap_norm=overlap_sum/tolerance,r12_combined_norm=normalized,
                 spatial_expected_l1=expected.sum(axis=0),provable_unmasked_fixed_floor=fixed_lower,
                 provable_same_mask_reverse_tri_lower=reverse,
                 zero_dc_expected_reference=fixed_lower+expected[selected].sum(axis=0))
    return dict(
        by_slot=[dict(slot=j,**{k:float(v[j]) for k,v in table.items()}) for j in range(10)],
        by_site=[dict(site=s,d_sj=d[i].tolist(),z_sj=z[i].tolist(),t_sj=total[i].tolist(),
                      overlap_sj=overlap[i].tolist()) for i,s in enumerate(sites)],
        U_re=float(normalized.max()),U_re_worst_slot=int(normalized.argmax()),
        U_abs=float(combined.max()),U_abs_worst_slot=int(combined.argmax()),
        max_site_reconstruction_err=exact_site,max_slot_reconstruction_err=exact_slot,
        padding_max_real=0. if padding_verified else None,padding_max_imag=0. if padding_verified else None,
    )


_R13_ELIGIBLE = {
    'd2_shared_l1_cold_act0':'shared_l1', 'd2_shared_l1_cold_act1':'shared_l1',
    'd2_shared_l1_warm_act1':'shared_l1', 'd2_dual_l1_cold_act0':'dual_group_l1',
    'd2_dual_l1_warm_act1':'dual_group_l1',
}


def _r13_min_gap(candidates, thresholds):
    if not candidates:
        return dict(best_joint_candidate=None,best_joint_max_ratio=None,
                    min_U_re=None,min_U_re_gap=None,min_U_abs=None,min_U_abs_gap=None)
    re_limit, abs_limit = (thresholds[k] for k in ('U_re_limit','U_abs_limit'))

    def ratio(row):
        def divide(value,limit):
            return value/limit if limit else (0. if not value else math.inf)
        return max(divide(row['U_re'],re_limit),divide(row['U_abs'],abs_limit))

    best = min(candidates,key=lambda row:(ratio(row),row['label']))
    min_re = min(row['U_re'] for row in candidates)
    min_abs = min(row['U_abs'] for row in candidates)
    rate = ratio(best)
    return dict(best_joint_candidate=best['label'],best_joint_max_ratio=rate if math.isfinite(rate) else None,
                min_U_re=min_re,min_U_re_gap=min_re-re_limit,min_U_abs=min_abs,min_U_abs_gap=min_abs-abs_limit)


def _r13_step0d_gate(candidates, thresholds, *, timed_out=False):
    eligible = [row for row in candidates if row['label'] in _R13_ELIGIBLE
                and _R13_ELIGIBLE[row['label']] == row.get('family')]
    families = {k:[] for k in ('shared_l1','dual_group_l1')}
    passes = []
    for row in eligible:
        if row['U_re'] <= thresholds['U_re_limit'] and row['U_abs'] <= thresholds['U_abs_limit']:
            passes.append(row['label'])
            families[row['family']].append(row['label'])
    state = {(False,False):'S1-DIAG-INF',(True,False):'PASS_SINGLE_ONLY',
             (False,True):'PASS_DUAL_ONLY',(True,True):'PASS_BOTH'}
    status = 'S1-DIAG-TIMEOUT' if timed_out else state[tuple(map(bool,families.values()))]
    minimum = _r13_min_gap(eligible,thresholds)
    minimum['by_family'] = {k:_r13_min_gap([r for r in eligible if r['family']==k],thresholds) for k in families}
    return dict(thresholds=thresholds,eligible_candidates=list(_R13_ELIGIBLE),passing_candidates=passes,
                passing_by_family=families,min_gap=minimum,status=status,
                proceed_to_cpu2=status.startswith('PASS_'))


def _mask_level_inputs(plan, audit):
    edges = _runtime_ciphertext_edges(plan,audit['boots'])
    _, ops, _, _, _ = edges
    tagged = {str(row['value_id']):row['node'] for row in audit['region_values']}
    pinned = [ordinal for out,(op,args,ordinal) in ops.items() if op=='mod_switch'
              and (out in tagged or any(a in tagged for a in args))]
    wanted = {group['root'] for group in audit['v2_reduction_groups']}
    roots = {tagged[out]:out for out,(op,_,_) in ops.items()
             if op=='rescale' and tagged.get(out) in wanted}
    if set(roots) != wanted:
        raise ValueError('Expected the pinned v2 reduction roots')
    return edges,pinned,roots


class _R13MaskProblem:
    def __init__(self, plan, audit, peaks, means, activations, grad_dict, reference, c1_frozen, checkpoint):
        self.plan = plan
        self.locations = audit['boots']
        self.sites = [row['agent_node'] for row in self.locations]
        self.reference = np.asarray(reference,dtype=np.float64)
        self.tolerance = 1e-5+1e-4*np.abs(self.reference[:10])
        self.activations, self.grad_dict = activations,grad_dict
        self.gradients = np.stack([grad_dict[s] for s in self.sites])
        if self.reference.shape != (8192,) or self.gradients.shape != (62,10,8192):
            raise ValueError('Expected the frozen 62-Boot, 8192-slot plaintext model')
        self.padding_verified = (audit.get('r13_plaintext_padding_zero') is True
                                 and not np.any(self.reference[10:]))
        peak = np.asarray([peaks[s] for s in self.sites])
        mean = np.asarray([means[s] for s in self.sites])
        self.dc = real_residual_dc_v2(peak,mean)
        self.dc_by_site = dict(zip(self.sites,self.dc,strict=True))
        self.prior = real_residual_prior(peak,dc_scales=self.dc)
        self.spatial = self.prior.real-self.dc[:,None]
        self.alt_dc = 2e-5+5e-3*np.abs(mean)**3
        self.expected = np.sqrt(2./np.pi)*5e-6*np.linalg.norm(self.gradients,axis=2)
        self.c1_sites = set(c1_frozen['sites'])
        self.c1_mask = np.asarray(c1_frozen['mask'])
        if len(self.c1_sites)!=52 or not self.c1_sites<=set(self.sites) or self.c1_mask.shape!=(8192,):
            raise ValueError('Expected the frozen C1 layout and balanced mask')
        if np.any(np.abs(self.c1_mask)!=1) or self.c1_mask.sum()!=0:
            raise ValueError('Frozen C1 mask is not balanced')
        summed = np.abs(self.gradients.sum(axis=2))
        self.unmasked_dc = summed*self.dc[:,None]
        score = (np.max(summed/self.tolerance,axis=1)*self.dc
                 + np.max(summed,axis=1)*self.dc/np.median(self.tolerance)
                 + .5*np.max(summed,axis=1))
        self.scores = dict(zip(self.sites,score,strict=True))
        self.ranked = sorted(self.sites,key=lambda s:(-self.scores[s],s))
        self.edges,self.pinned,self.roots = _mask_level_inputs(plan,audit)
        self.physical = {}
        self.checkpoint = checkpoint

    def legal(self, selected):
        self.checkpoint()
        key = frozenset(selected)
        if key not in self.physical:
            try:
                self.physical[key] = verify_joint_level_plan(
                    self.plan,self.locations,mask_sites=key,pinned_modswitches=self.pinned,
                    l_output_min=4,v2_region_outputs=self.roots,_prepared=self.edges)
            except ValueError:
                self.physical[key] = None
        return self.physical[key] is not None

    def selections(self):
        greedy = set()
        for count in (44,52):
            for site in self.ranked:
                if len(greedy)>=count:
                    break
                if site not in greedy and self.legal(greedy|{site}):
                    greedy.add(site)
            if len(greedy)!=count:
                raise ValueError(f'Expected a legal {count}-site greedy set')
            if count==44:
                s44 = greedy.copy()
        local = self.c1_sites.copy()
        outgoing = sorted(self.c1_sites,key=lambda s:(self.scores[s],s))
        if 22616 not in local:
            for old in outgoing:
                if self.legal(local-{old}|{22616}):
                    local.remove(old)
                    local.add(22616)
                    break
        if 22616 not in local:
            raise ValueError('The prescribed local swap must include Boot 22616')
        for old in outgoing:
            if len(local)<=48:
                break
            if old in local and self.legal(local-{old}):
                local.remove(old)
        return dict(S_44=s44,S_48=local,S_52=greedy)

    def solve(self, label, family, selected, *, warm, act):
        masks, stats = [],{}
        groups = (('shared',selected),) if family=='shared_l1' else (
            ('a',{s for s in selected if s<=13861}),('b',{s for s in selected if s>13861}))
        unm = self.unmasked_dc[~np.isin(self.sites,tuple(selected))].sum(axis=0)
        for name,sites in groups:
            self.checkpoint()
            if warm:
                start = self.c1_mask
            else:
                start = np.tile((1.,1.,-1.,-1.),2048) if name=='b' else None
            weight = len(sites)/len(selected)
            mask, details = _build_slot_l1_mask(
                self.grad_dict,sites,self.tolerance,self.dc_by_site,unmasked_dc_re=weight*unm/self.tolerance,
                unmasked_dc_abs=weight*unm,activation_vectors=self.activations,activation_weight=act,
                init_mask=start,checkpoint=self.checkpoint)
            masks.append(dict(group_id=name,sites=sorted(sites),mask=mask))
            stats[name] = details
        return dict(label=label,family=family,sites=sorted(selected),mask_groups=masks,
                    solver_stats=stats,physical_changes=self.physical[frozenset(selected)])

    def fixed(self, label, selected, mask, family=''):
        return dict(label=label,family=family,sites=sorted(selected),
                    mask_groups=[dict(group_id='shared',sites=sorted(selected),mask=mask)])

    def signs(self, candidate):
        sign = np.ones((62,8192),dtype=np.float64)
        for group in candidate['mask_groups']:
            sign[np.isin(self.sites,group['sites'])] = group['mask']
        return sign

    def d3(self, candidate):
        sign = self.signs(candidate)
        d = np.einsum('sij,sj->si',self.gradients,self.dc[:,None]*sign,optimize=True)
        z = np.einsum('sij,sj->si',self.gradients,self.spatial*sign,optimize=True)
        report = _r13_decompose(d,z,np.isin(self.sites,candidate['sites']),self.expected,
                                self.tolerance,self.sites,padding_verified=self.padding_verified)
        ratios = [abs(float(np.mean(group['mask']*self.activations[s])))
                  / max(abs(float(self.activations[s].mean())),.15)
                  for group in candidate['mask_groups'] for s in group['sites']]
        autocorr = [float(abs(np.mean(group['mask']*np.roll(group['mask'],-1))))
                    for group in candidate['mask_groups']]
        report.update(max_activation_ratio=max(ratios,default=0.),lag1_autocorr=max(autocorr,default=0.))
        return report

    def d4(self, candidate):
        alt = np.einsum('sij,sj->si',self.gradients,(self.alt_dc[:,None]+self.spatial)*self.signs(candidate),
                        optimize=True)
        bound = np.abs(alt).sum(axis=0)
        return dict(U_re=float(np.max(bound/self.tolerance)),U_abs=float(bound.max()))


def diagnose_r13_mask_gap(plan, audit, peaks, means, activations, grad_dict, reference, c1_frozen, *, budget_sec=20.):
    """Run the bounded R13 Step 0D plaintext controls and report the joint gate."""
    started = time.monotonic()
    deadline = started+min(float(budget_sec),20.)

    def checkpoint():
        if time.monotonic()>=deadline:
            raise TimeoutError('The R13 Step 0D budget expired')

    problem = _R13MaskProblem(plan,audit,peaks,means,activations,grad_dict,reference,c1_frozen,checkpoint)
    rows, d4 = [], {}
    c1 = problem.fixed('d1_frozen_c1',problem.c1_sites,problem.c1_mask)
    control = problem.d3(c1)
    thresholds = dict(U_re_c1=control['U_re'],U_abs_c1=control['U_abs'],
                      U_re_limit=.70*control['U_re'],U_abs_limit=.45*control['U_abs'])
    rows.append(dict(label=c1['label'],family='',sites=c1['sites'],d3_decomposition=control,
                     U_re=control['U_re'],U_abs=control['U_abs']))

    def record(candidate):
        result = problem.d3(candidate)
        rows.append(dict(label=candidate['label'],family=candidate['family'],sites=candidate['sites'],
                         d3_decomposition=result,U_re=result['U_re'],U_abs=result['U_abs'],
                         solver_stats=candidate.get('solver_stats')))

    timed_out = False
    try:
        sets = problem.selections()
        for number in (52,48):
            record(problem.fixed(f'd1_c1_on_{number}',sets[f'S_{number}'],problem.c1_mask))
        for act in (0.,.35):
            mask = build_jacobian_orthogonal_mask(
                grad_dict,sets['S_52'],1/problem.tolerance,site_dc_scales=problem.dc_by_site,imag_dc_weight=2.,
                abs_weight=1.,abs_tol_ref=float(np.median(problem.tolerance)),
                activation_vectors=activations,activation_weight=act)
            candidate = problem.fixed(f'd2_legacy_act{act:g}',sets['S_52'],mask)
            record(candidate)
            d4[candidate['label']] = problem.d4(candidate)
        for label,family in _R13_ELIGIBLE.items():
            candidate = problem.solve(label,family,sets['S_52'],warm='warm' in label,act=float(label[-1]))
            record(candidate)
            d4[label] = problem.d4(candidate)
            checkpoint()
    except TimeoutError:
        timed_out = True
    gate = _r13_step0d_gate(rows,thresholds,timed_out=timed_out)
    return dict(gate,controls=rows,D4=d4,cpu_seconds=time.monotonic()-started)


def plan_real_residual_v3_candidate(plan, audit, peaks, means, activations, grad_dict, reference,
                                    replay, c1_frozen, *, tail_gradient=None, budget_sec=300.0):
    """Evaluate the 12 R13b plaintext combinations and freeze only exact passes."""
    started = time.monotonic()
    deadline = started+min(float(budget_sec),300.)

    def checkpoint():
        if time.monotonic()>=deadline:
            raise TimeoutError('The R13 CPU-2 budget expired')

    problem = _R13MaskProblem(plan,audit,peaks,means,activations,grad_dict,reference,c1_frozen,checkpoint)
    c1 = problem.fixed('C1',problem.c1_sites,problem.c1_mask)
    c1_mask = problem.signs(c1)
    c1_signal = problem.prior*c1_mask
    signs = real_residual_signs(problem.sites)
    sigma_sp_2 = float(5e-6*np.linalg.norm(problem.gradients[:,2,:])/problem.tolerance[2])
    report = dict(pool=[],finalists=[],frozen=[],floor_analysis={},sigma_sp_2=sigma_sp_2,
                  q95_sp_floor=1.96*sigma_sp_2)

    def dc_trials(mask):
        return _r13b_dc_trials(problem.gradients,problem.tolerance,problem.dc,mask,signs)

    def stress(residuals, *, exact=False):
        return run_plaintext_dual_stress_mc(
            problem.gradients,problem.reference,residuals,signs,replay=replay if exact else None,
            tail_gradient=tail_gradient,checkpoint=checkpoint,per_slot_metrics=True)

    exact_modes = ('p95_J_real','p95_max_real','p95_J_imag')
    outcome = 'S1-CPU'
    thresholds = {}
    pool = []
    try:
        base_linear,c1_linear = stress(problem.prior),stress(c1_signal)
        c1_dc = dc_trials(c1_mask)
        report.update(baseline_linear=base_linear,c1_linear=c1_linear,c1_dc=c1_dc)
        thresholds = dict(U_re_limit=.70*c1_linear['U_re'],U_abs_limit=.45*c1_linear['U_abs'])
        sets = problem.selections()
        attempts = [(number,'shared_l1',warm,act) for number in (52,48,44)
                    for warm in (False,True) for act in ((0.,1.) if number==52 else (1.,))]
        attempts += [(number,'dual_group_l1',warm,act) for number in (52,48)
                     for warm,act in ((False,0.),(True,1.))]
        for number,family,warm,act in attempts:
            checkpoint()
            label = f'{family}_{number}_{"warm" if warm else "cold"}_act{act:g}'
            candidate = problem.solve(label,family,sets[f'S_{number}'],warm=warm,act=act)
            mask = problem.signs(candidate)
            signal = problem.prior*mask
            candidate_dc = dc_trials(mask)
            linear = stress(signal)
            checks = _r13b_stress_gate(base_linear,c1_linear,linear,c1_dc,candidate_dc,sigma_sp_2)
            d3 = problem.d3(candidate)
            row = dict(label=label,family=family,sites=candidate['sites'],solver_stats=candidate['solver_stats'],
                       U_re=linear['U_re'],U_abs=linear['U_abs'],linear=linear,linear_checks=checks)
            report['pool'].append(row)
            report['floor_analysis'][label] = d3
            pad = d3['padding_max_real'], d3['padding_max_imag']
            if not all(checks['bounds'].values()):
                row['rejection'] = 'unsigned_bounds'
            elif any(item['regressed_slots'] for item in checks['modes'].values()):
                row['rejection'] = 'slot_migration'
            elif any(value is None or value>=1e-5 for value in pad):
                row['rejection'] = 'padding'
            elif not all(item['dc']['passed'] for item in checks['modes'].values()):
                row['rejection'] = 'dc_normalized_real'
            else:
                pool.append((row,candidate,signal,candidate_dc))

        def ranking(item):
            row = item[0]
            checks = row['linear_checks']
            loss = max(sum(result[k]/max(c1_linear['modes'][mode][k],1e-12) for k in exact_modes)
                       for mode,result in row['linear']['modes'].items())
            return not checks['passed'],loss,len(row['sites']),row['family']!='shared_l1',row['label']

        pool.sort(key=ranking)
        best_by_family = {}
        for item in pool:
            best_by_family.setdefault(item[0]['family'],item)
        finalists = list(best_by_family.values())
        finalists.sort(key=ranking)
        if finalists:
            base_exact,c1_exact = stress(problem.prior,exact=True),stress(c1_signal,exact=True)
            report.update(baseline_exact=base_exact,c1_exact=c1_exact)
        for index,(row,candidate,signal,candidate_dc) in enumerate(finalists):
            if index and deadline-time.monotonic()<115.:
                report['second_finalist_skipped'] = 'remaining_budget_under_115'
                break
            decoded = stress(signal,exact=True)
            gate = _r13b_stress_gate(base_exact,c1_exact,decoded,c1_dc,candidate_dc,sigma_sp_2)
            final = dict(label=row['label'],exact=decoded,checks=gate,non_top3=None,
                         solver_stats=candidate['solver_stats'])
            report['finalists'].append(final)
            if not gate['passed']:
                continue
            top = _real_mask_top_three(problem.sites,candidate['sites'],problem.gradients,problem.tolerance,
                                       problem.prior,signal,signs)
            indices = [problem.sites.index(s) for s in top]

            def replay_remaining(residuals):
                checkpoint()
                masked = residuals.copy()
                masked[indices] = 0
                result = replay(masked,signs['P-Indep'],checkpoint)
                return np.max(np.abs(result.real-problem.reference)/(1e-5+1e-4*np.abs(problem.reference)),axis=1)

            b,c,n = map(replay_remaining,(problem.prior,c1_signal,signal))
            old,c1_p95,new = (float(np.quantile(x,.95)) for x in (b,c,n))
            wins = int(np.count_nonzero(n<b))
            passed = new <= min(.50*old,1.05*c1_p95) and wins>=58
            final['non_top3'] = dict(sites=top,base_p95=old,c1_p95=c1_p95,candidate_p95=new,wins=wins,passed=passed)
            if passed:
                report['frozen'].append(dict(schema_version=2,family=candidate['family'],
                    sites=candidate['sites'],mask_groups=candidate['mask_groups'],
                    physical_changes=candidate['physical_changes'],cpu_metrics_vs_c1=final))
                outcome = 'frozen'
    except TimeoutError:
        report['timed_out'] = True
    report['status'] = outcome
    if thresholds:
        minimum = _r13_min_gap(report['pool'],thresholds)
        minimum['by_mode'] = {}
        for mode in signs:
            if not report['pool']:
                break
            rows = [row['linear_checks']['modes'][mode] for row in report['pool']]
            old = c1_linear['modes'][mode]
            limits = (rows[0]['tail']['p95_limit'],.45*old['p95_max_real'],1.05*old['p95_J_imag'])
            gaps = {}
            for key,limit in zip(exact_modes,limits,strict=True):
                value = min(row['linear']['modes'][mode][key] for row in report['pool'])
                gaps[key] = dict(minimum=value,limit=limit,gap=value-limit)
            dc_min = min(row['dc']['p95'] for row in rows)
            dc_limit = rows[0]['dc']['p95_limit']
            gaps['p95_J_real_dc'] = dict(minimum=dc_min,limit=dc_limit,gap=dc_min-dc_limit,
                                         max_wins=max(row['dc']['real_wins'] for row in rows))
            minimum['by_mode'][mode] = gaps
        report['min_gap_summary'] = minimum
    report['seconds'] = time.monotonic()-started
    return report


def select_r14a_cifar_indices(labels, *, split):
    """Select balanced records from the training prefix or the fixed held-out shard."""
    labels = np.asarray(labels)
    if split == 'cal10':
        start, count = 0, 1
        valid_length = 10 <= len(labels) <= 50000
    elif split == 'val20':
        start, count = 9000, 2
        valid_length = len(labels) == 1000
    else:
        raise ValueError('Expected cal10 or val20')
    if labels.ndim != 1 or not valid_length or not np.isin(labels,range(10)).all():
        raise ValueError('Expected labels from the prescribed CIFAR range')
    selected = sorted(int(index)+start for label in range(10)
                      for index in np.flatnonzero(labels==label)[:count])
    if len(selected) != count*10:
        raise ValueError('Every class needs the specified number of samples')
    return selected


def _r14a_gram_svd(rows, rank=10):
    eigenvalues,basis = np.linalg.eigh(rows @ rows.T)
    leading = slice(None,-rank-1,-1)
    compressed = basis[:,leading].T @ rows
    values = np.maximum(eigenvalues[leading],0.)
    return compressed,values


def _r14a_ordinal_groups(locations, selected):
    ordered = sorted(locations,key=lambda row:row['ordinal'])
    middle = len(ordered)//2
    return [(name,{row['agent_node'] for row in group if row['agent_node'] in selected})
            for name,group in (('a',ordered[:middle]),('b',ordered[middle:]))]


def _r14a_multisample_metrics(real, imag, reference, ranges):
    errors = real - reference[:,None,:real.shape[-1]]
    real_logits = errors[:,:,:10]
    imaginary_logits = imag[:,:,:10]
    logit_scale = np.maximum(1.,np.linalg.norm(reference[:,:10],axis=1))
    rel_range = np.abs(real_logits).max(axis=2)/ranges[:,None]
    rel_l2 = np.linalg.norm(real_logits,axis=2)/logit_scale[:,None]
    match = real[:,:,:10].argmax(axis=2)==reference[:,:10].argmax(axis=1)[:,None]
    return dict(rel_range_trials=rel_range, q95_rel_range_max_real=np.quantile(rel_range,.95,axis=1),
                q95_rel_l2_real=np.quantile(rel_l2,.95,axis=1),
                q95_max_abs_imag=np.quantile(np.abs(imaginary_logits).max(axis=2),.95,axis=1),
                argmax_match_rate=match.mean(axis=1),
                padding_max_real=float(np.max(np.abs(real[:,:,10:]),initial=0.)),
                padding_max_imag=float(np.max(np.abs(imag[:,:,10:]),initial=0.)))


def _r14a_multisample_gate(baseline, c1, candidate, *, padding_verified):
    bounds = {name:candidate[name]<=min(.25*baseline[name],.75*c1[name])
              for name in ('U_rel_max','U_rel_med')}
    independent_base_limit = .25*np.median(baseline['modes']['P-Indep']['q95_rel_range_max_real'])
    checks = {}
    for mode,row in candidate['modes'].items():
        base,old = baseline['modes'][mode],c1['modes'][mode]
        new_range,base_range,old_range = (x['q95_rel_range_max_real'] for x in (row,base,old))
        wins = np.count_nonzero(row['rel_range_trials']<base['rel_range_trials'],axis=1)
        image_limits = np.maximum(1.15*old_range,.75*np.median(old_range))
        regressions = np.flatnonzero(new_range>image_limits)
        same_mode_base_limit = .50*np.median(base_range)
        conditions = dict(
            base_q95_median=bool(np.median(new_range)<=min(independent_base_limit,same_mode_base_limit)),
            base_win_rate=bool(wins.mean()/row['rel_range_trials'].shape[1]>=60/64),
            c1_q95_median=bool(np.median(new_range)<=.65*np.median(old_range)),
            c1_q95_max=bool(np.max(new_range)<=.80*np.max(old_range)),
            imaginary=bool(np.median(row['q95_max_abs_imag'])<=1.05*np.median(old['q95_max_abs_imag'])),
            no_image_regression=not len(regressions),
            padding=padding_verified and row['padding_max_real']<1e-5 and row['padding_max_imag']<1e-5,
        )
        checks[mode] = dict(failures=[name for name,value in conditions.items() if not value],
                            base_wins=wins,regressed_image_positions=regressions,image_limits=image_limits,
                            independent_base_limit=float(independent_base_limit),
                            same_mode_base_limit=float(same_mode_base_limit))
    return dict(bounds=bounds,modes=checks,
                passed=all(bounds.values()) and all(not row['failures'] for row in checks.values()))


def plan_multisample_mask_candidate(plan, audit, activations, gradients, references, c1_frozen, replay,
                                    *, budget_sec=300., svd_rank=24):
    """Screen eight cal10 masks with original gradients and freeze exact finalists."""
    started = time.monotonic()
    deadline = started+min(float(budget_sec),300.)

    def checkpoint():
        if time.monotonic()>=deadline:
            raise TimeoutError('The R14b CPU-2 budget expired')

    sites = tuple(row['agent_node'] for row in audit['boots'])
    activations,gradients,references = (np.asarray(x,dtype=np.float64) for x in (activations,gradients,references))
    if (activations.shape!=(10,62,8192) or gradients.shape!=(10,62,10,8192)
            or references.shape!=(10,8192) or not all(np.isfinite(x).all() for x in (activations,gradients,references))):
        raise ValueError('Expected ten plaintext images with all 62 frozen Boot activations and gradients')
    n_images,_,n_logits,n_slots = gradients.shape
    if type(svd_rank) is not int or not 1<=svd_rank<=n_images*n_logits:
        raise ValueError('Expected a Gram-SVD rank from 1 through the number of image-logit rows')
    report = dict(pool=[],finalists=[],frozen=[],status='S1-CPU',svd_rank=svd_rank)
    ranges = np.maximum(1.,np.ptp(references[:,:10],axis=1))
    padding_verified = audit.get('r14a_plaintext_padding_zero') is True and not np.any(references[:,10:])
    c1_sites = set(c1_frozen['sites'])
    c1_mask = np.asarray(c1_frozen['mask'],dtype=np.float64)
    if (len(c1_sites)!=52 or not c1_sites<=set(sites) or c1_mask.shape!=(8192,)
            or np.any(np.abs(c1_mask)!=1) or c1_mask.sum()!=0):
        raise ValueError('Expected a frozen balanced C1 mask on 52 Boot sites')
    peak = np.max(np.abs(activations),axis=(0,2))
    means = activations.mean(axis=2)
    dc = real_residual_dc_v2(peak,np.sqrt(np.mean(means**2,axis=0)))
    dc_by_site = dict(zip(sites,dc,strict=True))
    exposure = np.max(np.abs(gradients.sum(axis=3)),axis=2)/ranges[:,None]
    real_exposure = exposure*dc
    scores = real_exposure.mean(axis=0)+.5*real_exposure.max(axis=0)+.25*2e-5*exposure.mean(axis=0)
    ranked = [sites[index] for index in np.argsort(-scores,kind='stable')]
    representative = activations[np.argmax(np.abs(means),axis=0),np.arange(len(sites))]
    activation_by_site = dict(zip(sites,representative,strict=True))
    draws = real_residual_signs(sites)
    prior = real_residual_prior(peak,dc_scales=dc)
    c1_signal = prior.copy()
    c1_signal[np.isin(sites,tuple(c1_sites))] *= c1_mask

    def evaluate(signal, *, exact=False):
        real_projection = np.einsum('nsjd,sd->nsj',gradients,signal.real,optimize=True)
        imag_projection = np.einsum('nsjd,sd->nsj',gradients,signal.imag,optimize=True)
        bounds = np.hypot(real_projection,imag_projection).sum(axis=1).max(axis=1)/ranges
        modes = {}
        for mode,pairs in draws.items():
            checkpoint()
            if exact:
                if mode!='P-Indep':
                    continue
                decoded = np.stack([replay(n,signal,pairs[:16],checkpoint) for n in range(10)])
                if decoded.shape!=(10,16,8192) or not np.isfinite(decoded).all():
                    raise ValueError('Expected a finite 8192-slot output for each exact calibration draw')
                real,imag = decoded.real,decoded.imag
            else:
                real = references[:,None,:10]+pairs[:,:,0] @ real_projection
                imag = pairs[:,:,1] @ imag_projection
            modes[mode] = _r14a_multisample_metrics(real,imag,references,ranges)
        return dict(U_rel_by_image=bounds,U_rel_max=float(bounds.max()),
                    U_rel_med=float(np.median(bounds)),modes=modes)

    try:
        edges,pinned,roots = _mask_level_inputs(plan,audit)
        selections = {}
        chosen = set()
        for site in ranked:
            checkpoint()
            proposed = chosen|{site}
            try:
                physical = verify_joint_level_plan(plan,audit['boots'],mask_sites=proposed,pinned_modswitches=pinned,
                    l_output_min=4,v2_region_outputs=roots,_prepared=edges)
            except ValueError:
                continue
            chosen = proposed
            if len(chosen) in (48,52):
                selections[len(chosen)] = chosen,physical
            if len(chosen)==52:
                break
        if len(chosen)!=52:
            raise ValueError('Could not construct the prescribed legal 52-site set')
        report['site_score_cal'] = dict(zip(sites,scores.tolist(),strict=True))
        compression_started = time.monotonic()
        compressed,energies,explained = {},{},{}
        for i,site in enumerate(sites):
            checkpoint()
            scaled = (gradients[:,i]/ranges[:,None,None]).reshape(n_images*n_logits,n_slots)
            compressed[site],energies[site] = _r14a_gram_svd(scaled,svd_rank)
            trace = np.einsum('ij,ij->',scaled,scaled)
            explained[site] = float(np.clip(energies[site].sum()/trace,0.,1.)) if trace else None
        report['gram_svd_seconds'] = time.monotonic()-compression_started
        report['gram_svd_eigenvalues'] = energies
        report['gram_svd_explained_variance_ratio'] = explained
        base,c1 = evaluate(prior),evaluate(c1_signal)
        report.update(baseline=base,c1=c1)
        finalists = {}
        for family in ('shared_l1_multi','dual_group_l1_multi'):
            for count in (52,48):
                selected,physical = selections[count]
                groups = [('shared',selected)] if family=='shared_l1_multi' else _r14a_ordinal_groups(audit['boots'],selected)
                for start in ('checkerboard','warm_c1'):
                    checkpoint()
                    signal = prior.copy()
                    masks = []
                    label = f'{family}_{count}_{start}'
                    for name,group in groups:
                        mask,stats = _build_slot_l1_mask(compressed,group,np.ones(svd_rank),dc_by_site,
                            activation_vectors=activation_by_site,activation_weight=1.,
                            init_mask=c1_mask if start=='warm_c1' else None,checkpoint=checkpoint)
                        signal[np.isin(sites,tuple(group))] *= mask
                        masks.append(dict(group_id=name,sites=sorted(group),mask=mask,solver_stats=stats))
                    metrics = evaluate(signal)
                    gate = _r14a_multisample_gate(base,c1,metrics,padding_verified=padding_verified)
                    report['pool'].append(dict(label=label,family=family,sites=sorted(selected),
                                               metrics=metrics,checks=gate))
                    if all(gate['bounds'].values()):
                        rank = (not gate['passed'],metrics['U_rel_med'],metrics['U_rel_max'],len(selected),family)
                        if family not in finalists or rank<finalists[family][0]:
                            candidate = dict(schema_version=2,family=family,sites=sorted(selected),
                                             mask_groups=masks,physical_changes=physical)
                            finalists[family] = rank,candidate,signal,label,gate
        if finalists:
            base_exact,c1_exact = evaluate(prior,exact=True),evaluate(c1_signal,exact=True)
            report.update(baseline_exact=base_exact,c1_exact=c1_exact)
        for index,(_,candidate,signal,label,linear_gate) in enumerate(sorted(finalists.values(),key=lambda item:item[0])):
            if index and deadline-time.monotonic()<115.:
                report['second_finalist_skipped'] = 'remaining_budget_under_115'
                break
            metrics = evaluate(signal,exact=True)
            gate = _r14a_multisample_gate(base_exact,c1_exact,metrics,padding_verified=padding_verified)
            blocked_modes = [mode for mode,row in linear_gate['modes'].items()
                             if mode not in gate['modes'] and row['failures']]
            final = dict(label=label,metrics=metrics,checks=gate,non_top3=[],blocked_linear_modes=blocked_modes)
            report['finalists'].append(final)
            if not gate['passed']:
                continue
            for n in range(10):
                top = _real_mask_top_three(sites,candidate['sites'],gradients[n],np.full(10,ranges[n]),
                                           prior,signal,draws)
                indices = [sites.index(site) for site in top]
                trials = []
                for residuals in (prior,signal):
                    checkpoint()
                    matched = residuals.copy()
                    matched[indices] = 0
                    outcome = replay(n,matched,draws['P-Indep'][:16],checkpoint)
                    if outcome.shape!=(16,8192) or not np.isfinite(outcome).all():
                        raise ValueError('Expected a finite full-slot non-top-three replay')
                    trials.append(np.abs(outcome[:,:10].real-references[n,:10]).max(axis=1)/ranges[n])
                old,new = (float(np.quantile(values,.95)) for values in trials)
                wins = int(np.count_nonzero(trials[1]<trials[0]))
                final['non_top3'].append(dict(image=n,sites=top,base_q95=old,candidate_q95=new,wins=wins,
                                              passed=new<=.50*old and wins>=14))
            if not blocked_modes and all(row['passed'] for row in final['non_top3']):
                report['frozen'].append(dict(candidate,cpu_metrics_vs_c1=final))
                report['status'] = 'frozen'
    except TimeoutError:
        report['timed_out'] = True
    report['seconds'] = time.monotonic()-started
    return report


def plan_real_residual_v2_candidate(plan, audit, peaks, means, activations, grad_dict, reference,
                                    replay, c1_frozen, *, tail_gradient=None, budget_sec=300.0,
                                    allow_dual_group=True):
    """Use frozen plaintext features to select and validate at most two R12 candidates."""
    started = time.monotonic()
    deadline = started + min(budget_sec,300.0)

    def checkpoint():
        if time.monotonic() >= deadline:
            raise TimeoutError('The CPU-2 v2 budget expired')

    reference = np.asarray(reference, dtype=np.float64)
    locations = audit['boots']
    sites = tuple(row['agent_node'] for row in locations)
    signs = real_residual_signs(sites)
    peak_array = np.array([peaks[s] for s in sites])
    mean_array = np.array([means[s] for s in sites])
    dc = real_residual_dc_v2(peak_array,mean_array)
    dc_scales = dict(zip(sites,dc,strict=True))
    prior = real_residual_prior(peak_array,dc_scales=dc)
    gradients = np.stack([grad_dict[s] for s in sites])
    if reference.shape != (8192,) or gradients.shape != (62,10,8192):
        raise ValueError('Expected the frozen 8192-slot reference and 62 ten-logit gradients')
    tolerance = 1e-5 + 1e-4*np.abs(reference)
    median_tol = float(np.median(tolerance[:10]))
    projected_dc = np.abs(gradients.sum(axis=2))
    normalized = np.max(projected_dc/tolerance[:10],axis=1)*dc
    absolute = np.max(projected_dc,axis=1)*dc
    imaginary = 2.0*np.max(projected_dc,axis=1)
    scores = dict(zip(sites,normalized+absolute/median_tol+.25*imaginary,strict=True))
    ranked = sorted(sites,key=lambda s:(-scores[s],s))
    c1_sites = set(c1_frozen['sites'])
    c1_mask = np.asarray(c1_frozen['mask'])
    if not c1_sites <= set(sites) or len(c1_sites) != 52 or c1_mask.shape != reference.shape:
        raise ValueError('Expected the frozen 52-site C1 mask')
    c1_prior = prior.copy()
    c1_prior[np.isin(sites,tuple(c1_sites))] *= c1_mask
    edges = _runtime_ciphertext_edges(plan,locations)
    _, operations, _, _, _ = edges
    region_ids = {str(row['value_id']):row['node'] for row in audit['region_values']}
    pinned = [ordinal for out,(op,args,ordinal) in operations.items() if op=='mod_switch'
              and (out in region_ids or any(a in region_ids for a in args))]
    wanted = {group['root'] for group in audit['v2_reduction_groups']}
    roots = {region_ids[out]:out for out,(op,_,_) in operations.items()
             if op=='rescale' and region_ids.get(out) in wanted}
    if set(roots) != wanted:
        raise ValueError('Expected the pinned v2 reduction roots')
    physical = {}

    def legal(selected):
        checkpoint()
        key = frozenset(selected)
        if key not in physical:
            try:
                physical[key] = verify_joint_level_plan(
                    plan,locations,mask_sites=key,pinned_modswitches=pinned,l_output_min=4,
                    v2_region_outputs=roots,_prepared=edges)
            except ValueError:
                physical[key] = None
        return physical[key] is not None

    def score(residuals, exact=False):
        return run_plaintext_dual_stress_mc(
            gradients,reference,residuals,signs,replay=replay if exact else None,
            tail_gradient=tail_gradient,checkpoint=checkpoint,per_slot_metrics=True)

    report = dict(pool=[],finalists=[],frozen=[],site_22616=dict(
        peak=float(peaks[22616]),mean=float(means[22616]),dc_prior=float(dc_scales[22616]),
        score=float(scores[22616]),rank=ranked.index(22616)+1))
    try:
        selections = []
        greedy = set()
        for size in (36,42,48,52):
            for site in ranked:
                if len(greedy) >= size:
                    break
                if site not in greedy and legal(greedy | {site}):
                    greedy.add(site)
            if greedy:
                selections.extend((f'greedy_{size}','shared_orth_v2',greedy.copy(),weight)
                                  for weight in (0.0,.35))
        greedy52 = greedy.copy()

        incoming = [s for s in ranked if s not in c1_sites and scores[s] > min(scores[u] for u in c1_sites)]
        if not incoming:
            incoming = [s for s in ranked if s not in c1_sites][:1]
        local = c1_sites.copy()
        added = set()
        outgoing = sorted(c1_sites,key=lambda s:(scores[s],s))
        for site in incoming[:2]:
            for old in outgoing:
                if old in local and legal(local-{old}|{site}):
                    local.remove(old)
                    local.add(site)
                    added.add(site)
                    break
        if added:
            selections.append(('local_swap_52','shared_orth_v2',local.copy(),.35))
            for old in outgoing:
                if len(local) <= 48:
                    break
                if old in local and legal(local-{old}):
                    local.remove(old)
            selections.append(('local_swap_48','shared_orth_v2',local.copy(),.35))
        if allow_dual_group:
            selections.extend((name,'dual_group_orth',selected,.35) for name,selected in
                              (('dual_greedy_52',greedy52),('dual_local_swap_48',local if added else set()))
                              if selected)

        baseline_linear,c1_linear = score(prior),score(c1_prior)
        report['baseline_linear'],report['c1_linear'] = baseline_linear,c1_linear
        pool, seen = [],set()
        for label,family,selected,weight in selections:
            checkpoint()
            signature = family,tuple(sorted(selected)),weight
            if signature in seen or not legal(selected):
                continue
            seen.add(signature)
            group_sites = (('shared',selected),) if family=='shared_orth_v2' else (
                ('a',{s for s in selected if s <= 13861}),('b',{s for s in selected if s > 13861}))
            if any(not group for _,group in group_sites):
                continue
            residuals = prior.copy()
            groups, centers = [],{}
            for group_id,group in group_sites:
                mask = build_jacobian_orthogonal_mask(
                    grad_dict,group,1.0/tolerance[:10],site_dc_scales=dc_scales,imag_dc_weight=2.0,
                    abs_weight=1.0,abs_tol_ref=median_tol,activation_vectors=activations,activation_weight=weight)
                residuals[np.isin(sites,tuple(group))] *= mask
                groups.append(dict(group_id=group_id,sites=sorted(group),mask=mask))
                for site in group:
                    old_dc = abs(float(means[site]))
                    masked_dc = abs(float(np.mean(mask*activations[site])))
                    centers[site] = dict(mean_abs=old_dc,masked_mean_abs=masked_dc,
                                         ratio=masked_dc/old_dc if old_dc else None)
            linear = score(residuals)
            checks = _r12_stress_gate(baseline_linear,c1_linear,linear)
            changes = physical[frozenset(selected)]
            row = dict(label=label,family=family,sites=sorted(selected),activation_weight=weight,
                       centering=centers,physical_changes=changes,linear=linear,linear_checks=checks)
            report['pool'].append(row)
            if all(checks['bounds'].values()):
                pool.append((row,groups,residuals))
            else:
                row['rejection'] = 'unsigned_bounds'
        report['screen_seconds'] = time.monotonic() - started
        if not pool:
            report['status'] = 'S1-CPU'
            return report

        def rank(item):
            row,_,_ = item
            worst = max(v['p95_J_real']/max(c1_linear['modes'][m]['p95_J_real'],1e-12)
                        + v['p95_max_real']/max(c1_linear['modes'][m]['p95_max_real'],1e-12)
                        + v['p95_J_imag']/max(c1_linear['modes'][m]['p95_J_imag'],1e-12)
                        for m,v in row['linear']['modes'].items())
            return worst,len(row['sites']),row['label'],row['activation_weight']

        pool.sort(key=rank)
        primary = next((row for row in pool if row[0]['family']=='shared_orth_v2'),None)
        backup = next((row for row in pool if row[0]['family']=='dual_group_orth'),None)
        baseline_exact,c1_exact = score(prior,True),score(c1_prior,True)
        report['baseline_exact'],report['c1_exact'] = baseline_exact,c1_exact
        for number,item in enumerate(x for x in (primary,backup) if x is not None):
            if number and deadline-time.monotonic() < 115.0:
                report['backup_skipped'] = 'remaining_budget_under_115'
                break
            row,groups,residuals = item
            exact = score(residuals,True)
            checks = _r12_stress_gate(baseline_exact,c1_exact,exact)
            finalist = dict(label=row['label'],score=exact,checks=checks)
            report['finalists'].append(finalist)
            if not checks['passed']:
                continue
            three = _real_mask_top_three(sites,row['sites'],gradients,tolerance,prior,residuals,signs)
            indices = [sites.index(s) for s in three]
            base_remaining,c1_remaining,cand_remaining = [signal.copy() for signal in (prior,c1_prior,residuals)]
            for signal in (base_remaining,c1_remaining,cand_remaining):
                signal[indices] = 0

            def real_trials(signal):
                checkpoint()
                decoded = replay(signal,signs['P-Indep'],checkpoint)
                return np.max(np.abs(decoded.real-reference)/tolerance,axis=1)

            b,c,n = map(real_trials,(base_remaining,c1_remaining,cand_remaining))
            old,c1_p95,new = (float(np.quantile(x,.95)) for x in (b,c,n))
            wins = int(np.count_nonzero(n < b))
            passed = new <= min(.50*old,1.05*c1_p95) and wins >= 58
            finalist['non_top3'] = dict(sites=three,base_p95=old,c1_p95=c1_p95,
                                         candidate_p95=new,wins=wins,passed=passed)
            if passed:
                report['frozen'].append(dict(schema_version=2,sites=row['sites'],family=row['family'],
                    mask_groups=groups,physical_changes=row['physical_changes'],cpu_metrics_vs_c1=finalist))
        report['status'] = 'frozen' if report['frozen'] else 'S1-CPU'
    except TimeoutError:
        report['status'] = 'frozen' if report['frozen'] else 'S1-CPU'
        report['timed_out'] = True
    finally:
        report['seconds'] = time.monotonic()-started
    return report


def _matched_real_non_top3(reference, residuals, masked, top_indices, signs, replay, checkpoint):
    """Compare the same remaining Boots under paired real-error stress."""
    tolerance = 1e-5 + 1e-4 * np.abs(reference)
    indices = list(top_indices)
    base = residuals.copy()
    candidate = masked.copy()
    unmasked_top = masked.copy()
    top_only = np.zeros_like(residuals)
    base[indices] = 0
    candidate[indices] = 0
    unmasked_top[indices] = residuals[indices]
    top_only[indices] = residuals[indices]

    def real_trials(signal):
        checkpoint()
        output = replay(signal, signs, checkpoint)
        if output.shape != (len(signs), len(reference)) or not np.isfinite(output).all():
            raise ValueError('Expected a full finite plaintext result for each non-top-three draw')
        return np.max(np.abs(output.real - reference) / tolerance, axis=1)

    base_trials = real_trials(base)
    cand_trials = real_trials(candidate)
    base_p95 = float(np.quantile(base_trials, .95))
    cand_p95 = float(np.quantile(cand_trials, .95))
    wins = int(np.count_nonzero(cand_trials < base_trials))
    return dict(
        base_without_top3_real_p95=base_p95, cand_without_top3_real_p95=cand_p95,
        non_top3_real_p95_ratio=cand_p95 / base_p95 if base_p95 else (None if cand_p95 else 0.0),
        non_top3_real_wins=wins, non_top3_passed=cand_p95 <= .5 * base_p95 and wins >= 58,
        base_top3_only_real_p95=float(np.quantile(real_trials(top_only), .95)),
        unmask_top3_real_p95=float(np.quantile(real_trials(unmasked_top), .95)),
    )


def plan_real_residual_candidate(plan, audit, peaks, grad_dict, reference, replay, *,
                                 tail_gradient=None, budget_sec=300.0):
    """Freeze at most two physically legal masks after exact paired CPU checks."""
    started = time.monotonic()
    deadline = started + min(budget_sec, 300.0)

    def checkpoint():
        if time.monotonic() >= deadline:
            raise TimeoutError('The CPU-2 budget expired')

    reference = np.asarray(reference, dtype=np.float64)
    slots = len(reference)
    if slots != 8192 or not np.isfinite(reference).all():
        raise ValueError('Expected the frozen 8192-slot reference')
    locations = audit['boots']
    sites = tuple(row['agent_node'] for row in locations)
    signs = real_residual_signs(sites)
    gradients = np.stack([grad_dict[site] for site in sites])
    if gradients.shape != (len(sites), 10, slots) or not np.isfinite(gradients).all():
        raise ValueError('Expected ten finite ideal logit gradients for all Boots')
    site_peaks = np.array([peaks[site] for site in sites])
    dc_scales = real_residual_dc(site_peaks)
    prior = real_residual_prior(site_peaks)
    tolerance = 1e-5 + 1e-4 * np.abs(reference)
    weighted_dc = np.max(np.abs(gradients.sum(axis=2)) / tolerance[:10], axis=1)
    ordering = sorted(zip(sites, weighted_dc * dc_scales),
                      key=lambda item: (-item[1], item[0]))
    site_dc_scales = dict(zip(sites, dc_scales, strict=True))

    # Keep the existing regional level transitions pinned relative to the frozen graph.
    levels, ops, _, _, _ = _runtime_ciphertext_edges(plan, locations)
    region_ids = {str(row['value_id']): row['node'] for row in audit['region_values']}
    pinned = [ordinal for out, (kind, args, ordinal) in ops.items() if kind == 'mod_switch'
              and (out in region_ids or any(arg in region_ids for arg in args))]
    roots = {region_ids[out]: out for out, (kind, _, _) in ops.items()
             if kind == 'rescale' and out in region_ids}
    before_levels = {row['agent_node']: levels[str(row['input_id'])] for row in locations}
    greedy = set()
    pool = []
    seen = set()
    report = dict(pool=[], finalists=[], exact_baseline=None, frozen=[])
    try:
        baseline_linear = run_plaintext_dual_stress_mc(gradients, reference, prior, signs, checkpoint=checkpoint)
        report['baseline_linear'] = baseline_linear
        for size in _REAL_MASK_BUDGETS:
            for site, _ in ordering:
                checkpoint()
                if len(greedy) >= size:
                    break
                if site in greedy:
                    continue
                trial = greedy | {site}
                try:
                    boundary = verify_joint_level_plan(
                        plan, locations, mask_sites=trial, pinned_modswitches=pinned,
                        l_native_min=4, l_output_min=4, v2_region_outputs=roots)
                except ValueError:
                    continue
                greedy = trial
            selected = tuple(sorted(greedy))
            if not selected or selected in seen:
                continue
            seen.add(selected)
            changed = {s: row for s, row in boundary.items() if s in before_levels}
            drops = sum(before_levels[s] - row['input_level'] for s, row in changed.items())
            for family in ('shared_orth', 'shared_checker'):
                checkpoint()
                if family == 'shared_orth':
                    mask = build_jacobian_orthogonal_mask(
                        grad_dict, selected, 1.0 / tolerance[:10],
                        site_dc_scales=site_dc_scales, imag_dc_weight=2.0)
                else:
                    mask = np.tile((1., -1.), slots // 2)
                residual = prior.copy()
                residual[np.isin(sites, selected)] *= mask
                scores = run_plaintext_dual_stress_mc(gradients, reference, residual, signs, checkpoint=checkpoint)
                modes = scores['modes'].values()
                objective = (max(m['p95_J'] for m in modes) + .15 * max(m['p95_J_imag'] for m in modes)
                             + 2.0 * len(selected) + 10.0 * len(changed))
                data = dict(sites=selected, family=family, physical_changes=boundary,
                            boot_level_drops=drops, linear=scores, objective=objective)
                report['pool'].append(data)
                pool.append((data, mask, residual))
        report['screen_seconds'] = time.monotonic() - started
        if not pool:
            report['status'] = 'no_legal_candidates'
            return report
        pool.sort(key=lambda row: (row[0]['objective'], row[0]['linear']['U_re'], len(row[0]['sites']),
                                   row[0]['boot_level_drops'], row[0]['family'], row[0]['sites']))
        primary = pool[0][0]
        reserve = [r for r in pool[1:] if len(r[0]['sites']) < len(primary['sites'])
                   or r[0]['boot_level_drops'] < primary['boot_level_drops']]
        if len(seen) == 1:
            reserve = pool[1:]
        finalists = [pool[0], *reserve[:1]]
        exact_baseline = run_plaintext_dual_stress_mc(
            gradients, reference, prior, signs, replay=replay, tail_gradient=tail_gradient, checkpoint=checkpoint)
        report['exact_baseline'] = exact_baseline
        if any(m['median_J_real'] <= m['median_J_imag'] for m in exact_baseline['modes'].values()):
            report['status'] = 'baseline_real_not_dominant'
            return report

        for rank, (data, mask, residual) in enumerate(finalists, start=1):
            checkpoint()
            if rank == 2 and deadline - time.monotonic() < 115:
                report['reserve_skipped'] = 'fewer_than_115_seconds_left'
                break
            result = dict(rank=rank, sites=data['sites'], family=data['family'],
                          physical_changes=data['physical_changes'])
            report['finalists'].append(result)
            exact = run_plaintext_dual_stress_mc(
                gradients, reference, residual, signs, replay=replay, tail_gradient=tail_gradient, checkpoint=checkpoint)
            passed, checks = _real_residual_gate(exact_baseline, exact)
            result.update(exact=exact, checks=checks, U_re_pass=exact['U_re'] <= .5 * exact_baseline['U_re'])
            if not passed:
                result['passed'] = False
                continue
            top_three = _real_mask_top_three(sites, data['sites'], gradients, tolerance, prior, residual, signs)
            matched = _matched_real_non_top3(
                reference, prior, residual, [sites.index(site) for site in top_three],
                signs['P-Indep'], replay, checkpoint)
            old, new = (s['modes']['P-Indep']['p95_J_real'] for s in (exact_baseline, exact))
            reduced = matched['unmask_top3_real_p95']
            retained = (old - reduced) / (old - new) if old > new else 0.0
            result.update(**matched, removed_top_three=top_three, real_p95_after_removal=reduced,
                          real_p95_gain_retained=retained, passed=matched['non_top3_passed'])
            if result['passed']:
                report['frozen'].append(dict(sites=data['sites'], family=data['family'], mask=mask,
                                             physical_changes=data['physical_changes']))
        report['status'] = 'passed' if report['frozen'] else 'finalists_rejected'
    except TimeoutError:
        report['budget_expired'] = True
        report['status'] = 'passed' if report['frozen'] else 'timeout'
    finally:
        report['seconds'] = time.monotonic() - started
    return report


def plan_boot_scalar_gains(recorded, spec, *, locations, mock_max_abs, headroom_report,
                           b_cap, k_max, mask_mode='none', allow_legal_level_drop=False):
    if type(k_max) is not int or not 0 <= k_max <= 2:
        raise ValueError('The scalar gain exponent must be between 0 and 2')
    if not math.isfinite(b_cap) or not 0 < b_cap <= 2.0:
        raise ValueError('The scalar gain envelope must be positive and at most 2')
    room = headroom_report.headroom_legal if allow_legal_level_drop else headroom_report.headroom_strict
    sites = {}
    for row in locations:
        node = row['agent_node']
        peak = mock_max_abs[node]
        if not math.isfinite(peak) or peak < 0:
            raise ValueError(f'Invalid Mock input peak at Boot {node}')
        if room[node] < 1 or node in headroom_report.direct_unaligned_add_sites:
            sites[node] = 0
            continue
        sites[node] = max((k for k in range(1, k_max + 1) if (1 << k) * peak <= b_cap), default=0)
    return BootGainPlan(sites, b_cap, k_max, dict(room), dict(mock_max_abs), mask_mode)


def check_native_boot_input(level_in, scale_in_log2, q_primes, q0_level, native_cfg):
    if not max(native_cfg['input_level_min'], q0_level + 1) <= level_in <= native_cfg['input_level_max']:
        return False, {'reason': 'level_outside_native_profile'}
    if not math.isfinite(scale_in_log2) or scale_in_log2 <= 0:
        return False, {'reason': 'invalid_input_scale'}
    # The selected S45 probe uses the first extra prime with an exact multiplier.
    q0 = math.prod(q_primes[:q0_level + 1])
    log_target = round(math.log2(q0 / native_cfg['bootstrap_ratio']))
    available_bits = math.log2(q0) - log_target
    normalization_prime = q_primes[q0_level + 1]
    exact_multiplier = normalization_prime * 2.0**(log_target - scale_in_log2)
    if not (1 <= exact_multiplier <= 2**53 and exact_multiplier.is_integer()):
        return False, {'reason': 'no_exact_first_extra_q_multiplier'}
    remaining = available_bits - math.log2(max(1.0, native_cfg['input_peak']))
    guard = native_cfg['guard_bits']
    enough_capacity = remaining >= guard if guard == 4.0 else remaining > guard
    return enough_capacity, dict(normalized_log2_scale=log_target, multiplier=int(exact_multiplier),
                                 available_integer_bits=remaining)


def plan_boot_input_scale_alignment(recorded, spec, *, locations, q_primes, q0_level,
                                    native_cfg, target_sites, target_scale_log2):
    if target_scale_log2 not in BOOT_INPUT_SCALE_PROBES:
        raise ValueError('The only preregistered probe uses S45')
    profile, = spec['boot_profiles']
    peaks = native_cfg['mock_max_abs']
    selected = {}
    for row in locations:
        node, level = row['agent_node'], row['input_level']
        if node not in target_sites:
            continue
        accepted, _ = check_native_boot_input(level, target_scale_log2, q_primes, q0_level, dict(
            native_cfg, input_level_min=profile['input_level_min'],
            input_level_max=profile['input_level_max'], input_peak=peaks[node]))
        if accepted:
            selected[node] = dict(input_level=level, input_scale_log2=target_scale_log2)
    return BootInputScalePlan(selected)


def plan_gain_candidate(recorded, spec, name, baseline, audit, peaks, reductions, groups):
    cap = (1.0, 2.0)[BOOT_GAIN_CANDIDATES.index(name)]
    region_ids = {str(row['value_id']) for row in audit['region_values']}
    steps = {str(step['output']): step for step in baseline['execution'] if step['kind'] == 'compute'}
    pinned = [step['ordinal'] for value, step in steps.items()
              if step['op'] == 'mod_switch'
              and (value in region_ids or any(str(source) in region_ids for source in step['inputs']))]
    boot_rows = audit['boots']
    headroom = compute_runtime_plan_headroom(baseline, boot_rows, pinned_modswitches=pinned)
    priorities = [site for site in _PRIORITY_GAIN_SITES if 2 * peaks[site] <= cap]
    relaxed = (sum(headroom.headroom_strict[site] >= 1 for site in priorities) < 2
               and sum(headroom.headroom_legal[site] >= 1 for site in priorities) >= 2)
    gain = plan_boot_scalar_gains(recorded, spec, locations=boot_rows, mock_max_abs=peaks,
                                  headroom_report=headroom, b_cap=cap, k_max=2,
                                  allow_legal_level_drop=relaxed)
    active = {node for node, k in gain.site_k.items() if k}
    if not active:
        raise ValueError(f'{name} has no admissible Boot gain site')
    group_outputs = {}
    for group in groups:
        root = group['root']
        group_outputs[root], = (str(row['value_id']) for row in audit['region_values']
                                if row['node'] == root and str(row['value_id']) in steps
                                and steps[str(row['value_id'])]['op'] == 'rescale')
    lower_bound = spec['levels']['lower_bound']
    boundary_changes = verify_joint_level_plan(
        baseline, boot_rows, active, pinned_modswitches=pinned,
        max_boot_drop=int(relaxed), max_output_drop=int(relaxed),
        l_native_min=lower_bound, l_output_min=lower_bound, v2_region_outputs=group_outputs)
    updated = dict(reductions)
    for root, shift in boundary_changes['__v2_regions__'].items():
        pending = [root]
        while pending:
            node = pending.pop()
            reduction = updated[node]
            updated[node] = ReductionScale(reduction.level + shift, reduction.result_scale,
                                           reduction.terms, reduction.root)
            if reduction.terms > 1:
                pending.extend(recorded.nodes[node].args)
    return gain, updated, boundary_changes


class _Measure(_Emitter):
    """Use the writer's physical rules without materializing instructions or payloads."""

    def __init__(self, spec, slots, multiply_levels, boot_slot_mask, boot_slot_mask_per_site=False,
                 *, scale_mode='waterline'):
        super().__init__(spec, slots, multiply_levels, boot_slot_mask=boot_slot_mask,
                         boot_slot_mask_per_site=boot_slot_mask_per_site, scale_mode=scale_mode)
        self.latencies = {kind: spec['operators'][op]['latency_us_by_level']
                          for kind, op in _OPERATORS.items()}
        self.serial = 0

    def begin(self):
        # Alignments shared by different logical nodes are charged per use in
        # this estimate. Trial scores are independent of prior trial caches.
        self.modswitches.clear()
        self.cost = 0
        self.plain_scale = math.inf
        self.rounding = 0.0

    def encode(self, name, data, level, scale):
        if data is not None:
            self.plain_scale = min(self.plain_scale, scale)
        return self.operation('encode', (), level, scale, components=1)

    def operation(self, kind, args, level, scale, *, components=2, props='', tag=None):
        self.validate(kind, level, scale)
        if kind in self.latencies:
            costs = self.latencies[kind]
            if kind in ('rescalec', 'modswitchc'):
                self.cost += sum(costs[level + 1:args[0].level + 1])
            else:
                self.cost += costs[level]
            if kind == 'rescalec':
                self.rounding += 2.0**-scale
        self.serial += 1
        return _Value(f'%measure{self.serial}', level, scale, components)


def resnet20_v2_region(recorded, locations):
    """Find the two frozen v2 Chebyshev blocks by their replayed Boot boundaries."""
    nodes = recorded.nodes
    boots = {int(tag.removeprefix('poseidon_agent_boot_')): node
             for node, labels in locations.items() for tag in labels.split('+')
             if tag.startswith('poseidon_agent_boot_')}
    if len(boots) != 62 or not {224, 312, 310, 398} <= boots.keys():
        raise ValueError('Expected the frozen ResNet20 Agent Boot plan for v2')
    blocks = []
    for incoming, outgoing in ((224, 310), (312, 398)):
        start, end = boots[incoming], boots[outgoing]
        pending = list(nodes[end].args)
        block = {start}
        while pending:
            node = pending.pop()
            if node < start or node >= end or nodes[node].kind == 'bootstrap' and node != start:
                raise ValueError('Unexpected dependency at a frozen v2 Boot boundary')
            if node in block or nodes[node].kind == 'constant':
                continue
            block.add(node)
            pending.extend(arg for arg in nodes[node].args if arg < 0 or nodes[arg].kind != 'constant')
        if not any(start in nodes[node].args for node in block):
            raise ValueError('Frozen v2 block did not consume its incoming Boot')
        blocks.append((block, nodes[start].args[0], end))
    if blocks[0][0] & blocks[1][0]:
        raise ValueError('The two frozen v2 activation blocks unexpectedly overlap')
    return blocks


def plan_resnet20_v2(recorded, spec, *, locations, multiply_levels, boot_slot_mask,
                    boot_slot_mask_per_site, apply):
    """Plan each frozen coefficient sum up to its fixed Boot and consumer contracts."""
    blocks = resnet20_v2_region(recorded, locations)
    markers = {**locations}
    for region, source, outgoing in blocks:
        for node in sorted(region | {source, outgoing}):
            tag = f'poseidon_agent_region_{node}'
            markers[node] = '+'.join(filter(None, (locations.get(node), tag)))
    if not apply:
        return markers, {}, []

    nodes = recorded.nodes
    users = defaultdict(list)
    for node in nodes:
        for arg in node.args:
            users[arg].append(node.id)
    for output in recorded._outputs:
        users[output.nid].append(None)

    def physical_values(decisions):
        emitter = _Measure(spec, recorded.slots, multiply_levels, boot_slot_mask, boot_slot_mask_per_site,
                       scale_mode=scale_mode)
        values = {-i-1: _Value(f'%arg{i}', emitter.boot['output_level'], emitter.scale, 2)
                  for i in range(len(recorded._inputs))}
        for node in nodes:
            if node.kind == 'constant':
                values[node.id] = node.const_key, node.data
                continue
            emitter.begin()
            values[node.id] = emitter.lower(node, [values[arg] for arg in node.args], markers.get(node.id),
                                            reduction=decisions.get(node.id))
        return values

    original = physical_values({})
    planned = {}
    report = []
    for region, _, _ in blocks:
        trees = {}
        for node in sorted(region):
            op = nodes[node]
            if op.kind == 'mul' and op.args[1] >= 0 and nodes[op.args[1]].kind == 'constant':
                trees[node] = {node: 1}
            elif (op.kind == 'add' and len(op.args) == 2
                  and all(arg in trees and users[arg] == [node] for arg in op.args)):
                left, right = (trees.pop(arg) for arg in op.args)
                terms = left[op.args[0]] + right[op.args[1]]
                trees[node] = {**left, **right, node: terms}
        groups = [(root, members) for root, members in trees.items() if members[root] == 7]
        if len(groups) != 4:
            raise ValueError('Expected four seven-coefficient reductions in each frozen v2 block')
        for root, members in groups:
            leaves = [node for node, terms in members.items() if terms == 1]
            exit_value = original[root]
            level = min(original[nodes[node].args[0]].level for node in leaves)
            if level != exit_value.level + 1:
                raise ValueError('Regional reduction would change the original boundary level')
            for node, terms in members.items():
                planned[node] = ReductionScale(level, exit_value.scale, terms, root=node == root)
            report.append(dict(root=root, coefficient_products=leaves, level=level,
                               log2_scale=exit_value.scale + math.log2(spec['context']['rns_moduli'][level])))
    trial = physical_values(planned)
    internal = {node for node, decision in planned.items() if not decision.root}
    for node in nodes:
        if (node.kind != 'constant' and node.id not in internal
                and original[node.id].physical != trial[node.id].physical):
            raise ValueError(f'Regional scale changed a preserved physical value at node {node.id}')
    return markers, planned, report


def search(recorded, spec, *, locations, multiply_levels, boot_slot_mask=False,
           boot_slot_mask_per_site=False, ranker=None, checkpoint=None, trial_limit=12, region_limit=512,
           ideal_inputs=None, output_slots=None, compiler_coalesces_rescales=False, scale_mode='waterline'):
    """Return a physical policy only after all affected consumers are checked.

    The score estimates arithmetic costs from the OperatorSpec. Bootstrap
    input/output contracts are held fixed. CKKS precision and runtime latency
    require separate validation of the compiled plan.
    """
    if not 1 <= trial_limit <= 12 or not 1 <= region_limit <= 512:
        raise ValueError('Invalid physical search limits')
    if (ideal_inputs is None) != (output_slots is None):
        raise ValueError('Supply ideal inputs and active output coordinates together')
    checkpoint = checkpoint or (lambda: None)
    sensitivity = None
    sensitivity_report = None
    if ideal_inputs is not None:
        started = time.monotonic()

        def check_sensitivity():
            checkpoint()
            if time.monotonic() - started >= 15:
                raise SensitivityUnavailable('Ideal sensitivity reached its local time allowance')

        try:
            sensitivity = ideal_sensitivity(recorded, ideal_inputs, output_slots, checkpoint=check_sensitivity)
        except SensitivityUnavailable as exc:
            sensitivity_report = dict(available=False, reason=str(exc))
        else:
            sensitivity_report = dict(
                available=True, metric='ideal_real_output_weighted_rescale_spacing',
                output_coordinates=sensitivity.output_coordinates,
                active_nodes=len(sensitivity.influence),
                peak_retained_vector_bytes=sensitivity.peak_vector_bytes,
                seconds=time.monotonic() - started)
    influence = {} if sensitivity is None else sensitivity.influence
    emitter = _Measure(spec, recorded.slots, multiply_levels, boot_slot_mask, boot_slot_mask_per_site)
    nodes = recorded.nodes
    values = {-i-1: _Value(f'%arg{i}', emitter.boot['output_level'], emitter.scale, 2)
              for i in range(len(recorded._inputs))}
    users = defaultdict(list)
    boot_inputs = {}
    costs = {}
    plain_scales = {}
    rounding = {}
    for node in nodes:
        checkpoint()
        if node.kind == 'constant':
            values[node.id] = node.const_key, node.data
            continue
        args = [values[arg] for arg in node.args]
        for arg in set(node.args):
            users[arg].append(node.id)
        if node.kind == 'bootstrap':
            boot_inputs[node.id] = args[0].physical
        emitter.begin()
        values[node.id] = emitter.lower(node, args, locations.get(node.id))
        costs[node.id] = emitter.cost
        plain_scales[node.id] = emitter.plain_scale
        rounding[node.id] = emitter.rounding
    outputs = {item.nid: values[item.nid].physical for item in recorded._outputs}

    shapes = {}
    actions = []
    legal_choices = [('native', 1), ('native', 2)]
    legal_choices.extend(('weighted', drops) for drops in range(1, multiply_levels))
    for node in nodes:
        checkpoint()
        if node.kind != 'mul' or not all(isinstance(values[arg], _Value) for arg in node.args):
            continue
        args = [values[arg] for arg in node.args]
        shape = tuple(arg.physical for arg in args)
        if shape not in shapes:
            local = []
            for decision in legal_choices:
                emitter.begin()
                try:
                    result = emitter.lower(node, args, locations.get(node.id), decision=decision)
                except ValueError:
                    continue
                local.append((decision, emitter.cost, result.scale, emitter.rounding))
            shapes[shape] = local
        for decision, cost, scale, spacing in shapes[shape]:
            if cost < costs[node.id]:
                risk = (abs(scale - values[node.id].scale) if sensitivity is None else
                        (spacing - rounding[node.id]) * influence.get(node.id, 0.0))
                actions.append(dict(id=f'p{node.id}-{decision[0]}-{decision[1]}',
                                    node=node.id, changes={node.id: decision},
                                    public=dict(role='gpu_mul_rescale', region=node.id,
                                                dependencies=len(users[node.id]),
                                                local_cost=cost - costs[node.id],
                                                risk=risk)))

    def priority(action):
        local, risk = action['public']['local_cost'], action['public']['risk']
        return (local, risk, action['node']) if sensitivity is None else (risk, local, action['node'])

    actions.sort(key=priority)
    reductions = []
    suppressed_reductions = 0
    for node in nodes:
        checkpoint()
        if node.kind != 'add' or len(node.args) != 2 or node.args[0] == node.args[1]:
            continue
        if any(arg < 0 or arg in outputs or users[arg] != [node.id] for arg in node.args):
            continue
        operands = [nodes[arg] for arg in node.args]
        if any(item.kind != 'mul' or isinstance(values[item.args[1]], _Value) for item in operands):
            continue
        sources = [values[item.args[0]] for item in operands]
        if sources[0].level != sources[1].level:
            continue
        level = sources[0].level
        add_cost = emitter.latencies['addcc']
        saving = emitter.latencies['rescalec'][level] + add_cost[level - 1] - add_cost[level]
        if saving > 0:
            # Leave these potentially coalescible pairs to the compiler.
            # A manually placed Rescale(AddCC) can hide a larger reduction tree.
            if compiler_coalesces_rescales:
                suppressed_reductions += 1
                continue
            changes = {arg: ('defer', 1) for arg in node.args}
            changes[node.id] = ('join', 1)
            risk = (2.0**-values[node.id].scale - rounding[node.id]) * influence.get(node.id, 0.0)
            risk -= sum(rounding[arg] * influence.get(arg, 0.0) for arg in node.args)
            reductions.append(dict(id=f'j{node.id}', node=node.id, changes=changes,
                                   public=dict(role='gpu_join_rescale', region=node.id,
                                               dependencies=3, local_cost=-saving, risk=risk)))
    reductions.sort(key=priority)
    # Keep an example of each physical transformation on the small trial slate.
    actions = [item for pair in zip(actions, reductions) for item in pair] + (
        actions[len(reductions):] if len(actions) > len(reductions) else reductions[len(actions):])
    # A cost-ordered slate bounds provider input, including on wide graphs.
    actions = actions[:trial_limit * 2]
    lookup = {action['id']: action for action in actions}
    if ranker is not None and actions:
        order = ranker(actions, lane='gpu', limit=trial_limit,
                       compatible=lambda left, right: not left['changes'].keys() & right['changes'].keys())
    else:
        order = [(action['id'],) for action in actions[:trial_limit]]
    # A shared add can make two identical native scales feasible together.
    # Reserve a small budget for such pairs even without a provider.
    by_node = defaultdict(list)
    for action in actions:
        if len(action['changes']) == 1:
            by_node[action['node']].append(action)
    pairs = []
    for action in actions:
        nid = action['node']
        if len(action['changes']) != 1:
            continue
        for consumer in users[nid]:
            if nodes[consumer].kind != 'add':
                continue
            for other in nodes[consumer].args:
                if other > nid:
                    pairs.extend((action['id'], match['id']) for match in by_node[other]
                                 if match['changes'][other] == action['changes'][nid])
    order = list(dict.fromkeys((*order[:1], *pairs[:2], *order[1:])))

    best = {}
    best_delta = 0
    best_risk = 0.0
    evaluated = checked = accepted = 0
    for ids in order[:trial_limit]:
        checkpoint()
        if not ids or any(key not in lookup for key in ids) or len(ids) > 2:
            continue
        decisions = {node: decision for key in ids for node, decision in lookup[key]['changes'].items()}
        if len(decisions) != sum(len(lookup[key]['changes']) for key in ids):
            continue
        queue = list(decisions)
        heapq.heapify(queue)
        queued = set(queue)
        rebuilt = {}
        delta = 0
        risk_delta = 0.0
        visited = 0
        evaluated += 1
        try:
            while queue:
                checkpoint()
                if len(queued) > region_limit:
                    raise ValueError('GPU physical trial exceeded the affected region limit')
                nid = heapq.heappop(queue)
                node = nodes[nid]
                args = [rebuilt.get(arg, values[arg]) for arg in node.args]
                emitter.begin()
                result = emitter.lower(node, args, locations.get(nid), decision=decisions.get(nid),
                                       boot_input=boot_inputs.get(nid))
                if emitter.plain_scale < plain_scales[nid]:
                    raise ValueError('GPU physical trial reduces plaintext encoding scale')
                if nid in outputs:
                    emitter.pin(result, outputs[nid])
                if result.scale < values[nid].scale:
                    raise ValueError('GPU physical trial reduces ciphertext scale')
                rebuilt[nid] = result
                visited += 1
                delta += emitter.cost - costs[nid]
                risk_delta += (emitter.rounding - rounding[nid]) * influence.get(nid, 0.0)
                if result.physical != values[nid].physical:
                    for user in users[nid]:
                        if user not in queued:
                            queued.add(user)
                            heapq.heappush(queue, user)
        except ValueError:
            checked += visited
            continue
        checked += visited
        if delta >= 0 or risk_delta > 0:
            continue
        accepted += 1
        if (risk_delta, delta) < (best_risk, best_delta):
            best = decisions
            best_delta = delta
            best_risk = risk_delta

    initial_cost = sum(costs.values())
    summary = dict(
        metric='operator_spec_arithmetic_estimate_us', baseline_estimated_us=initial_cost,
        selected_estimated_us=initial_cost + best_delta, actions_on_slate=len(actions),
        trials=evaluated, searched_nodes=checked, improving_trials=accepted,
        compiler_coalesces_rescales=compiler_coalesces_rescales,
        compiler_join_deferrals_suppressed=suppressed_reductions,
        selected_join_deferrals=sum(action == ('join', 1) for action in best.values()),
        selected=[dict(node=node, mode=mode, rescale_levels=drops)
                  for node, (mode, drops) in sorted(best.items())],
        baseline_fallback=not best,
    )
    if sensitivity_report is not None:
        summary['sensitivity'] = sensitivity_report
        if sensitivity is not None:
            baseline_risk = sum(spacing * influence.get(node, 0.0) for node, spacing in rounding.items())
            sensitivity_report.update(baseline_proxy=baseline_risk, selected_proxy=baseline_risk + best_risk)
    if boot_slot_mask_per_site:
        summary['slot_mask_policy'] = PER_SITE_SLOT_MASK_POLICY
    return PhysicalSearch(best, boot_inputs, outputs, summary)
