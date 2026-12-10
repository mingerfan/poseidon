"""Plaintext-only, model-independent planning for grouped CKKS slot masks."""

from collections import Counter
from dataclasses import dataclass
import math
import time

import numpy as np

from .poseidon_gpu_search import (
    _build_slot_l1_mask,
    real_residual_dc_v2,
    real_residual_prior,
)


@dataclass(frozen=True)
class CalibrationPack:
    model_id: str
    slots: int
    boot_audit: object
    activations: np.ndarray
    seed_gradients: np.ndarray
    seed_scales: np.ndarray
    bucket_ids: object
    references: np.ndarray
    active_slot_masks: object = None
    slot_partitions: object = None


@dataclass(frozen=True)
class MaskPlanningSpec:
    max_groups: int = 4
    svd_energy_target: float = .85
    svd_energy_floor: float = .75
    svd_rank_bounds: tuple = (8,32)
    site_fractions: tuple = (1.,.90)
    prep_budget_per_group: int = 16
    non_top_ratio: float = .05
    seed: int = 1100
    budget_sec: float = 300.


def _partitions(parts, slots):
    if parts is None:
        parts = (np.arange(slots),)
    owner = np.zeros(slots,dtype=bool)
    result = []
    for part in parts:
        part = np.asarray(part)
        if (part.ndim!=1 or part.dtype.kind not in 'iu' or not part.size or part.size%2
                or np.any(part<0) or np.any(part>=slots) or len(np.unique(part))!=len(part)
                or np.any(owner[part])):
            raise ValueError('Slot partitions must be disjoint nonempty even integer ranges')
        owner[part] = True
        result.append(np.sort(part))
    if not owner.all():
        raise ValueError('Slot partitions must cover all slots')
    return result


def build_partitioned_l1_mask(grad_dict, site_set, tolerance, site_dc_scales, *, slot_partitions=None,
                              init_mask=None, sweeps=24, block_size=256, checkpoint=lambda: None):
    """Minimize unsigned DC error using only same-partition exchanges."""
    sites = sorted(site_set)
    if not sites or block_size<1 or sweeps<0:
        raise ValueError('Expected selected sites and a valid sweep and block size')
    if slot_partitions is None and np.shape(grad_dict[sites[0]])[-1:]==(8192,):
        checkpoint()
        return _build_slot_l1_mask(grad_dict, sites, tolerance, site_dc_scales, init_mask=init_mask,
                                   sweeps=sweeps, block_size=block_size, checkpoint=checkpoint)
    rows = np.stack([np.asarray(grad_dict[site],dtype=float) for site in sites])
    channels,slots = rows.shape[1:]
    weights = np.asarray(tolerance,dtype=float)
    dc = np.asarray([site_dc_scales[site] for site in sites],dtype=float)
    if (weights.shape!=(channels,) or np.any(weights<=0) or np.any(dc<0)
            or not all(np.isfinite(x).all() for x in (rows,weights,dc))):
        raise ValueError('Expected finite site gradients, nonnegative DC and positive channel tolerances')
    parts = _partitions(slot_partitions,slots)
    mask = np.empty(slots) if init_mask is None else np.array(init_mask,dtype=float,copy=True)
    if init_mask is None:
        for part in parts:
            mask[part] = np.tile((1.,-1.),len(part)//2)
    if mask.shape!=(slots,) or np.any(np.abs(mask)!=1.) or any(mask[part].sum()!=0 for part in parts):
        raise ValueError('Initial mask must balance every slot partition')

    norms = np.linalg.norm(rows,axis=-1)
    real_norms = dc @ norms
    multipliers = np.stack((1./((real_norms/weights).max() or 1.)/weights,
                            np.full(channels,1./(real_norms.max() or 1.)),
                            np.full(channels,1./(norms.sum(axis=0).max() or 1.))))
    category_weights = np.array([1.,1.,.5])
    columns = np.ascontiguousarray(np.moveaxis(rows,-1,0))
    flat = columns.reshape(slots,-1)
    active_slot = np.any(flat != 0.0, axis=1)
    projection = (mask @ flat).reshape(len(sites),channels)

    def values(projected):
        magnitude = np.abs(projected)
        real = dc @ magnitude
        return np.stack((real,real,magnitude.sum(axis=0)))*multipliers

    def score(projected):
        current = values(projected)
        return float(category_weights @ (current.max(axis=1)+.25*current.mean(axis=1)))

    best = initial = score(projection)
    history = [initial]
    stale = swaps = 0
    for sweep in range(sweeps):
        before = swaps
        for part in parts:
            active_part = part[active_slot[part]]
            if not active_part.size:
                continue
            remaining = np.ones(slots,dtype=bool)
            for _ in range(math.ceil(len(part)/(2*block_size))):
                checkpoint()
                if best==0. or not remaining[active_part].any():
                    break
                current = values(projection)
                focus = np.full((3,channels),.25/channels)
                focus[np.arange(3),current.argmax(axis=1)] += 1.
                focus *= multipliers*category_weights[:,None]
                derivative = flat @ ((dc[:,None]*(focus[0]+focus[1])+focus[2])*np.sign(projection)).ravel()
                positive = part[(mask[part]>0)&remaining[part]]
                negative = part[(mask[part]<0)&remaining[part]]
                positive = positive[np.argsort(-derivative[positive],kind='stable')]
                negative = negative[np.argsort(derivative[negative],kind='stable')]

                def exchange(partners, directional):
                    nonlocal best, projection, swaps
                    accepted = 0
                    n = len(partners)
                    block = positive[:min(block_size,n)]
                    if not block.size:
                        return 0
                    offsets = (0,n//4,n//2)
                    if not active_slot[block].any():
                        # The original exchange also tries partners outside the leading block.
                        indices = np.arange(len(block))
                        if not any(active_slot[partners[(indices+off)%n]].any() for off in offsets):
                            return 0
                    for k,i in enumerate(block):
                        if directional and derivative[i]<=derivative[partners[k]]:
                            break
                        for j in dict.fromkeys(partners[(k+off)%n] for off in offsets):
                            if not remaining[j] or not (active_slot[i] or active_slot[j]):
                                continue
                            trial = projection+2.*(columns[j]-columns[i])
                            cost = score(trial)
                            if cost<best:
                                mask[i],mask[j] = -1.,1.
                                remaining[i] = remaining[j] = False
                                projection,best = trial,cost
                                accepted += 1
                                break
                    swaps += accepted
                    return accepted

                if not exchange(negative,True):
                    exchange(np.roll(negative,sweep+1),False)
                remaining[positive[:block_size]] = remaining[negative[:block_size]] = False
        history.append(best)
        stale = stale+1 if swaps==before else 0
        if best==0. or stale==2:
            break
    real = dc @ np.abs(projection)
    return mask,dict(initial_energy=initial,final_energy=best,energy_history=history,swaps_accepted=swaps,
                     dc_U_re=float(np.max(real/weights)),dc_U_abs=float(real.max()))


def select_gram_svd_rank(seed_gradients, seed_scales, bucket_ids, *, spec=MaskPlanningSpec(),
                          checkpoint=lambda: None):
    gradients = np.asarray(seed_gradients,dtype=float)
    scales = np.asarray(seed_scales,dtype=float)
    if gradients.ndim!=4 or scales.shape!=(gradients.shape[0],) or not np.isfinite(scales).all() or np.any(scales<1):
        raise ValueError('Expected sample/site/seed/slot gradients and one finite scale per image')
    n,b,m,s = gradients.shape
    buckets = tuple(bucket_ids)
    if any(size<1 for size in gradients.shape) or len(buckets)!=n:
        raise ValueError('Expected one bucket per calibration sample and nonempty dimensions')
    counts = Counter(buckets)
    row_weights = np.repeat([1./math.sqrt(counts[key]) for key in buckets],m)
    normalizer = row_weights/np.repeat(scales,m)
    lo,hi = spec.svd_rank_bounds
    hi = min(hi,n*m)
    if lo<1 or lo>hi:
        raise ValueError('The calibration pack has too few rows for the configured ranks')
    basis,compressed,retained = [],[],[]
    for site in range(b):
        checkpoint()
        matrix = gradients[:,site].reshape(n*m,s)*normalizer[:,None]
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite calibration gradients')
        eigenvalues,vectors = np.linalg.eigh(matrix @ matrix.T)
        energy = np.maximum(eigenvalues[::-1],0.)
        total = float(energy.sum())
        retained.append(np.clip(np.cumsum(energy[:hi])/total,0.,1.) if total else np.ones(hi))
        leading = vectors[:,::-1][:,:hi]
        basis.append(leading/row_weights[:,None])
        compressed.append(leading.T @ matrix)
    retained = np.stack(retained)
    eligible = np.flatnonzero(np.median(retained,axis=0)[lo-1:]>=spec.svd_energy_target)
    rank = int(eligible[0]+lo) if len(eligible) else hi
    return dict(rank=rank,max_rank=hi,basis=basis,compressed=compressed,retained=retained)


def check_compression_distortion(compressed, full, energy_retained, *, spec=MaskPlanningSpec()):
    """Compare matched candidate/bucket summaries and their unsigned-bound ordering."""
    if not full or compressed.keys()!=full.keys():
        raise ValueError('Compression checks need a matched nonempty candidate pool')
    gaps = {}
    for key,row in full.items():
        if not row or compressed[key].keys()!=row.keys():
            raise ValueError('Compression checks need all matching buckets')
        gaps[key] = {bucket:{metric:abs(compressed[key][bucket][metric]-reference[metric])/max(reference[metric],1e-12)
                             for metric in ('U_rel','P-Site_Q95')} for bucket,reference in row.items()}

    def aggregate(rows):
        return {key:float(np.median([value['U_rel'] for value in row.values()])) for key,row in rows.items()}

    a,b = aggregate(compressed),aggregate(full)
    keys = sorted(full)
    x = np.array([a[key] for key in keys])
    y = np.array([b[key] for key in keys])
    i,j = np.triu_indices(len(keys),1)
    left,right = np.sign(x[i]-x[j]),np.sign(y[i]-y[j])
    denominator = math.sqrt(np.count_nonzero(left)*np.count_nonzero(right))
    tau = float(left @ right/denominator) if denominator else float(np.array_equal(left,right))
    ranks_a = sorted(keys,key=a.__getitem__)
    ranks_b = sorted(keys,key=b.__getitem__)
    captures_top = set(ranks_b[:2])<=set(ranks_a[:4])
    energy = float(np.median(energy_retained))
    passed = (energy>=spec.svd_energy_floor and tau>=.70 and captures_top
              and all(row['U_rel']<=.25 and row['P-Site_Q95']<=.20 for items in gaps.values() for row in items.values()))
    return dict(passed=passed,status='PASS' if passed else 'S3-COMPRESSION-DISTORTION',
                compression_distortion_failed=not passed,energy_median=energy,kendall_tau=tau,
                captures_full_top_two=captures_top,by_candidate=gaps)


def build_qwen_vocab_screen_seeds(logits, block_cap=4096, *, top_m=16):
    logits = np.asarray(logits,dtype=float)
    if (logits.ndim!=1 or len(logits)<2 or not np.isfinite(logits).all()
            or type(block_cap) is not int or block_cap<1 or type(top_m) is not int or top_m<2):
        raise ValueError('Expected finite vocabulary logits and positive screen limits')
    top = np.argsort(-logits,kind='stable')[:top_m].tolist()
    sentinels = [start+int(np.argmax(logits[start:start+block_cap])) for start in range(0,len(logits),block_cap)]
    union = sorted(set(top)|set(sentinels))
    return dict(top_m=top,block_sentinels=sentinels,indices=union,block_map={i:i//block_cap for i in union},
                margin_top12=float(logits[top[0]]-logits[top[1]]))


def topology_mask_groups(boot_audit, selected, groups):
    ordered = sorted((row for row in boot_audit if row['agent_node'] in selected),key=lambda row:row['ordinal'])
    if not 1<=groups<=min(4,len(ordered)) or len(ordered)!=len(selected):
        raise ValueError('Expected a nonempty topology group for each selected mask')
    sites = [row['agent_node'] for row in ordered]
    if groups==1:
        return [('shared',sites)]
    if groups==2:
        all_boots = sorted(boot_audit,key=lambda row:row['ordinal'])
        midpoint = all_boots[len(all_boots)//2]['ordinal']
        first = [row['agent_node'] for row in ordered if row['ordinal']<midpoint]
        last = [row['agent_node'] for row in ordered if row['ordinal']>=midpoint]
        if not first or not last:
            raise ValueError('The selected sites do not span both ordinal groups')
        return [('a',first),('b',last)]
    roles = {}
    for row in ordered:
        roles.setdefault(row['op_group'],[]).append(row['agent_node'])
    parts = list(roles.values()) if len(roles)==groups else [part.tolist() for part in np.array_split(sites,groups)]
    return [(f'g{i}',part) for i,part in enumerate(parts)]


def check_non_top_r(selected_sites, single_site_gains, baseline, candidate, *, spec=MaskPlanningSpec()):
    """Recheck one matched 16-draw replay after removing the same strongest sites."""
    r = max(3,min(12,round(spec.non_top_ratio*len(selected_sites))))
    top = sorted(selected_sites,key=lambda site:(-single_site_gains[site],site))[:r]
    left,right = (np.asarray(replay(top),dtype=float) for replay in (baseline,candidate))
    if any(row.shape!=(16,) or not np.isfinite(row).all() or np.any(row<0) for row in (left,right)):
        raise ValueError('Expected 16 matched finite nonnegative replay errors')
    old,new = (float(np.quantile(row,.95)) for row in (left,right))
    wins = int(np.count_nonzero(right<left))
    return dict(removed_sites=top,baseline_q95=old,candidate_q95=new,wins=wins,passed=new<=.50*old and wins>=14)


def _group_partitions(pack, sites):
    if pack.slot_partitions is None and pack.active_slot_masks is None:
        return None
    codes = []
    for site in sites:
        parts = pack.slot_partitions
        if isinstance(parts,dict):
            parts = parts.get(site)
        if parts is None and pack.active_slot_masks is not None and site in pack.active_slot_masks:
            active = np.asarray(pack.active_slot_masks[site])
            if active.shape!=(pack.slots,) or active.dtype!=bool:
                raise ValueError('Expected a full-length boolean active-slot mask')
            parts = [np.flatnonzero(x) for x in (active,~active) if np.any(x)]
        code = np.zeros(pack.slots,dtype=int)
        for i,part in enumerate(_partitions(parts,pack.slots)):
            code[part] = i
        codes.append(code)
    _,inverse = np.unique(np.stack(codes,axis=1),axis=0,return_inverse=True)
    return _partitions([np.flatnonzero(inverse==i) for i in np.unique(inverse)],pack.slots)


def _walsh_init_mask(parts, slots, stride):
    mask = np.empty(slots)
    for part in _partitions(parts, slots):
        step = max(1, min(stride, len(part)//2))
        periods, remainder = divmod(len(part), 2*step)
        end = len(part)-remainder
        mask[part[:end]] = np.tile(np.repeat((1., -1.), step), periods)
        mask[part[end:end+remainder//2]] = 1.
        mask[part[end+remainder//2:]] = -1.
    return mask


def plan_generic_gpu_mask(pack, *, physical_check, preparation_delta, replay, spec=MaskPlanningSpec()):
    """Produce audited schema-v3 masks from calibration-only candidates and replay callbacks."""
    candidate_diagnostics, pool_diagnostics = [], []
    try:
        return _plan_generic_gpu_mask(pack, physical_check, preparation_delta, replay, spec,
                                      candidate_diagnostics, pool_diagnostics)
    except TimeoutError as exc:
        exc.candidate_diagnostics = candidate_diagnostics
        exc.pool_diagnostics = pool_diagnostics
        raise


def _plan_generic_gpu_mask(pack, physical_check, preparation_delta, replay, spec,
                           candidate_diagnostics, pool_diagnostics):
    end = time.monotonic()+min(spec.budget_sec,300.)

    def checkpoint():
        if time.monotonic()>=end:
            raise TimeoutError('The generic mask planning budget expired')

    sites = [row['agent_node'] for row in pack.boot_audit]
    gradients = np.asarray(pack.seed_gradients)
    n,b,m,s = gradients.shape
    reference = np.asarray(pack.references)
    activations = np.asarray(pack.activations)
    if (len(sites)!=b or len(set(sites))!=b or pack.slots!=s or reference.shape!=(n,m)
            or activations.shape!=(n,b,s) or not np.isfinite(reference).all()
            or not np.isfinite(activations).all() or not 1<=spec.max_groups<=4):
        raise ValueError('Invalid model-independent calibration pack')
    scales = np.asarray(pack.seed_scales)
    compression = select_gram_svd_rank(gradients,scales,pack.bucket_ids,spec=spec,checkpoint=checkpoint)
    peak = np.max(np.abs(activations),axis=(0,2))
    dc = real_residual_dc_v2(peak,np.sqrt(np.mean(activations.mean(axis=-1)**2,axis=0)))
    prior = real_residual_prior(peak,seed=spec.seed,slots=s,dc_scales=dc)
    dc_by_site = dict(zip(sites,dc,strict=True))
    risk = np.max(np.abs(gradients.sum(axis=-1)),axis=-1)/scales[:,None]*dc
    ranked = [sites[i] for i in np.argsort(-(risk.mean(axis=0)+.5*risk.max(axis=0)),kind='stable')]
    positions = {site:i for i,site in enumerate(sites)}
    buckets = {key:np.flatnonzero(np.asarray(pack.bucket_ids)==key) for key in dict.fromkeys(pack.bucket_ids)}
    signs = {}
    for mode,field in (('P-Site','agent_node'),('P-Block','layer_index'),('P-Stage','op_group')):
        roles = {key:i for i,key in enumerate(dict.fromkeys(row[field] for row in pack.boot_audit))}
        draws = np.random.default_rng(spec.seed).choice((-1,1),size=(64,len(roles),2))
        signs[mode] = draws[:,[roles[row[field]] for row in pack.boot_audit]]

    def project(residual):
        return np.einsum('nbms,bs->nbm',gradients,residual,optimize=True)/scales[:,None,None]

    def scores(projection):
        bounds = np.abs(projection).sum(axis=1).max(axis=1)
        trials = np.abs(signs['P-Site'][:,:,0] @ projection.real).max(axis=-1)
        return float(np.median(bounds)),{key:dict(U_rel=float(np.median(bounds[idx])),
                    **{'P-Site_Q95':float(np.quantile(trials[idx],.95))}) for key,idx in buckets.items()}

    unmasked_projection = project(prior)
    initial = unmasked_projection.real
    unmasked_U_rel_med = scores(unmasked_projection)[0]
    unmasked_sample_bounds = np.abs(unmasked_projection).sum(axis=1).max(axis=1)
    base_by_site = np.abs(initial).max(axis=-1)

    def harmless_sites(subset, mask):
        kept = {}
        for site in subset:
            checkpoint()
            i = positions[site]
            base_s = base_by_site[:, i]
            cand_s = np.max(np.abs((gradients[:, i] @ (prior[i]*mask)).real)/scales[:, None], axis=-1)
            cost = float(cand_s.sum())
            if (base_s.sum() > 0 and cost <= .85*base_s.sum()
                    and np.all(cand_s <= base_s+.05*base_s.max()+1e-12)):
                kept[site] = cost
        return kept

    def diagnostic(name, row):
        bounds = np.abs(row['projection']).sum(axis=1).max(axis=1)
        return dict(name=name, strategy=row['strategy'], groups_count=len(row['mask_groups']),
                    U_rel_med=row['U_rel_med'], unmasked_U_rel_med=unmasked_U_rel_med,
                    prep_delta=row['prep_delta'], eligible=row['eligible'],
                    masked_sites_count=len(row['sites']),
                    pruned_harmful_sites_count=row['pruned_harmful_sites_count'],
                    sample_linear_ratio=(bounds/np.maximum(unmasked_sample_bounds, 1e-12)).tolist())

    def pool_at(rank):
        rows = {site:matrix[:rank] for site,matrix in zip(sites,compression['compressed'],strict=True)}
        tolerance = np.ones(rank)
        base_risk = base_by_site.sum(axis=0)
        full,approx,pool = {},{},{}
        seen = set()
        partitions = {}

        def parts_for(subset):
            key = tuple(sorted(subset))
            if key not in partitions:
                partitions[key] = _group_partitions(pack, key)
            return partitions[key]

        def balanced(mask, parts):
            return mask.sum() == 0 if parts is None else all(mask[part].sum() == 0 for part in parts)

        def fit(subset, *, stride=None, previous=None, refit_pruned=True):
            try:
                parts = parts_for(subset)
            except ValueError:
                return (), None
            init = previous
            if init is None or not balanced(init, parts):
                init = None if stride is None else _walsh_init_mask(parts, s, stride)
            mask,_ = build_partitioned_l1_mask(rows,subset,tolerance,dc_by_site,slot_partitions=parts,
                                               init_mask=init,checkpoint=checkpoint)
            kept = tuple(harmless_sites(subset, mask))
            if kept and len(kept) != len(subset) and refit_pruned:
                return fit(kept, stride=stride, refit_pruned=False)
            return kept, mask

        def evaluate(strategy, groups):
            if not groups:
                return None
            residual = prior.copy()
            layouts, masked_sites = [], []
            for group, subset, mask in groups:
                masked_sites.extend(subset)
                residual[[positions[site] for site in subset]] *= mask
                layouts.append(dict(group_id=group,sites=sorted(subset),mask=mask.tolist()))
            masked_sites.sort()
            physical = physical_check(masked_sites)
            projection = project(residual)
            bound, score = scores(projection)
            return dict(strategy=strategy, sites=masked_sites, mask_groups=layouts,
                        physical_changes=physical, U_rel_med=bound, score=score,
                        prep_delta=None if physical is None else preparation_delta(layouts),
                        residual=residual, projection=projection)

        def reassign(selected, groups):
            choices = {}
            for index, (_, mask) in enumerate(groups):
                compatible = [site for site in selected if balanced(mask, parts_for((site,)))]
                for site, cost in harmless_sites(compatible, mask).items():
                    if site not in choices or cost < choices[site][1]:
                        choices[site] = (index, cost)
            members = [[] for _ in groups]
            for site, (index, _) in sorted(choices.items()):
                members[index].append(site)
            reassigned = []
            for index, ((old, mask), subset) in enumerate(zip(groups, members, strict=True)):
                if not subset:
                    continue
                if tuple(subset) != tuple(sorted(old)):
                    subset, mask = fit(subset, stride=1 << index, previous=mask, refit_pruned=False)
                if subset:
                    reassigned.append((subset, mask))
            return reassigned

        def cover_candidate(groups):
            return evaluate('residual_cover', [(f'g{i}', subset, mask) for i, (subset, mask) in enumerate(groups)])

        for fraction in spec.site_fractions:
            selected = []
            limit = max(1,round(fraction*b))
            for site in ranked:
                checkpoint()
                changes = physical_check((*selected,site))
                if changes is not None:
                    selected.append(site)
                if len(selected)==limit:
                    break
            selected = tuple(sorted(selected))
            if not selected or selected in seen:
                continue
            seen.add(selected)
            best_prev = None
            cover_groups = []
            uncovered = set(selected)
            for count in range(1,min(spec.max_groups,len(selected))+1):
                checkpoint()
                name = f'{len(selected)}-{count}'
                topology = []
                try:
                    layout = topology_mask_groups(pack.boot_audit,selected,count)
                    for _, subset in layout:
                        parts_for(subset)
                except ValueError:
                    layout = ()
                for group, subset in layout:
                    kept, mask = fit(subset)
                    if kept:
                        topology.append((group, kept, mask))
                if count == 1:
                    cover_groups = [(subset, mask) for _, subset, mask in topology]
                elif uncovered:
                    stride = 1 << (count-1)
                    kept, mask = fit(sorted(uncovered), stride=stride)
                    if not kept and len(uncovered) > 1:
                        high_risk = sorted(uncovered, key=lambda site: (-base_risk[positions[site]], site))
                        kept, mask = fit(high_risk[:len(high_risk)//2], stride=stride)
                    if kept:
                        cover_groups.append((kept, mask))
                covered = {site for subset, _ in cover_groups for site in subset}
                uncovered = set(selected)-covered

                baseline = evaluate('shared' if count == 1 else 'topology', topology)
                cover = None
                if count > 1 and cover_groups:
                    cover = cover_candidate(cover_groups)
                    reassigned_groups = reassign(selected, cover_groups)
                    reassigned = cover_candidate(reassigned_groups)
                    if (reassigned is not None and reassigned['physical_changes'] is not None
                            and reassigned['U_rel_med'] < cover['U_rel_med']):
                        cover = reassigned
                        cover_groups = reassigned_groups
                        uncovered = set(selected)-set(cover['sites'])
                options = [row for row in (baseline, cover) if row is not None and row['physical_changes'] is not None]
                if not options:
                    continue
                prep_budget = spec.prep_budget_per_group*(count-1)
                candidate = min(options, key=lambda row: (row['prep_delta'] > prep_budget, row['U_rel_med']))
                bound, extra = candidate['U_rel_med'], candidate['prep_delta']
                full[name] = candidate['score']
                restored = np.stack([(basis[:,:rank] @ (basis_rows[:rank] @ signal)).reshape(n,m)
                        for basis,basis_rows,signal in zip(compression['basis'],compression['compressed'],
                                                         candidate['residual'],strict=True)],axis=1)
                _,approx[name] = scores(restored)
                eligible = bound < unmasked_U_rel_med and (count==1 or (best_prev is not None
                    and bound<=.85*best_prev and extra<=prep_budget))
                if eligible:
                    best_prev = bound if best_prev is None else min(best_prev, bound)
                candidate.update(eligible=eligible, pruned_harmful_sites_count=len(selected)-len(candidate['sites']))
                pool[name] = candidate
                pool_diagnostics.append(diagnostic(name, candidate))
        return full,approx,pool

    diagnostics = dict(candidate_diagnostics=candidate_diagnostics, pool_diagnostics=pool_diagnostics,
                       unmasked_U_rel_med=unmasked_U_rel_med)
    rank = compression['rank']
    full,approx,pool = pool_at(rank)
    if not pool:
        return dict(status='S1-CPU',frozen=None,**diagnostics)
    distortion = check_compression_distortion(approx,full,compression['retained'][:,rank-1],spec=spec)
    if not distortion['passed'] and rank<compression['max_rank']:
        rank = compression['max_rank']
        pool_diagnostics.clear()
        full,approx,pool = pool_at(rank)
        if not pool:
            return dict(status='S1-CPU',frozen=None,**diagnostics)
        distortion = check_compression_distortion(approx,full,compression['retained'][:,rank-1],spec=spec)
    if not distortion['passed']:
        return dict(status=distortion['status'],frozen=None,compression_distortion=distortion,svd_rank_k=rank,
                    **diagnostics)

    draws = signs['P-Site'][:,:,0]
    baseline_trials = draws @ initial

    def matched(sample, signal, removed):
        checkpoint()
        signal = signal.copy()
        signal[[positions[site] for site in removed]] = 0
        decoded = np.asarray(replay(sample,signal,signs['P-Site'][:16],checkpoint))
        if decoded.shape!=(16,m) or not np.isfinite(decoded).all():
            raise ValueError('Expected 16 exact replays for the calibration output seeds')
        return np.abs(decoded.real-reference[sample]).max(axis=-1)/scales[sample]

    baseline_cache = {}

    def matched_baseline(sample, removed):
        key = (sample, tuple(removed))
        if key not in baseline_cache:
            baseline_cache[key] = matched(sample, prior, removed)
        return baseline_cache[key]

    eligible = ((name, row) for name, row in pool.items() if row['eligible'])
    for name, candidate in sorted(eligible, key=lambda item: item[1]['U_rel_med']):
        checkpoint()
        gains = {}
        for site in candidate['sites']:
            i = positions[site]
            delta = candidate['projection'][:,i].real-initial[:,i]
            changed = baseline_trials+draws[None,:,i,None]*delta[:,None,:]
            gains[site] = -float(np.quantile(np.abs(changed).max(axis=-1),.95))
        residual = candidate['residual']
        checks = []
        candidate_diagnostics.append(dict(diagnostic(name, candidate), non_top_r=checks))
        for sample in range(n):
            check = check_non_top_r(candidate['sites'], gains,
                                    lambda removed: matched_baseline(sample, removed),
                                    lambda removed: matched(sample, residual, removed), spec=spec)
            checks.append(check)
            if not check['passed']:
                break
        else:
            metrics = dict(U_rel_med=candidate['U_rel_med'],prep_delta=candidate['prep_delta'],non_top_r=checks)
            for mode,draw in signs.items():
                metrics[mode] = float(np.quantile(np.abs(draw[:,:,0] @ candidate['projection'].real).max(axis=-1),.95))
            frozen = {key:candidate[key] for key in ('sites','mask_groups','physical_changes')}
            frozen.update(schema_version=3,expected_boots=b,svd_rank_k=rank,
                          compression_distortion=distortion,cpu_metrics=metrics)
            return dict(status='frozen',frozen=frozen,**diagnostics)
    return dict(status='S1-CPU',frozen=None,compression_distortion=distortion,svd_rank_k=rank,
                **diagnostics)
