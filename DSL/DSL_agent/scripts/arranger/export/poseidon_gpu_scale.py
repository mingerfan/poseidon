"""Lower the recorded Agent graph with explicit physical levels and native scales."""

from dataclasses import dataclass
from collections import Counter
import gzip
import hashlib
import math
import re

import numpy as np

try:
    from ..backends.gpu_scale import NativeScaleModel
except ImportError:
    from gpu_scale import NativeScaleModel


PER_SITE_SLOT_MASK_POLICY = 'per_site_seed_sequence_123'


def make_rescale_normalization(active_q, input_scale, drop_count, target_scale):
    """Mirror the pinned Poseidon integer coefficient normalization."""
    if (not 0 < drop_count < len(active_q) or not 0 < input_scale < math.inf
            or not math.ldexp(1.0, 40) <= target_scale < math.inf):
        raise ValueError('Invalid rescale normalization scale or level range')
    if math.log2(target_scale) >= sum(map(math.log2, active_q[:-drop_count])) - 1:
        raise ValueError('Rescale exceeds the remaining coefficient modulus')
    native_scale = input_scale
    limit = math.ldexp(1.0, 64)
    for count in range(1, drop_count + 1):
        native_scale /= active_q[-count]
        ratio = target_scale / native_scale
        if not 0 < ratio < limit:
            continue
        multiplier = math.floor(ratio + 0.5)
        error = abs(multiplier / ratio - 1.0)
        if 0 < multiplier < limit and math.isfinite(input_scale * multiplier) and error <= 1e-9:
            return count, multiplier, error
    raise ValueError('Rescale has no admissible integer coefficient multiplier')


def balanced_slot_mask(slots, agent_node=None):
    """Build the shared mask or the deterministic mask for one Agent Boot."""
    if slots < 2 or slots % 2:
        raise ValueError('A balanced Boot mask requires an even slot count')
    seed = 123 if agent_node is None else np.random.SeedSequence([123, agent_node])
    mask = np.ones(slots, dtype=np.float64)
    mask[:slots // 2] = -1
    np.random.Generator(np.random.PCG64(seed)).shuffle(mask)
    mask.flags.writeable = False
    return mask


def decompose_rotation_naf(shift: int, slots: int) -> tuple[int, ...]:
    """Decompose a cyclic rotation into non-adjacent signed binary digits."""
    if slots < 2 or slots & (slots - 1):
        raise ValueError('NAF rotations require a power-of-two slot count')
    remaining = shift % slots
    if remaining > slots // 2:
        remaining -= slots
    steps = []
    bit = 1
    while remaining:
        if remaining & 1:
            digit = 2 - remaining % 4
            steps.append((digit * bit) % slots)
            remaining -= digit
        remaining //= 2
        bit *= 2
    return tuple(steps)


@dataclass(frozen=True)
class _Value:
    name: str
    level: int
    scale: float
    components: int
    nominal_scale: int | None = None

    @property
    def type_scale(self):
        return round(self.scale) if self.nominal_scale is None else self.nominal_scale

    @property
    def type(self):
        return f'tensor<1x!ckks.poly<{self.components} * {self.type_scale} * {self.level}>>'

    @property
    def physical(self):
        return self.level, self.scale, self.components


@dataclass(frozen=True)
class ReductionScale:
    level: int
    result_scale: float
    terms: int
    root: bool = False


def plan_s2c_alap_levels(recorded, *, input_level, minimum_level, log_q, multiply_levels,
                         locations=None, boot_atten_k=None, boot_atten_factors=None):
    """Return the required levels and a summary for fixed-S40 S2C lowering."""
    eager = {-i - 1: input_level for i in range(len(recorded._inputs))}
    operands = {}
    for node in recorded.nodes:
        if node.kind == 'constant':
            continue
        ciphers = operands[node.id] = tuple(arg for arg in node.args if arg in eager)
        if node.kind == 'bootstrap':
            eager[node.id] = input_level
        else:
            level = min(eager[arg] for arg in ciphers)
            if node.kind == 'mul':
                level -= 2 if len(ciphers) == 1 else multiply_levels
            eager[node.id] = level

    locations = locations or {}
    boot_atten_k = boot_atten_k or {}
    boot_atten_factors = boot_atten_factors or {}
    q_bits = [sum(log_q[:level + 1]) for level in range(input_level + 1)]
    req = {output.nid: min(eager[output.nid], minimum_level) for output in recorded._outputs}
    before = {kind: [] for kind in ('rotate', 'mul_cp', 'mul_cc')}
    after = {kind: [] for kind in before}
    for node in reversed(recorded.nodes):
        if node.id not in req or node.kind == 'constant':
            continue
        ciphers = operands[node.id]
        arg_req = req[node.id]
        kind = node.kind
        if kind == 'bootstrap':
            match = re.search(r'poseidon_agent_boot_(\d+)', locations.get(node.id) or '')
            if match is None:
                raise ValueError('S2C Boot requires an Agent identity')
            identity = int(match[1])
            attenuated = boot_atten_factors.get(identity, 0) > 1 or boot_atten_k.get(identity, 0) > 0
            arg_req = minimum_level + (2 if attenuated else 0)
        elif kind == 'mul':
            is_cp = len(ciphers) == 1
            kind = 'mul_cp' if is_cp else 'mul_cc'
            arg_req += 2 if is_cp else multiply_levels
            bits = 40 + (28 if is_cp else 40) + 1
            while arg_req < len(q_bits) and bits >= q_bits[arg_req]:
                arg_req += 1
        if kind in before:
            before[kind].append(min(eager[arg] for arg in ciphers))
            after[kind].append(arg_req)
        for arg in ciphers:
            req[arg] = max(req.get(arg, minimum_level), arg_req)

    for nid, level in req.items():
        if level > eager[nid]:
            raise ValueError(f'S2C ALAP node {nid} requires level {level} above eager level {eager[nid]}')
    live = [nid for nid in req if nid >= 0]
    summary = dict(enabled=True, total_live_nodes=len(live),
                   lowered_nodes=sum(req[nid] < eager[nid] for nid in live))
    for kind, levels in before.items():
        summary[f'avg_{kind}_level_before'] = sum(levels) / len(levels) if levels else 0.0
        levels = after[kind]
        summary[f'avg_{kind}_level_after'] = sum(levels) / len(levels) if levels else 0.0
    return req, summary


def _plan_s2c_lazy_reductions(recorded, boot_nodes, *, input_level, log_q, multiply_levels,
                              ladder, alap_levels, ciphertext_operands):
    outputs = {value.nid for value in recorded._outputs}
    users = [[] for _ in recorded.nodes]
    states = {-i - 1: (input_level, 40) for i in range(len(recorded._inputs))}
    products = {}
    q_bits = [sum(log_q[:level + 1]) for level in range(input_level + 1)]
    mulcc = ciphertext_operands == 2
    drops = multiply_levels if mulcc else 2
    unary = ('negate',) if mulcc else ('negate', 'rotate')
    for node in recorded.nodes:
        if alap_levels is not None and node.id not in alap_levels:
            continue
        for arg in node.args:
            if arg >= 0:
                users[arg].append(node.id)
        if node.kind == 'constant':
            continue
        ciphers = [states[arg] for arg in node.args if arg in states]
        if node.kind == 'bootstrap':
            states[node.id] = input_level, 40
            continue
        level, scale = min(item[0] for item in ciphers), 40
        if ladder is not None:
            kind = ('mul_cc' if len(ciphers) == 2 else 'mul_cp') if node.kind == 'mul' else node.kind
            result = ladder.operation(kind, *(x for state in ciphers for x in state))
            if result is None:
                raise ValueError(f'Infeasible ladder operation at recorded node {node.id}')
            level, scale = result[:2]
        elif node.kind == 'mul':
            level -= 2 if len(ciphers) == 1 else multiply_levels
        if node.kind == 'mul' and len(ciphers) == ciphertext_operands:
            product_level = (level if alap_levels is None else alap_levels[node.id]) + drops
            result_scale = scale if alap_levels is None else 40
            product_scale = 2 * result_scale if mulcc else result_scale + 28
            if (mulcc or alap_levels is not None) and product_scale + 1 >= q_bits[product_level]:
                kind = 'ciphertext' if mulcc else 'ALAP plaintext'
                raise ValueError(f'S2C {kind} product lacks Q at node {node.id}')
            products[node.id] = product_level, result_scale
        states[node.id] = level, scale
    leaves = {nid for nid in products if nid not in outputs and nid not in boot_nodes and users[nid]
              and all(recorded.nodes[user].kind == 'add' or recorded.nodes[user].kind in unary for user in users[nid])}
    while True:
        marked = {}
        for node in recorded.nodes:
            if node.id in leaves:
                level, scale = products[node.id]
                marked[node.id] = level, scale, 1
            elif node.kind in unary and node.args[0] in marked:
                marked[node.id] = marked[node.args[0]]
            elif node.kind == 'add' and all(arg in marked for arg in node.args):
                (level, scale, left), (other, rhs_scale, right) = (marked[arg] for arg in node.args)
                level = min(level, other)
                product_scale = 2 * scale if mulcc else scale + 28
                if scale == rhs_scale and product_scale + (left + right - 1).bit_length() + 1 < q_bits[level]:
                    marked[node.id] = level, scale, left + right
        starters = {nid for nid in leaves if all(user in marked for user in users[nid])}
        if starters == leaves:
            break
        leaves = starters

    def base_of(nid):
        while nid in marked and nid not in leaves and recorded.nodes[nid].kind in unary:
            nid = recorded.nodes[nid].args[0]
        return nid

    for nid in reversed(range(len(recorded.nodes))):
        if nid not in marked or nid in leaves or any(user in marked and user not in leaves for user in users[nid]):
            continue
        node = recorded.nodes[nid]
        if (node.kind in unary or
                node.kind == 'add' and base_of(node.args[0]) == base_of(node.args[1])):
            del marked[nid]

    # A component may share a product or contain a materialized intermediate.
    # Count each physical product and each S40 root once before enabling it.
    selected = {}
    visited = set()
    for start in marked:
        if start in visited:
            continue
        pending, component = [start], set()
        while pending:
            nid = pending.pop()
            if nid in component:
                continue
            component.add(nid)
            pending.extend(user for user in users[nid] if user in marked and user not in leaves)
            if nid not in leaves:
                pending.extend(arg for arg in recorded.nodes[nid].args if arg in marked)
        visited.update(component)
        roots = {nid for nid in component if nid in outputs or nid in boot_nodes or not users[nid]
                 or any(user not in component or user in leaves for user in users[nid])}
        if len(component & leaves) > len(roots):
            selected.update((nid, ReductionScale(*marked[nid], nid in roots)) for nid in component)
    deferred = len(selected.keys() & leaves)
    roots = sum(entry.root for entry in selected.values())
    max_terms = max((value.terms for value in selected.values()), default=0)
    return selected, len(products), deferred, roots, max_terms


def plan_s2c_lazy_mulcp_reductions(recorded, boot_nodes, *, input_level, log_q, multiply_levels,
                                  ladder=None, alap_levels=None):
    """Delay Rescale where the reduction saves operations at the original output type."""
    selected, total, deferred, roots, max_terms = _plan_s2c_lazy_reductions(
        recorded, boot_nodes, input_level=input_level, log_q=log_q, multiply_levels=multiply_levels,
        ladder=ladder, alap_levels=alap_levels, ciphertext_operands=1)
    return selected, dict(mulcp_total=total, mulcp_deferred=deferred, lazy_roots=roots,
                          rescales_eliminated=deferred - roots,
                          max_terms=max_terms,
                          rotates_at_deferred_scale=sum(recorded.nodes[nid].kind == 'rotate' for nid in selected))


def plan_s2c_lazy_mulcc_reductions(recorded, boot_nodes, *, input_level, log_q, multiply_levels,
                                  ladder=None, alap_levels=None):
    """Delay ciphertext product reduction through compatible addition trees."""
    selected, total, deferred, roots, max_terms = _plan_s2c_lazy_reductions(
        recorded, boot_nodes, input_level=input_level, log_q=log_q, multiply_levels=multiply_levels,
        ladder=ladder, alap_levels=alap_levels, ciphertext_operands=2)
    return selected, dict(mulcc_total=total, mulcc_deferred=deferred, lazy_mulcc_roots=roots,
                          mulcc_rescales_eliminated=deferred - roots, max_mulcc_terms=max_terms)


class _Emitter:
    def __init__(self, spec, slots, multiply_levels, *, boot_slot_mask=False,
                 boot_slot_mask_per_site=False, mask_sites=(), mask_vector=None, mask_groups=None,
                 scale_mode='waterline', boot_atten_k=None, fused_atten_mask_sites=(),
                 fused_atten_mask_per_site=False, rotation_policy='direct', rns_moduli=None,
                 s2c_lazy_rescale=False, s2c_lazy_rescale_summary=None,
                 boot_atten_factors=None, boot_xavg_p=None, s2c_alap_levels=False,
                 s2c_alap_summary=None, rotation_min_uses=4, s2c_lazy_mulcc='off',
                 s2c_lazy_mulcc_summary=None):
        if boot_slot_mask_per_site and not boot_slot_mask:
            raise ValueError('Per-site Boot masks require Boot slot masking')
        context = spec['context']
        self.s2c = scale_mode in ('s2c_v4', 's2c_q50p25', 's2c_ladder')
        if s2c_lazy_rescale and not self.s2c:
            raise ValueError('S2C lazy rescale requires the S2C scale mode')
        self.s2c_lazy_rescale = s2c_lazy_rescale
        self.s2c_lazy_rescale_summary = s2c_lazy_rescale_summary
        if self.s2c:
            if not rns_moduli or [q.bit_length() for q in rns_moduli] != context['rns_moduli_log2']:
                raise ValueError('S2C emission requires the matching exact Q chain')
            if boot_slot_mask or mask_sites or mask_groups is not None or fused_atten_mask_sites:
                raise ValueError('S2C emission requires scalar Boot attenuation')
        self.moduli = rns_moduli if self.s2c else context['rns_moduli']
        self.log_q = [math.log2(q) for q in self.moduli]
        self.minimum = spec['levels']['lower_bound']
        self.boot, = spec['boot_profiles']
        self.scale = context['default_scale_log2']
        self.scale_model = None
        self.ladder = None
        if scale_mode == 'native':
            self.scale_model = NativeScaleModel(tuple(self.moduli), self.boot['input_level_min'],
                                                self.boot['output_level'], self.scale,
                                                self.boot['output_scale_log2'])
        elif scale_mode == 's2c_ladder':
            if __package__:
                from ..backends.refresh import LadderScaleModel
            else:
                from s2c_ladder import LadderScaleModel
            self.ladder = LadderScaleModel(self.boot['input_level_min'], self.boot['output_level'])
        elif scale_mode != 'waterline' and not self.s2c:
            raise ValueError('Invalid GPU scale mode')
        if s2c_lazy_mulcc not in ('off', 'relin_rescale', 'rescale_only'):
            raise ValueError('Invalid S2C lazy ciphertext multiplication mode')
        if s2c_lazy_mulcc != 'off' and (not self.s2c or self.ladder is not None):
            raise ValueError('S2C lazy ciphertext multiplication requires fixed S40 S2C')
        self.s2c_lazy_mulcc = s2c_lazy_mulcc
        self.s2c_lazy_mulcc_summary = s2c_lazy_mulcc_summary
        if s2c_alap_levels and (not self.s2c or self.ladder is not None):
            raise ValueError('S2C ALAP levels require fixed S40 S2C')
        self.s2c_alap_levels = s2c_alap_levels
        self.s2c_alap_summary = s2c_alap_summary
        self.boot_atten_k = boot_atten_k or {}
        self.boot_atten_factors = boot_atten_factors or {}
        self.boot_xavg_p = boot_xavg_p or {}
        if (self.boot_atten_factors or self.boot_xavg_p) and (not self.s2c or self.ladder is not None):
            raise ValueError('Integer Boot attenuation requires fixed S40 S2C')
        self.fused_atten_mask_sites = frozenset(fused_atten_mask_sites)
        self.fused_atten_mask_per_site = fused_atten_mask_per_site
        self.emitted_fused_sites = set()
        if self.fused_atten_mask_sites and (
                self.scale_model is None or boot_slot_mask or mask_sites or mask_groups is not None
                or mask_vector is not None
                or any(self.boot_atten_k.get(site, 0) < 1 for site in self.fused_atten_mask_sites)):
            raise ValueError('Fused attenuation masks require exclusive native Boot attenuation')
        if fused_atten_mask_per_site and not self.fused_atten_mask_sites:
            raise ValueError('Per-site fused attenuation masks require selected sites')
        if rotation_policy not in ('direct', 'naf_pow2', 'hybrid'):
            raise ValueError('Unknown GPU rotation policy')
        if rotation_policy == 'hybrid' and (type(rotation_min_uses) is not int or rotation_min_uses < 2):
            raise ValueError('Hybrid rotation requires an integer rotation_min_uses of at least two')
        self.rotation_policy = rotation_policy
        self.hybrid_direct_offsets = frozenset()
        self.rotation_offsets = set()
        self.total_rotates = 0
        self.boot_scale_aligned = None
        self.multiply_levels = multiply_levels
        self.slots = slots
        self.lines = []
        self.constants = {}
        self.modswitches = {}
        self.encodings = {}
        self.boot_input_levels = None
        self.unit = ('poseidon_scale_unit', None)
        self.boot_slot_mask = boot_slot_mask
        self.boot_slot_mask_per_site = boot_slot_mask_per_site
        self.mask_sites = frozenset(mask_sites)
        self.boot_masks_by_site = {}
        self.site_mask_map = {}
        self.boot_mask = None

        def balanced_vector(vector):
            mask = np.asarray(vector,dtype=np.float64)
            if (mask.shape != (slots,) or np.count_nonzero(mask == 1) != slots // 2
                    or np.count_nonzero(mask == -1) != slots // 2):
                raise ValueError('The frozen Boot mask must be balanced across all slots')
            return mask

        if mask_groups is not None:
            if boot_slot_mask or self.mask_sites or mask_vector is not None:
                raise ValueError('Mask groups are exclusive with the other Boot mask modes')
            names = [group['group_id'] for group in mask_groups]
            if (not 1<=len(names)<=4 or any(not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_]+',name)
                                          for name in names) or len(set(names))!=len(names)):
                raise ValueError('Expected one to four distinct Boot mask group names')
            for group in mask_groups:
                group_id = group['group_id']
                name = 'poseidon_boot_slot_mask' if group_id=='shared' else f'poseidon_boot_slot_mask_{group_id}'
                members = set(group['sites'])
                if not members or len(members)!=len(group['sites']) or members & self.site_mask_map.keys():
                    raise ValueError('Boot mask groups require distinct nonempty site sets')
                mask = name,balanced_vector(group['mask'])
                self.site_mask_map.update((site,mask) for site in members)
            self.mask_sites = frozenset(self.site_mask_map)
        elif self.mask_sites or mask_vector is not None:
            if boot_slot_mask or not self.mask_sites or mask_vector is None:
                raise ValueError('A frozen Boot mask requires a vector and its selected sites')
            self.boot_mask = 'poseidon_boot_slot_mask', balanced_vector(mask_vector)
        elif boot_slot_mask and not boot_slot_mask_per_site:
            self.boot_mask = 'poseidon_boot_slot_mask', balanced_slot_mask(slots)

    def mask_for_boot(self, identity):
        if self.site_mask_map:
            return self.site_mask_map[identity]
        if not self.boot_slot_mask_per_site:
            return self.boot_mask
        if identity not in self.boot_masks_by_site:
            self.boot_masks_by_site[identity] = (
                f'poseidon_boot_slot_mask_{identity}', balanced_slot_mask(self.slots, identity))
        return self.boot_masks_by_site[identity]

    def validate(self, kind, level, scale):
        if (not self.minimum <= level < len(self.moduli) or not math.isfinite(scale)
                or scale < 0 or scale + 1 >= sum(self.log_q[:level + 1])):
            raise ValueError(f'{kind} needs more Q capacity at level {level}, log2(scale)={scale}')

    def operation(self, kind, args, level, scale, *, components=2, props='', tag=None):
        self.validate(kind, level, scale)
        if self.s2c and not float(scale).is_integer():
            raise ValueError('S2C emission requires integer log2 scales')
        nominal = None
        if self.scale_model is not None:
            # MLIR verifies nominal integer metadata separately from the
            # actual scale used for native Q arithmetic and runtime encoding.
            if kind in ('mulcc', 'mulcp'):
                nominal = args[0].type_scale + args[1].type_scale
            elif kind in ('relinearize', 'modswitchc'):
                nominal = args[0].type_scale
        value = _Value(f'%c{len(self.lines)}', level, scale, components, nominal)
        inputs = ', '.join(arg.name for arg in args)
        types = ', '.join(arg.type for arg in args)
        loc = f'loc("{tag}":1:0)' if tag else 'loc(unknown)'
        attrs = '' if self.s2c else f' {{runtime.scale_log2 = {scale:.17E} : f64}}'
        self.lines.append(f'    {value.name} = "ckks.{kind}"({inputs}){props}{attrs}'
                          f' : ({types}) -> {value.type} {loc}\n')
        return value

    def encode(self, name, data, level, scale):
        key = name, level, scale
        if key not in self.encodings:
            index = self.constants.setdefault(name, (len(self.constants), data))[0]
            self.encodings[key] = self.operation(
                'encode', (), level, scale, components=1, props=f' <{{payload = #p{index}}}>')
        return self.encodings[key]

    def switch(self, value, level):
        if value.level == level:
            return value
        if level > value.level:
            raise ValueError(f'Modulus switch cannot raise level {value.level} to {level}')
        key = value, level
        if key not in self.modswitches:
            drop = value.level - level
            self.modswitches[key] = self.operation(
                'modswitchc', (value,), level, value.scale, components=value.components,
                props=f' <{{downFactor = {drop} : i64}}>')
        return self.modswitches[key]

    def pin(self, value, physical):
        level, scale, components = physical
        if (value.scale, value.components) != (scale, components):
            raise ValueError('GPU search changed a boundary scale or component count')
        return self.switch(value, level)

    def dropped_scale(self, value, drops, tag):
        if drops < 1 or value.level - drops < self.minimum:
            raise ValueError(f'Native rescale lacks {drops} Q at level {value.level} ({tag})')
        return sum(self.log_q[value.level - drops + 1:value.level + 1])

    def align(self, value, level):
        if value.scale != self.scale:
            value = self.multiply_plain(value, self.unit, self.scale, 1)
        return self.switch(value, level)

    def multiply_plain(self, value, constant, scale, drops, *, tag=None, defer=False):
        # Choose the encoding scale from the dropped primes. The payload
        # remains the original constant, even for the full-slot unit.
        modulus_drop = self.dropped_scale(value, drops, tag)
        plain_scale = scale + modulus_drop - value.scale
        plain = self.encode(*constant, value.level, plain_scale)
        if constant[1] is None:
            if self.scale_model is not None and not self.scale_model.unit_ok(plain_scale):
                raise ValueError(f'Invalid native unit encoding at log2(scale)={plain_scale}')
            factor = 2.0**plain_scale
            if abs(round(factor) / factor - 1.0) > 1e-8:
                raise ValueError(f'Encoded unit loses precision at level {value.level}, log2(scale)={plain_scale}')
        product = self.operation('mulcp', (value, plain), value.level,
                                 value.scale + plain_scale, tag=tag)
        if defer:
            return product
        return self.operation('rescalec', (product,), value.level - drops, scale)

    def lower_reduction(self, node, args, tag, plan):
        first, second = args
        if node.kind == 'mul':
            return self.multiply_plain(self.switch(first, plan.level), second,
                                       plan.result_scale, 1, tag=tag, defer=True)
        scale = plan.result_scale + self.dropped_scale(first, 1, tag)
        if first.physical != second.physical or abs(first.scale - scale) > 1e-12:
            raise ValueError('Regional reduction operands do not share their planned physical scale')
        self.validate('regional reduction with carry', first.level, scale + (plan.terms - 1).bit_length())
        total = self.operation('addcc', args, plan.level, scale, tag=tag)
        if plan.root:
            return self.operation('rescalec', (total,), plan.level - 1, plan.result_scale, tag=tag)
        return total

    def _emit_pow2_doubling(self, value, k, identity):
        for _ in range(k):
            value = self.operation('addcc', (value, value), value.level, value.scale,
                                   tag=f'poseidon_agent_gain_pre_{identity}')
        return value

    def _emit_post_boot_inv_pow2(self, value, k, prime_q, out_level, identity):
        scale = prime_q - prime_q % (1 << k)
        inverse = math.ldexp(1.0, -k)
        integer = round(inverse * scale)
        if integer * (1 << k) != scale or abs(integer / scale - inverse) > 1e-12 * (1 + inverse):
            raise ValueError('Inverse gain is not exactly encodable')
        log_scale = math.log2(scale)
        encoded = self.encode(f'poseidon_inverse_gain_{k}', np.full(self.slots, inverse), value.level,
                              log_scale)
        product = self.operation('mulcp', (value, encoded), value.level, value.scale + log_scale,
                                 tag=f'poseidon_agent_gain_post_{identity}')
        return self.operation('rescalec', (product,), out_level, product.scale - math.log2(prime_q),
                              tag=f'poseidon_agent_gain_restore_{identity}')

    def _emit_pre_boot_scale_align(self, value, scale, identity):
        plaintext_scale = scale - value.scale
        if plaintext_scale < 0 or not float(plaintext_scale).is_integer():
            raise ValueError('Boot input unit requires an exact integer power-of-two encoding scale')
        unit = self.encode(*self.unit, value.level, plaintext_scale)
        return self.operation('mulcp', (value, unit), value.level, scale,
                              tag=f'poseidon_agent_scale_pre_{identity}')

    def _emit_pre_boot_atten(self, value, k, target_scale, drops, identity, *, fused_mask=None):
        scale = target_scale + self.scale_model.dropped_scale(value.level, drops) - value.scale
        if not self.scale_model.unit_ok(scale, atten_k=k):
            raise ValueError(f'Invalid native attenuation encoding at Boot {identity}')
        inverse = math.ldexp(1.0, -k)
        if fused_mask is None:
            constant = f'poseidon_atten_inv_{k}', np.full(self.slots, inverse, dtype=np.float64)
            tag = f'poseidon_agent_atten_pre_{identity}' if identity is not None else None
        else:
            suffix = f'_{identity}' if self.fused_atten_mask_per_site else ''
            constant = f'poseidon_atten_mask_inv_{k}{suffix}', fused_mask[1] * inverse
            tag = f'poseidon_agent_atten_mask_pre_{identity}'
        return self.multiply_plain(value, constant, target_scale, drops, tag=tag)

    def _emit_post_boot_atten(self, value, k, identity):
        tag = f'poseidon_agent_atten_post_{identity}' if identity is not None else None
        for _ in range(k):
            value = self.operation('addcc', (value, value), value.level, value.scale, tag=tag)
        return value

    def _s2c_rescale(self, value, drops, scale=None):
        target = value.level - drops
        scale = self.scale if scale is None else scale
        if target < self.boot['input_level_min']:
            raise ValueError(f'S2C rescale would drop below the minimum level: L{value.level} - {drops}')
        actual, _, _ = make_rescale_normalization(self.moduli[:value.level + 1],
                                                   math.ldexp(1.0, value.type_scale), drops,
                                                   math.ldexp(1.0, scale))
        if self.ladder is not None and actual != drops:
            raise ValueError('S2C ladder Rescale differs from its planned Q drop')
        return self.operation('rescalec', (value,), target, scale)

    def _s2c_mul_cp(self, value, constant, tag):
        return self._s2c_rescale(self._s2c_product(value, constant, tag), 2, value.scale)

    def _s2c_product(self, value, constant, tag):
        plain = self.encode(*constant, value.level, 28)
        return self.operation('mulcp', (value, plain), value.level, value.scale + 28, tag=tag)

    def s2c_lazy_reduction(self, node, args, tag, plan):
        first = args[0]
        if node.kind == 'mul':
            if not isinstance(first, _Value):
                args = args[::-1]
            if self.s2c_alap_levels:
                args = self.switch(args[0], plan.level), args[1]
            return self._s2c_product(*args, tag)
        scale = plan.result_scale + 28
        if any(value.level < plan.level or value.scale != scale for value in args):
            raise ValueError('S2C lazy reduction lost its planned level or scale')
        args = tuple(self.switch(value, plan.level) for value in args)
        self.validate('S2C lazy reduction with carry', plan.level, scale + (plan.terms - 1).bit_length())
        if node.kind == 'rotate':
            return self._rotate(args[0], node, tag)
        return self.operation('addcc' if node.kind == 'add' else 'negatec', args, plan.level, scale, tag=tag)

    def s2c_lazy_mulcc_reduction(self, node, args, tag, plan, mode):
        scale = 2 * plan.result_scale
        if node.kind == 'mul':
            args = tuple(self.switch(value, plan.level) for value in args)
            product = self.operation('mulcc', args, plan.level, scale, components=3, tag=tag)
            if mode == 'rescale_only':
                return self.operation('relinearize', (product,), plan.level, scale)
            return product
        components = 3 if mode == 'relin_rescale' else 2
        if any(value.level < plan.level or value.scale != scale or value.components != components for value in args):
            raise ValueError('S2C lazy ciphertext reduction lost its planned level, scale or components')
        args = tuple(self.switch(value, plan.level) for value in args)
        self.validate('S2C lazy ciphertext reduction with carry', plan.level, scale + (plan.terms - 1).bit_length())
        kind = 'addcc' if node.kind == 'add' else 'negatec'
        return self.operation(kind, args, plan.level, scale, components=components, tag=tag)

    def _emit_post_boot_atten_factor(self, value, factor, xavg_p, identity):
        if (type(factor) is not int or not 1 <= factor <= (1 << 28)
                or type(xavg_p) is not int or xavg_p < 1 or xavg_p & (xavg_p - 1)
                or self.slots % xavg_p or factor % xavg_p):
            raise ValueError(f'Invalid integer attenuation at Boot {identity}')
        if factor == 1:
            return value
        tag = f'poseidon_agent_atten_post_{identity}'
        step = self.slots // xavg_p
        for _ in range(xavg_p.bit_length() - 1):
            shifted = self._emit_rotate_steps(value, step, tag)
            value = self.operation('addcc', (value, shifted), value.level, value.scale, tag=tag)
            step *= 2
        base = acc = value
        for bit in bin(factor // xavg_p)[3:]:
            acc = self.operation('addcc', (acc, acc), acc.level, acc.scale, tag=tag)
            if bit == '1':
                acc = self.operation('addcc', (acc, base), acc.level, acc.scale, tag=tag)
        return acc

    def _s2c_boot(self, node_id, source, tag):
        match = re.search(r'poseidon_agent_boot_(\d+)', tag or '')
        if match is None:
            raise ValueError('S2C Boot requires an Agent identity')
        identity = int(match[1])
        k = self.boot_atten_k.get(identity, 0)
        if type(k) is not int or not 0 <= k <= 28:
            raise ValueError(f'Invalid S2C attenuation at Boot {identity}')
        integer = identity in self.boot_atten_factors or identity in self.boot_xavg_p
        if integer:
            factor = self.boot_atten_factors.get(identity, 1 << k)
            xavg_p = self.boot_xavg_p.get(identity, 1)
            if type(factor) is not int or not 1 <= factor <= (1 << 28):
                raise ValueError(f'Invalid integer attenuation at Boot {identity}')
            if factor > 1:
                scalar = f'poseidon_atten_inv_m{factor}', np.full(self.slots, 1.0 / factor, dtype=np.float64)
                if self.s2c_alap_levels:
                    source = self.switch(source, self.boot['input_level_min'] + 2)
                source = self._s2c_mul_cp(source, scalar, f'poseidon_agent_atten_pre_{identity}')
        elif self.ladder is not None:
            alignment = self.ladder.plan_boot_align(source.level, source.scale, atten_k=k)
            if alignment is None:
                raise ValueError(f'Unalignable S2C ladder Boot {identity}')
            _, target, drops, pt_scale = alignment
            if drops:
                scalar = (f'poseidon_atten_inv_{k}', np.full(self.slots, math.ldexp(1.0, -k))) if k else self.unit
                mark = 'atten_pre' if k else 'scale_pre'
                source = self._s2c_align(source, scalar, pt_scale, drops, target,
                                         f'poseidon_agent_{mark}_{identity}')
                if not k and self.boot_scale_aligned is not None:
                    self.boot_scale_aligned[node_id] = drops
        elif k:
            scalar = f'poseidon_atten_inv_{k}', np.full(self.slots, math.ldexp(1.0, -k))
            if self.s2c_alap_levels:
                source = self.switch(source, self.boot['input_level_min'] + 2)
            source = self._s2c_mul_cp(source, scalar, f'poseidon_agent_atten_pre_{identity}')
        source = self.switch(source, self.boot['input_level_min'])
        if self.boot_input_levels is not None:
            self.boot_input_levels[node_id] = source.level
        value = self.operation('bootstrapc', (source,), self.boot['output_level'], self.scale, tag=tag)
        if integer:
            return self._emit_post_boot_atten_factor(value, factor, xavg_p, identity)
        return self._emit_post_boot_atten(value, k, identity)

    def _s2c_align(self, value, scalar, pt_scale, drops, target, tag=None):
        plain = self.encode(*scalar, value.level, pt_scale)
        result = self.operation('mulcp', (value, plain), value.level, value.scale + pt_scale, tag=tag)
        return self._s2c_rescale(result, drops, target) if drops else result

    def _rotate(self, value, node, tag):
        shift, = node.attrs['offset']
        return self._emit_rotate_steps(value, shift, tag)

    def _emit_rotate_steps(self, value, shift, tag):
        norm = shift % self.slots
        steps = ((norm,) if self.rotation_policy == 'direct' or norm in self.hybrid_direct_offsets
                 else decompose_rotation_naf(norm, self.slots))
        self.rotation_offsets.update(steps)
        self.total_rotates += len(steps)
        for index, step in enumerate(steps):
            props = f' <{{offset = array<i64: {step}>}}>'
            value = self.operation('rotatec', (value,), value.level, value.scale, props=props,
                                   tag=tag if index == len(steps) - 1 else None)
        return value

    def _s2c_binary(self, kind, first, second, tag, *, target_level=None):
        if not isinstance(second, _Value):
            if target_level is not None:
                first = self.switch(first, target_level + (2 if kind == 'mul' else 0))
            if kind == 'mul':
                return self._s2c_mul_cp(first, second, tag)
            plain = self.encode(*second, first.level, first.scale)
            return self.operation('addcp', (first, plain), first.level, first.scale, tag=tag)
        level = (min(first.level, second.level) if target_level is None
                 else target_level + (self.multiply_levels if kind == 'mul' else 0))
        args = self.switch(first, level), self.switch(second, level)
        result, drops = self.scale, 3
        if self.ladder is not None:
            state = self.ladder.operation('mul_cc' if kind == 'mul' else kind,
                                          level, first.scale, level, second.scale)
            if state is None:
                raise ValueError(f'Infeasible S2C ladder operation at {tag}')
            end, result, _ = state
            drops = level - end
        if kind == 'add':
            args = tuple(self._s2c_align(value, self.unit, result - value.scale, 0, result)
                         if value.scale < result else value for value in args)
            return self.operation('addcc', args, level, result, tag=tag)
        product_scale = first.scale + second.scale
        product = self.operation('mulcc', args, level, product_scale, components=3, tag=tag)
        relin = self.operation('relinearize', (product,), level, product_scale)
        return self._s2c_rescale(relin, drops, result)

    def _native_align(self, value, target, drops, *, tag=None):
        return self.multiply_plain(value, self.unit, target, drops, tag=tag) if drops else value

    def _native_binary(self, kind, first, second, tag):
        model = self.scale_model
        if not isinstance(second, _Value):
            if kind == 'mul':
                plan = model.plan_mul_cp(first.level, first.scale)
                if plan is None:
                    raise ValueError(f'Native plaintext multiplication is infeasible at {tag}')
                return self.multiply_plain(first, second, plan[1], plan[2], tag=tag)
            plain = self.encode(*second, first.level, first.scale)
            return self.operation('addcp', (first, plain), first.level, first.scale, tag=tag)
        if kind == 'add':
            plan = model.plan_add_cc(first.level, first.scale, second.level, second.scale)
            if plan is None:
                raise ValueError(f'Native ciphertext addition is infeasible at {tag}')
            level, scale, d1, d2 = plan
            left = self.switch(self._native_align(first, scale, d1), level)
            right = self.switch(self._native_align(second, scale, d2), level)
            return self.operation('addcc', (left, right), level, scale, tag=tag)
        plan = model.plan_mul_cc(first.level, first.scale, second.level, second.scale)
        if plan is None:
            raise ValueError(f'Native ciphertext multiplication is infeasible at {tag}')
        mode, out_level, scale, drops, side, target, lift = plan
        level = min(first.level, second.level)
        if side == 0:
            first = self._native_align(first, target, lift)
        if side == 1:
            second = self._native_align(second, target, lift)
        first, second = self.switch(first, level), self.switch(second, level)
        product_scale = first.scale + second.scale
        product = self.operation('mulcc', (first, second), level, product_scale, components=3,
                                 tag=None if mode == 'unit' else tag)
        relin = self.operation('relinearize', (product,), level, product_scale)
        if mode == 'unit':
            return self.multiply_plain(relin, self.unit, scale, drops, tag=tag)
        return self.operation('rescalec', (relin,), out_level, scale)

    def lower(self, node, args, tag, *, decision=None, boot_input=None, reduction=None,
              boot_gain_plan=None, boot_input_scale_plan=None, target_level=None):
        if reduction is not None:
            return self.lower_reduction(node, args, tag, reduction)
        first = args[0]
        if node.kind == 'bootstrap':
            if self.s2c:
                return self._s2c_boot(node.id, first, tag)
            match = re.search(r'poseidon_agent_boot_(\d+)', tag or '')
            identity = int(match[1]) if match is not None else None
            k = self.boot_atten_k.get(identity, 0)
            fused_mask = None
            if identity in self.fused_atten_mask_sites:
                if boot_input is not None or boot_gain_plan is not None or boot_input_scale_plan is not None:
                    raise ValueError('Fused attenuation masks require native Boot alignment')
                site = identity if self.fused_atten_mask_per_site else None
                name = 'poseidon_fused_atten_mask' if site is None else f'poseidon_fused_atten_mask_{site}'
                fused_mask = name, balanced_slot_mask(self.slots, site)
                self.emitted_fused_sites.add(identity)
            if k and (boot_gain_plan is not None or boot_input_scale_plan is not None
                      or self.boot_slot_mask or identity in self.mask_sites):
                raise ValueError(f'Native attenuation conflicts with another Boot wrapper at {identity}')
            if boot_input is not None:
                first = self.pin(first, boot_input)
            mask = None
            if self.boot_slot_mask or self.mask_sites:
                agent_node = re.search(r'poseidon_agent_boot_(\d+)', tag or '')
                if agent_node is None:
                    raise ValueError('A masked Boot requires an Agent identity')
                identity = int(agent_node[1])
                if self.boot_slot_mask or identity in self.mask_sites:
                    mask = self.mask_for_boot(identity)
                    first = self.multiply_plain(first, mask, first.scale, 1,
                                                tag=f'poseidon_agent_mask_pre_{identity}')
            gain = 0
            if boot_gain_plan is not None or boot_input_scale_plan is not None:
                identity = int(re.search(r'poseidon_agent_boot_(\d+)', tag or '')[1])
                if boot_gain_plan is not None:
                    gain = boot_gain_plan.site_k.get(identity, 0)
                    first = self._emit_pow2_doubling(first, gain, identity)
                if boot_input_scale_plan is not None and identity in boot_input_scale_plan.site_overrides:
                    physical = boot_input_scale_plan.site_overrides[identity]
                    first = self.switch(first, physical['input_level'])
                    first = self._emit_pre_boot_scale_align(first, physical['input_scale_log2'], identity)
            if (self.scale_model is not None and boot_input is None
                    and boot_input_scale_plan is None):
                alignment = self.scale_model.plan_boot_align(first.level, first.scale, atten_k=k)
                if alignment is None:
                    raise ValueError(f'Unalignable native Boot {identity}')
                _, target, drops, _ = alignment
                if k:
                    first = self._emit_pre_boot_atten(first, k, target, drops, identity, fused_mask=fused_mask)
                elif drops:
                    align_tag = f'poseidon_agent_scale_pre_{identity}' if identity is not None else None
                    first = self._native_align(first, target, drops, tag=align_tag)
                    if self.boot_scale_aligned is not None:
                        self.boot_scale_aligned[node.id] = drops
            if not self.boot['input_level_min'] <= first.level <= self.boot['input_level_max']:
                raise ValueError(f'Agent Boot input needs level {first.level} at {tag}')
            if self.boot_input_levels is not None:
                self.boot_input_levels[node.id] = first.level
            value = self.operation('bootstrapc', (first,), self.boot['output_level'],
                                   self.boot['output_scale_log2'], tag=tag)
            if k:
                value = self._emit_post_boot_atten(value, k, identity)
            post_mask = fused_mask if fused_mask is not None else mask
            if post_mask is not None:
                value = self.multiply_plain(value, post_mask, value.scale, 1,
                                            tag=f'{tag}+poseidon_agent_mask_post_{identity}')
            if gain:
                value = self._emit_post_boot_inv_pow2(value, gain, self.moduli[value.level],
                                                     value.level - 1, identity)
            return value
        if node.kind == 'rotate':
            if target_level is not None:
                first = self.switch(first, target_level)
            return self._rotate(first, node, tag)
        if node.kind == 'negate':
            if target_level is not None:
                first = self.switch(first, target_level)
                args = (first,)
            return self.operation('negatec', args, first.level, first.scale, tag=tag)
        if node.kind not in ('add', 'mul'):
            raise ValueError(f'Unsupported recorded GPU operation {node.kind}')
        second = args[1]
        if not isinstance(first, _Value) and isinstance(second, _Value):
            first, second = second, first
        if self.s2c:
            return self._s2c_binary(node.kind, first, second, tag, target_level=target_level)
        if self.scale_model is not None and decision is None:
            return self._native_binary(node.kind, first, second, tag)
        if not isinstance(second, _Value):
            if node.kind == 'mul':
                return self.multiply_plain(first, second, self.scale, 1, tag=tag,
                                           defer=decision == ('defer', 1))
            plain = self.encode(*second, first.level, first.scale)
            return self.operation('addcp', (first, plain), first.level, first.scale, tag=tag)
        if node.kind == 'add' and decision == ('join', 1):
            dropped = self.dropped_scale(first, 1, tag)
            if (first.physical != second.physical
                    or abs(first.scale - (self.scale + dropped)) > 1e-12):
                raise ValueError('Deferred products do not share the native join scale')
            self.validate('deferred join with carry', first.level, first.scale + 1)
            total = self.operation('addcc', args, first.level, first.scale, tag=tag)
            return self.operation('rescalec', (total,), first.level - 1, self.scale)
        level = min(first.level, second.level)
        if node.kind == 'add' and first.scale != second.scale:
            # A Boot branch can normalize at its higher producer level
            # before the eventual level alignment.
            level = min(value.level - (value.scale != self.scale) for value in args)
            first, second = (self.align(value, level) for value in args)
        else:
            first, second = (self.switch(value, level) for value in args)
        if node.kind == 'add':
            return self.operation('addcc', (first, second), level, first.scale, tag=tag)
        product_scale = first.scale + second.scale
        native_drops = decision[1] if decision and decision[0] == 'native' else None
        product = self.operation('mulcc', (first, second), level, product_scale, components=3,
                                 tag=tag if native_drops is not None else None)
        relin = self.operation('relinearize', (product,), level, product_scale)
        if native_drops is not None:
            scale = product_scale - self.dropped_scale(relin, native_drops, tag)
            if not self.scale <= scale <= self.boot['output_scale_log2'] + 10:
                raise ValueError('Native multiplication rescale is outside the search scale range')
            return self.operation('rescalec', (relin,), level - native_drops, scale)
        # Use the levels reserved by the Agent to encode the unit at a high
        # scale even when both ciphertexts have just been bootstrapped.
        drops = decision[1] if decision is not None else self.multiply_levels
        return self.multiply_plain(relin, self.unit, self.scale, drops, tag=tag)


def lower_to_emitter(recorded, spec, *, locations, multiply_levels, boot_slot_mask=False,
                     boot_slot_mask_per_site=False, physical_search=None, regional_reductions=None,
                     checkpoint=None, boot_gain_plan=None, boot_input_scale_plan=None, mask_sites=(),
                     mask_vector=None, mask_groups=None, boot_input_levels=None, scale_mode='waterline',
                     boot_atten_k=None, boot_scale_aligned=None, fused_atten_mask_sites=(),
                     fused_atten_mask_per_site=False, rotation_policy='direct', rotation_summary=None,
                     rns_moduli=None, s2c_lazy_rescale=False, s2c_lazy_rescale_summary=None,
                     boot_atten_factors=None, boot_xavg_p=None, s2c_alap_levels=False,
                     s2c_alap_summary=None, rotation_min_uses=4, s2c_lazy_mulcc='off',
                     s2c_lazy_mulcc_summary=None):
    if scale_mode in ('s2c_v4', 's2c_q50p25', 's2c_ladder') and (
            physical_search or regional_reductions or boot_gain_plan or boot_input_scale_plan):
        raise ValueError('S2C emission uses the frozen integer scale contract')
    emitter = _Emitter(spec, recorded.slots, multiply_levels, boot_slot_mask=boot_slot_mask,
                       boot_slot_mask_per_site=boot_slot_mask_per_site, mask_sites=mask_sites,
                       mask_vector=mask_vector,mask_groups=mask_groups,
                       scale_mode=scale_mode, boot_atten_k=boot_atten_k,
                       fused_atten_mask_sites=fused_atten_mask_sites,
                       fused_atten_mask_per_site=fused_atten_mask_per_site, rotation_policy=rotation_policy,
                       rns_moduli=rns_moduli, s2c_lazy_rescale=s2c_lazy_rescale,
                       s2c_lazy_rescale_summary=s2c_lazy_rescale_summary,
                       boot_atten_factors=boot_atten_factors, boot_xavg_p=boot_xavg_p,
                       s2c_alap_levels=s2c_alap_levels, s2c_alap_summary=s2c_alap_summary,
                       rotation_min_uses=rotation_min_uses, s2c_lazy_mulcc=s2c_lazy_mulcc,
                       s2c_lazy_mulcc_summary=s2c_lazy_mulcc_summary)
    emitter.boot_input_levels = boot_input_levels
    emitter.boot_scale_aligned = boot_scale_aligned
    inputs = [_Value(f'%arg{i}', emitter.boot['output_level'], emitter.scale, 2)
              for i in range(len(recorded._inputs))]
    values = {-i-1: value for i, value in enumerate(inputs)}
    decisions = physical_search.decisions if physical_search else {}
    boot_inputs = physical_search.boot_inputs if physical_search else {}
    regional_reductions = regional_reductions or {}
    if rotation_policy == 'hybrid':
        raw_counts = Counter(node.attrs['offset'][0] % recorded.slots
                             for node in recorded.nodes if node.kind == 'rotate')
        for period in emitter.boot_xavg_p.values():
            if period >= 1:
                raw_counts.update((recorded.slots // period) << bit for bit in range(period.bit_length() - 1))
        emitter.hybrid_direct_offsets = frozenset(shift for shift, count in raw_counts.items()
                                                  if count >= rotation_min_uses)
    alap_levels = None
    if s2c_alap_levels:
        alap_levels, alap_summary = plan_s2c_alap_levels(
            recorded, input_level=emitter.boot['output_level'], minimum_level=emitter.boot['input_level_min'],
            log_q=emitter.log_q, multiply_levels=multiply_levels, locations=locations,
            boot_atten_k=boot_atten_k, boot_atten_factors=boot_atten_factors)
    lazy, lazy_cc, pending = {}, {}, {}
    if emitter.s2c_lazy_rescale or emitter.s2c_lazy_mulcc != 'off':
        sources = {node.args[0] for node in recorded.nodes if node.kind == 'bootstrap'}
    if emitter.s2c_lazy_rescale:
        lazy, summary = plan_s2c_lazy_mulcp_reductions(
            recorded, sources, input_level=emitter.boot['output_level'], log_q=emitter.log_q,
            multiply_levels=multiply_levels, ladder=emitter.ladder, alap_levels=alap_levels)
        if emitter.s2c_lazy_rescale_summary is not None:
            emitter.s2c_lazy_rescale_summary.update(summary)
    if emitter.s2c_lazy_mulcc != 'off':
        lazy_cc, summary = plan_s2c_lazy_mulcc_reductions(
            recorded, sources, input_level=emitter.boot['output_level'], log_q=emitter.log_q,
            multiply_levels=multiply_levels, ladder=emitter.ladder, alap_levels=alap_levels)
        if emitter.s2c_lazy_mulcc_summary is not None:
            emitter.s2c_lazy_mulcc_summary.update(summary)
    for node in recorded.nodes:
        if checkpoint is not None:
            checkpoint()
        if node.kind == 'constant':
            values[node.id] = node.const_key, node.data
        elif node.id in lazy:
            reduction = lazy[node.id]
            args = ([values[arg] for arg in node.args] if node.kind == 'mul' else
                    [pending[arg] for arg in node.args])
            result = pending[node.id] = emitter.s2c_lazy_reduction(node, args, locations.get(node.id), reduction)
            if reduction.root:
                values[node.id] = emitter._s2c_rescale(result, 2, reduction.result_scale)
        elif node.id in lazy_cc:
            reduction = lazy_cc[node.id]
            operands = values if node.kind == 'mul' else pending
            args = [operands[arg] for arg in node.args]
            result = pending[node.id] = emitter.s2c_lazy_mulcc_reduction(
                node, args, locations.get(node.id), reduction, emitter.s2c_lazy_mulcc)
            if reduction.root:
                if emitter.s2c_lazy_mulcc == 'relin_rescale':
                    result = emitter.operation('relinearize', (result,), result.level, result.scale)
                values[node.id] = emitter._s2c_rescale(result, multiply_levels, reduction.result_scale)
        else:
            args = [values[index] for index in node.args]
            values[node.id] = emitter.lower(node, args, locations.get(node.id),
                                            decision=decisions.get(node.id),
                                            boot_input=boot_inputs.get(node.id),
                                            reduction=regional_reductions.get(node.id),
                                            boot_gain_plan=boot_gain_plan,
                                            boot_input_scale_plan=boot_input_scale_plan,
                                            target_level=alap_levels.get(node.id) if alap_levels is not None else None)
    if emitter.emitted_fused_sites != emitter.fused_atten_mask_sites:
        raise ValueError('Fused attenuation mask contains an unknown Agent Boot')
    if rotation_summary is not None:
        rotation_summary.update(rotation_policy=rotation_policy, distinct_offsets=len(emitter.rotation_offsets),
                                total_rotates=emitter.total_rotates, offsets=sorted(emitter.rotation_offsets))
        if rotation_policy == 'hybrid':
            rotation_summary.update(rotation_min_uses=rotation_min_uses,
                                    hybrid_direct_count=len(emitter.hybrid_direct_offsets))
    if s2c_alap_levels and emitter.s2c_alap_summary is not None:
        emitter.s2c_alap_summary.update(alap_summary, emitted_encodes=len(emitter.encodings),
                                        emitted_constants=len(emitter.constants),
                                        emitted_modswitches=len(emitter.modswitches))
    outputs = [values[value.nid] for value in recorded._outputs]
    if physical_search:
        outputs = [emitter.pin(value, physical_search.outputs[item.nid])
                   for item, value in zip(recorded._outputs, outputs)]
    elif emitter.ladder is not None:
        aligned = []
        for value in outputs:
            state = emitter.ladder.plan_output_align(value.level, value.scale)
            if state is None:
                raise ValueError('Unalignable S2C ladder output')
            _, scale, drops = state
            aligned.append(emitter._s2c_align(value, emitter.unit, 20, drops, scale) if drops else value)
        outputs = aligned
    elif emitter.scale_model is not None:
        aligned = []
        for value in outputs:
            plan = emitter.scale_model.plan_output_align(value.level, value.scale)
            if plan is None:
                raise ValueError('Unalignable native GPU output')
            aligned.append(emitter._native_align(value, plan[1], plan[2]))
        outputs = aligned
    return emitter, inputs, outputs


def emit(recorded, path, spec, *, name, locations, multiply_levels, boot_slot_mask=False,
         boot_slot_mask_per_site=False, physical_search=None, regional_reductions=None, checkpoint=None,
         boot_gain_plan=None, boot_input_scale_plan=None, mask_sites=(), mask_vector=None, mask_groups=None,
         boot_input_levels=None, scale_mode='waterline', boot_atten_k=None, boot_scale_aligned=None,
         fused_atten_mask_sites=(), fused_atten_mask_per_site=False, rotation_policy='direct',
         rotation_summary=None, rns_moduli=None, s2c_lazy_rescale=False, s2c_lazy_rescale_summary=None,
         boot_atten_factors=None, boot_xavg_p=None, s2c_alap_levels=False,
         s2c_alap_summary=None, rotation_min_uses=4, s2c_lazy_mulcc='off', s2c_lazy_mulcc_summary=None):
    emitter, inputs, outputs = lower_to_emitter(
        recorded, spec, locations=locations, multiply_levels=multiply_levels, boot_slot_mask=boot_slot_mask,
        boot_slot_mask_per_site=boot_slot_mask_per_site, physical_search=physical_search,
        regional_reductions=regional_reductions, checkpoint=checkpoint, boot_gain_plan=boot_gain_plan,
        boot_input_scale_plan=boot_input_scale_plan, mask_sites=mask_sites, mask_vector=mask_vector,
        mask_groups=mask_groups, boot_input_levels=boot_input_levels, scale_mode=scale_mode,
        boot_atten_k=boot_atten_k, boot_scale_aligned=boot_scale_aligned, fused_atten_mask_sites=fused_atten_mask_sites,
        fused_atten_mask_per_site=fused_atten_mask_per_site, rotation_policy=rotation_policy,
        rotation_summary=rotation_summary, rns_moduli=rns_moduli, s2c_lazy_rescale=s2c_lazy_rescale,
        s2c_lazy_rescale_summary=s2c_lazy_rescale_summary, boot_atten_factors=boot_atten_factors,
        boot_xavg_p=boot_xavg_p, s2c_alap_levels=s2c_alap_levels, s2c_alap_summary=s2c_alap_summary,
        rotation_min_uses=rotation_min_uses, s2c_lazy_mulcc=s2c_lazy_mulcc,
        s2c_lazy_mulcc_summary=s2c_lazy_mulcc_summary)
    result_types = ', '.join(value.type for value in outputs)
    arguments = ', '.join(f'{value.name}: {value.type}' for value in inputs)
    moduli = ', '.join(map(str, emitter.moduli))
    with gzip.open(path, 'xt', compresslevel=3) as stream:
        for index, data in emitter.constants.values():
            if checkpoint is not None:
                checkpoint()
            if data is None:
                payload = 'dense<1.0>'
            else:
                vector = np.asarray(data, dtype='<f8').reshape(-1)
                if len(vector) != recorded.slots:
                    raise ValueError('Invalid recorded GPU plaintext size')
                payload = f'dense<"0x{vector.tobytes().hex().upper()}">'
            stream.write(f'#p{index} = {payload} : tensor<{recorded.slots}xf64>\n')
        function_attrs = '' if emitter.s2c else f' attributes {{ckks.rns_moduli = array<i64: {moduli}>}}'
        stream.write(f'module {{\n  func.func @_hecate_{name}({arguments}) -> ({result_types})'
                     f'{function_attrs} {{\n')
        stream.writelines(emitter.lines)
        stream.write('    return ' + ', '.join(value.name for value in outputs) + ' : '
                     + result_types + '\n  }\n}\n')
    if checkpoint is not None:
        checkpoint()
    return path


_ENCODE_PAYLOAD = re.compile(r'payload = #p(\d+)')


def capture_s2c_template(recorded, spec, *, name, locations, multiply_levels, scale_mode='s2c_q50p25',
                         rns_moduli=None, boot_atten_k=None, boot_atten_factors=None, boot_xavg_p=None,
                         rotation_policy='direct', rotation_min_uses=4, s2c_lazy_rescale=True,
                         s2c_alap_levels=True, boot_input_levels=None, boot_scale_aligned=None,
                         rotation_summary=None, s2c_lazy_rescale_summary=None, s2c_alap_summary=None,
                         s2c_lazy_mulcc='off', s2c_lazy_mulcc_summary=None) -> dict:
    """Capture ordered raw plaintexts and the S2C instruction structure in memory."""
    emitter, inputs, outputs = lower_to_emitter(
        recorded, spec, locations=locations, multiply_levels=multiply_levels, scale_mode=scale_mode,
        rns_moduli=rns_moduli, boot_atten_k=boot_atten_k, boot_atten_factors=boot_atten_factors,
        boot_xavg_p=boot_xavg_p, rotation_policy=rotation_policy, rotation_min_uses=rotation_min_uses,
        s2c_lazy_rescale=s2c_lazy_rescale, s2c_alap_levels=s2c_alap_levels, boot_input_levels=boot_input_levels,
        boot_scale_aligned=boot_scale_aligned, rotation_summary=rotation_summary,
        s2c_lazy_rescale_summary=s2c_lazy_rescale_summary, s2c_alap_summary=s2c_alap_summary,
        s2c_lazy_mulcc=s2c_lazy_mulcc, s2c_lazy_mulcc_summary=s2c_lazy_mulcc_summary)
    if not emitter.s2c:
        raise ValueError('Template capture requires S2C emission')
    index_to_data = {index: data for index, data in emitter.constants.values()}
    unit = np.ones(recorded.slots, dtype='<f8')
    structure_lines, encode_payloads = [], []
    for line in emitter.lines:
        match = _ENCODE_PAYLOAD.search(line)
        if match is not None:
            data = index_to_data[int(match[1])]
            vector = unit if data is None else np.ascontiguousarray(data, dtype='<f8').reshape(-1)
            if vector.shape != (recorded.slots,):
                raise ValueError('Invalid recorded GPU plaintext size')
            encode_payloads.append(vector)
            line = _ENCODE_PAYLOAD.sub('payload = #p_', line, count=1)
        structure_lines.append(line)
    args = ', '.join(f'{value.name}: {value.type}' for value in inputs)
    result_types = ', '.join(value.type for value in outputs)
    structure_lines.append(f'_hecate_{name}({args}) -> ({result_types})\n')
    structure_lines.append('return ' + ', '.join(value.name for value in outputs) + ' : ' + result_types + '\n')
    signature = hashlib.sha256(''.join(structure_lines).encode('utf-8')).hexdigest()
    return dict(encode_payloads=encode_payloads, structure_signature=signature,
                encode_count=len(encode_payloads), distinct_constants=len(emitter.constants))
