"""Token/attention arithmetic expressed through the existing backend interface."""

import math

import numpy as np

from . import approx, multi
from .layout import (FlatLayout, MultiFlatLayout, TokenLayout, ScoreLayout,
                     MultiTokenLayout, MultiScoreLayout, MULTI_SEQUENCE_LAYOUTS, SEQUENCE_LAYOUTS,
                     KernelError, layout_blocks, multi_flat_layout)
from .linear import linear_flat
from .poly import act_cheb, act_minimax, cheb_eval
from .slots import memoize, scope, sum_slots, vector


def values(value, layout):
    return list(value) if isinstance(layout, (*SEQUENCE_LAYOUTS, MultiFlatLayout)) else [value]


def plain(b, size, start=0, coefficient=1.0):
    def build():
        result = np.zeros(b.slots)
        result[start:start+size] = coefficient
        return result
    result = vector(b, ('transformer.plain', b.slots, size, start,
                        float(coefficient).hex()), build)
    return b.const(result)


def accumulate(items):
    result = None
    for item in items:
        result = item if result is None else result+item
    if result is None:
        raise KernelError('empty encrypted reduction')
    return result


def broadcast(b, scalar, width):
    result = scalar
    offset = 1
    while offset < width:
        result = result+result.rotate(-offset)
        offset *= 2
    return result*plain(b, width)


def scalar_sum(b, value, start, size):
    result = value*plain(b, size, start)
    if start:
        result = result.rotate(start)
    offset = 1
    while offset < size:
        result = result+result.rotate(offset)
        offset *= 2
    return result*plain(b, 1)


@scope
def gather(b, xs, source, index, sign=None, *, output=None):
    """Static last-axis gather, including cross-block edges and signed shuffles."""
    output = output or multi_flat_layout(b.slots, len(index))
    input_blocks = layout_blocks(source)
    result = []
    sign = np.ones(len(index), dtype=int) if sign is None else sign
    def build_groups():
        blocks = []
        for lo, hi, block in layout_blocks(output):
            groups = {}
            for j in range(lo, hi):
                k = int(index[j])
                source_block = next(i for i, (a, z, _) in enumerate(input_blocks) if a <= k < z)
                offset = (k-input_blocks[source_block][0])-(j-lo)
                mask = groups.setdefault((source_block, offset), np.zeros(b.slots))
                mask[j-lo] = sign[j]
            ordered = tuple(sorted(groups.items()))
            for _, mask in ordered:
                mask.flags.writeable = False
            blocks.append(ordered)
        return tuple(blocks)
    grouped = memoize(b, ('transformer.gather', b.slots, source, output,
                          tuple(int(v) for v in index),
                          tuple(float(v).hex() for v in sign)), build_groups)
    for groups in grouped:
        result.append(accumulate(xs[i].rotate(offset)*b.const(mask)
                                 for (i, offset), mask in groups))
    return result


@scope
def tall_linear(b, x, lin, weight, bias=None):
    weight = np.asarray(weight, dtype=np.float64)
    O, I = weight.shape
    Ip = 1 << (I-1).bit_length()
    if not isinstance(lin, FlatLayout) or lin.size != I or 2*Ip > b.slots:
        raise KernelError('tall linear requires a single input block')
    repeated, step = x, Ip
    while step < b.slots:
        repeated = repeated+repeated.rotate(-step)
        step *= 2
    rotated = [repeated.rotate(d) for d in range(Ip)]
    output = multi_flat_layout(b.slots, O)
    result = []
    for start, stop, block in layout_blocks(output):
        rows = np.arange(stop-start)
        total = None
        for d in range(Ip):
            def build_mask():
                columns = (rows+d) % Ip
                mask = np.zeros(b.slots)
                valid = columns < I
                mask[rows[valid]] = weight[start+rows[valid], columns[valid]]
                return mask
            mask = vector(b, ('transformer.tall', id(weight), b.slots, lin,
                              start, stop, d), build_mask, owners=(weight,))
            term = rotated[d]*b.const(mask)
            total = term if total is None else total+term
        if bias is not None:
            def build_bias():
                offset = np.zeros(b.slots)
                offset[:stop-start] = bias[start:stop]
                return offset
            offset = vector(b, ('transformer.tall_bias', id(bias), b.slots,
                                start, stop), build_bias, owners=(bias,))
            total = total+b.const(offset)
        result.append(total)
    return (result if isinstance(output, MultiFlatLayout) else result[0]), output


def feature_roll_permutation(width: int, stride: int) -> np.ndarray:
    """Map a feature index to the right-rotated index in its own block."""
    if (not isinstance(stride, int) or stride < 4 or stride & (stride - 1)
            or not isinstance(width, int) or width < stride or width % stride):
        raise KernelError('feature roll requires complete power-of-two blocks')
    p = (stride // 2).bit_length() - 1
    index = np.arange(width)
    f = index % stride
    return index - f + (((f & 1) << p) | (f >> 1))


def _bsgs_bit_block_swap(b, ct, width, hi_bit, lo_bit):
    size = 1 << width
    shifts = range(1 - size, size)
    step = (1 << hi_bit) - (1 << lo_bit)

    def rotations(n):
        return n - 1 + len(shifts[::n]) - int((size - 1) % n == 0)

    n1 = {4: 5, 3: 4}.get(width) or min(range(1, len(shifts) + 1), key=rotations)
    babies = [ct] + [ct.rotate(r * step) for r in range(1, n1)]
    indices = np.arange(b.slots)
    # For destination j, the source is j + (lo(j) - hi(j)) * step.
    difference = ((indices >> lo_bit) & (size - 1)) - ((indices >> hi_bit) & (size - 1))
    groups = []
    for g in shifts[::n1]:
        terms = []
        for r in range(min(n1, size - g)):
            def mask():
                # The giant rotation follows the multiplication.
                return np.roll((difference == g + r).astype(np.float64), g * step)
            plain_mask = vector(b, ('transformer.relayout.swap', b.slots, width, hi_bit,
                                    lo_bit, n1, g, r), mask)
            terms.append(babies[r] * b.const(plain_mask))
        partial = accumulate(terms)
        groups.append(partial.rotate(g * step) if g else partial)
    return accumulate(groups)


@scope
def relayout_feature_token(b, xs, layout, *, target_feature_major: bool, roll_absorbed: bool = False):
    if (not isinstance(layout, MultiTokenLayout) or layout.token_groups != 1
            or layout.n != b.slots or layout.L * layout.stride != layout.n
            or layout.D % layout.stride or layout.L < 4 or layout.L & (layout.L - 1)
            or len(xs) != layout.feature_chunks):
        raise KernelError('relayout requires one full power-of-two token group and complete features')
    if layout.feature_major == target_feature_major:
        return xs, layout
    if layout.stride == 2 * layout.L:
        if not roll_absorbed:
            raise KernelError('rectangular relayout requires feature roll absorption by a linear')
    elif layout.stride != layout.L:
        raise KernelError('relayout requires stride equal to L or 2*L')
    p = layout.L.bit_length() - 1
    w1 = (p + 1) // 2
    w2 = p - w1
    high = layout.stride.bit_length() - 1
    results = []
    for ct in xs:
        part = _bsgs_bit_block_swap(b, ct, w1, high + w2, w2)
        results.append(_bsgs_bit_block_swap(b, part, w2, high, 0))
    return results, MultiTokenLayout(layout.n, layout.L, layout.D, layout.stride,
                                     feature_major=target_feature_major)


@scope
def linear(b, xs, layout, weight, bias=None, *, algo='bsgs', n1=None, tall_min_ratio=4,
           roll_in: bool = False, roll_out: bool = False):
    weight = np.asarray(weight, dtype=np.float64)
    if roll_in or roll_out:
        if not isinstance(layout, MultiTokenLayout) or not layout.feature_major:
            raise KernelError('feature roll absorption requires multi_feature')
        if roll_in:
            weight = weight[:, feature_roll_permutation(weight.shape[1], layout.stride)]
        if roll_out:
            perm = feature_roll_permutation(weight.shape[0], layout.stride)
            weight = weight[perm, :]
            if bias is not None:
                bias = np.asarray(bias)[perm]
    if isinstance(layout, MultiTokenLayout):
        return _multi_linear(b, xs, layout, weight, bias, n1)
    O, I = weight.shape
    Ip = 1 << (I-1).bit_length()
    source = layout.token if isinstance(layout, TokenLayout) else layout
    count = len(layout_blocks(source))
    groups = layout.L if isinstance(layout, TokenLayout) else 1
    result, output = [], None
    for t in range(groups):
        chunk = xs[t*count:(t+1)*count]
        value = chunk if isinstance(source, MultiFlatLayout) else chunk[0]
        if isinstance(source, FlatLayout) and 2*Ip <= b.slots and O/Ip >= tall_min_ratio:
            value, output = tall_linear(b, value, source, weight, bias)
        else:
            run = multi.linear_blocks if isinstance(source, MultiFlatLayout) or O > I else linear_flat
            if isinstance(source, FlatLayout) and O > I:
                value = [value]
                source = MultiFlatLayout(source.n, source.size)
            value, output = run(b, value, source, weight, bias, algo=algo, n1=n1)
        result.extend(values(value, output))
    if isinstance(layout, TokenLayout):
        return result, TokenLayout(b.slots, layout.L, O)
    return (result if isinstance(output, MultiFlatLayout) else result[0]), output


def _lanes(b, value, width, direction):
    return sum_slots(b, value, width, direction)


def _slot_mask(b, layout, block):
    def build():
        mask = np.zeros(b.slots)
        mask[layout.slot_indices(block)] = 1.0
        return mask
    return vector(b, ('transformer.multi.active', layout, block), build)


def _multi_linear(b, xs, layout, weight, bias, n1):
    O, I = weight.shape
    if I != layout.D:
        raise KernelError('weight input differs from multi-token layout')
    stride = layout.stride
    feature_major = layout.feature_major
    row_stride = layout.row_stride if feature_major else 1
    max_block = stride if I > stride // 2 else stride // 2
    B = min(max_block, 1 << (I - 1).bit_length(), 1 << (O - 1).bit_length())
    n1 = min(n1 or 1 << (B.bit_length() // 2), B)
    stream_masks = B == stride and layout.token_groups == 1
    cyclic = feature_major and B == stride
    output = MultiTokenLayout(b.slots, layout.L, O, stride, feature_major=feature_major)
    results = []
    for group in range(layout.token_groups):
        tokens = layout.tokens_in_group(group)
        starts = np.arange(tokens)[:, None] * (1 if feature_major else stride)
        first = group * layout.feature_chunks
        source = xs[first:first + layout.feature_chunks]
        duplicate = not cyclic and I <= B and 2 * B <= stride
        if duplicate:
            source = [source[0] + source[0].rotate(-B * row_stride)]
        babies = [[value, *(value.rotate(r * row_stride) for r in range(1, n1))] for value in source]
        pieces = [[] for _ in range(output.feature_chunks)]
        for out_feature in range(0, O, B):
            out_ct, out_base = divmod(out_feature, stride)
            rows = np.arange(min(B, O - out_feature))
            giants = {}
            for in_feature in range(0, I, B):
                in_ct, in_base = divmod(in_feature, stride)
                for giant in range(0, B, n1):
                    for r in range(min(n1, B - giant)):
                        columns = rows + giant + r
                        for wrap in ((0,) if cyclic or duplicate else (0, B)):
                            if cyclic or duplicate:
                                selected = rows
                                cols = columns % B
                            else:
                                selected = rows[(columns >= wrap) & (columns < wrap + B)]
                                cols = selected + giant + r - wrap
                            present = in_feature + cols < I
                            selected, cols = selected[present], cols[present]
                            factors = weight[out_feature + selected, in_feature + cols]
                            if not np.any(factors):
                                continue

                            def build():
                                plain = np.zeros(b.slots)
                                destinations = in_base + selected + giant - wrap
                                if feature_major:
                                    plain[starts + (destinations % stride) * row_stride] = factors
                                else:
                                    plain[(starts + destinations) % b.slots] = factors
                                return plain
                            # A full block in one token group visits each projection mask once.
                            plain = (build() if stream_masks else vector(
                                b, ('transformer.multi.linear', id(weight), layout.n, stride,
                                    tokens, B, out_feature, in_feature, giant, r, wrap, feature_major),
                                build, owners=(weight,)))
                            term = babies[in_ct][r] * b.const(plain)
                            step = in_base - out_base + giant - wrap
                            shift = (step % stride if cyclic else step) * row_stride
                            giants[shift] = term if shift not in giants else giants[shift] + term
            if giants:
                pieces[out_ct].append(accumulate(term.rotate(step) if step else term
                                                 for step, term in giants.items()))
        for chunk, terms in enumerate(pieces):
            value = accumulate(terms) if terms else source[0] * 0.0
            if bias is not None:
                block = group * output.feature_chunks + chunk
                start = chunk * stride
                def build_bias():
                    plain = np.zeros(b.slots)
                    plain[output.slot_indices(block)] = bias[start:start + stride]
                    return plain
                offset = vector(b, ('transformer.multi.bias', id(bias), output, block), build_bias, owners=(bias,))
                value = value + b.const(offset)
            results.append(value)
    return results, output


def approximation(a, prefix, fn):
    result=dict(fn=fn, **{key: a.get(prefix+'_'+key) for key in
                ('method', 'domain', 'deg', 'degrees', 'eps', 'deg0', 'iters')})
    if a.get(prefix+'_fit') is not None:result['fit']=a[prefix+'_fit']
    if prefix+'_coefficients' in a:result['coefficients']=a[prefix+'_coefficients']
    return result


def configuration(a):
    if a['method'] in approx.NEW_METHODS:
        return approx.configuration(a)
    if a['method'] == 'minimax_comp':
        return 'minimax_comp', tuple(a['degrees']), *a['domain']
    return 'cheb', a['deg'], *a['domain']


def apply(b, value, a, *, exact=False):
    if exact:
        if getattr(b, '_windowed_exact', False):
            return b.apply_exact(value, a['fn'])
        from ..backends.mock import MockExpr
        return MockExpr(b, approx.function(a['fn'], value.value))
    if a['method'] in approx.NEW_METHODS:
        return approx.activation(b, value, a)
    if a['method'] == 'cheb':
        return act_cheb(b, value, a['fn'], a['deg'], a['domain'], coefficients=a.get('coefficients'))
    if a['method'] == 'minimax_comp':
        return act_minimax(b, value, tuple(a['degrees']), a['domain'])
    if a['method'] == 'exact' and a['fn'] == 'square':
        return value*value
    raise KernelError('unsupported approximation')


def _eval_unit_poly(b, u, a, scale=1.0):
    coeffs = a.get('coefficients')
    if coeffs is None:
        if a['method'] == 'cheb':
            from .poly import cheb_fit
            coeffs = cheb_fit(a['fn'], a['deg'], *a['domain'])
        else:
            coeffs = approx.fitted_coefficients(a)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if scale != 1.0:
        coeffs = coeffs * scale
    return cheb_eval(b, u, coeffs)


def _sparse_encode_safe(coeff, nonzeros, slots):
    return abs(coeff) * (nonzeros / slots) >= 1e-4


def _safe_domain_pad(domain: tuple[float, float]) -> float:
    lo, hi = domain
    if lo <= 0.0 <= hi:
        return 0.0
    margin = 0.05 * (hi - lo)
    return max(lo + margin, min(hi - margin, 1.0 if lo > 0.0 else -1.0))


@scope
def activation(b, xs, layout, a, *, exact=False):
    if isinstance(layout, MULTI_SEQUENCE_LAYOUTS):
        output = []
        for block, value in enumerate(xs):
            active = _slot_mask(b, layout, block)
            if a.get('domain') is not None and not a['domain'][0] <= 0 <= a['domain'][1]:
                value = value + b.const((1 - active) * _safe_domain_pad(a['domain']))
            applied = apply(b, value, a, exact=exact)
            if not (isinstance(layout, MultiTokenLayout) and layout.feature_major and np.all(active == 1.0)):
                applied = applied * b.const(active)
            output.append(applied)
        return output
    from ..backends.mock import MockExpr
    result = []
    for x, (_, _, block) in zip(xs, layout.blocks):
        if exact:
            if getattr(b, '_windowed_exact', False):
                result.append(b.apply_exact(x, a['fn'], prefix=block.size))
                continue
            out = np.zeros_like(x.value)
            out[..., :block.size] = approx.function(a['fn'], x.value[..., :block.size])
            result.append(MockExpr(b, out))
        else:
            result.append(apply(b, x, a)*plain(b, block.size))
    return result


@scope
def normalize(b, xs, layout, weight, bias, eps, a, *, rms=False, exact=False, observe=None):
    if isinstance(layout, MultiTokenLayout):
        return _multi_normalize(b, xs, layout, weight, bias, eps, a, rms, exact, observe)
    if not isinstance(layout, TokenLayout):
        raise KernelError('normalization requires TokenLayout')
    blocks = layout_blocks(layout.token)
    result = []
    for t in range(layout.L):
        chunk = xs[t*len(blocks):(t+1)*len(blocks)]
        b.stage('mean')
        mean = accumulate(scalar_sum(b, x, 0, block.size) for x, (_, _, block) in zip(chunk, blocks))*(1/layout.D)
        b.stage('center')
        centered = chunk if rms else [x-broadcast(b, mean, block.size)
                                      for x, (_, _, block) in zip(chunk, blocks)]
        b.stage('variance')
        variance = accumulate(scalar_sum(b, x*x, 0, block.size)
                              for x, (_, _, block) in zip(centered, blocks))*(1/layout.D)
        # Broadcast the positive variance before evaluating rsqrt: every slot
        # then has a value in the same declared positive interval.
        variance = broadcast(b, variance, b.slots)+eps
        if observe is not None:
            observe(variance, FlatLayout(b.slots, 1), a)
        b.stage('rsqrt')
        inverse = apply(b, variance, a, exact=exact)
        b.stage('scale')
        for x, (lo, hi, block) in zip(centered, blocks):
            value = x*inverse
            if weight is not None:
                def build_weight():
                    mask = np.zeros(b.slots); mask[:hi-lo] = weight[lo:hi]
                    return mask
                mask = vector(b, ('transformer.norm_weight', id(weight), b.slots, lo, hi),
                              build_weight, owners=(weight,))
                value = value*b.const(mask)
            else:
                value = value*plain(b, block.size)
            if bias is not None:
                def build_bias():
                    offset = np.zeros(b.slots); offset[:hi-lo] = bias[lo:hi]
                    return offset
                offset = vector(b, ('transformer.norm_bias', id(bias), b.slots, lo, hi),
                                build_bias, owners=(bias,))
                value = value+b.const(offset)
            result.append(value)
    return result, layout


def _multi_normalize(b, xs, layout, weight, bias, eps, a, rms, exact, observe):
    if isinstance(layout, MultiTokenLayout) and layout.feature_major:
        return _fm_normalize(b, xs, layout, weight, bias, eps, a, rms, exact, observe)
    width = min(layout.stride, 1 << (layout.D - 1).bit_length())
    can_fuse = not exact and observe is None and a['method'] in ('cheb', 'remez')
    if can_fuse:
        lo, hi = a['domain']
        act_off = (2.0 * eps - (hi + lo)) / (hi - lo)
        pad_u = (2.0 * _safe_domain_pad(a['domain']) - (hi + lo)) / (hi - lo)
    result = []
    for group in range(layout.token_groups):
        start = group * layout.feature_chunks
        chunk = xs[start:start + layout.feature_chunks]
        heads = np.arange(layout.tokens_in_group(group)) * layout.stride
        fuse_affine = can_fuse and _sparse_encode_safe(2.0 / ((hi - lo) * layout.D), heads.size, b.slots)
        slot0 = np.zeros(b.slots)
        slot0[heads] = 2.0 / ((hi - lo) * layout.D) if fuse_affine else 1.0 / layout.D
        reducer = b.const(slot0)
        masks = [_slot_mask(b, layout, start + i) for i in range(len(chunk))]
        centered = chunk
        if not rms:
            b.stage('mean')
            mean_reducer = reducer
            if fuse_affine:
                mean_slot0 = np.zeros(b.slots)
                mean_slot0[heads] = 1.0 / layout.D
                mean_reducer = b.const(mean_slot0)
            mean = accumulate(_lanes(b, x, width, 1) for x in chunk) * mean_reducer
            b.stage('center')
            mean = _lanes(b, mean, width, -1)
            centered = [x - mean for x in chunk]
            if layout.D % width:
                centered[-1] = centered[-1] * b.const(masks[-1])
        b.stage('variance')
        variance = accumulate(_lanes(b, x * x, width, 1) for x in centered) * reducer
        broadcast_width = width if fuse_affine else min(layout.D, width)
        variance = _lanes(b, variance, broadcast_width, -1)
        if fuse_affine:
            bcast = np.zeros(b.slots, dtype=bool)
            bcast[heads[:, None] + np.arange(broadcast_width)] = True
            safe = variance + b.const(np.where(bcast, act_off, pad_u))
            b.stage('rsqrt')
            inverse = _eval_unit_poly(b, safe, a)
        else:
            safe = variance + b.const(np.where(masks[0], eps, _safe_domain_pad(a['domain'])))
            if observe is not None:
                observe(safe, FlatLayout(b.slots, b.slots), a)
            b.stage('rsqrt')
            inverse = apply(b, safe, a, exact=exact)
        b.stage('scale')
        for i, (x, active) in enumerate(zip(centered, masks)):
            pos = layout.slot_indices(start + i)
            feature = i * layout.stride
            plain = active.copy()
            if weight is not None:
                plain[pos] = weight[feature:feature + layout.stride]
            value = (x * inverse) * b.const(plain)
            if bias is not None:
                offset = np.zeros(b.slots)
                offset[pos] = bias[feature:feature + layout.stride]
                value = value + b.const(offset)
            result.append(value)
    return result, layout


def _fm_cyclic_sum(value, stride, row_stride):
    total = value
    step = 1
    while step < stride:
        total = total + total.rotate(step * row_stride)
        step *= 2
    return total


def _fm_normalize(b, xs, layout, weight, bias, eps, a, rms, exact, observe):
    stride, row_stride = layout.stride, layout.row_stride
    can_fuse = not exact and observe is None and a['method'] in ('cheb', 'remez')
    if can_fuse:
        lo, hi = a['domain']
        scale = 2.0 / ((hi - lo) * layout.D)
        act_off = (2.0 * eps - (hi + lo)) / (hi - lo)
        pad_u = (2.0 * _safe_domain_pad(a['domain']) - (hi + lo)) / (hi - lo)
    result = []
    for group in range(layout.token_groups):
        start = group * layout.feature_chunks
        tokens = layout.tokens_in_group(group)
        chunk = xs[start:start + layout.feature_chunks]
        centered = chunk
        if not rms:
            b.stage('mean')
            sum_r = _fm_cyclic_sum(accumulate(chunk), stride, row_stride)
            mean = sum_r * (1.0 / layout.D)
            b.stage('center')
            centered = [x - mean for x in chunk]
            if layout.D % stride:
                last = start + layout.feature_chunks - 1
                centered[-1] = centered[-1] * b.const(_slot_mask(b, layout, last))
        b.stage('variance')
        sum_r2 = _fm_cyclic_sum(accumulate(x * x for x in chunk), stride, row_stride)
        fuse_affine = can_fuse and _sparse_encode_safe(scale, tokens * stride, b.slots)
        if fuse_affine:
            variance = sum_r2 * scale
            if not rms:
                variance = variance - mean * (sum_r * scale)
            offset, pad = act_off, pad_u
        else:
            variance = sum_r2 * (1.0 / layout.D)
            if not rms:
                variance = variance - mean * mean
            offset, pad = eps, _safe_domain_pad(a['domain'])
        if tokens == row_stride:
            safe = variance + offset
        else:
            mask = np.arange(row_stride) < tokens
            safe = variance + b.const(np.tile(np.where(mask, offset, pad), stride))
        if observe is not None:
            observe(safe, FlatLayout(b.slots, b.slots), a)
        b.stage('rsqrt')
        inverse = _eval_unit_poly(b, safe, a) if fuse_affine else apply(b, safe, a, exact=exact)
        b.stage('scale')
        for i, x in enumerate(centered):
            pos = layout.slot_indices(start + i)
            start_feature = i * stride
            plain = _slot_mask(b, layout, start + i)
            if weight is not None:
                plain = plain.copy()
                plain[pos] = weight[start_feature:start_feature + stride]
            value = (x * b.const(plain)) * inverse
            if bias is not None:
                offset = np.zeros(b.slots)
                offset[pos] = bias[start_feature:start_feature + stride]
                value = value + b.const(offset)
            result.append(value)
    return result, layout


@scope
def matmul(b, left, ll, right, rl, *, transpose_b, heads, kv_heads, scale=None, keep='all'):
    if isinstance(rl, MultiTokenLayout):
        return _multi_matmul(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep)
    if not isinstance(rl, TokenLayout) or heads < kv_heads or heads % kv_heads:
        raise KernelError('invalid attention head mapping')
    if transpose_b:
        if not isinstance(ll, TokenLayout) or ll.D % heads or rl.D % kv_heads or ll.D//heads != rl.D//kv_heads:
            raise KernelError('Q/K head widths differ')
        dh = ll.D//heads
        out = ScoreLayout(b.slots, ll.L, heads, rl.L)
        qcount, kcount = len(layout_blocks(ll.token)), len(layout_blocks(rl.token))
        result = []
        for i in range(ll.L):
            terms = []
            for h in range(heads):
                q = gather(b, left[i*qcount:(i+1)*qcount], ll.token,
                           range(h*dh, (h+1)*dh), output=FlatLayout(b.slots, dh))[0]
                kh = h//(heads//kv_heads)
                for j in range(rl.L):
                    if keep == 'causal' and j > i:
                        continue
                    k = gather(b, right[j*kcount:(j+1)*kcount], rl.token,
                               range(kh*dh, (kh+1)*dh), output=FlatLayout(b.slots, dh))[0]
                    dot = scalar_sum(b, q*k, 0, dh)
                    if scale is not None:
                        dot = dot*scale
                    terms.append(dot.rotate(-(h*rl.L+j)))
            result.append(accumulate(terms))
        return result, out
    if not isinstance(ll, ScoreLayout) or ll.H != heads or ll.Lk != rl.L or rl.D % kv_heads:
        raise KernelError('P/V dimensions differ')
    dh = rl.D//kv_heads
    out = TokenLayout(b.slots, ll.L, heads*dh)
    vcount = len(layout_blocks(rl.token))
    output_blocks = layout_blocks(out.token)
    result = []
    for i, p in enumerate(left):
        terms = [[] for _ in output_blocks]
        for h in range(heads):
            kh = h//(heads//kv_heads)
            for j in range(rl.L):
                if keep == 'causal' and j > i:
                    continue
                probability = scalar_sum(b, p, h*rl.L+j, 1)
                part = gather(b, right[j*vcount:(j+1)*vcount], rl.token,
                              range(kh*dh, (kh+1)*dh), output=FlatLayout(b.slots, dh))[0]
                product = broadcast(b, probability, dh)*part
                for c, (lo, hi, _) in enumerate(output_blocks):
                    start, stop = max(lo, h*dh), min(hi, (h+1)*dh)
                    if start < stop:
                        clipped = product*plain(b, stop-start, start-h*dh)
                        terms[c].append(clipped.rotate(lo-h*dh))
        result.extend(accumulate(group) for group in terms)
    return result, out


def _score_keys(layout, query_group, key_group, diagonal, keep):
    q = np.arange(layout.tokens_in_group(query_group))
    key = key_group * layout.tokens_per_ct + (q + diagonal) % layout.ring
    valid = key < layout.Lk
    if keep == 'causal':
        valid &= key <= query_group * layout.tokens_per_ct + q
    return q[valid]


def _align_kv(b, values, layout, heads, kv_heads, width):
    if heads == kv_heads:
        return values
    result = []
    for group, value in enumerate(values):
        starts = np.arange(layout.tokens_in_group(group))[:, None] * layout.stride
        parts = []
        for h in range(heads):
            kh = h // (heads // kv_heads)
            plain = np.zeros(b.slots)
            plain[starts + h * width + np.arange(width)] = 1.0
            parts.append(value.rotate((kh - h) * width) * b.const(plain))
        result.append(accumulate(parts))
    return result


def _rot_table(ct, count, step, radix=8):
    starts = range(0, count, radix)
    giants = [ct if start == 0 else ct.rotate(start * step) for start in starts]
    return [base if offset == 0 else base.rotate(offset * step)
            for start, base in zip(starts, giants)
            for offset in range(min(radix, count - start))]


def _rot_table_fused(ct, count, giant_step, baby_step, radix=8):
    starts = range(0, count, radix)
    giants = [ct if start == 0 else ct.rotate((start // radix) * giant_step) for start in starts]
    return [base if offset == 0 else base.rotate(offset * baby_step)
            for start, base in zip(starts, giants)
            for offset in range(min(radix, count - start))]


def _multi_matmul_chunked_diag(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, dh):
    stride, length = rl.stride, rl.L
    head_stride = max(dh, 1 << (length - 1).bit_length())
    if (rl.token_groups != 1 or length * stride != b.slots or heads != kv_heads
            or dh & (dh - 1) or stride % dh or stride % head_stride
            or heads % (stride // dh) or keep not in ('all', 'causal')):
        raise KernelError('chunked attention requires compatible heads and a full-ring token group')
    chunks = rl.feature_chunks
    ratio = head_stride // dh
    head_offsets = np.arange(stride // head_stride) * head_stride
    radix = min(8, length)
    score = (MultiScoreLayout(b.slots, length, heads, length, stride, head_stride, head_step=ratio)
             if transpose_b else ll)
    if (len(right) != chunks
            or (transpose_b and (ll.D != heads * dh or len(left) != chunks))
            or (not transpose_b and (score.H != heads or score.head_stride != head_stride
                                    or score.head_step != ratio or len(left) != chunks * ratio))):
        raise KernelError('chunked attention operand layouts differ')
    active = [_score_keys(score, 0, 0, d, keep) for d in range(length)]

    def selector(d, sub, offset, coefficient):
        def build():
            mask = np.zeros(b.slots)
            mask[active[d][:, None] * stride + sub * dh + head_offsets + offset] = coefficient
            return mask
        key = ('transformer.multi.chunked', score, keep, d if keep == 'causal' else None,
               sub, offset, float(coefficient).hex())
        return b.const(vector(b, key, build))

    result = []
    if transpose_b:
        if scale == 0.0:
            zero = b.const(np.zeros(b.slots))
            return [left[0] * zero for _ in range(chunks * ratio)], score
        coefficient = 1.0 if scale is None else scale
        for c, keys in enumerate(right):
            rotated = _rot_table(keys, length, stride, radix)
            terms = [[] for _ in range(ratio)]
            for start in range(0, length, radix):
                acc = [[] for _ in range(ratio)]
                for r in range(min(radix, length - start)):
                    d = start + r
                    if not active[d].size:
                        continue
                    reduced = _lanes(b, left[c] * rotated[d], dh, 1)
                    shifted = reduced.rotate(-r) if r else reduced
                    for sub in range(ratio):
                        acc[sub].append(shifted * selector(d, sub, r, coefficient))
                for sub, group in enumerate(acc):
                    if group:
                        total = accumulate(group)
                        step = sub * dh - start
                        terms[sub].append(total.rotate(step) if step else total)
            result.extend(accumulate(group) for group in terms)
        return result, score

    for c, values in enumerate(right):
        v_rots = _rot_table(values, length, stride, radix)
        aligned = [left[c * ratio + sub].rotate(-sub * dh) if sub else left[c * ratio]
                   for sub in range(ratio)]
        s_rots = [_rot_table(value, length, 1, radix) for value in aligned]
        terms = []
        for d in range(length):
            if active[d].size:
                merged = accumulate(rotated[d] * selector(d, sub, 0, 1.0)
                                    for sub, rotated in enumerate(s_rots))
                terms.append(_lanes(b, merged, dh, -1) * v_rots[d])
        result.append(accumulate(terms))
    return result, MultiTokenLayout(b.slots, length, heads * dh, stride)


def _skew_tokens(b, ct, length, stride, dh, direction=1):
    if (length * stride != b.slots or dh < 1 or dh & (dh - 1)
            or stride % dh or direction not in (1, -1)):
        raise KernelError('token skew requires a full ring and power-of-two heads')
    giants = 1 << (dh.bit_length() // 2)
    baby_size = dh // giants
    step = direction * stride
    babies = [ct if r == 0 else ct.rotate(r * step) for r in range(baby_size)]
    parts = []
    for k in range(giants):
        terms = []
        for r, baby in enumerate(babies):
            j = k * baby_size + r
            mask = vector(b, ('transformer.multi.skew', b.slots, dh, j),
                          lambda: (np.arange(b.slots) % dh == j).astype(np.float64))
            terms.append(baby * b.const(mask))
        group = accumulate(terms)
        parts.append(group.rotate(k * baby_size * step) if k else group)
    return accumulate(parts)


def _multi_matmul_chunked(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, dh):
    stride, length = rl.stride, rl.L
    head_stride = max(dh, 1 << (length - 1).bit_length())
    if (rl.token_groups != 1 or length * stride != b.slots or heads != kv_heads
            or dh < 1 or dh & (dh - 1) or stride % dh or stride % head_stride
            or heads % (stride // dh) or keep not in ('all', 'causal')):
        raise KernelError('chunked attention requires compatible heads and a full-ring token group')
    if length % dh:
        return _multi_matmul_chunked_diag(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, dh)
    chunks, ratio = rl.feature_chunks, head_stride // dh
    halves = length // dh
    head_offsets = np.arange(stride // head_stride) * head_stride
    radix = min(8, dh)
    score = (MultiScoreLayout(b.slots, length, heads, length, stride, head_stride, head_step=ratio)
             if transpose_b else ll)
    if (len(right) != chunks
            or (transpose_b and (ll.D != heads * dh or len(left) != chunks))
            or (not transpose_b and (score.H != heads or score.head_stride != head_stride
                                    or score.head_step != ratio or len(left) != chunks * ratio))):
        raise KernelError('chunked attention operand layouts differ')
    valid_tokens = [_score_keys(score, 0, 0, delta, keep) for delta in range(length)]

    def build_mask(tag, d, b_step, sub, wrap, coefficient):
        m, r = divmod(d, dh)
        last = m == halves - 1
        j_lo, j_hi = (dh - r, dh) if wrap else (0, dh - r if last else dh)
        if j_lo >= j_hi:
            return None

        def build():
            mask = np.zeros(b.slots)
            for j in range(j_lo, j_hi):
                delta = (d + j) % length
                positions = valid_tokens[delta][:, None] * stride + head_offsets + sub * dh + j + b_step
                mask[positions % b.slots] = coefficient
            return mask

        diagonal = (last, r) if keep == 'all' else d
        key = (tag, score, keep, diagonal, b_step, sub, wrap, float(coefficient).hex())
        mask = vector(b, key, build)
        return b.const(mask) if mask.any() else None

    result = []
    if transpose_b:
        if scale == 0.0:
            zero = b.const(np.zeros(b.slots))
            return [left[0] * zero for _ in range(chunks * ratio)], score
        coefficient = 1.0 if scale is None else float(scale)
        for c, keys in enumerate(right):
            skewed = _skew_tokens(b, keys, length, stride, dh)
            rotations = _rot_table_fused(skewed, length, radix * stride, stride - 1, radix)
            q_rots = [left[c].rotate(-baby) if baby else left[c] for baby in range(radix)]
            buckets = [{} for _ in range(ratio)]
            for d, rotated in enumerate(rotations):
                m, r = divmod(d, dh)
                giant, baby = divmod(r, radix)
                shifted = q_rots[baby] * rotated
                for sub, bucket in enumerate(buckets):
                    mask = build_mask('transformer.multi.skew_qk', d, baby, sub, False, coefficient)
                    if mask is not None:
                        shift = sub * dh - m * dh - giant * radix
                        bucket.setdefault(shift, []).append(shifted * mask)
                    if m == halves - 1 and r:
                        mask = build_mask('transformer.multi.skew_qk', d, baby, sub, True, coefficient)
                        if mask is not None:
                            shift = sub * dh + dh - giant * radix
                            bucket.setdefault(shift, []).append(shifted * mask)
            for bucket in buckets:
                terms = []
                for shift, group in bucket.items():
                    total = accumulate(group)
                    terms.append(total.rotate(shift) if shift else total)
                result.append(accumulate(terms))
        return result, score

    for c, values in enumerate(right):
        skewed = _skew_tokens(b, values, length, stride, dh)
        rotations = _rot_table(skewed, length, stride, min(8, length))
        giants = {}

        def get_giant(sub, shift):
            key = sub, shift
            if key not in giants:
                value = left[c * ratio + sub]
                giants[key] = value.rotate(shift) if shift else value
            return giants[key]

        terms = []
        for d, rotated in enumerate(rotations):
            m, r = divmod(d, dh)
            giant, baby = divmod(r, radix)
            masked_parts = []
            for sub in range(ratio):
                mask = build_mask('transformer.multi.skew_av', d, baby, sub, False, 1.0)
                if mask is not None:
                    shift = m * dh + giant * radix - sub * dh
                    masked_parts.append(get_giant(sub, shift) * mask)
                if m == halves - 1 and r:
                    mask = build_mask('transformer.multi.skew_av', d, baby, sub, True, 1.0)
                    if mask is not None:
                        shift = giant * radix - dh - sub * dh
                        masked_parts.append(get_giant(sub, shift) * mask)
            if masked_parts:
                merged = accumulate(masked_parts)
                aligned = merged.rotate(baby) if baby else merged
                terms.append(aligned * rotated)
        result.append(accumulate(terms))
    return result, MultiTokenLayout(b.slots, length, heads * dh, stride)


def _multi_matmul(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, *, packed: bool = True):
    if rl.feature_major or (isinstance(ll, MultiTokenLayout) and ll.feature_major):
        raise KernelError('multi_feature does not support attention matmul')
    if (not isinstance(ll, MultiTokenLayout if transpose_b else MultiScoreLayout)
            or ll.L != rl.L or ll.stride != rl.stride or min(heads, kv_heads) < 1
            or heads % kv_heads or rl.D % kv_heads):
        raise KernelError('invalid multi-token attention layout or head mapping')
    dh = rl.D // kv_heads
    if dh & (dh - 1):
        raise KernelError('multi-token attention requires power-of-two heads inside each lane')
    if heads * dh > rl.stride:
        return _multi_matmul_chunked(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, dh)
    if transpose_b:
        if ll.D != heads * dh:
            raise KernelError('multi-token Q/K head widths differ')
        key_width = ll.L if ll.token_groups == 1 else ll.token_groups * ll.tokens_per_ct
        head_stride = max(dh, 1 << (key_width - 1).bit_length())
        score = output = MultiScoreLayout(b.slots, ll.L, heads, rl.L, ll.stride, head_stride)
    else:
        score = ll
        if score.H != heads:
            raise KernelError('multi-token P/V head counts differ')
        output = MultiTokenLayout(b.slots, rl.L, heads * dh, rl.stride)
    half = heads * dh
    blk_lanes = b.slots // (2 * rl.stride)
    split = 2 * ((rl.L + 3) // 4)
    if (packed and rl.token_groups == 1 and rl.L >= 4 and 2 * half <= rl.stride
            and rl.L + split <= blk_lanes and dh == score.head_stride and (transpose_b or 2 * split <= dh)):
        return _multi_matmul_packed4(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep,
                                    score, output, dh)
    aligned = _align_kv(b, right, rl, heads, kv_heads, dh)
    if rl.token_groups == 1:
        if 2 * rl.L * rl.stride > b.slots:
            raise KernelError('single-group multi-token attention requires room to duplicate K/V')
        aligned = [aligned[0] + aligned[0].rotate(-rl.L * rl.stride)]
    rotated = [[value if d == 0 else value.rotate(d * rl.stride) for d in range(score.ring)]
               for value in aligned]
    result = []
    for group, value in enumerate(left):
        terms = []
        for key_group, keys in enumerate(rotated):
            for diagonal, key in enumerate(keys):
                active = _score_keys(score, group, key_group, diagonal, keep)
                if not active.size:
                    continue
                offset = key_group * score.ring + diagonal
                starts = active * score.stride
                reduced = _lanes(b, value * key, dh, 1) if transpose_b else value
                for h in ((None,) if dh == score.head_stride else range(heads)):
                    mask = np.zeros(b.slots)
                    coefficient = scale if transpose_b and scale is not None else 1.0
                    if h is None:
                        mask[starts[:, None] + np.arange(heads) * dh] = coefficient
                        step = offset
                    else:
                        mask[starts + h * dh] = coefficient
                        step = offset + h * (score.head_stride - dh)
                    if transpose_b:
                        part = reduced * b.const(mask)
                        terms.append(part.rotate(-step) if step else part)
                    else:
                        part = (value.rotate(step) if step else value) * b.const(mask)
                        terms.append(_lanes(b, part, dh, -1) * key)
        result.append(accumulate(terms))
    return result, output


def _multi_matmul_packed4(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, score, output, dh):
    if transpose_b and scale == 0.0:
        return [left[0] * b.const(np.zeros(b.slots))], output
    length, stride, half = rl.L, rl.stride, heads * dh
    blk_shift = (b.slots // (2 * stride)) * stride
    groups = (length + 3) // 4
    split = 2 * groups
    k0 = _align_kv(b, right, rl, heads, kv_heads, dh)[0]
    k_hi = k0 * plain(b, split * stride)
    k_lo = k0 - k_hi
    both = (k0 + k_hi.rotate(-length * stride) + k_lo.rotate(split * stride - blk_shift)
            + k0.rotate(-(length - split) * stride - blk_shift))
    kv_quad = both + both.rotate(stride - half)
    quarters = ((0, 0, 0, 0), (0, half, 1, half - 1),
                (blk_shift, 0, split, blk_shift - split),
                (blk_shift, half, split + 1, blk_shift - split + half - 1))
    heads_at = np.arange(heads) * dh
    active = [_score_keys(score, 0, 0, d, keep) for d in range(length)]

    def selector(index, coefficient):
        mask = np.zeros(b.slots)
        for block, upper, first, _ in quarters:
            d = first + 2 * index
            if d < length:
                starts = block + active[d] * stride + upper
                mask[starts[:, None] + heads_at] = coefficient
        return mask

    terms = []
    if transpose_b:
        q0 = left[0]
        q_hl = q0 + q0.rotate(-half)
        q_quad = q_hl + q_hl.rotate(-blk_shift)
        coefficient = scale if scale is not None else 1.0
        for index in range(groups):
            keys = kv_quad.rotate(2 * index * stride) if index else kv_quad
            reduced = _lanes(b, q_quad * keys, dh, 1)
            mask = selector(index, coefficient)
            if np.any(mask):
                part = reduced * b.const(mask)
                terms.append(part.rotate(-2 * index) if index else part)
        acc = accumulate(terms)
        out_parts = []
        for block, upper, first, shift in quarters:
            mask = np.zeros(b.slots)
            for index in range(groups):
                d = first + 2 * index
                if d < length:
                    starts = block + active[d] * stride + upper + 2 * index
                    mask[starts[:, None] + heads_at] = 1.0
            if np.any(mask):
                part = acc * b.const(mask)
                out_parts.append(part.rotate(shift) if shift else part)
        return [accumulate(out_parts)], output

    p0 = left[0]
    p_hl = p0 + p0.rotate(1 - half)
    p_quad = p_hl + p_hl.rotate(split - blk_shift)
    for index in range(groups):
        vals = kv_quad.rotate(2 * index * stride) if index else kv_quad
        probs = p_quad.rotate(2 * index) if index else p_quad
        mask = selector(index, 1.0)
        if np.any(mask):
            part = probs * b.const(mask)
            terms.append(_lanes(b, part, dh, -1) * vals)
    acc = accumulate(terms)
    folded = acc + acc.rotate(blk_shift)
    folded = folded + folded.rotate(half)
    out_mask = np.zeros(b.slots)
    out_mask[np.arange(length)[:, None] * stride + np.arange(half)] = 1.0
    return [folded * b.const(out_mask)], output


def _square_normalize(b, probabilities, widths, steps, step_inv, exact, observe, final_inv=None):
    for index in range(steps):
        b.stage(f'round{index}.square')
        squares = [p*p for p in probabilities]
        b.stage(f'round{index}.sum')
        total = accumulate(scalar_sum(b, q, 0, width) for q, width in zip(squares, widths))
        total = broadcast(b, total, b.slots)
        last = final_inv is not None and index == steps-1
        attrs = final_inv if last else step_inv
        if observe is not None:
            observe('final_inv' if last else f'step_inv[{index}]', total, FlatLayout(b.slots, 1), attrs, None)
        b.stage(f'round{index}.inverse')
        inverse = apply(b, total, attrs, exact=exact)
        inverse_result = getattr(observe, 'inverse_result', None)
        if inverse_result is not None:
            inverse_result('final_inv' if last else f'step_inv[{index}]', total, inverse)
        b.stage(f'round{index}.normalize')
        probabilities = [q*inverse for q in squares]
    return probabilities


@scope
def softmax(b, xs, layout, exp, inv, *, keep='all', mask=None, mask_layout=None,
            shift=0.0, inv_scale=1.0, steps=0, step_inv=None, final_inv=None, exact=False, observe=None,
            row_scale=None):
    if isinstance(layout, MultiScoreLayout):
        return _multi_softmax(b, xs, layout, exp, inv, keep=keep, mask=mask, mask_layout=mask_layout,
                              shift=shift, inv_scale=inv_scale, steps=steps, step_inv=step_inv,
                              final_inv=final_inv, exact=exact, observe=observe, row_scale=row_scale)
    if isinstance(layout, TokenLayout) and len(layout_blocks(layout.token)) > 1:
        blocks = layout_blocks(layout.token)
        result = []
        for i in range(layout.L):
            exponentials = []
            active = min(layout.D, i+1) if keep == 'causal' else layout.D
            b.stage('exp')
            for c, (lo, hi, block) in enumerate(blocks):
                width = max(0, min(hi, active)-lo)
                x = xs[i*len(blocks)+c]
                if shift != 0:
                    x = x-shift
                if steps:
                    x = x*(2.0**-steps)
                key = None
                if mask is not None:
                    key = gather(b, mask, mask_layout, range(lo, hi), output=block)[0]
                if observe is not None and width:
                    observe('exp', x, FlatLayout(b.slots, width), exp, key)
                e = apply(b, x, exp, exact=exact)*plain(b, width)
                exponentials.append(e if key is None else e*key)
            b.stage('sum')
            total = accumulate(scalar_sum(b, e, 0, block.size)
                               for e, (_, _, block) in zip(exponentials, blocks))
            total = broadcast(b, total, b.slots)
            if inv_scale != 1:
                total = total*(1/inv_scale)
            if observe is not None:
                observe('inv', total, FlatLayout(b.slots, 1), inv, None)
            b.stage('inverse')
            inverse = apply(b, total, inv, exact=exact)
            inverse_result = getattr(observe, 'inverse_result', None)
            if inverse_result is not None:
                inverse_result('inv', total, inverse)
            if inv_scale != 1:
                inverse = inverse*(1/inv_scale)
            b.stage('normalize')
            probabilities = [e*inverse for e in exponentials]
            if steps:
                probabilities = _square_normalize(b, probabilities,
                    [block.size for _, _, block in blocks], steps, step_inv, exact, observe, final_inv)
            result.extend(probabilities)
        return result, layout
    if isinstance(layout, ScoreLayout):
        heads, width, length = layout.H, layout.Lk, layout.L
    elif isinstance(layout, TokenLayout) and len(layout_blocks(layout.token)) == 1:
        heads, width, length = 1, layout.D, layout.L
    else:
        raise KernelError('softmax input requires ScoreLayout or a single-block TokenLayout')
    result = []
    key = (gather(b, mask, mask_layout, range(width), output=FlatLayout(b.slots, width))[0]
           if mask is not None and mask_layout is not None else mask)
    for i in range(length):
        terms = []
        for h in range(heads):
            active = min(width, i+1) if keep == 'causal' else width
            b.stage('exp')
            if steps:
                # Fold the public 2^-k into the existing head mask multiply.
                segment = (xs[i].rotate(h*width)-shift)*plain(b, active, coefficient=2.0**-steps)
            else:
                segment = xs[i].rotate(h*width)*plain(b, active)
                if shift != 0:
                    segment = segment-shift
            if observe is not None:
                observe('exp', segment, FlatLayout(b.slots, active), exp, key)
            e = apply(b, segment, exp, exact=exact)*plain(b, active)
            if key is not None:
                e = e*key
            b.stage('sum')
            total = scalar_sum(b, e, 0, active)
            total = broadcast(b, total, b.slots)
            if inv_scale != 1:
                total = total*(1/inv_scale)
            if observe is not None:
                observe('inv', total, FlatLayout(b.slots, 1), inv, None)
            b.stage('inverse')
            inverse = apply(b, total, inv, exact=exact)
            inverse_result = getattr(observe, 'inverse_result', None)
            if inverse_result is not None:
                inverse_result('inv', total, inverse)
            if inv_scale != 1:
                inverse = inverse*(1/inv_scale)
            b.stage('normalize')
            probability = e*inverse
            if steps:
                probability = _square_normalize(b, [probability], [active],
                    steps, step_inv, exact, observe, final_inv)[0]
            b.stage('combine')
            terms.append(probability.rotate(-h*width))
        result.append(accumulate(terms))
    return result, layout


@scope
def _multi_attention_mask(b, layout, group, mask, mask_layout, *, bsgs: bool = True):
    if not isinstance(mask_layout, FlatLayout) or mask_layout.size < layout.Lk or len(mask) != 1:
        raise KernelError('multi-token attention mask must use one flat ciphertext')
    ring = layout.ring
    value = mask[0]
    if layout.token_groups == 1:
        value = value + value.rotate(-ring)
        if bsgs:
            n_q = layout.tokens_in_group(group)
            n1 = max(1, math.isqrt(n_q))
            n2 = (n_q + n1 - 1) // n1
            if n_q > 4 and (n2 - 1) * n1 + ring <= layout.stride:
                step = 1 - layout.stride
                babies = [value if j == 0 else value.rotate(j * step) for j in range(n1)]
                outer = []
                for k in range(n2):
                    start = k * n1
                    inner = accumulate(babies[j] * plain(b, ring, j * layout.stride + start)
                                       for j in range(min(n1, n_q - start)))
                    outer.append(inner.rotate(start * step) if start else inner)
                diagonal = accumulate(outer)
                return accumulate(diagonal if h == 0 else diagonal.rotate(-h * layout.head_stride)
                                  for h in range(layout.heads_per_ct))
    terms = []
    for key_group in range(layout.token_groups):
        for q in range(layout.tokens_in_group(group)):
            target = q * layout.stride + key_group * ring
            # Fuse the keyed ring slice and its wrap into the diagonal selector.
            spans = ((0, ring, q),) if layout.token_groups == 1 else (
                (0, ring - q, key_group * ring + q), (ring - q, ring, key_group * ring))
            for start, stop, source in spans:
                width = min(stop - start, layout.Lk - source) if layout.token_groups > 1 else stop - start
                if width > 0:
                    position = target + start
                    terms.append(value.rotate(source - position) * plain(b, width, position))
    diagonal = accumulate(terms)
    return accumulate(diagonal if h == 0 else diagonal.rotate(-h * layout.head_stride) for h in range(layout.heads_per_ct))


def _multi_softmax(b, xs, layout, exp, inv, *, keep, mask, mask_layout, shift, inv_scale,
                   steps, step_inv, final_inv, exact, observe, row_scale=None):
    if row_scale is not None:
        if row_scale != 'sqrt' or keep != 'causal' or steps <= 0:
            raise KernelError('softmax row_scale requires sqrt, keep="causal" and steps>0')
        if not exact:
            return _multi_softmax_sqrt(b, xs, layout, exp, inv, mask, mask_layout, shift,
                                       inv_scale, steps, step_inv, final_inv, observe)
    can_fuse = not exact and observe is None
    result = []
    for group in range(layout.token_groups):
        key = _multi_attention_mask(b, layout, group, mask, mask_layout) if mask is not None else None
        for h_chunk in range(layout.head_chunks):
            value = xs[group * layout.head_chunks + h_chunk]
            n_heads = len(layout.head_indices(h_chunk))
            live = np.zeros(b.slots)
            lanes = np.zeros(b.slots)
            heads = (np.arange(layout.tokens_in_group(group))[:, None] * layout.stride
                     + np.arange(n_heads) * layout.head_stride)
            lanes[heads[..., None] + np.arange(layout.head_stride)] = 1.0
            for key_group in range(layout.token_groups):
                for diagonal in range(layout.ring):
                    q = _score_keys(layout, group, key_group, diagonal, keep)
                    live[heads[q] + key_group * layout.ring + diagonal] = 1.0
            b.stage('exp')
            factor = 2.0**-steps
            safe_exp = _safe_domain_pad(exp['domain'])
            if can_fuse and exp['method'] in ('cheb', 'remez'):
                elo, ehi = exp['domain']
                eff_scale = factor * (2.0 / (ehi - elo))
                if eff_scale != 1.0:
                    value = value * eff_scale
                act_off = (-2.0 * shift * factor - (ehi + elo)) / (ehi - elo)
                pad_u = (2.0 * safe_exp - (ehi + elo)) / (ehi - elo)
                value = value + b.const(np.where(live, act_off, pad_u))
                probability = _eval_unit_poly(b, value, exp) * b.const(live)
            else:
                if factor != 1.0:
                    value = value * factor
                value = value + b.const(np.where(live, -shift * factor, safe_exp))
                if observe is not None:
                    observe('exp', value, FlatLayout(b.slots, b.slots), exp, key)
                probability = apply(b, value, exp, exact=exact) * b.const(live)
            if key is not None:
                probability = probability * key
            for iteration in range(steps + 1):
                if iteration:
                    b.stage(f'round{iteration - 1}.square')
                    probability = probability * probability
                    last = final_inv is not None and iteration == steps
                    attrs = final_inv if last else step_inv
                    name = 'final_inv' if last else f'step_inv[{iteration - 1}]'
                    divisor = 1.0
                else:
                    attrs, name, divisor = inv, 'inv', inv_scale
                lo, hi = attrs['domain']
                fuse_affine = (can_fuse and attrs['method'] in ('cheb', 'remez')
                               and _sparse_encode_safe(2.0 / ((hi - lo) * divisor), heads.size, b.slots))
                fuse_div = can_fuse and (divisor == 1.0 or _sparse_encode_safe(1.0 / divisor, heads.size, b.slots))
                first = np.zeros(b.slots)
                if fuse_affine:
                    first[heads] = 2.0 / ((hi - lo) * divisor)
                elif fuse_div:
                    first[heads] = 1.0 / divisor
                else:
                    first[heads] = 1.0
                b.stage(f'{name}.sum')
                summed = _lanes(b, probability, layout.head_stride, 1) * b.const(first)
                total = _lanes(b, summed, layout.head_stride, -1)
                if fuse_affine:
                    offset = -(hi + lo) / (hi - lo)
                    safe_u = (2.0 * _safe_domain_pad(attrs['domain']) - (hi + lo)) / (hi - lo)
                    total = total + b.const(np.where(lanes, offset, safe_u))
                    b.stage(f'{name}.inverse')
                    inverse = _eval_unit_poly(b, total, attrs, scale=(1.0 / divisor))
                else:
                    if not fuse_div and divisor != 1:
                        total = total * (1 / divisor)
                    total = total + b.const((1 - lanes) * _safe_domain_pad(attrs['domain']))
                    if observe is not None:
                        observe(name, total, FlatLayout(b.slots, b.slots), attrs, None)
                    b.stage(f'{name}.inverse')
                    inverse = apply(b, total, attrs, exact=exact)
                    inverse_result = getattr(observe, 'inverse_result', None)
                    if inverse_result is not None:
                        inverse_result(name, total, inverse)
                    if divisor != 1:
                        inverse = inverse * (1 / divisor)
                b.stage(f'{name}.normalize')
                probability = probability * inverse
            result.append(probability)
    return result, layout


def _multi_softmax_sqrt(b, xs, layout, exp, inv, mask, mask_layout, shift, inv_scale,
                        steps, step_inv, final_inv, observe):
    w_max = math.sqrt(float(layout.L))
    w_max_sq = float(layout.L)
    switch_step = max(1, steps // 2)
    can_fuse = observe is None
    result = []
    for group in range(layout.token_groups):
        key = _multi_attention_mask(b, layout, group, mask, mask_layout) if mask is not None else None
        for h_chunk in range(layout.head_chunks):
            value = xs[group * layout.head_chunks + h_chunk]
            n_heads = len(layout.head_indices(h_chunk))
            n_tok = layout.tokens_in_group(group)
            tok_ids = group * layout.tokens_per_ct + np.arange(n_tok)
            w_tok = np.sqrt(tok_ids + 1.0)
            heads = np.arange(n_tok)[:, None] * layout.stride + np.arange(n_heads) * layout.head_stride
            lanes = np.zeros(b.slots, dtype=bool)
            lanes[heads[..., None] + np.arange(layout.head_stride)] = True
            live = np.zeros(b.slots, dtype=bool)
            live_w = np.zeros(b.slots)
            for key_group in range(layout.token_groups):
                for diagonal in range(layout.ring):
                    q = _score_keys(layout, group, key_group, diagonal, 'causal')
                    positions = heads[q] + key_group * layout.ring + diagonal
                    live[positions] = True
                    live_w[positions] = w_tok[q, None]
            b.stage('exp')
            factor = 2.0**-steps
            safe_exp = _safe_domain_pad(exp['domain'])
            if can_fuse and exp['method'] in ('cheb', 'remez'):
                elo, ehi = exp['domain']
                eff_scale = factor * (2.0 / (ehi - elo))
                if eff_scale != 1.0:
                    value = value * eff_scale
                act_off = (-2.0 * shift * factor - (ehi + elo)) / (ehi - elo)
                pad_u = (2.0 * safe_exp - (ehi + elo)) / (ehi - elo)
                value = value + b.const(np.where(live, act_off, pad_u))
                probability = _eval_unit_poly(b, value, exp) * b.const(live_w)
            else:
                value = value * factor
                value = value + b.const(np.where(live, -shift * factor, safe_exp))
                if observe is not None:
                    observe('exp', value, FlatLayout(b.slots, b.slots), exp, key)
                probability = apply(b, value, exp) * b.const(live_w)
            if key is not None:
                probability = probability * key
            for iteration in range(steps + 1):
                if iteration == 0:
                    attrs, name, tok_div, scalar_div = inv, 'inv', w_tok[:, None], inv_scale
                else:
                    b.stage(f'round{iteration - 1}.square')
                    probability = probability * probability
                    last = final_inv is not None and iteration == steps
                    attrs = final_inv if last else step_inv
                    name = 'final_inv' if last else f'step_inv[{iteration - 1}]'
                    if iteration < switch_step:
                        tok_div, scalar_div = w_tok[:, None], w_max
                    elif iteration == switch_step:
                        tok_div, scalar_div = np.ones((n_tok, 1)), w_max_sq
                    else:
                        tok_div, scalar_div = np.ones((n_tok, 1)), 1.0
                post_scale = 1.0 / scalar_div
                lo, hi = attrs['domain']
                affine = 2.0 / ((hi - lo) * tok_div * scalar_div)
                divisor = 1.0 / (tok_div * scalar_div)
                use_poly = can_fuse and attrs['method'] in ('cheb', 'remez')
                fuse_affine = use_poly and _sparse_encode_safe(float(np.min(affine)), heads.size, b.slots)
                fuse_div = can_fuse and _sparse_encode_safe(float(np.min(divisor)), heads.size, b.slots)
                first = np.zeros(b.slots)
                if fuse_affine:
                    first[heads] = affine
                elif fuse_div:
                    first[heads] = divisor
                else:
                    first[heads] = 1.0 / tok_div
                b.stage(f'{name}.sum')
                summed = _lanes(b, probability, layout.head_stride, 1) * b.const(first)
                total = _lanes(b, summed, layout.head_stride, -1)
                if use_poly:
                    if not fuse_affine:
                        coeff = 2.0 / (hi - lo) if fuse_div else 2.0 / ((hi - lo) * scalar_div)
                        total = total * coeff
                    offset = -(hi + lo) / (hi - lo)
                    safe_u = (2.0 * _safe_domain_pad(attrs['domain']) - (hi + lo)) / (hi - lo)
                    total = total + b.const(np.where(lanes, offset, safe_u))
                    b.stage(f'{name}.inverse')
                    inverse = _eval_unit_poly(b, total, attrs, scale=post_scale)
                else:
                    if not fuse_div and scalar_div != 1.0:
                        total = total * post_scale
                    total = total + b.const((1 - lanes) * _safe_domain_pad(attrs['domain']))
                    if observe is not None:
                        observe(name, total, FlatLayout(b.slots, b.slots), attrs, None)
                    b.stage(f'{name}.inverse')
                    inverse = apply(b, total, attrs)
                    inverse_result = getattr(observe, 'inverse_result', None)
                    if inverse_result is not None:
                        inverse_result(name, total, inverse)
                    if post_scale != 1.0:
                        inverse = inverse * post_scale
                b.stage(f'{name}.normalize')
                probability = probability * inverse
            result.append(probability)
    return result, layout


@scope
def shuffle(b, xs, layout, index, sign):
    if isinstance(layout, MultiTokenLayout):
        if layout.feature_major:
            raise KernelError('multi_feature does not support shuffle')
        if len(index) != layout.D or (sign is not None and len(sign) != layout.D):
            raise KernelError('shuffle requires a token-width static index map')
        if layout.feature_chunks != 1:
            raise KernelError('multi-token shuffle requires a single feature chunk')
        signs = np.ones(layout.D, dtype=np.float64) if sign is None else np.asarray(sign, dtype=np.float64)
        grouped = {}
        for j, src in enumerate(index):
            source = int(src)
            if not 0 <= source < layout.D:
                raise KernelError('shuffle index out of range')
            grouped.setdefault(source - j, []).append((j, float(signs[j])))
        result = []
        for group, value in enumerate(xs):
            starts = np.arange(layout.tokens_in_group(group))[:, None] * layout.stride
            terms = []
            for shift, entries in grouped.items():
                vec = np.zeros(b.slots)
                destinations = np.array([j for j, _ in entries], dtype=np.int64)
                coefficients = np.array([c for _, c in entries], dtype=np.float64)
                vec[starts + destinations] = coefficients
                rotated = value if shift == 0 else value.rotate(shift)
                terms.append(rotated * b.const(vec))
            result.append(accumulate(terms))
        return result, layout
    if not isinstance(layout, TokenLayout) or len(index) != layout.D:
        raise KernelError('shuffle requires a token-width static index map')
    count = len(layout_blocks(layout.token))
    return [part for t in range(layout.L) for part in gather(b,
            xs[t*count:(t+1)*count], layout.token, index, sign)], layout


@scope
def select(b, xs, layout, mask, mask_layout):
    if isinstance(layout, MultiTokenLayout):
        if layout.feature_major:
            raise KernelError('multi_feature does not support select')
        if not isinstance(mask_layout, FlatLayout) or mask_layout.size != layout.L or len(mask) != 1:
            raise KernelError('multi-token select requires a single flat one-hot mask')
        if layout.feature_chunks != 1 or layout.D > layout.n // 2:
            raise KernelError('multi-token select requires a single feature chunk fitting one flat block')
        width = 1 << (layout.D - 1).bit_length()
        step_dir = 1 - layout.stride
        terms = []
        for group, value in enumerate(xs):
            n_t = layout.tokens_in_group(group)
            t0 = group * layout.tokens_per_ct
            m = mask[0] if t0 == 0 else mask[0].rotate(t0)
            n1 = max(1, math.isqrt(n_t))
            n2 = (n_t + n1 - 1) // n1
            babies = [m if j == 0 else m.rotate(j * step_dir) for j in range(n1)]
            outer = []
            for k in range(n2):
                start = k * n1
                inner = accumulate(
                    babies[j] * plain(b, 1, j * layout.stride + start)
                    for j in range(min(n1, n_t - start))
                )
                outer.append(inner.rotate(start * step_dir) if start else inner)
            scattered = accumulate(outer)
            broadcasted = _lanes(b, scattered, width, -1)
            selected = value * broadcasted
            step = layout.stride
            while step < n_t * layout.stride:
                selected = selected + selected.rotate(step)
                step *= 2
            terms.append(selected)
        combined = accumulate(terms) * plain(b, layout.D)
        return [combined], TokenLayout(layout.n, 1, layout.D)
    if not isinstance(layout, TokenLayout) or not isinstance(mask_layout, (FlatLayout, MultiFlatLayout)) or mask_layout.size != layout.L:
        raise KernelError('select requires token input and a matching one-hot mask')
    count = len(layout_blocks(layout.token))
    result = []
    mask_blocks = layout_blocks(mask_layout)
    for c, (_, _, block) in enumerate(layout_blocks(layout.token)):
        terms = []
        for t in range(layout.L):
            index, (lo, hi, _) = next((j, entry) for j, entry in enumerate(mask_blocks) if entry[0] <= t < entry[1])
            coefficient = scalar_sum(b, mask[index], t-lo, 1)
            terms.append(xs[t*count+c]*broadcast(b, coefficient, block.size))
        result.append(accumulate(terms))
    return result, TokenLayout(layout.n, 1, layout.D)
