"""R4's six-step mux convolution, BN folding, option A shortcut and residual add."""

import numpy as np

from .layout import KernelError, MuxLayout, mux_layout
from .slots import accumulate, sum_slots, sum_slots_target


def _bucket_mux_group(b, B, lin, lout, group, active, output_grid, scale, buckets):
    k, T, p = lin.k, lin.T, lin.p
    ko = lout.k
    pow2_k = not (k & (k - 1))
    pow2_T = not (T & (T - 1))
    to0, rest = divmod(p * group, ko * ko)
    ao0, bo0 = divmod(rest, ko)
    tt = to0 if pow2_T and 0 <= to0 < T else 0
    ta = ao0 % k if pow2_k and k > 1 else 0
    tb = bo0 % k if pow2_k and k > 1 else 0
    Cs = sum_slots_target(b, B, k, 1, tb) if pow2_k else sum_slots(b, B, k, 1)
    row_stride = k * lin.W
    Cs = sum_slots_target(b, Cs, k, row_stride, ta) if pow2_k else sum_slots(b, Cs, k, row_stride)
    channel_stride = k * k * lin.H * lin.W
    Cs = (sum_slots_target(b, Cs, T, channel_stride, tt) if pow2_T
          else sum_slots(b, Cs, T, channel_stride))
    out_channel_stride = ko * ko * lout.H * lout.W
    pre_g = (to0 - tt) * out_channel_stride if to0 != tt and active > 1 else 0
    if pre_g:
        Cs = Cs.rotate(-pre_g)

    for j in range(active):
        o = p * group + j
        to, rest = divmod(o, ko * ko)
        ao, bo = divmod(rest, ko)
        res_delta = ((to - tt) * out_channel_stride - pre_g
                     + (ao - ta) * (ko * lout.W) + (bo - tb) - j * lin.block)
        rot_shift = -res_delta % lin.n
        mask = np.zeros(lin.n, dtype=np.float64)
        mask[(output_grid[0, o] - res_delta) % lin.n] = 1.0 if scale is None else scale[o]
        buckets[rot_shift] = accumulate(buckets.get(rot_shift), Cs * b.const(mask))


def _sum_buckets(buckets):
    result = None
    for offset, value in sorted(buckets.items()):
        result = accumulate(result, value.rotate(offset) if offset else value)
    return result


def _conv2d_cyclic(b, x, lin, lout, weight, shift):
    n, height, width = lin.n, lin.H, lin.W
    co, ci, fh, fw = weight.shape
    page = height * width
    p_in, p_out = lin.block // page, lout.block // page
    center = (fh - 1) // 2
    translated = [[x.rotate(width * (iy - center) + ix - center) for ix in range(fw)] for iy in range(fh)]
    ys, xs = np.arange(height)[:, None], np.arange(width)[None, :]
    result = None
    for d in range(p_in):
        step_pages = d - p_in if d > p_in // 2 else d
        step = step_pages * page
        inner = None
        for iy in range(fh):
            for ix in range(fw):
                dy, dx = iy - center, ix - center
                valid = (0 <= ys + dy) & (ys + dy < height) & (0 <= xs + dx) & (xs + dx < width)
                pages = np.zeros((p_out, height, width), dtype=np.float64)
                for source in range(p_out):
                    output, channel = (source - step_pages) % p_out, source % p_in
                    if output < co and channel < ci and weight[output, channel, iy, ix] != 0.0:
                        pages[source] = weight[output, channel, iy, ix] * valid
                if np.any(pages):
                    inner = accumulate(inner, translated[iy][ix] * b.const(np.tile(pages.reshape(-1), lout.p)))
        if inner is not None:
            result = accumulate(result, inner.rotate(step) if step else inner)
    if result is None:
        result = x * b.const(np.zeros(n, dtype=np.float64))
    if shift is not None and np.any(shift):
        offset = np.zeros(n, dtype=np.float64)
        offset[lout.index_grid()] = shift[None, :, None, None]
        result = accumulate(result, b.const(offset))
    return result


def conv2d_mux(b, x, lin: MuxLayout, weight: np.ndarray, *, stride: int,
               scale: np.ndarray | None = None, shift: np.ndarray | None = None,
               factorized: bool = False, cyclic: bool = False):
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 4:
        raise KernelError("weight must have shape (Co, Ci, fh, fw)")
    Co, Ci, fh, fw = weight.shape
    if Ci != lin.C or fh != fw or fh % 2 != 1:
        raise KernelError("convolution requires matching input channels and an odd square kernel")
    if type(stride) is not int or stride not in (1, 2) or lin.H % stride or lin.W % stride:
        raise KernelError("stride must be 1 or 2 and divide H and W")
    lout = mux_layout(lin.n, Co, lin.H//stride, lin.W//stride, lin.k*stride)
    cyclic_path = (cyclic and stride == 1 and lin.k == 1 and lin.p * lin.block == lin.n
                   and lout.p * lout.block == lin.n and lout.block % lin.block == 0)
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != (Co,):
            raise KernelError("scale must have length Co")
        if factorized or cyclic_path:
            weight = weight * scale[:, None, None, None]
            scale = None
    if shift is not None:
        shift = np.asarray(shift, dtype=np.float64)
        if shift.shape != (Co,):
            raise KernelError("shift must have length Co")
    if cyclic_path:
        return _conv2d_cyclic(b, x, lin, lout, weight, shift), lout
    n, k, H, W, T, p, block = lin.n, lin.k, lin.H, lin.W, lin.T, lin.p, lin.block
    ko, Ho, Wo, po, blocko = lout.k, lout.H, lout.W, lout.p, lout.block
    center = (fh-1)//2

    # Step 1: emit every spatial translation before inspecting weight vectors.
    translated = [[x.rotate(k*k*W*(i1-center)+k*(i2-center)) for i2 in range(fw)] for i1 in range(fh)]
    grid = lin.index_grid()
    output_grid = lout.index_grid()
    ys = np.arange(H)[:, None]
    xs = np.arange(W)[None, :]
    D = None
    buckets = {}
    for group in range((Co+p-1)//p):
        # Step 2: only all-zero weight vectors and their empty groups are skipped.
        B = None
        for i1 in range(fh):
            for i2 in range(fw):
                dy, dx = i1-center, i2-center
                valid = (0 <= ys+dy) & (ys+dy < H) & (0 <= xs+dx) & (xs+dx < W)
                u = np.zeros(n, dtype=np.float64)
                active = min(p, Co-p*group)
                values = weight[p*group:p*group+active, :, i1, i2, None, None]
                u[grid[:active]] = values*valid[None, None, :, :]
                if not np.any(u):
                    continue
                B = accumulate(B, translated[i1][i2]*b.const(u))
        if B is None:
            continue
        if factorized:
            _bucket_mux_group(b, B, lin, lout, group, active, output_grid, scale, buckets)
            continue

        # Step 3: fold the two interleaved channel axes, then channel groups.
        Cs = sum_slots(b, B, k, 1)
        Cs = sum_slots(b, Cs, k, k*W)
        Cs = sum_slots(b, Cs, T, k*k*H*W)

        # Step 4: project each copy's convolution into output copy zero.
        for j in range(p):
            o = p*group+j
            if o >= Co:
                continue
            to, r = divmod(o, ko*ko)
            ao, bo = divmod(r, ko)
            delta = to*(ko*ko*Ho*Wo)+ao*(ko*Wo)+bo-j*block
            mask = np.zeros(n, dtype=np.float64)
            mask[output_grid[0, o]] = 1.0 if scale is None else scale[o]
            D = accumulate(D, Cs.rotate(-delta)*b.const(mask))

    if factorized:
        D = _sum_buckets(buckets)

    # Step 5: fill all power-of-two output copies.
    for j in range(po.bit_length()-1):
        D = accumulate(D, D.rotate(-(2**j)*blocko))

    # Step 6: apply the public shift to every output copy.
    if shift is not None and np.any(shift):
        offset = np.zeros(n, dtype=np.float64)
        offset[output_grid] = shift[None, :, None, None]
        D = accumulate(D, b.const(offset))
    return D, lout


def fold_bn(gamma, beta, mean, var, eps, conv_bias=None) -> tuple[np.ndarray, np.ndarray]:
    scale = np.asarray(gamma, dtype=np.float64)/np.sqrt(np.asarray(var, dtype=np.float64)+eps)
    shift = np.asarray(beta, dtype=np.float64)-scale*np.asarray(mean, dtype=np.float64)
    if conv_bias is not None:
        shift = shift+scale*np.asarray(conv_bias, dtype=np.float64)
    return scale, shift


def downsample_pad_mux(b, x, lin: MuxLayout, pad_before: int, pad_after: int, *,
                       factorized: bool = False):
    Co = lin.C+pad_before+pad_after
    if factorized and lin.H % 2 == lin.W % 2 == 0 and pad_before >= 0 and pad_after >= 0:
        lout = mux_layout(lin.n, Co, lin.H // 2, lin.W // 2, lin.k * 2)
        result = _downsample_bsgs(b, x, lin, lout, pad_before)
        if result is not None:
            return result, lout
    weight = np.zeros((Co, lin.C, 1, 1), dtype=np.float64)
    for c in range(lin.C):
        weight[c+pad_before, c, 0, 0] = 1.0
    return conv2d_mux(b, x, lin, weight, stride=2, factorized=factorized)


def _downsample_bsgs(b, x, lin, lout, pad_before):
    ig, og = lin.index_grid(), lout.index_grid()
    shifts = []
    for c in range(lin.C):
        diff = (ig[0, c, ::2, ::2] - og[0, c + pad_before]) % lin.n
        if not np.all(diff == diff.flat[0]):
            return None
        shifts.append(int(diff.flat[0]))

    best = None
    for g in range(1, lin.C + 1):
        if lin.C % g:
            continue
        offsets = [{(shifts[q*g + r] - shifts[r]) % lin.n for r in range(g)}
                   for q in range(lin.C // g)]
        if any(len(offset) != 1 for offset in offsets):
            continue
        base = shifts[0]
        babies = [(shift - base) % lin.n for shift in shifts[:g]]
        giants = [(next(iter(offset)) + base) % lin.n for offset in offsets]
        cost = len(set(babies) - {0}) + len(set(giants) - {0})
        if best is None or cost < best[0]:
            best = cost, babies, giants
    if best is None:
        return None

    _, babies, giants = best
    baby_vals = {0: x}
    for bs in dict.fromkeys(babies):
        if bs:
            baby_vals[bs] = x.rotate(bs)
    result = None
    for q, gs in enumerate(giants):
        masks = {}
        for r, bs in enumerate(babies):
            if bs not in masks:
                masks[bs] = np.zeros(lin.n, dtype=np.float64)
            c = q * len(babies) + r
            masks[bs][(og[0, c + pad_before] + gs) % lin.n] = 1.0
        inner = None
        for bs, mask in masks.items():
            inner = accumulate(inner, baby_vals[bs] * b.const(mask))
        result = accumulate(result, inner.rotate(gs) if gs else inner)
    for j in range(lout.p.bit_length() - 1):
        result = accumulate(result, result.rotate(-(2**j) * lout.block))
    return result


def add_mux(b, x, lx: MuxLayout, y, ly: MuxLayout):
    if lx != ly:
        raise KernelError("residual layouts must match")
    return accumulate(x, y), lx
