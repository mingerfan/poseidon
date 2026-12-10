"""R5 global spatial mean from mux slots to a single flat copy."""

import numpy as np

from .layout import FlatLayout, KernelError, MuxLayout
from .slots import accumulate, sum_slots


def mean_mux(b, x, lin: MuxLayout, *, factorized: bool = False):
    if lin.H & (lin.H-1) or lin.W & (lin.W-1):
        raise KernelError("mean_mux requires power-of-two H and W")
    B = sum_slots(b, x, lin.W, lin.k)
    B = sum_slots(b, B, lin.H, lin.k*lin.k*lin.W)
    if factorized:
        return _mean_bsgs(b, B, lin), FlatLayout(lin.n, lin.C)
    out = None
    for t in range(lin.T):
        for a in range(lin.k):
            src = t*lin.k*lin.k*lin.H*lin.W+a*lin.k*lin.W
            dst = t*lin.k*lin.k+a*lin.k
            mask = np.zeros(lin.n, dtype=np.float64)
            indices = np.arange(dst, min(dst+lin.k, lin.C))
            mask[indices] = 1/(lin.H*lin.W)
            if not np.any(mask):
                continue
            out = accumulate(out, B.rotate(src-dst)*b.const(mask))
    return out, FlatLayout(lin.n, lin.C)


def _mean_bsgs(b, B, lin):
    b_step = lin.k * lin.W - lin.k
    g_step = lin.k * lin.k * lin.H * lin.W - lin.k * lin.k
    babies = {0: B}
    out = None
    for t in range(lin.T):
        gs = t * g_step
        inner = None
        for a in range(lin.k):
            dst = t * lin.k * lin.k + a * lin.k
            if dst >= lin.C:
                continue
            if a not in babies:
                babies[a] = B.rotate(a * b_step)
            indices = np.arange(dst, min(dst + lin.k, lin.C))
            mask = np.zeros(lin.n, dtype=np.float64)
            mask[(indices + gs) % lin.n] = 1.0 / (lin.H * lin.W)
            inner = accumulate(inner, babies[a] * b.const(mask))
        if inner is not None:
            out = accumulate(out, inner.rotate(gs) if gs else inner)
    return out
