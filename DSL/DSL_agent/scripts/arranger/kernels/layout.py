"""Single-ciphertext mux slot layout from the R4 formulas."""

from dataclasses import dataclass

import numpy as np


class KernelError(Exception):
    pass


@dataclass(frozen=True)
class MuxLayout:
    n: int
    C: int
    H: int
    W: int
    k: int

    @property
    def T(self):
        return (self.C+self.k*self.k-1)//(self.k*self.k)

    @property
    def used(self):
        return self.T*self.k*self.k*self.H*self.W

    @property
    def p(self):
        return 1 << ((self.n//self.used).bit_length()-1)

    @property
    def block(self):
        return self.n//self.p

    def slot(self, c: int, y: int, x: int, copy: int = 0) -> int:
        t, r = divmod(c, self.k*self.k)
        a, b = divmod(r, self.k)
        return copy*self.block+t*(self.k*self.k*self.H*self.W)+(self.k*y+a)*(self.k*self.W)+(self.k*x+b)

    def index_grid(self) -> np.ndarray:
        copy = np.arange(self.p, dtype=np.int64)[:, None, None, None]
        c = np.arange(self.C, dtype=np.int64)[None, :, None, None]
        y = np.arange(self.H, dtype=np.int64)[None, None, :, None]
        x = np.arange(self.W, dtype=np.int64)[None, None, None, :]
        t, r = np.divmod(c, self.k*self.k)
        a, b = np.divmod(r, self.k)
        return copy*self.block+t*(self.k*self.k*self.H*self.W)+(self.k*y+a)*(self.k*self.W)+(self.k*x+b)


@dataclass(frozen=True)
class FlatLayout:
    """Flat values occupy [:size]; every slot in [size:n] must remain zero."""

    n: int
    size: int


def mux_layout(n, C, H, W, k) -> MuxLayout:
    for name, value in (("n", n), ("k", k)):
        if type(value) is not int or value < 1 or value & (value-1):
            raise KernelError(f"{name} must be a positive power of two")
    if any(type(value) is not int or value < 1 for value in (C, H, W)):
        raise KernelError("C, H and W must be positive integers")
    layout = MuxLayout(n, C, H, W, k)
    if layout.used > n:
        raise KernelError("tensor does not fit in a single ciphertext")
    return layout


def channel_slots(lay: MuxLayout, c: int) -> np.ndarray:
    return lay.index_grid()[0, c].reshape(-1)


def pack_mux(x: np.ndarray, lay: MuxLayout) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (lay.C, lay.H, lay.W):
        raise KernelError("input shape differs from mux layout")
    result = np.zeros(lay.n, dtype=np.float64)
    result[lay.index_grid()] = x[None, ...]
    return result


def unpack_mux(v: np.ndarray, lay: MuxLayout, copy: int = 0) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (lay.n,) or not 0 <= copy < lay.p:
        raise KernelError("slot vector or copy index differs from mux layout")
    return v[lay.index_grid()[copy]]


def pack_flat(v: np.ndarray, lay: FlatLayout) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (lay.size,) or not 1 <= lay.size <= lay.n:
        raise KernelError("input shape differs from flat layout")
    out = np.zeros(lay.n, dtype=np.float64)
    out[:lay.size] = v
    return out


def unpack_flat(x: np.ndarray, lay: FlatLayout) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != lay.n or not 1 <= lay.size <= lay.n:
        raise KernelError("slot array differs from flat layout")
    return x[..., :lay.size]


@dataclass(frozen=True)
class MultiMuxLayout:
    """Consecutive channel intervals, each with its own mux replication."""

    n: int
    C: int
    H: int
    W: int
    k: int

    @property
    def blocks(self):
        capacity = self.n//(self.k*self.k*self.H*self.W)*self.k*self.k
        if not capacity:
            raise KernelError("spatial tiling not supported: k²·H·W > n")
        return tuple((start, min(start+capacity, self.C),
                      mux_layout(self.n, min(capacity, self.C-start), self.H, self.W, self.k))
                     for start in range(0, self.C, capacity))

    def index_grid(self):
        return [lay.index_grid() for _, _, lay in self.blocks]


@dataclass(frozen=True)
class ConcatMuxLayout(MultiMuxLayout):
    """An ordered concatenation of valid, possibly unequal channel blocks."""

    partition_sizes: tuple[int, ...]

    @property
    def blocks(self):
        if not self.partition_sizes or sum(self.partition_sizes) != self.C:
            raise KernelError("concat partitions must sum to C")
        result, start = [], 0
        for size in self.partition_sizes:
            block = mux_layout(self.n, size, self.H, self.W, self.k)
            result.append((start, start+size, block))
            start += size
        return tuple(result)


@dataclass(frozen=True)
class MultiFlatLayout:
    n: int
    size: int

    @property
    def blocks(self):
        capacity = self.n//2
        return tuple((start, min(start+capacity, self.size),
                      FlatLayout(self.n, min(capacity, self.size-start)))
                     for start in range(0, self.size, capacity))

    def index_grid(self):
        return [np.arange(lay.size) for _, _, lay in self.blocks]


def multi_mux_layout(n, C, H, W, k):
    # Validate through the original factory without changing its behavior.
    mux_layout(n, 1, 1, 1, 1)
    if type(k) is not int or k < 1 or k & (k-1):
        raise KernelError("k must be a positive power of two")
    if any(type(value) is not int or value < 1 for value in (C, H, W)):
        raise KernelError("C, H and W must be positive integers")
    groups = n//(k*k*H*W)
    if not groups:
        raise KernelError("spatial tiling not supported: k²·H·W > n")
    return (mux_layout(n, C, H, W, k) if C <= groups*k*k
            else MultiMuxLayout(n, C, H, W, k))


def multi_flat_layout(n, size):
    mux_layout(n, 1, 1, 1, 1)
    if type(size) is not int or size < 1:
        raise KernelError("flat size must be a positive integer")
    return FlatLayout(n, size) if size <= n//2 else MultiFlatLayout(n, size)


def layout_blocks(lay):
    if isinstance(lay, (MultiMuxLayout, MultiFlatLayout, *SEQUENCE_LAYOUTS)):
        return lay.blocks
    return ((0, lay.C if isinstance(lay, MuxLayout) else lay.size, lay),)


def pack_multi(x, lay):
    x = np.asarray(x, dtype=np.float64)
    expected = (lay.C, lay.H, lay.W) if isinstance(lay, MultiMuxLayout) else (lay.size,)
    if x.shape != expected:
        raise KernelError("input shape differs from multi layout")
    pack = pack_mux if isinstance(lay, MultiMuxLayout) else pack_flat
    return [pack(x[start:end], block) for start, end, block in lay.blocks]


def unpack_multi(values, lay):
    if len(values) != len(lay.blocks):
        raise KernelError("ciphertext count differs from multi layout")
    decoded = []
    for value, (_, _, block) in zip(values, lay.blocks):
        value = np.asarray(value, dtype=np.float64)
        if isinstance(block, MuxLayout):
            decoded.append(unpack_mux(value, block) if value.ndim == 1 else
                           np.stack([unpack_mux(sample, block) for sample in value]))
        else:
            decoded.append(unpack_flat(value, block))
    axis = -3 if isinstance(lay, MultiMuxLayout) else -1
    return np.concatenate(decoded, axis=axis)


def layout_record(lay):
    from dataclasses import asdict

    kind = ('token' if isinstance(lay, TokenLayout) else
            'score' if isinstance(lay, ScoreLayout) else
            'multi_token' if isinstance(lay, MultiTokenLayout) else
            'multi_score' if isinstance(lay, MultiScoreLayout) else
            'multi_mux' if isinstance(lay, MultiMuxLayout) else
            'multi_flat' if isinstance(lay, MultiFlatLayout) else
            'mux' if isinstance(lay, MuxLayout) else 'flat')
    record = dict(kind=kind, **asdict(lay))
    if isinstance(lay, MultiTokenLayout) and not lay.feature_major:
        del record['feature_major']
    if isinstance(lay, MultiScoreLayout) and lay.head_step == 1:
        del record['head_step']
    if isinstance(lay, (MultiMuxLayout, MultiFlatLayout, *SEQUENCE_LAYOUTS)):
        record['blocks'] = [dict(start=start, end=end, layout=layout_record(block))
                            for start, end, block in lay.blocks]
    return record


def layout_from_record(record):
    fields = {key: value for key, value in record.items() if key not in ('kind', 'blocks')}
    if record['kind'] == 'multi_mux' and 'partition_sizes' in fields:
        fields['partition_sizes'] = tuple(fields['partition_sizes'])
        return ConcatMuxLayout(**fields)
    return {'mux': MuxLayout, 'flat': FlatLayout, 'token': TokenLayout, 'score': ScoreLayout,
            'multi_token': MultiTokenLayout, 'multi_score': MultiScoreLayout,
            'multi_mux': MultiMuxLayout, 'multi_flat': MultiFlatLayout}[record['kind']](**fields)


@dataclass(frozen=True)
class TokenLayout:
    """Each token owns consecutive flat blocks, each of capacity n/2."""

    n: int
    L: int
    D: int

    def __post_init__(self):
        if self.n < 2 or self.n & (self.n-1) or min(self.L, self.D) < 1:
            raise KernelError('invalid TokenLayout dimensions')

    @property
    def token(self):
        return multi_flat_layout(self.n, self.D)

    @property
    def blocks(self):
        return tuple((t*self.D+start, t*self.D+end, block)
                     for t in range(self.L) for start, end, block in layout_blocks(self.token))


@dataclass(frozen=True)
class ScoreLayout:
    """One query ciphertext, with consecutive head/key intervals."""

    n: int
    L: int
    H: int
    Lk: int

    def __post_init__(self):
        if (self.n < 2 or self.n & (self.n-1) or min(self.L, self.H, self.Lk) < 1
                or self.H*self.Lk > self.n):
            raise KernelError('attention heads/keys do not fit ScoreLayout')

    @property
    def blocks(self):
        size = self.H*self.Lk
        return tuple((t*size, (t+1)*size, FlatLayout(self.n, size)) for t in range(self.L))


def _validate_sequence_stride(n, length, stride):
    if n < 2 or n & (n - 1) or length < 1 or stride < 2 or stride > n or stride & (stride - 1):
        raise KernelError('invalid multi-token sequence dimensions or stride')


@dataclass(frozen=True)
class MultiTokenLayout:
    n: int
    L: int
    D: int
    stride: int
    feature_major: bool = False

    def __post_init__(self):
        _validate_sequence_stride(self.n, self.L, self.stride)
        if self.D < 1:
            raise KernelError('multi-token feature size must be positive')

    @property
    def row_stride(self):
        return self.n // self.stride if self.feature_major else self.stride

    @property
    def tokens_per_ct(self):
        return min(self.L, self.n // self.stride)

    @property
    def token_groups(self):
        return (self.L + self.tokens_per_ct - 1) // self.tokens_per_ct

    @property
    def feature_chunks(self):
        return (self.D + self.stride - 1) // self.stride

    def tokens_in_group(self, group):
        return min(self.tokens_per_ct, self.L - group * self.tokens_per_ct)

    @property
    def blocks(self):
        return _lane_blocks(self, self.feature_chunks)

    def slot_indices(self, block):
        group, chunk = divmod(block, self.feature_chunks)
        width = min(self.stride, self.D - chunk * self.stride)
        tokens = np.arange(self.tokens_in_group(group))[:, None]
        if self.feature_major:
            return np.arange(width)[None, :] * self.row_stride + tokens
        return tokens * self.stride + np.arange(width)


def multi_token_layout(n: int, L: int, D: int, *, stride: int | None = None,
                       feature_major: bool = False) -> MultiTokenLayout:
    if D < 1:
        raise KernelError('multi-token feature size must be positive')
    if stride is None:
        stride = min(n, 2 << (D - 1).bit_length())
    return MultiTokenLayout(n, L, D, stride, feature_major=feature_major)


@dataclass(frozen=True)
class MultiScoreLayout:
    n: int
    L: int
    H: int
    Lk: int
    stride: int
    head_stride: int
    key_ring: int | None = None
    diagonal: bool = True
    head_step: int = 1

    def __post_init__(self):
        _validate_sequence_stride(self.n, self.L, self.stride)
        ring = self.L if self.token_groups == 1 else self.tokens_per_ct
        if (self.L != self.Lk or self.H < 1 or self.key_ring not in (None, ring)
                or self.token_groups * ring > self.head_stride or self.head_stride > self.stride
                or self.stride % self.head_stride
                or not self.diagonal):
            raise KernelError('attention dimensions do not fit diagonal MultiScoreLayout')
        if self.head_step < 1 or (self.head_step > 1 and self.H % (self.heads_per_ct * self.head_step)):
            raise KernelError('invalid multi-score head step')

    @property
    def heads_per_ct(self):
        return min(self.H, self.stride // self.head_stride)

    @property
    def head_chunks(self):
        return (self.H + self.heads_per_ct - 1) // self.heads_per_ct

    def head_indices(self, h_chunk):
        if self.head_step == 1:
            return np.arange(h_chunk * self.heads_per_ct, min(self.H, (h_chunk + 1) * self.heads_per_ct))
        feature, sub = divmod(h_chunk, self.head_step)
        return (feature * self.heads_per_ct + np.arange(self.heads_per_ct)) * self.head_step + sub

    @property
    def tokens_per_ct(self):
        return min(self.L, self.n // self.stride)

    @property
    def token_groups(self):
        return (self.L + self.tokens_per_ct - 1) // self.tokens_per_ct

    @property
    def ring(self):
        return self.L if self.token_groups == 1 else self.tokens_per_ct

    def tokens_in_group(self, group):
        return min(self.tokens_per_ct, self.L - group * self.tokens_per_ct)

    @property
    def blocks(self):
        return _lane_blocks(self, self.head_chunks)

    def slot_indices(self, block):
        group, h_chunk = divmod(block, self.head_chunks)
        q = np.arange(self.tokens_in_group(group))[:, None, None]
        h = np.arange(len(self.head_indices(h_chunk)))[None, :, None]
        key_groups, in_group = np.divmod(np.arange(self.Lk), self.tokens_per_ct)
        diagonal = key_groups * self.ring + (in_group - q) % self.ring
        return q * self.stride + h * self.head_stride + diagonal


def _lane_blocks(layout, chunks):
    blocks = []
    start = 0
    for group in range(layout.token_groups):
        size = layout.tokens_in_group(group) * layout.stride
        for _ in range(chunks):
            blocks.append((start, start + size, FlatLayout(layout.n, size)))
            start += size
    return tuple(blocks)


def multi_score_layout(n, L, H, Lk):
    head_stride = 1 << (Lk - 1).bit_length()
    stride = 1 << (H * head_stride - 1).bit_length()
    return MultiScoreLayout(n, L, H, Lk, max(2, stride), head_stride)


MULTI_SEQUENCE_LAYOUTS = (MultiTokenLayout, MultiScoreLayout)
SEQUENCE_LAYOUTS = (TokenLayout, ScoreLayout, *MULTI_SEQUENCE_LAYOUTS)


def pack_sequence(value, layout):
    value = np.asarray(value, dtype=np.float64)
    if isinstance(layout, MULTI_SEQUENCE_LAYOUTS):
        is_token = isinstance(layout, MultiTokenLayout)
        expected = (layout.L, layout.D) if is_token else (layout.H, layout.L, layout.Lk)
        if value.shape != expected:
            raise KernelError('input shape differs from multi-token sequence layout')
        return [_pack_lanes(value, layout, block) for block in range(len(layout.blocks))]
    if isinstance(layout, TokenLayout):
        if value.shape != (layout.L, layout.D):
            raise KernelError('input shape differs from TokenLayout')
        return [pack_flat(value[t, start:end], block) for t in range(layout.L)
                for start, end, block in layout_blocks(layout.token)]
    if value.shape != (layout.H, layout.L, layout.Lk):
        raise KernelError('input shape differs from ScoreLayout')
    return [pack_flat(value[:, t, :].reshape(-1), FlatLayout(layout.n, layout.H*layout.Lk))
            for t in range(layout.L)]


def unpack_sequence(values, layout):
    if len(values) != len(layout.blocks):
        raise KernelError('ciphertext count differs from sequence layout')
    if isinstance(layout, MULTI_SEQUENCE_LAYOUTS):
        return _unpack_lanes(values, layout)
    if isinstance(layout, TokenLayout):
        count = len(layout_blocks(layout.token))
        return np.stack([np.concatenate([np.asarray(values[t*count+i])[..., :block.size]
                        for i, (_, _, block) in enumerate(layout_blocks(layout.token))], axis=-1)
                        for t in range(layout.L)], axis=-2)
    return np.stack([np.asarray(value)[..., :layout.H*layout.Lk].reshape(
                     np.asarray(value).shape[:-1]+(layout.H, layout.Lk))
                     for value in values], axis=-2)


def _pack_lanes(value, layout, block):
    slots = layout.slot_indices(block)
    row = np.zeros(layout.n, dtype=value.dtype)
    if isinstance(layout, MultiTokenLayout):
        group, chunk = divmod(block, layout.feature_chunks)
        start = group * layout.tokens_per_ct
        feature = chunk * layout.stride
        row[slots] = value[start:start + slots.shape[0], feature:feature + slots.shape[1]]
    else:
        group, h_chunk = divmod(block, layout.head_chunks)
        start = group * layout.tokens_per_ct
        row[slots] = value[layout.head_indices(h_chunk), start:start + slots.shape[0], :].transpose(1, 0, 2)
    return row


def _unpack_lanes(values, layout):
    first = np.asarray(values[0])
    is_token = isinstance(layout, MultiTokenLayout)
    shape = (layout.L, layout.D) if is_token else (layout.H, layout.L, layout.Lk)
    result = np.empty(first.shape[:-1] + shape, dtype=first.dtype)
    for block, value in enumerate(values):
        slots = layout.slot_indices(block)
        value = np.asarray(value)
        if value.shape != first.shape or value.shape[-1] != layout.n:
            raise KernelError('ciphertext shape differs from multi-token sequence layout')
        padding = np.ones(layout.n, dtype=bool)
        padding[slots] = False
        if np.any(value[..., padding] != 0.0):
            raise KernelError('multi-token sequence padding must be zero')
        if is_token:
            group, chunk = divmod(block, layout.feature_chunks)
            start = group * layout.tokens_per_ct
            feature = chunk * layout.stride
            result[..., start:start + slots.shape[0], feature:feature + slots.shape[1]] = value[..., slots]
        else:
            group, h_chunk = divmod(block, layout.head_chunks)
            start = group * layout.tokens_per_ct
            result[..., layout.head_indices(h_chunk), start:start + slots.shape[0], :] = (
                value[..., slots].swapaxes(-3, -2))
    return result
