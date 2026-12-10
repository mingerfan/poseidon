"""Accumulation and the exact R4 SumSlots schedule."""

from contextvars import ContextVar
from functools import wraps


_current = ContextVar('arranger_public_vectors', default=None)


def scope(function):
    """Nested transformer kernels share only their current call's public data."""
    @wraps(function)
    def scoped(backend, *args, **kwargs):
        current = _current.get()
        if current is not None and current[0] is backend:
            return function(backend, *args, **kwargs)
        token = _current.set((backend, {}, {}))
        try:
            return function(backend, *args, **kwargs)
        finally:
            _current.reset(token)
    return scoped


def memoize(backend, key, factory, *, owners=()):
    current = _current.get()
    if current is None or current[0] is not backend:
        return factory()
    _, values, references = current
    for owner in owners:
        references[id(owner)] = owner
    if key not in values:
        shared = getattr(backend, 'shared_state', None)
        values[key] = factory() if shared is None else shared.kernel(key, factory, owners)
    return values[key]


def vector(backend, key, factory, *, owners=()):
    current = _current.get()
    if current is None or current[0] is not backend:
        # Existing single-call CNN kernels retain their streaming allocation.
        return factory()
    def readonly():
        value = factory()
        value.flags.writeable = False
        return value
    return memoize(backend, key, readonly, owners=owners)


def accumulate(acc, term):
    return term if acc is None else acc+term


def sum_slots(b, A, M: int, stride: int):
    if M == 1:
        return A
    L = M.bit_length()-1
    B = [A]
    for j in range(1, L+1):
        B.append(accumulate(B[j-1], B[j-1].rotate(2**(j-1)*stride)))
    C = B[L]
    for j in range(L):
        if (M//2**j) % 2 == 1:
            C = accumulate(C, B[j].rotate((M//2**(j+1))*2**(j+1)*stride))
    return C


def sum_slots_target(b, A, M: int, stride: int, target: int = 0):
    """Exact power-of-two bit-directed slot sum landing at target * stride."""
    if type(M) is not int or M < 1 or M & (M - 1):
        raise ValueError("M must be a positive power of two")
    if type(stride) is not int or type(target) is not int or not 0 <= target < M:
        raise ValueError("Expected an integer stride and a target in [0, M)")
    cur = A
    for r in range(M.bit_length() - 1):
        sign = -1 if (target >> r) & 1 else 1
        cur = accumulate(cur, cur.rotate(sign * (1 << r) * stride))
    return cur
