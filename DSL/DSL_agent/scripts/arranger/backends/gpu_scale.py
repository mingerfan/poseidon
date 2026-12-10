"""Native Poseidon CKKS level and log-scale transitions."""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class NativeScaleModel:
    rns_moduli: tuple[int, ...]
    boot_in_level: int
    boot_out_level: int
    waterline: float = 40.0
    boot_scale: float = 45.0
    max_scale: float = 54.0
    min_plain_scale: float = 24.9
    min_aux_plain_scale: float = 20.0
    unit_rel_tol: float = 1e-8
    scale_tol: float = 1e-12
    boot_range_cap: float = 0.9
    max_atten_k: int = 16
    log_q: tuple[float, ...] = field(init=False, repr=False, compare=False)
    capacity: tuple[float, ...] = field(init=False, repr=False, compare=False)
    drop_table: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        log_q = tuple(math.log2(q) for q in self.rns_moduli)
        object.__setattr__(self, 'log_q', log_q)
        object.__setattr__(self, 'capacity', tuple(sum(log_q[:li + 1]) for li in range(len(log_q))))
        object.__setattr__(self, 'drop_table', {
            (li, d): sum(log_q[li - d + 1:li + 1])
            for li in range(len(log_q)) for d in (1, 2, 3) if li >= d
        })

    def dropped_scale(self, level, drops):
        if not 1 <= drops <= 3 or not self.boot_in_level <= level - drops < level < len(self.log_q):
            raise ValueError(f'Illegal drop of {drops} Q at level {level}')
        return self.drop_table[level, drops]

    def capacity_ok(self, level, scale):
        return (self.boot_in_level <= level < len(self.capacity)
                and math.isfinite(scale) and 0 <= scale and scale + 1 < self.capacity[level])

    def unit_ok(self, plain_scale, *, atten_k=0):
        if not self.min_aux_plain_scale <= plain_scale < 1020.0 or plain_scale < atten_k:
            return False
        factor = 2.0 ** (plain_scale - atten_k)
        return abs(round(factor) / factor - 1.0) <= self.unit_rel_tol

    def boot_atten_k(self, peak):
        if peak is None:
            return 0
        if not math.isfinite(peak) or peak < 0:
            raise ValueError('Expected a finite nonnegative Boot peak')
        if peak <= self.boot_range_cap:
            return 0
        if peak > math.ldexp(self.boot_range_cap, self.max_atten_k):
            return None
        k = math.ceil(math.log2(peak / self.boot_range_cap))
        return k + (math.ldexp(peak, -k) > self.boot_range_cap)

    def plan_align(self, level, scale, target):
        if abs(scale - target) <= self.scale_tol:
            return level, 0, math.inf
        return self._plan_scalar_align(level, scale, target, 0)

    def _plan_scalar_align(self, level, scale, target, atten_k):
        for drops in (1, 2, 3):
            next_level = level - drops
            if next_level < self.boot_in_level:
                break
            plain_scale = target + self.dropped_scale(level, drops) - scale
            if (self.unit_ok(plain_scale, atten_k=atten_k)
                    and self.capacity_ok(level, scale + plain_scale)
                    and self.capacity_ok(next_level, target)):
                return next_level, drops, plain_scale
        return None

    def plan_boot_align(self, level, scale, *, atten_k=0):
        if atten_k is None:
            return None
        if type(atten_k) is not int or not 0 <= atten_k <= self.max_atten_k:
            raise ValueError('Invalid Boot attenuation exponent')
        if atten_k:
            choice = self._plan_scalar_align(level, scale, self.waterline, atten_k)
        else:
            if abs(scale - self.waterline) <= self.scale_tol:
                return level, self.waterline, 0, math.inf
            if abs(scale - self.boot_scale) <= self.scale_tol:
                return level, self.boot_scale, 0, math.inf
            choice = self.plan_align(level, scale, self.waterline)
        if choice is not None:
            next_level, drops, plain_scale = choice
            return next_level, self.waterline, drops, plain_scale
        return None

    def plan_output_align(self, level, scale):
        return self.plan_boot_align(level, scale)

    def plan_mul_cp(self, level, scale):
        for target, drops in ((self.waterline, 1), (self.waterline, 2), (scale, 1)):
            next_level = level - drops
            if next_level < self.boot_in_level:
                continue
            plain_scale = target + self.dropped_scale(level, drops) - scale
            if (plain_scale >= self.min_plain_scale and self.capacity_ok(level, scale + plain_scale)
                    and self.capacity_ok(next_level, target)):
                return next_level, target, drops, plain_scale
        return None

    def plan_add_cc(self, l1, s1, l2, s2):
        if abs(s1 - s2) <= self.scale_tol:
            scale = self.waterline if abs(s1 - self.waterline) <= self.scale_tol else s1
            return min(l1, l2), scale, 0, 0
        best_key = best = None
        for target in dict.fromkeys((self.waterline, s1, s2)):
            a = self.plan_align(l1, s1, target)
            b = self.plan_align(l2, s2, target)
            if a is None or b is None:
                continue
            level, d1, d2 = min(a[0], b[0]), a[1], b[1]
            key = level, target == self.waterline, -(d1 + d2), -((d1 > 0) + (d2 > 0)), target == s1
            if best_key is None or key > best_key:
                best_key, best = key, (level, target, d1, d2)
        return best

    def _native_result(self, level, product_scale, drops):
        out_level = level - drops
        if out_level < self.boot_in_level or not self.capacity_ok(level, product_scale):
            return None
        scale = product_scale - self.dropped_scale(level, drops)
        if self.waterline <= scale <= self.max_scale and self.capacity_ok(out_level, scale):
            return scale
        return None

    def plan_mul_cc(self, l1, s1, l2, s2):
        level = min(l1, l2)
        product_scale = s1 + s2
        for drops in (1, 2):
            scale = self._native_result(level, product_scale, drops)
            if scale is not None:
                return 'native', level - drops, scale, drops, -1, 0.0, 0
        if level - 2 >= self.boot_in_level and l1 != l2:
            side, high, hs, ls = (0, l1, s1, s2) if l1 > l2 else (1, l2, s2, s1)
            target = max(self.waterline + self.dropped_scale(level, 2) - ls, 50.0)
            if target <= self.max_scale:
                choice = self.plan_align(high, hs, target)
                if choice is not None and choice[0] >= level:
                    scale = self._native_result(level, target + ls, 2)
                    if scale is not None:
                        return 'prelift_native', level - 2, scale, 2, side, target, choice[1]
        if level - 3 >= self.boot_in_level:
            plain_scale = self.waterline + self.dropped_scale(level, 3) - product_scale
            if (self.unit_ok(plain_scale) and self.capacity_ok(level, product_scale + plain_scale)
                    and self.capacity_ok(level - 3, self.waterline)):
                return 'unit', level - 3, self.waterline, 3, -1, 0.0, 0
        return None

    @staticmethod
    def rescale_latency(table, level, drops):
        return sum(table['rescale_single'][level - i] for i in range(drops))

    def align_latency(self, table, level, drops):
        return table['mul_single'][level] + self.rescale_latency(table, level, drops) if drops else 0.0

    def boot_wrapper_latency(self, table, level, drops, atten_k):
        return self.align_latency(table, level, drops) + atten_k * table['add_double'][self.boot_out_level]

    def mul_cc_latency(self, table, l1, l2, plan):
        mode, _, _, drops, side, _, lift = plan
        level = min(l1, l2)
        latency = table['mul_double'][level] + self.rescale_latency(table, level, drops)
        if mode == 'unit':
            latency += table['mul_single'][level]
        elif mode == 'prelift_native':
            latency += self.align_latency(table, (l1, l2)[side], lift)
        return latency

    def operation(self, kind, l1, s1, l2=None, s2=None, *, table=None):
        """Return a logical operation's state and priced physical operations."""
        cost = 0.0
        if kind == 'mul_cc':
            plan = self.plan_mul_cc(l1, s1, l2, s2)
            if plan is None:
                return None
            if table is not None:
                cost = self.mul_cc_latency(table, l1, l2, plan)
            return plan[1], plan[2], cost
        if kind == 'mul_cp':
            plan = self.plan_mul_cp(l1, s1)
            if plan is None:
                return None
            if table is not None:
                cost = self.align_latency(table, l1, plan[2])
            return plan[0], plan[1], cost
        if l2 is not None:
            plan = self.plan_add_cc(l1, s1, l2, s2)
            if plan is None:
                return None
            level, scale, d1, d2 = plan
            if table is not None:
                cost = (table['add_double'][level] + self.align_latency(table, l1, d1)
                        + self.align_latency(table, l2, d2))
                if kind == 'sub':
                    cost += table['negate_single'][l2]
        else:
            level, scale = l1, s1
            if table is not None:
                key = {'neg': 'negate_single', 'rot': 'rotate_single'}.get(kind, 'add_single')
                cost = table[key][level]
        return level, scale, cost
