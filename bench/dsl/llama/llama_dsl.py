#!/usr/bin/env python3
"""
LLaMA-3.1-8B Hybrid DSL Frontend, Explicit Physical CKKS Lowering & RuntimePlan V8 Emitter.

Pure-SSA V8 RuntimePlan architecture:
  - Uses RuntimePlan V8 (`format_version: 8`) with `ValueKind::Buffer` (`kind: "buffer"`)
    so ALL multi-output packed GPU ops (`llama.boot_pair`, `llama.fast_linear_bf16`,
    `llama.qk_pair`, `llama.av_four`, `llama.softmax_pair_dsl`, `llama.swiglu_pair_dsl`)
    communicate strictly via explicit SSA Buffer -> `llama.extract_tile` -> `Release` edges
    with ZERO hidden runner side-channels.
  - Residual connections use standard V8 `mod_switch` + `add_cc` instructions directly.
  - Nonlinear algorithms & Chebyshev BSGS decomposition trees are computed in Python DSL
    and serialized into `llama-manifest.json`, enabling rapid zero-recompile GPU iteration.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import numpy as np


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")


def sha256_prefixed(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def parse_r20_fixture(path: Path) -> tuple[list[int], list[int]]:
    """Exact match to cerium_source::parameters_from_fixture (drops prime index 8 -> Q49/P25)."""
    tokens = path.read_text().split()
    if len(tokens) < 3 or tokens[0] != "RELU_PRECISION_V1":
        raise ValueError(f"invalid fixture header in {path}")
    nq, np_ = int(tokens[1]), int(tokens[2])
    if nq != 50 or np_ != 25 or len(tokens) < 3 + nq + np_:
        raise ValueError(f"expected Q50/P25 fixture in {path}")
    q, p = [], []
    for i in range(nq + np_):
        prime = int(tokens[3 + i])
        if i == 8:
            continue
        (q if i < nq else p).append(prime)
    return q, p


def chebyshev_fit(fn, a: float, b: float, degree: int, n_samples: int = 4096) -> list[float]:
    k = np.arange(n_samples, dtype=np.float64)
    u = np.cos(np.pi * (k + 0.5) / n_samples)
    x = 0.5 * (b - a) * u + 0.5 * (a + b)
    y = fn(x)
    T = np.cos(np.outer(np.arange(degree + 1, dtype=np.float64), np.pi * (k + 0.5) / n_samples))
    c = (2.0 / n_samples) * (T @ y)
    c[0] *= 0.5
    return [float(v) for v in c]


def chebyshev_fit_even(a: float, b: float, degree: int, n_samples: int = 4096) -> list[float]:
    """Fit even Chebyshev polynomial of SiLU(x) - 0.5*x in w = T_2(x/M), returning [c_0, c_2, ..., c_{2k}]."""
    k = np.arange(n_samples, dtype=np.float64)
    u = np.cos(np.pi * (k + 0.5) / n_samples)
    x = 0.5 * (b - a) * u + 0.5 * (a + b)
    y = x / (1.0 + np.exp(-x)) - 0.5 * x
    even_degs = np.arange(0, degree + 1, 2, dtype=np.float64)
    T = np.cos(np.outer(even_degs, np.pi * (k + 0.5) / n_samples))
    c = (2.0 / n_samples) * (T @ y)
    c[0] *= 0.5
    return [float(v) for v in c]


def cheb_split(c: list[float], m: int) -> tuple[list[float], list[float]]:
    """Exact Chebyshev division: sum c_k T_k(u) = R(u) + T_m(u) * Q(u), deg(R) < m."""
    c = [float(v) for v in c]
    if len(c) <= m:
        return c, []
    R = list(c[:m])
    Q = [0.0] * (len(c) - m)
    Q[0] = c[m]
    for k in range(1, len(c) - m):
        Q[k] += 2.0 * c[m + k]
        R[m - k] -= c[m + k]
    return R, Q


def build_cheb_bsgs_tree(c: list[float], baby_max: int = 8) -> dict[str, Any]:
    """Recursively decompose Chebyshev coeffs into a minimal-depth BSGS tree (m = 32, 16, 8)."""
    # Strip trailing exact zeros
    while len(c) > 1 and abs(c[-1]) < 1e-18:
        c = c[:-1]
    if len(c) <= baby_max:
        return dict(kind="leaf", coeffs=c)
    # Largest power of 2 < len(c)
    m = 1
    while (m << 1) < len(c):
        m <<= 1
    R, Q = cheb_split(c, m)
    if not Q:
        return build_cheb_bsgs_tree(R, baby_max)
    return dict(
        kind="node",
        m=m,
        left=build_cheb_bsgs_tree(R, baby_max),
        right=build_cheb_bsgs_tree(Q, baby_max),
    )


@dataclass
class LayerNonlinearConfig:
    layer: int
    # RMSNorm
    rms_mode: str = "cerium_fast"  # cerium_fast
    rms_newton: int = 10           # 10 (Cerium) | 9 (Boot after step 9 -> periodic inv_div & high-Q exit!)
    rms_periodic_fast: bool = False
    rms_attn_q: int = 14
    rms_ffn_0b_q: int = 19         # 19 (V5) | 17 for deg30 & 18 for deg46/62 (V6 opt)
    linear_up_q: int = 0           # 0 = share norm2 Q; 13 = drop norm2 to Q13 (P14) for linear_up!
    rms_divisor_t0: float = 0.01
    rms_divisor_rest: float = 0.01
    # Softmax
    softmax_mode: str = "cerium_fast"  # cerium_fast | g3g3f3_3boot | g3g3f3_3boot_b8
    softmax_batch: int = 2             # 2 (paired) | 8 (8-lane batched GPU!)
    softmax_max_scale: float = 80.0
    softmax_max_bias: float = 0.0
    softmax_inv_mode: int = 2          # 2: 2-boot(6N), 1: 1-boot(6N)
    # SwiGLU / SiLU
    silu_mode: str = "cerium_1boot"    # cerium_1boot | cheb_bsgs_1boot | cheb_even_1boot | cheb_even_0boot
    silu_batch: int = 2                # 2 (paired) | 8 (8-lane batched GPU!)
    silu_domain_m: float = 12.0
    silu_degree: int = 31
    silu_prec_d: int = 2               # 2: full 60-bit rescale, 1: fast 30-bit rescale (0-Boot)
    silu_tree: dict[str, Any] = field(default_factory=dict)


def default_layer_config(
    layer: int,
    preset: str = "cerium_fast",
    calib_gate_max: float | None = None,
) -> LayerNonlinearConfig:
    cfg = LayerNonlinearConfig(layer=layer)
    if layer > 28:
        cfg.rms_divisor_t0 = 2.0
        cfg.rms_divisor_rest = 2.0
    elif layer >= 2:
        cfg.rms_divisor_t0 = 2.0
        cfg.rms_divisor_rest = 0.01
    else:
        cfg.rms_divisor_t0 = 0.01
        cfg.rms_divisor_rest = 0.01

    if preset == "cerium_fast":
        # Exact Run B equivalent (148 Boots: 120 primary + 28 silu, 21.15s on A800)
        cfg.rms_mode = "cerium_fast"
        cfg.rms_newton = 10
        cfg.softmax_mode = "cerium_fast"
        cfg.softmax_inv_mode = 2
        cfg.silu_mode = "cerium_1boot"
    elif preset == "dsl_fast_v1":
        # 32-layer held-out PROVEN better-than-Cerium accuracy:
        #  - Softmax: 3-stage deg-7 (g3->g3->f3) packed 2 rounds/Boot (3 max Boots/lane instead of 7!
        #    Saves 32 paired Boots + 25% sign math!) + 1-Boot inv_sqrt2 (saves 8 paired Boots!)
        #    => Softmax Boots drop from 96 -> 56!
        #  - SiLU: 1-Boot full-60-bit BSGS Chebyshev deg-31/47 (11 CC mults vs ~65 in 3-branch sign!
        #    32L held-out PPL 4.177 vs Cerium 4.241!)
        #  - RMSNorm: Cerium fast 10-Newton (or 9-Newton saving 2 Boots)
        cfg.rms_mode = "cerium_fast"
        cfg.rms_newton = 10
        cfg.softmax_mode = "g3g3f3_3boot"
        cfg.softmax_max_scale = 80.0
        cfg.softmax_max_bias = 0.0
        cfg.softmax_inv_mode = 1
        m_est = (calib_gate_max * 1.8) if calib_gate_max is not None else (12.0 if layer == 0 else 20.0)
        m_est = max(10.0, m_est)
        if m_est <= 30.0:
            deg = 31 if m_est <= 15.0 else 47
            cfg.silu_mode = "cheb_bsgs_1boot"
            cfg.silu_domain_m = m_est
            cfg.silu_degree = deg
            coeffs = chebyshev_fit(lambda z: z / (1.0 + np.exp(-z)), -m_est, m_est, deg)
            cfg.silu_tree = build_cheb_bsgs_tree(coeffs, baby_max=8)
        else:
            cfg.silu_mode = "cerium_1boot"
    elif preset == "dsl_fast_v2_0boot_silu":
        # Ultra-aggressive: dsl_fast_v1 Softmax (56 Boots) + ZERO-Boot 30-bit BSGS Chebyshev deg-31 SiLU (0 Boots!)
        # Total Block Boots: 148 -> ONLY 80 Boots!!
        cfg = default_layer_config(layer, "dsl_fast_v1", calib_gate_max=calib_gate_max)
        if cfg.silu_mode == "cheb_bsgs_1boot" and cfg.silu_degree <= 31:
            cfg.silu_mode = "cheb_bsgs_0boot"
            cfg.silu_prec_d = 1
    elif preset == "dsl_fast_v2_0boot_60b":
        # Ultra-aggressive + FULL 60-bit precision: Softmax (56 Boots) + ZERO-Boot 60-bit BSGS Chebyshev deg-31 SiLU!
        # Snap domain_m so (2^20 / domain_m) is an exact integer (0-drop exact scale 2^40 -> 2^60!).
        cfg = default_layer_config(layer, "dsl_fast_v1", calib_gate_max=calib_gate_max)
        if cfg.silu_mode == "cheb_bsgs_1boot" and cfg.silu_degree <= 31:
            cfg.silu_mode = "cheb_bsgs_0boot"
            cfg.silu_prec_d = 2
            m_exact = float(1 << 20) / float(round((1 << 20) / cfg.silu_domain_m))
            cfg.silu_domain_m = m_exact
            coeffs = chebyshev_fit(lambda z: z / (1.0 + np.exp(-z)), -m_exact, m_exact, cfg.silu_degree)
            cfg.silu_tree = build_cheb_bsgs_tree(coeffs, baby_max=8)
    elif preset in (
        "dsl_fast_v2_batch", "dsl_fast_v3_0boot_30b", "dsl_fast_v3_0boot_60b",
        "dsl_fast_v4_100boot_std", "dsl_fast_v4_72boot",
        "dsl_fast_v5_100boot_std", "dsl_fast_v5_72boot_30b", "dsl_fast_v5_72boot_60b",
    ):
        # 8-lane Batched 3-stage Softmax + 8-lane Batched EVEN BSGS Chebyshev SiLU (ONLY 8 CC mults for deg-30!)
        #  - dsl_fast_v5_*: adds periodic-inv_div fast RMSNorm (N9+Boot -> -45s across 32L!) + tight [0,75] 0-Boot inv_sqrt2!
        #    * dsl_fast_v5_100boot_std: 100 Boots/L (1-Boot full 60-bit EVEN Cheb30/46, 100% standard keys!)
        #    * dsl_fast_v5_72boot_30b:   72 Boots/L (0-Boot 30-bit EVEN Cheb30, P=19 dnum=1)
        #    * dsl_fast_v5_72boot_60b:   72 Boots/L (0-Boot FULL 60-BIT EVEN Cheb30, P=24 dnum=1 — ZERO 30-bit SiLU noise!)
        cfg.rms_mode = "cerium_fast"
        cfg.rms_periodic_fast = preset.startswith("dsl_fast_v5_")
        cfg.rms_newton = 9 if cfg.rms_periodic_fast else 10
        cfg.softmax_mode = "g3g3f3_3boot_b8"
        cfg.softmax_batch = 8
        cfg.softmax_max_scale = 80.0
        cfg.softmax_max_bias = 0.0
        cfg.softmax_inv_mode = 0 if preset in (
            "dsl_fast_v4_100boot_std", "dsl_fast_v4_72boot",
            "dsl_fast_v5_100boot_std", "dsl_fast_v5_72boot_30b", "dsl_fast_v5_72boot_60b",
        ) else 1
        m_est = (calib_gate_max * 1.8) if calib_gate_max is not None else (12.0 if layer == 0 else 20.0)
        m_est = max(10.0, m_est)
        if m_est <= 30.0:
            deg = 30 if m_est <= 15.0 else 46
            cfg.silu_batch = 8
            cfg.silu_degree = deg
            if preset in ("dsl_fast_v3_0boot_60b", "dsl_fast_v5_72boot_60b") and deg <= 30:
                cfg.silu_mode = "cheb_even_0boot"
                cfg.silu_prec_d = 2
                m_est = float(1 << 20) / float(round((1 << 20) / m_est))
            elif preset in ("dsl_fast_v3_0boot_30b", "dsl_fast_v4_72boot", "dsl_fast_v5_72boot_30b") and deg <= 30:
                cfg.silu_mode = "cheb_even_0boot"
                cfg.silu_prec_d = 1
            else:
                cfg.silu_mode = "cheb_even_1boot"
                cfg.silu_prec_d = 2
            cfg.silu_domain_m = m_est
            even_coeffs = chebyshev_fit_even(-m_est, m_est, deg)
            cfg.silu_tree = build_cheb_bsgs_tree(even_coeffs, baby_max=4)
        else:
            cfg.silu_mode = "cerium_1boot"
            cfg.silu_batch = 2
    elif preset in (
        "dsl_fast_v6_72boot", "dsl_fast_v6_30L_opt", "dsl_fast_v6_31L_opt",
        "dsl_fast_v6_test_0b_deg46", "dsl_fast_v6_test_0b_deg62",
    ):
        # V6: Bug-fixed BSGS tree alignment + 0-Boot 30-bit EVEN Cheb deg-30/46/62 + P14 linear_up & attn_q=13!
        #   - dsl_fast_v6_72boot:  30/32 layers 0-Boot, V5 Q-levels (baseline comparison)
        #   - dsl_fast_v6_30L_opt: 30/32 layers 0-Boot (L30/L31 cerium, 2360 Boots), attn_q=13, gate_q=17/18, up_q=13!
        #   - dsl_fast_v6_31L_opt: 31/32 layers 0-Boot (only L31 cerium, 2332 Boots), attn_q=13, gate_q=17/18, up_q=13!
        is_opt = preset in ("dsl_fast_v6_30L_opt", "dsl_fast_v6_31L_opt", "dsl_fast_v6_test_0b_deg46", "dsl_fast_v6_test_0b_deg62")
        cfg.rms_mode = "cerium_fast"
        cfg.rms_periodic_fast = True
        cfg.rms_newton = 9
        cfg.rms_attn_q = 14
        cfg.softmax_mode = "g3g3f3_3boot_b8"
        cfg.softmax_batch = 8
        cfg.softmax_max_scale = 80.0
        cfg.softmax_max_bias = 0.0
        cfg.softmax_inv_mode = 0
        m_est = (calib_gate_max * 1.8) if calib_gate_max is not None else (12.0 if layer == 0 else 20.0)
        m_est = max(10.0, m_est)
        if preset == "dsl_fast_v6_test_0b_deg46":
            m_est, deg = 20.0, 46
            cfg.silu_mode = "cheb_even_0boot"
            cfg.silu_prec_d = 1
            cfg.silu_batch = 8
            cfg.silu_degree = deg
            cfg.silu_domain_m = m_est
            cfg.rms_ffn_0b_q = 19
            cfg.linear_up_q = 13
            cfg.silu_tree = build_cheb_bsgs_tree(chebyshev_fit_even(-m_est, m_est, deg), baby_max=4)
        elif preset == "dsl_fast_v6_test_0b_deg62":
            m_est, deg = 42.0, 62
            cfg.silu_mode = "cheb_even_0boot"
            cfg.silu_prec_d = 1
            cfg.silu_batch = 8
            cfg.silu_degree = deg
            cfg.silu_domain_m = m_est
            cfg.rms_ffn_0b_q = 19
            cfg.linear_up_q = 13
            cfg.silu_tree = build_cheb_bsgs_tree(chebyshev_fit_even(-m_est, m_est, deg), baby_max=4)
        else:
            max_cheb_m = 45.0 if preset == "dsl_fast_v6_31L_opt" else 35.0
            if m_est <= max_cheb_m:
                deg = 30 if m_est <= 15.0 else (46 if m_est <= 25.0 else 62)
                cfg.silu_mode = "cheb_even_0boot"
                cfg.silu_prec_d = 1
                cfg.silu_batch = 8
                cfg.silu_degree = deg
                cfg.silu_domain_m = m_est
                if is_opt:
                    cfg.rms_ffn_0b_q = 18 if deg <= 30 else 19
                    cfg.linear_up_q = 13
                cfg.silu_tree = build_cheb_bsgs_tree(chebyshev_fit_even(-m_est, m_est, deg), baby_max=4)
            else:
                cfg.silu_mode = "cerium_1boot"
                cfg.silu_batch = 2
    elif preset == "dsl_fast_v1_silu_only":
        # Controlled ablation: Cerium Softmax + 1-Boot BSGS Chebyshev SiLU
        cfg = default_layer_config(layer, "cerium_fast", calib_gate_max=calib_gate_max)
        v1 = default_layer_config(layer, "dsl_fast_v1", calib_gate_max=calib_gate_max)
        cfg.silu_mode = v1.silu_mode
        cfg.silu_domain_m = v1.silu_domain_m
        cfg.silu_degree = v1.silu_degree
        cfg.silu_tree = v1.silu_tree
    elif preset == "dsl_fast_v1_sm_only":
        # Controlled ablation: 3-max-Boot g3->g3->f3 Softmax + Cerium 1-Boot SiLU
        cfg = default_layer_config(layer, "cerium_fast", calib_gate_max=calib_gate_max)
        cfg.softmax_mode = "g3g3f3_3boot"
        cfg.softmax_inv_mode = 1
    else:
        raise ValueError(f"unknown preset: {preset}")
    return cfg


class LlamaV8Lowering:
    """Builds a PlanVerifier-clean RuntimePlan V8 + OperatorSpec V2 + llama-manifest.json."""

    def __init__(
        self,
        q_primes: list[int],
        p_primes: list[int],
        *,
        layers: int = 1,
        preset: str = "cerium_fast",
        valid_tokens: int = 38,
        calib_gate_max: list[float] | None = None,
    ):
        self.q_primes = q_primes
        self.p_primes = p_primes
        self.layers = layers
        self.preset = preset
        self.valid_tokens = valid_tokens
        self.context_id = "llama31-8b-q49-p25"
        self.degree = 65536
        self.slots = 32768
        self.device = dict(kind="device", rank=0, index=0)
        self.host = dict(kind="host", rank=0)

        self.values: list[dict[str, Any]] = []
        self.initialization: list[dict[str, Any]] = []
        self.execution: list[dict[str, Any]] = []
        self.external_inputs: list[str] = []
        self.api_calls: list[dict[str, Any]] = []
        self.layer_configs: list[LayerNonlinearConfig] = [
            default_layer_config(
                l,
                preset,
                calib_gate_max=(calib_gate_max[l] if calib_gate_max and l < len(calib_gate_max) else None),
            )
            for l in range(layers)
        ]

    def _add_ct(self, *, level: int, scale_log2: float, place: dict[str, Any] | None = None, components: int = 2) -> str:
        vid = str(len(self.values))
        self.values.append(
            dict(
                id=vid,
                kind="ciphertext",
                place=self.device if place is None else place,
                context=self.context_id,
                level=int(level),
                scale_log2=float(scale_log2),
                ntt=True,
                components=int(components),
            )
        )
        return vid

    def _add_buf(self, *, buffer_bytes: int, layout: str) -> str:
        vid = str(len(self.values))
        self.values.append(
            dict(
                id=vid,
                kind="buffer",
                place=self.device,
                context=self.context_id,
                level=0,
                scale_log2=0.0,
                ntt=False,
                components=0,
                buffer_bytes=str(int(buffer_bytes)),
                buffer_layout=layout,
            )
        )
        return vid

    def _compute(self, op: str, inputs: list[str], out_id: str, attrs: dict[str, Any] | None = None) -> str:
        row: dict[str, Any] = dict(kind="compute", op=op, inputs=list(inputs), output=out_id, place=self.device)
        if attrs is not None:
            row["attrs"] = attrs
        self.execution.append(row)
        return out_id

    def _apicall_ct(self, callee: str, inputs: list[str], *, level: int, scale_log2: float, meta: dict[str, Any]) -> str:
        call_id = len(self.api_calls)
        self.api_calls.append(dict(call_id=call_id, callee=callee, **meta))
        out = self._add_ct(level=level, scale_log2=scale_log2)
        return self._compute("ApiCall", inputs, out, attrs=dict(callee=callee, call_id=str(call_id)))

    def _apicall_buf(self, callee: str, inputs: list[str], *, buffer_bytes: int, layout: str, meta: dict[str, Any]) -> str:
        call_id = len(self.api_calls)
        self.api_calls.append(dict(call_id=call_id, callee=callee, **meta))
        out = self._add_buf(buffer_bytes=buffer_bytes, layout=layout)
        return self._compute("ApiCall", inputs, out, attrs=dict(callee=callee, call_id=str(call_id)))

    def _extract_tiles(self, buf_id: str, count: int, *, level: int, scale_log2: float, tag: str) -> list[str]:
        outs = []
        for idx in range(count):
            outs.append(
                self._apicall_ct(
                    "llama.extract_tile",
                    [buf_id],
                    level=level,
                    scale_log2=scale_log2,
                    meta=dict(index=idx, count=count, tag=tag),
                )
            )
        return outs

    def _ct_bytes(self, q_count: int) -> int:
        return 2 * q_count * self.degree * 4

    def _boot_pair(self, a: str, b: str, *, profile: str, tag: str) -> list[str]:
        buf = self._apicall_buf(
            "llama.boot_pair",
            [a, b],
            buffer_bytes=2 * self._ct_bytes(27),
            layout="llama_ct_vec_2",
            meta=dict(profile=profile, tag=tag),
        )
        return self._extract_tiles(buf, 2, level=26, scale_log2=50.0, tag=tag)

    def _emit_linear(
        self,
        inputs: list[str],
        *,
        layer: int,
        proj: str,
        in_width: int,
        out_width: int,
        out_level: int,
        use_o_col_perm: bool = False,
        with_rope: bool = False,
        release_babies_after: bool = False,
    ) -> list[str]:
        nout = out_width // 256
        buf = self._apicall_buf(
            "llama.fast_linear_bf16",
            inputs,
            buffer_bytes=nout * self._ct_bytes(out_level + 1),
            layout=f"llama_ct_vec_{nout}",
            meta=dict(
                layer=layer,
                proj=proj,
                in_width=in_width,
                out_width=out_width,
                use_o_col_perm=use_o_col_perm,
                with_rope=with_rope,
                release_babies_after=release_babies_after,
            ),
        )
        return self._extract_tiles(buf, nout, level=out_level, scale_log2=40.0, tag=f"L{layer}.{proj}")

    def _emit_rmsnorm(self, x_tiles: list[str], *, layer: int, which: str, cfg: LayerNonlinearConfig) -> list[str]:
        # Pure-SSA paired input refresh (8 physical Boots for 16 tiles)
        refreshed: list[str] = []
        for i in range(0, 16, 2):
            refreshed.extend(self._boot_pair(x_tiles[i], x_tiles[i + 1], profile="llama-r8192", tag=f"L{layer}.{which}.in{i}"))
        high_q_target = 0
        if which == "ffn_rms" and cfg.silu_mode in ("cheb_bsgs_0boot", "cheb_even_0boot"):
            high_q_target = 24 if cfg.silu_prec_d == 2 else cfg.rms_ffn_0b_q
        elif cfg.rms_periodic_fast:
            # Boot after step 9 (exact same 4 RMS Boots!) -> y @ Q27 -> 1-prime rescale inv_div -> periodic gamma!
            high_q_target = cfg.rms_attn_q
        out_lvl = (high_q_target - 1) if high_q_target > 0 else 13
        buf = self._apicall_buf(
            "llama.rms_norm_after_boot",
            refreshed,
            buffer_bytes=16 * self._ct_bytes(out_lvl + 1),
            layout="llama_ct_vec_16",
            meta=dict(
                layer=layer,
                which=which,
                rms_mode=cfg.rms_mode,
                rms_newton=(9 if high_q_target > 0 else cfg.rms_newton),
                high_q_target=high_q_target,
                divisor_t0=cfg.rms_divisor_t0,
                divisor_rest=cfg.rms_divisor_rest,
                valid_tokens=self.valid_tokens,
            ),
        )
        return self._extract_tiles(buf, 16, level=out_lvl, scale_log2=40.0, tag=f"L{layer}.{which}")

    def build_block(self, state: list[str], mask_dev: str, layer: int) -> list[str]:
        cfg = self.layer_configs[layer]

        # 1. Attention RMSNorm
        norm1 = self._emit_rmsnorm(state, layer=layer, which="attn_rms", cfg=cfg)

        # 2. Q / K / V BF16 Linear Projections (baby steps shared across Q, K, V!)
        q_lvl = self.values[int(norm1[0])]["level"] - 1
        q = self._emit_linear(norm1, layer=layer, proj="q", in_width=4096, out_width=4096, out_level=q_lvl, with_rope=True)
        k = self._emit_linear(norm1, layer=layer, proj="k", in_width=4096, out_width=1024, out_level=q_lvl, with_rope=True)
        v = self._emit_linear(norm1, layer=layer, proj="v", in_width=4096, out_width=1024, out_level=q_lvl, release_babies_after=True)

        # 3. GQA QK pairs (8 pairs -> 16 score tiles)
        scores: list[str] = []
        for i in range(0, 16, 2):
            buf = self._apicall_buf(
                "llama.qk_pair",
                [q[i], q[i + 1], k[i // 4]],
                buffer_bytes=2 * self._ct_bytes(q_lvl - 3),
                layout="llama_ct_vec_2",
                meta=dict(layer=layer, pair_index=i // 2, fast_attention=True),
            )
            scores.extend(self._extract_tiles(buf, 2, level=q_lvl - 4, scale_log2=40.0, tag=f"L{layer}.qk.{i}"))

        # 4. Softmax (2-lane paired or 8-lane batched -> 16 prob tiles)
        probs: list[str] = []
        sm_b = cfg.softmax_batch
        for i in range(0, 16, sm_b):
            callee = "llama.softmax_batch_dsl" if sm_b > 2 else "llama.softmax_pair_dsl"
            buf = self._apicall_buf(
                callee,
                scores[i : i + sm_b] + [mask_dev],
                buffer_bytes=sm_b * self._ct_bytes(13),
                layout=f"llama_ct_vec_{sm_b}",
                meta=dict(
                    layer=layer,
                    batch_index=i // sm_b,
                    batch_size=sm_b,
                    softmax_mode=cfg.softmax_mode,
                    max_scale=cfg.softmax_max_scale,
                    max_bias=cfg.softmax_max_bias,
                    inv_mode=cfg.softmax_inv_mode,
                ),
            )
            probs.extend(self._extract_tiles(buf, sm_b, level=12, scale_log2=40.0, tag=f"L{layer}.sm.{i}"))

        # 5. GQA AV four-batches (4 KV groups -> 16 attention tiles)
        attn: list[str] = []
        for i in range(0, 16, 4):
            buf = self._apicall_buf(
                "llama.av_four",
                [probs[i], probs[i + 1], probs[i + 2], probs[i + 3], v[i // 4]],
                buffer_bytes=4 * self._ct_bytes(8),
                layout="llama_ct_vec_4",
                meta=dict(layer=layer, group_index=i // 4, fast_attention=True),
            )
            attn.extend(self._extract_tiles(buf, 4, level=7, scale_log2=40.0, tag=f"L{layer}.av.{i}"))

        # 6. O Projection + Standard V8 `mod_switch` + `add_cc` Residual!
        o_proj = self._emit_linear(
            attn, layer=layer, proj="o", in_width=4096, out_width=4096,
            out_level=6, use_o_col_perm=True, release_babies_after=True,
        )
        res1: list[str] = []
        for i in range(16):
            o_d = self._compute("mod_switch", [o_proj[i]], self._add_ct(level=5, scale_log2=40.0), attrs=dict(target_level=5))
            res1.append(self._compute("add_cc", [state[i], o_d], self._add_ct(level=5, scale_log2=40.0)))

        # 7. FFN RMSNorm
        norm2 = self._emit_rmsnorm(res1, layer=layer, which="ffn_rms", cfg=cfg)

        # 8. Gate & Up BF16 Linear Projections
        g_lvl = self.values[int(norm2[0])]["level"] - 1
        if cfg.linear_up_q > 0 and self.values[int(norm2[0])]["level"] > (cfg.linear_up_q - 1):
            # Gate runs at high Q (17/18); Up only needs Q=12 output so drop norm2 to Q=13 (P=14, 29% fewer limbs!)
            gate = self._emit_linear(norm2, layer=layer, proj="gate", in_width=4096, out_width=14336, out_level=g_lvl, release_babies_after=True)
            up_in_lvl = cfg.linear_up_q - 1
            norm2_up = [
                self._compute("mod_switch", [t], self._add_ct(level=up_in_lvl, scale_log2=40.0), attrs=dict(target_level=up_in_lvl))
                for t in norm2
            ]
            up = self._emit_linear(norm2_up, layer=layer, proj="up", in_width=4096, out_width=14336, out_level=up_in_lvl - 1, release_babies_after=True)
        else:
            gate = self._emit_linear(norm2, layer=layer, proj="gate", in_width=4096, out_width=14336, out_level=g_lvl)
            up = self._emit_linear(norm2, layer=layer, proj="up", in_width=4096, out_width=14336, out_level=g_lvl, release_babies_after=True)

        # 9. SwiGLU / SiLU (2-lane paired or 8-lane batched -> 56 activated tiles)
        act_lvl = 7  # Q8 for down_proj
        activated: list[str] = []
        si_b = cfg.silu_batch
        for i in range(0, 56, si_b):
            callee = "llama.swiglu_batch_dsl" if si_b > 2 else "llama.swiglu_pair_dsl"
            in_ids = (gate[i : i + si_b] + up[i : i + si_b]) if si_b > 2 else [gate[i], up[i], gate[i + 1], up[i + 1]]
            buf = self._apicall_buf(
                callee,
                in_ids,
                buffer_bytes=si_b * self._ct_bytes(act_lvl + 1),
                layout=f"llama_ct_vec_{si_b}",
                meta=dict(
                    layer=layer,
                    batch_index=i // si_b,
                    batch_size=si_b,
                    silu_mode=cfg.silu_mode,
                    domain_m=cfg.silu_domain_m,
                    degree=cfg.silu_degree,
                    prec_d=cfg.silu_prec_d,
                    cheb_tree=cfg.silu_tree,
                ),
            )
            activated.extend(self._extract_tiles(buf, si_b, level=act_lvl, scale_log2=40.0, tag=f"L{layer}.silu.{i}"))

        # 10. Down Projection + Standard V8 `mod_switch` + `add_cc` Residual!
        down_proj = self._emit_linear(
            activated, layer=layer, proj="down", in_width=14336, out_width=4096,
            out_level=6, release_babies_after=True,
        )
        res2: list[str] = []
        for i in range(16):
            d_d = self._compute("mod_switch", [down_proj[i]], self._add_ct(level=5, scale_log2=40.0), attrs=dict(target_level=5))
            res2.append(self._compute("add_cc", [res1[i], d_d], self._add_ct(level=5, scale_log2=40.0)))
        return res2

    def build_and_export(self, out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        # V8 allows external inputs directly on Device (zero redundant Host<->Device copies!)
        state: list[str] = []
        for _ in range(16):
            d = self._add_ct(level=5, scale_log2=40.0, place=self.device)
            self.external_inputs.append(d)
            state.append(d)
        mask_d = self._add_ct(level=26, scale_log2=40.0, place=self.device)
        self.external_inputs.append(mask_d)

        for l in range(self.layers):
            state = self.build_block(state, mask_d, l)

        final_outputs = list(state)

        # Insert exact SSA last-use Release instructions
        all_rows = self.initialization + self.execution
        last_use: dict[str, int] = {}
        for idx, row in enumerate(all_rows):
            for vid in row.get("inputs", []):
                last_use[vid] = idx
        releases_at: dict[int, list[dict[str, Any]]] = {}
        final_set = set(final_outputs)
        ext_set = set(self.external_inputs)
        for vid, idx in last_use.items():
            if vid not in final_set and vid not in ext_set:
                releases_at.setdefault(idx, []).append(dict(kind="release", value=vid))

        init_out: list[dict[str, Any]] = []
        exec_out: list[dict[str, Any]] = []
        for idx, row in enumerate(all_rows):
            dest = init_out if idx < len(self.initialization) else exec_out
            dest.append(row)
            dest.extend(releases_at.get(idx, []))
        for ordinal, row in enumerate(init_out + exec_out):
            row["ordinal"] = ordinal

        q_bits = [int(round(math.log2(q))) for q in self.q_primes]
        n_q = len(self.q_primes)
        operators: dict[str, Any] = {
            name: dict(supported=True, latency_us_by_level=[20] * n_q, noise_by_level=None)
            for name in ("add_cc", "add_cp", "sub_cc", "sub_cp", "mul_cc", "mul_cp",
                         "negate", "rotate", "rescale", "mod_switch", "relinearize")
        }
        operators["rescale"]["max_levels_per_op"] = n_q
        operators["boot"] = dict(supported=True)
        boot_profiles = [
            dict(
                profile_id=pid,
                implementation="native",
                input_level_min=5,
                input_level_max=5,
                input_components=2,
                input_scale_log2=40,
                output_level=26,
                output_scale_log2=50,
                output_components=2,
                latency_us_by_input_level=[80000] * n_q,
                noise_by_input_level=None,
                host_requirements=dict(needs_secret_key=False, needs_host_compute=False),
            )
            for pid in ("llama-r8192", "llama-r65536")
        ]
        spec = dict(
            spec_format_version=2,
            spec_id="llama31-8b-a800-dsl-v1",
            version=1,
            status="validated",
            target_id="poseidon-ckks-gpu",
            rescale_mode="native",
            noise_unit=None,
            provenance=dict(
                kind="llama-dsl-explicit-lowering",
                repository="poseidon",
                revision="framework",
                path="bench/dsl/llama/llama_dsl.py",
                source_sha256=sha256_prefixed(Path(__file__).read_bytes()),
            ),
            context=dict(
                context_id=self.context_id,
                poly_degree=self.degree,
                rns_moduli_log2=q_bits,
                rns_moduli=self.q_primes,
                max_modulus_log2=max(q_bits),
                default_scale_log2=40,
            ),
            levels=dict(lower_bound=0, upper_bound=n_q - 1),
            operators=operators,
            boot_profiles=boot_profiles,
        )
        spec_bytes = json_bytes(spec)
        (out_dir / "operator-spec.json").write_bytes(spec_bytes)

        plan = dict(
            format_version=8,
            plan_id="1",
            target=dict(
                target_id="poseidon-ckks-gpu",
                world_size=1,
                device_counts=[1],
                capability_version=1,
                operator_spec=dict(id=spec["spec_id"], version=1, source_sha256=sha256_prefixed(spec_bytes)),
            ),
            values=self.values,
            external_inputs=self.external_inputs,
            initialization=init_out,
            execution=exec_out,
            finalization=[],
            final_outputs=final_outputs,
        )
        plan_bytes = json_bytes(plan)
        (out_dir / "model.runtime-plan.json").write_bytes(plan_bytes)

        manifest = dict(
            format_version=1,
            preset=self.preset,
            layers=self.layers,
            valid_tokens=self.valid_tokens,
            plan_sha256=sha256_prefixed(plan_bytes),
            calls=self.api_calls,
        )
        (out_dir / "llama-manifest.json").write_bytes(json_bytes(manifest))

        # SSA liveness check
        live: set[str] = set(self.external_inputs)
        peak_vals = len(live)
        for row in init_out + exec_out:
            if row["kind"] == "release":
                assert row["value"] in live, f"non-live release {row['value']}"
                live.remove(row["value"])
            else:
                for inp in row.get("inputs", []):
                    assert inp in live, f"use after release {inp}"
                out = row.get("output")
                if out is not None:
                    assert out not in live, f"redefined {out}"
                    live.add(out)
                    peak_vals = max(peak_vals, len(live))
        for fo in final_outputs:
            assert fo in live, f"final output {fo} not live"

        callee_counts = Counter(c["callee"] for c in self.api_calls)
        op_counts = Counter(r.get("op", r["kind"]) for r in init_out + exec_out)
        summary = dict(
            format_version=8,
            preset=self.preset,
            layers=self.layers,
            total_values=len(self.values),
            total_instructions=len(init_out) + len(exec_out),
            peak_live_values=peak_vals,
            op_counts=dict(op_counts),
            api_callee_counts=dict(callee_counts),
        )
        (out_dir / "schedule.json").write_bytes(json_bytes(summary))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit verified RuntimePlan V8 for LLaMA-3.1-8B DSL")
    ap.add_argument("--fixture", required=True, help="Path to r20_fixture.txt")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument(
        "--preset",
        default="cerium_fast",
        choices=[
            "cerium_fast", "dsl_fast_v1", "dsl_fast_v1_silu_only", "dsl_fast_v1_sm_only",
            "dsl_fast_v2_batch", "dsl_fast_v3_0boot_30b", "dsl_fast_v3_0boot_60b",
            "dsl_fast_v4_100boot_std", "dsl_fast_v4_72boot",
            "dsl_fast_v5_100boot_std", "dsl_fast_v5_72boot_30b", "dsl_fast_v5_72boot_60b",
            "dsl_fast_v6_72boot", "dsl_fast_v6_30L_opt", "dsl_fast_v6_31L_opt",
            "dsl_fast_v6_test_0b_deg46", "dsl_fast_v6_test_0b_deg62",
            "dsl_fast_v2_0boot_silu", "dsl_fast_v2_0boot_60b",
        ],
    )
    ap.add_argument("--valid-tokens", type=int, default=38)
    ap.add_argument("--calibration", default="", help="Optional calibration_32L_v3.json path")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    q, p = parse_r20_fixture(Path(args.fixture))
    calib_gate = None
    if args.calibration:
        cdata = json.loads(Path(args.calibration).read_text())
        calib_gate = cdata.get("calib_gate_max")
    lowering = LlamaV8Lowering(
        q,
        p,
        layers=args.layers,
        preset=args.preset,
        valid_tokens=args.valid_tokens,
        calib_gate_max=calib_gate,
    )
    summary = lowering.build_and_export(Path(args.output_dir))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
