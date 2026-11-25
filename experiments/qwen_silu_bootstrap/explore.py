#!/usr/bin/env python3
"""Scalar feasibility study of SiLU functional bootstrapping; NumPy only.

Run from the repository root:
  python3 experiments/qwen_silu_bootstrap/explore.py --output /tmp/silu.json

Exact sine carriers stand in for EvalSine. This does NOT test CKKS, the
bootstrap's sine approximation, ciphertext noise, levels, latency, or Qwen
quality. Errors are sampled FP64 errors, not certified uniform bounds.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as ch


def silu(x):
    return x * (1 + np.tanh(x / 2)) / 2


def fit(function, degree, parity=None):
    coefficients = ch.chebinterpolate(function, degree)
    if parity == "odd":
        coefficients[::2] = 0
    return coefficients


def study(bound, degree, points):
    # ModRaise/C2S idealized input u = integer + x/R. R=8B leaves a
    # margin from arcsin's branch points: |2*pi*x/R| <= pi/4.
    ratio = 8 * bound
    angle = np.pi / 4
    sine_bound = np.sin(angle)
    x = np.linspace(-bound, bound, points)
    exact = silu(x)
    sine = np.sin(2 * np.pi * x / ratio)
    t = sine / sine_bound

    direct = fit(lambda z: silu(bound * z), degree)
    fused = fit(lambda z: silu(ratio / (2 * np.pi)
                              * np.arcsin(sine_bound * z)), degree)
    odd = fit(lambda z: ratio / (4 * np.pi)
              * np.arcsin(sine_bound * z), degree, "odd")

    def even_from_cosine(z):
        # c=cos(2*theta) in [0,1], z=2*c-1 in [-1,1]. The apparent
        # arccos singularity at c=1 cancels in a*tanh(a/2)/2.
        c = (z + 1) / 2
        absolute = bound / (2 * angle) * np.arccos(c)
        return absolute * np.tanh(absolute / 2) / 2

    even = fit(even_from_cosine, degree)
    candidates = {
        "direct_silu": (ch.chebval(x / bound, direct), [direct]),
        "sine_composite": (ch.chebval(t, fused), [fused]),
        # An additional square obtains cos(2*theta) from sin(theta).
        "odd_even_composite": (ch.chebval(t, odd)
                               + ch.chebval(1 - 4 * sine * sine, even),
                               [odd, even]),
    }
    results = {}
    for name, (values, coefficients) in candidates.items():
        error = values - exact
        results[name] = {
            "sampled_max_abs_error": float(np.max(np.abs(error))),
            "sampled_rmse": float(np.sqrt(np.mean(error * error))),
            "nonzero_coefficients": sum(int(np.count_nonzero(c)) for c in coefficients),
            "coefficients": [c.tolist() for c in coefficients],
        }
    # Derivative w.r.t. the UNNORMALIZED sine carrier, not input x.
    results["sine_composite"]["sampled_max_abs_carrier_derivative"] = float(
        np.max(np.abs(ch.chebval(t, ch.chebder(fused)) / sine_bound)))

    coarse_x = x[::max(1, points // 2000)]
    periodic_error = 0.0
    for integer in (-25, -1, 0, 1, 25):
        carrier = np.sin(2 * np.pi * (integer + coarse_x / ratio))
        recovered = ratio / (2 * np.pi) * np.arcsin(carrier)
        periodic_error = max(periodic_error,
                             float(np.max(np.abs(silu(recovered) - silu(coarse_x)))))
    if periodic_error > 1e-9:
        raise AssertionError("Normalized modular-band identity failed")
    if not all(np.isfinite(c).all() for _, cs in candidates.values() for c in cs):
        raise AssertionError("Non-finite interpolation coefficients")
    return {
        "bound": bound, "degree_per_polynomial": degree,
        "message_ratio_in_scalar_model": ratio,
        "sampled_modular_band_identity_error": periodic_error,
        "routes": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=100001)
    args = parser.parse_args()
    if args.points < 1001:
        parser.error("--points must be at least 1001")
    rows = [study(bound, degree, args.points)
            for bound in (2.0, 4.0, 8.0, 16.0)
            for degree in (7, 15, 31, 63)]
    report = {
        "scope": "sampled FP64 scalar feasibility only; exact sine carriers",
        "method": "Chebyshev interpolation, not Remez/minimax",
        "domains": "synthetic symmetric domains, not calibrated Qwen bounds",
        "numpy_version": np.__version__, "points_per_domain": args.points,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "comparison": "odd_even uses two polynomials plus a square; costs are not matched",
        "basis": {
            "direct_silu": "T_k(x/B)",
            "sine_composite": "T_k(sin(2*pi*x/R)/sin(pi/4)), R=8B",
            "odd_even_composite": "odd: sine_composite basis; even: T_k(1-4*sin(2*pi*x/R)^2)",
        },
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("B degree direct_error sine_composite_error odd_even_error")
    for row in rows:
        errors = [row["routes"][name]["sampled_max_abs_error"] for name in
                  ("direct_silu", "sine_composite", "odd_even_composite")]
        print(f'{row["bound"]:g} {row["degree_per_polynomial"]:2d} '
              + " ".join(f"{error:.6g}" for error in errors))


if __name__ == "__main__":
    main()
