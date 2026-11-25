#!/usr/bin/env python3
"""Freeze a bound-specific SiLU trigonometric fit for native CKKS bootstrap.

Requires NumPy. Coefficients approximate SiLU(B*z) in actual output units;
unlike ReLU they cannot be rescaled to a different B. Phase search and error
checks are sampled FP64 computations, not minimax or error certificates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as ch


def basis(z, phase, degree):
    theta = 2 * np.pi * phase * z[:, None] * np.arange(1, degree + 1)
    return np.column_stack((np.ones(len(z)), np.cos(theta), np.sin(theta)))


def silu(x):
    return x * (1 + np.tanh(x / 2)) / 2


def generate(bound, degree, phase=None, *, target="silu", center=0.0):
    if not np.isfinite(bound) or bound <= 0 or degree not in (15, 31):
        raise ValueError("positive finite bound and degree 15 or 31 required")
    if target not in ("silu", "identity", "rsqrt") or not np.isfinite(center):
        raise ValueError("unsupported functional bootstrap target/center")
    if target == "rsqrt" and center - bound <= 0:
        raise ValueError("rsqrt requires a strictly positive interval")
    function = {"silu": silu, "identity": lambda x: x,
                "rsqrt": lambda x: 1 / np.sqrt(x)}[target]
    phases = [.125, .2, .25, .3, .35, .4, .425, .45] if phase is None else [phase]
    if any(not np.isfinite(p) or not 0 < p < .5 for p in phases):
        raise ValueError("phase must lie in (0, .5)")
    train = np.cos(np.pi * (np.arange(4096) + .5) / 4096)
    check = np.linspace(-1, 1, 100001)
    best = None
    for p in phases:
        coefficients = np.linalg.lstsq(basis(train, p, degree), function(center + bound * train),
                                       rcond=1e-13)[0]
        if not np.isfinite(coefficients).all() or np.sum(np.abs(coefficients)) > 1e4:
            continue
        # Batch validation to avoid a large degree-by-grid temporary.
        maximum = 0.0
        for z in np.array_split(check, 32):
            maximum = max(maximum, float(np.max(np.abs(
                basis(z, p, degree) @ coefficients - function(center + bound * z)))))
        if best is None or maximum < best[0]:
            best = (maximum, p, coefficients)
    if best is None:
        raise ValueError("no stable finite target fit among the requested phases")
    error, phase, coefficients = best
    # exp(i*2*pi*K*t/2^r), |t|<=1, K=12 and r=3; subsequent
    # squarings produce exp(i*2*pi*(integer+phase*x/B)).
    carrier = ch.chebinterpolate(lambda t: np.exp(3j * np.pi * t), 31)
    # Preserve exact parity of the complex exponential, including its tiny
    # high-order terms. In particular the degree-31 coefficient stays nonzero.
    carrier[::2] = carrier[::2].real
    carrier[1::2] = 1j * carrier[1::2].imag
    grid = np.linspace(-1, 1, 100001)
    carrier_error = float(np.max(np.abs(ch.chebval(grid, carrier) - np.exp(3j * np.pi * grid))))
    if not np.isfinite(coefficients).all() or np.sum(np.abs(coefficients)) > 1e4:
        raise ValueError("unstable or nonfinite target coefficients")
    if carrier_error > 1e-12:
        raise ValueError("carrier interpolation failed its sampled accuracy check")
    return {
        "format": "POSEIDON_SILU_BOOTSTRAP_V1" if target == "silu" and center == 0
                  else "POSEIDON_FUNCTIONAL_BOOTSTRAP_V1", "target": target,
        "center": center,
        "bound": bound, "phase": phase, "degree": degree,
        "constant": float(coefficients[0]),
        "cosine": coefficients[1:degree + 1].tolist(),
        "sine": coefficients[degree + 1:].tolist(),
        "sampled_max_abs_error": error,
        "carrier": [[float(c.real), float(c.imag)] for c in carrier],
        "carrier_sampled_max_abs_error": carrier_error,
        "carrier_bound": 12, "doublings": 3,
        "fit": {"method": "truncated-SVD least squares on Chebyshev nodes",
                "rcond": 1e-13, "training_points": 4096,
                "validation_points": len(check), "numpy_version": np.__version__,
                "coefficient_units": "actual target output; interval-specific",
                "error_scope": "sampled FP64, not a certificate"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bound", type=float, required=True)
    parser.add_argument("--degree", type=int, choices=(15, 31), default=31)
    parser.add_argument("--phase", type=float)
    parser.add_argument("--target", choices=("silu", "identity", "rsqrt"), default="silu")
    parser.add_argument("--center", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = generate(args.bound, args.degree, args.phase, target=args.target, center=args.center)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: profile[k] for k in
                      ("bound", "degree", "phase", "sampled_max_abs_error",
                       "carrier_sampled_max_abs_error")}))


if __name__ == "__main__":
    main()
