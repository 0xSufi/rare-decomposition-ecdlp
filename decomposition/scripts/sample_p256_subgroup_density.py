#!/usr/bin/env python3
"""Estimate the P-256 curve-point density in the audited multiplicative subgroup.

This is a reproducible statistical sample, not an exact subgroup point count.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
SUBGROUP_ORDER = 578_943_015_663
GENERATOR = int(
    "8268e7d7263baeb4694741960727f0a2ee2ca1f36cc0b539d64900bb78818472",
    16,
)
SEED = 20_261_208
Z_95 = 1.959963984540054


def wilson_interval(successes, trials):
    estimate = successes / trials
    z2 = Z_95 * Z_95
    denominator = 1 + z2 / trials
    center = (estimate + z2 / (2 * trials)) / denominator
    half = Z_95 * math.sqrt(
        estimate * (1 - estimate) / trials + z2 / (4 * trials * trials)
    ) / denominator
    return [center - half, center + half]


def build_report(sample_size):
    if pow(GENERATOR, SUBGROUP_ORDER, P) != 1:
        raise ArithmeticError("generator is not in the claimed subgroup")
    prime_factors = (3, 257, 1531, 490_463)
    if any(pow(GENERATOR, SUBGROUP_ORDER // q, P) == 1
           for q in prime_factors):
        raise ArithmeticError("generator order is not exact")

    rng = random.Random(SEED)
    valid = 0
    zero_rhs = 0
    start = time.perf_counter()
    legendre_exponent = (P - 1) // 2
    for _ in range(sample_size):
        x = pow(GENERATOR, rng.randrange(SUBGROUP_ORDER), P)
        rhs = (x * x % P * x - 3 * x + B) % P
        symbol = pow(rhs, legendre_exponent, P)
        if symbol == 0:
            zero_rhs += 1
        if symbol in (0, 1):
            valid += 1

    estimate = valid / sample_size
    return {
        "status": "empirical_density_sample_not_exact_count",
        "curve": "NIST P-256 / secp256r1",
        "subgroup_order": SUBGROUP_ORDER,
        "exact_order_generator_hex": hex(GENERATOR),
        "sampling": {
            "method": "uniform random exponents e in [0,d), then x=g^e mod p",
            "with_replacement": True,
            "seed": SEED,
            "sample_size": sample_size,
            "valid_curve_x_count": valid,
            "zero_curve_rhs_count": zero_rhs,
            "estimated_density": estimate,
            "wilson_95_interval": wilson_interval(valid, sample_size),
            "elapsed_seconds": time.perf_counter() - start,
        },
        "claim_limit": (
            "The confidence interval describes this pseudo-random sample; "
            "it is not a proof of the exact density over the subgroup."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_subgroup_density_sample.json"))
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    report = build_report(args.sample_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "sample_size": report["sampling"]["sample_size"],
        "estimated_density": report["sampling"]["estimated_density"],
        "wilson_95_interval": report["sampling"]["wilson_95_interval"],
    }, indent=2))


if __name__ == "__main__":
    main()
