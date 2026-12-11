#!/usr/bin/env python3
"""Sample valid curve-x densities in the eight disjoint P-256 cosets."""

import argparse
import json
import math
import random
from pathlib import Path

from audit_p256_disjoint_coset_gate import (
    BLOCK_COUNT,
    COSSET_REPRESENTATIVES,
    CURVE_B,
    P,
    SUBGROUP_ORDER,
    exact_order_generator,
)


def wilson_interval(successes, trials, z=1.959963984540054):
    estimate = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    center = (estimate + z2 / (2 * trials)) / denominator
    radius = z * math.sqrt(
        estimate * (1 - estimate) / trials + z2 / (4 * trials * trials)
    ) / denominator
    return center - radius, center + radius


def sample(seed, samples_per_coset):
    _, generator = exact_order_generator()
    rng = random.Random(seed)
    blocks = []
    familywise_z = 2.7343687861  # 97.5% per block; Bonferroni over 8 blocks
    for representative in COSSET_REPRESENTATIVES:
        success = 0
        for _ in range(samples_per_coset):
            exponent = rng.randrange(SUBGROUP_ORDER)
            x = representative * pow(generator, exponent, P) % P
            rhs = (pow(x, 3, P) - 3 * x + CURVE_B) % P
            success += rhs == 0 or pow(rhs, (P - 1) // 2, P) == 1
        lower, upper = wilson_interval(success, samples_per_coset)
        joint_lower, joint_upper = wilson_interval(
            success, samples_per_coset, familywise_z
        )
        blocks.append({
            "representative": representative,
            "samples": samples_per_coset,
            "valid_x_count": success,
            "estimated_density": success / samples_per_coset,
            "wilson_95": [lower, upper],
            "wilson_95_familywise_bonferroni": [joint_lower, joint_upper],
            "estimated_factor_base_size_log2": math.log2(
                SUBGROUP_ORDER * success / samples_per_coset
            ) if success else None,
        })

    sizes = [SUBGROUP_ORDER * block["estimated_density"] for block in blocks]
    lower_sizes = [
        SUBGROUP_ORDER * block["wilson_95_familywise_bonferroni"][0]
        for block in blocks
    ]
    total_size = sum(sizes)
    lower_total_size = sum(lower_sizes)
    log2_rows_per_unknown = (
        BLOCK_COUNT - 1
        + sum(math.log2(size) for size in sizes)
        - math.log2(total_size)
        - math.log2(0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551)
    )
    log2_rows_per_unknown_lower = (
        BLOCK_COUNT - 1
        + sum(math.log2(size) for size in lower_sizes)
        - math.log2(lower_total_size)
        - math.log2(0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551)
    )
    return {
        "status": "empirical_density_sample_not_exact_count",
        "curve": "NIST P-256 / secp256r1",
        "seed": seed,
        "samples_per_coset": samples_per_coset,
        "blocks": blocks,
        "total_factor_base_log2_estimate": math.log2(total_size),
        "total_factor_base_log2_wilson_lower_proxy": math.log2(lower_total_size),
        "estimated_distinct_rows_per_unknown": 2 ** log2_rows_per_unknown,
        "estimated_distinct_rows_per_unknown_log2": log2_rows_per_unknown,
        "row_ratio_using_each_block_wilson_lower":
            2 ** log2_rows_per_unknown_lower,
        "row_ratio_using_each_block_wilson_lower_log2":
            log2_rows_per_unknown_lower,
        "rank_model": (
            "2^7 * product(B_i) / n distinct rows, divided by sum(B_i) "
            "unknowns; Wilson lower bounds are combined conservatively"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--samples-per-coset", type=int, default=30_000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_disjoint_coset_density_sample.json"),
    )
    args = parser.parse_args()
    report = sample(args.seed, args.samples_per_coset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "density_estimates": [b["estimated_density"] for b in report["blocks"]],
        "rows_per_unknown": report["estimated_distinct_rows_per_unknown"],
        "rows_per_unknown_wilson_lower_proxy":
            report["row_ratio_using_each_block_wilson_lower"],
    }, indent=2))


if __name__ == "__main__":
    main()
