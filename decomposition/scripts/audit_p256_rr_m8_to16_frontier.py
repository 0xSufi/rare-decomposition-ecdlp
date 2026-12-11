#!/usr/bin/env python3
"""Extend the exact small-factor RR subgroup frontier from m=8 through 16.

The inherited model chooses the smallest documented p-1 factor product for
which the random-support estimate predicts at least 99.9% probability of no
isolated factor-base column. It records an arithmetic gate only: no all-roots
solver or full-rank result is claimed.
"""

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import audit_p256_rr_m8_to10_frontier as frontier


def build_report():
    previous_path = ROOT / "data/p256_rr_m8_to16_frontier.json"
    if not previous_path.exists():
        previous_path = ROOT / "data/p256_rr_m8_to10_frontier.json"
    previous = json.loads(previous_path.read_text())
    samples = {
        row["summands"]: row["subgroup"]["density_sample"]
        for row in previous["candidates"]
    }
    sample_by_generator = {
        int(row["subgroup"]["exact_order_generator_hex"], 16):
            row["subgroup"]["density_sample"]
        for row in previous["candidates"]
    }

    # Reuse the 100,000-point samples already recorded for m=8,9,10, and take
    # the same sample for each newly selected subgroup.
    frontier.SUMMAND_RANGE = range(8, 17)
    sample_curve_x_density = frontier.sample_curve_x_density

    def reuse_or_sample(generator, order, sample_size):
        if generator in sample_by_generator:
            return sample_by_generator[generator]
        return sample_curve_x_density(generator, order, sample_size)

    frontier.sample_curve_x_density = reuse_or_sample
    report = frontier.build_report()
    report["status"] = "conditional_m8_m16_frontier_all_roots_solver_open"
    report["search_scope"]["summand_counts"] = list(range(8, 17))
    report["search_scope"]["relation_count_correction"] = (
        "Uses the large-B approximation 2^m*B^m/(m!*r); for every selected "
        "candidate B is at least 2^19 and m<=16, so the distinct-support "
        "falling-factorial correction is below 0.001 bits."
    )
    for row in report["candidates"]:
        if row["summands"] in samples:
            row["subgroup"]["density_sample"] = samples[row["summands"]]
    return report


def main():
    report = build_report()
    output = ROOT / "data/p256_rr_m8_to16_frontier.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output.relative_to(ROOT)),
        "status": report["status"],
        "candidates": [
            {
                "m": row["summands"],
                "order": row["subgroup"]["order"],
                "log2_factor_base": row["subgroup"]["factor_base_log2"],
                "log2_roots": row["relation_model"][
                    "expected_factor_base_only_decompositions_log2"
                ],
                "rows_per_column": row["relation_model"][
                    "expected_rows_per_factor_base_column"
                ],
                "unknowns": row["riemann_roch_unknown_count"],
                "log2_sparse_la": row["work_gate"][
                    "sparse_wiedemann_normal_equation_proxy_log2"
                ],
                "log2_explicit_floor": row["work_gate"][
                    "output_only_total_work_floor_log2"
                ]["explicit_radix_quadratic_gcd_model"],
            }
            for row in report["candidates"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
