#!/usr/bin/env python3
"""Quantify the all-roots solver threshold for the P-256 subgroup gate.

This asks whether one S_8 solve that returns every target decomposition could
amortize relation collection enough to cross 2^85. It is a conditional model,
not a measured P-256 oracle or an ECDLP attack.
"""

import argparse
import json
import math
from pathlib import Path


DEFAULT_INPUT = Path("data/p256_subgroup_gate.json")
DEFAULT_OUTPUT = Path("data/p256_subgroup_all_roots_gate.json")
TARGET_BITS = 85.0
FACTOR_BASE_X_LOG2 = 38.0746303970425
FITTED_T7_LOG2 = 48.82283693721072
SUMMANDS = 7
POINT_BYTES = 32


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def build_report(gate):
    log2_r = math.log2(int(gate["subgroup"]["order"]))
    log2_b = float(gate["factor_base_model"]["factor_base_log2"])
    log2_mu = float(
        gate["target_tagged_work_gate"][
            "mean_distinct_decompositions_per_target_log2"
        ]
    )
    log2_lambda = float(
        gate["relation_model"][
            "expected_distinct_relation_rows_per_variable_log2"
        ]
    )
    log2_la = 2 * log2_b
    log2_total_single = log2_sum(
        log2_b + FITTED_T7_LOG2,
        log2_la,
    )
    log2_collection_budget = log2_subtract(TARGET_BITS, log2_la)

    # If each target solve returns all mu distinct decompositions and every
    # root supplies one useful row, B rows require B/mu solve calls.
    log2_all_root_solver_cap = (
        log2_collection_budget - log2_b + log2_mu
    )
    log2_same_cost_collection = log2_b + FITTED_T7_LOG2 - log2_mu
    log2_same_cost_total = log2_sum(log2_same_cost_collection, log2_la)
    log2_max_overhead = log2_all_root_solver_cap - FITTED_T7_LOG2

    log2_ordered_roots = log2_mu + math.lgamma(SUMMANDS + 1) / math.log(2)
    ordered_roots = 2 ** log2_ordered_roots
    unordered_output_bytes = 2 ** log2_mu * SUMMANDS * POINT_BYTES
    ordered_output_bytes = ordered_roots * SUMMANDS * POINT_BYTES
    alpha_symmetric = log2_max_overhead / log2_mu
    alpha_ordered = log2_max_overhead / log2_ordered_roots

    return {
        "status": "conditional_all_roots_gate_not_an_attack",
        "curve": gate["curve"],
        "source_gate": str(DEFAULT_INPUT),
        "assumptions": [
            "Each full-root S_8 solve returns every distinct target decomposition.",
            "Each returned decomposition yields one independent useful relation row on average.",
            "Relation collection needs B unique rows; sparse linear algebra costs B^2.",
            "The fitted t7 is used only as a baseline cost for a one-witness solve; its source actually labels it ops per relation.",
        ],
        "model": {
            "factor_base_log2": log2_b,
            "expected_distinct_decompositions_per_target_log2": log2_mu,
            "expected_distinct_decompositions_per_target": 2 ** log2_mu,
            "expected_distinct_relation_rows_per_column_log2": log2_lambda,
            "linear_algebra_log2": log2_la,
            "one_witness_fitted_t7_log2": FITTED_T7_LOG2,
            "one_witness_total_work_log2": log2_total_single,
            "all_roots_work_if_solver_cost_equals_one_witness_log2":
                log2_same_cost_total,
            "max_all_roots_solver_log2_for_total_below_85":
                log2_all_root_solver_cap,
            "max_overhead_over_one_witness_factor": 2 ** log2_max_overhead,
            "max_overhead_bits": log2_max_overhead,
        },
        "output_size": {
            "ordered_rational_x_tuples_log2": log2_ordered_roots,
            "ordered_rational_x_tuples": ordered_roots,
            "bytes_for_unordered_relation_supports_per_target":
                unordered_output_bytes,
            "bytes_for_all_ordered_tuples_per_target": ordered_output_bytes,
            "interpretation": (
                "S_8 is symmetric in the seven leaf coordinates. A direct "
                "ordered solver may emit about 7! copies per unordered support; "
                "a symmetric quotient or streaming deduplication avoids charging "
                "those as separate relation rows."
            ),
        },
        "output_scaling_sensitivity": {
            "symmetric_root_count_alpha_threshold": alpha_symmetric,
            "ordered_root_count_alpha_threshold": alpha_ordered,
            "definition": (
                "If full-root runtime is t_one * roots^alpha, the all-roots "
                "gate crosses 85 only below the listed alpha, using the fitted "
                "one-witness t7 as t_one."
            ),
            "toy_all_roots_slope_reference": 1.2577774271350124,
            "toy_slope_is_not_a_p256_extrapolation": True,
        },
        "rank_caveat": (
            "Roots returned for one target share the same target column and "
            "may be dependent. The per-target row yield must be measured or "
            "rank-tested; raw decomposition multiplicity is not sufficient."
        ),
        "claim_limit": (
            "The all-roots crossing is conditional on a full-root P-256 "
            "restricted-input S_8 solve under the computed cap and adequate "
            "row rank. Neither has been demonstrated."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    gate = json.loads(args.input.read_text())
    report = build_report(gate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "one_witness_total_log2": report["model"][
            "one_witness_total_work_log2"
        ],
        "same_cost_all_roots_total_log2": report["model"][
            "all_roots_work_if_solver_cost_equals_one_witness_log2"
        ],
        "all_roots_solver_cap_log2": report["model"][
            "max_all_roots_solver_log2_for_total_below_85"
        ],
        "max_overhead_factor": report["model"][
            "max_overhead_over_one_witness_factor"
        ],
        "ordered_roots_log2": report["output_size"][
            "ordered_rational_x_tuples_log2"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
