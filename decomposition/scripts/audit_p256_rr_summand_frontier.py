#!/usr/bin/env python3
"""Sweep subgroup sizes and summand counts for the P-256 RR relation route.

This compares relation output, target-query count, preprocessing proxies, and
dense linear algebra. It does not solve the corresponding all-roots systems
or establish relation rank.
"""

import json
import math
from pathlib import Path

from audit_p256_riemann_roch_gate import R, TARGET_BITS
from audit_p256_rr_subgroup_frontier import (
    candidate_multipliers,
    factorization_for_multiplier,
    preprocessing_proxies,
)


SUBGROUP_ORDER_BASE = 1_103_806_595_329
MIN_SUMMANDS = 6
MAX_SUMMANDS = 10
ROWS_PER_COLUMN = 2


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1.0 + 2.0 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1.0 - 2.0 ** (b - a))


def report_candidate(multiplier, summands):
    order = multiplier * SUBGROUP_ORDER_BASE
    factors = factorization_for_multiplier(multiplier)
    log2_base = math.log2(order) - 1.0  # sampled curve-x density model rho=1/2
    log2_roots = (
        summands * log2_base
        + summands
        - math.lgamma(summands + 1) / math.log(2)
        - math.log2(R)
    )
    log2_requested_rows = log2_base + math.log2(ROWS_PER_COLUMN)
    log2_target_calls = max(0.0, log2_requested_rows - log2_roots)
    log2_total_root_output = max(log2_requested_rows, log2_roots)
    log2_linear_algebra = 2.0 * log2_base
    prep = preprocessing_proxies(order, factors)
    log2_fast_prep = prep["combined_quasilinear_log2_proxy"]
    log2_explicit_prep = prep[
        "explicit_direct_radix_plus_quadratic_gcd_log2_proxy"
    ]
    log2_non_solver_fast = log2_sum(log2_fast_prep, log2_linear_algebra)
    log2_non_solver_explicit = log2_sum(
        log2_explicit_prep, log2_linear_algebra
    )

    def solver_call_cap(log2_non_solver):
        if log2_non_solver >= TARGET_BITS:
            return None
        remaining_log2 = log2_subtract(TARGET_BITS, log2_non_solver)
        return remaining_log2 - log2_target_calls

    log2_fast_output_floor_total = log2_sum(
        log2_non_solver_fast, log2_total_root_output
    )
    log2_explicit_output_floor_total = log2_sum(
        log2_non_solver_explicit, log2_total_root_output
    )
    return {
        "multiplier": multiplier,
        "subgroup_order": order,
        "subgroup_factorization": {
            str(q): factors.count(q) for q in sorted(set(factors))
        },
        "summands": summands,
        "riemann_roch_unknown_count": summands - 1,
        "factor_base_log2": log2_base,
        "expected_unordered_target_decompositions_log2": log2_roots,
        "expected_target_queries_for_two_rows_per_column_log2":
            log2_target_calls,
        "target_queries_are_at_least_one": True,
        "expected_total_relation_output_log2": log2_total_root_output,
        "dense_B_squared_linear_algebra_log2": log2_linear_algebra,
        "preprocessing": prep,
        "max_all_roots_solver_cost_per_call_log2": {
            "quasilinear_preprocessing_model": solver_call_cap(
                log2_non_solver_fast
            ),
            "explicit_radix_and_quadratic_gcd_model": solver_call_cap(
                log2_non_solver_explicit
            ),
        },
        "output_only_total_work_floor_log2": {
            "quasilinear_preprocessing_model": log2_fast_output_floor_total,
            "explicit_radix_and_quadratic_gcd_model":
                log2_explicit_output_floor_total,
        },
        "one_target_yields_at_least_two_rows_per_column_in_mean": (
            log2_roots >= log2_requested_rows
        ),
        "scope": (
            "Relation counts use the random signed-support estimate and rho=1/2. "
            "The output-only floor assumes each returned root yields one row; "
            "it does not imply those rows are independent or full rank. "
            "All-roots solver cost is unknown."
        ),
    }


def build_report():
    multipliers = candidate_multipliers()
    rows = [
        report_candidate(multiplier, summands)
        for multiplier in multipliers
        for summands in range(MIN_SUMMANDS, MAX_SUMMANDS + 1)
    ]
    rows.sort(key=lambda row: (
        row["output_only_total_work_floor_log2"][
            "quasilinear_preprocessing_model"
        ],
        row["summands"],
        row["multiplier"],
    ))
    one_target_candidates = [
        row for row in rows
        if row["one_target_yields_at_least_two_rows_per_column_in_mean"]
        and row["output_only_total_work_floor_log2"][
            "quasilinear_preprocessing_model"
        ] < TARGET_BITS
    ]
    if not one_target_candidates:
        raise ArithmeticError("no one-target candidate below the output floor")
    best_one_target = max(
        one_target_candidates,
        key=lambda row: row["max_all_roots_solver_cost_per_call_log2"][
            "quasilinear_preprocessing_model"
        ],
    )
    return {
        "status": "summand_frontier_audit_solver_and_rank_open",
        "curve": "NIST P-256 / secp256r1",
        "target_log2_work": TARGET_BITS,
        "subgroup_order_base": SUBGROUP_ORDER_BASE,
        "candidate_multipliers": multipliers,
        "summand_domain": [MIN_SUMMANDS, MAX_SUMMANDS],
        "rows_per_column_for_relation_margin": ROWS_PER_COLUMN,
        "model": (
            "Expected signed m-sum decompositions 2^m*B^m/(m!*r), "
            "B=order/2, one target solver returning all roots, B^2 dense "
            "linear algebra, and the two preprocessing proxies from the "
            "existing subgroup frontier audit."
        ),
        "best_output_floor_candidate": rows[0],
        "best_one_target_candidate_by_solver_budget": best_one_target,
        "candidates": rows,
        "claim_limit": (
            "A low output-only work floor is conditional. It does not "
            "demonstrate a solver for the (m-1)-variable Riemann-Roch "
            "system, sufficient independent relation rank, or logarithm "
            "recovery."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_rr_summand_frontier.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    best = report["best_one_target_candidate_by_solver_budget"]
    print(json.dumps({
        "output": str(output),
        "best_multiplier": best["multiplier"],
        "best_summands": best["summands"],
        "factor_base_log2": best["factor_base_log2"],
        "decompositions_per_target_log2": best[
            "expected_unordered_target_decompositions_log2"
        ],
        "linear_algebra_log2": best["dense_B_squared_linear_algebra_log2"],
        "quasilinear_output_floor_log2": best[
            "output_only_total_work_floor_log2"
        ]["quasilinear_preprocessing_model"],
        "all_roots_solver_cap_log2": best[
            "max_all_roots_solver_cost_per_call_log2"
        ]["quasilinear_preprocessing_model"],
        "one_target_relation_margin": best[
            "one_target_yields_at_least_two_rows_per_column_in_mean"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
