#!/usr/bin/env python3
"""Compare x-orbit work gates for shared and tagged P-256 factor bases.

One x-coordinate represents the pair {P,-P}; relation rows carry signs.
For a shared base, summand permutations describe the same relation, so the
target coverage mean includes 1/m!. For m independently tagged bases, tuples
are position-labeled and there is no permutation divisor, but the matrix has
m times as many columns. Coverage is estimated with a Poisson model.
"""

import argparse
import json
import math
from pathlib import Path


GROUP_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
TARGET_BITS = 85.0
FITTED_T = {
    6: 42.6,
    7: 48.82283693721072,
    8: 56.74628937997329,
}
FULL_DEGREE_BASIS_T7 = 52.203945481834296


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def estimate(mode, m, log2_lambda, log2_oracle):
    log2_factorial = math.lgamma(m + 1) / math.log(2)
    if mode == "shared_base":
        # lambda ~= 2^m * binom(B,m)/n. The binomial is B^m/m! at this size.
        log2_columns = (
            math.log2(GROUP_ORDER) + log2_factorial - m + log2_lambda
        ) / m
        mode_description = (
            "one common x-orbit base; unordered supports deduplicate m! permutations"
        )
    elif mode == "independent_tagged_bases":
        # Each of m independent position-tagged bases has B x-orbits.
        log2_columns = (
            math.log2(GROUP_ORDER) - m + log2_lambda
        ) / m + math.log2(m)
        mode_description = (
            "m independent x-orbit bases; one tagged block per summand, no m! loss"
        )
    else:
        raise ValueError(f"unknown factor-base mode: {mode}")

    # Convert total tagged columns back to per-block size for the independent case.
    log2_per_block = (
        log2_columns if mode == "shared_base"
        else log2_columns - math.log2(m)
    )
    lam = 2 ** log2_lambda
    probability = -math.expm1(-lam)
    log2_probability = math.log2(probability)
    collection = log2_columns + log2_oracle - log2_probability
    linear_algebra = 2 * log2_columns
    total = log2_sum(collection, linear_algebra)
    oracle_cap = (
        log2_subtract(TARGET_BITS, linear_algebra)
        - log2_columns + log2_probability
        if linear_algebra < TARGET_BITS else None
    )
    return {
        "mode_description": mode_description,
        "mean_signed_decompositions_per_target": lam,
        "decomposition_success_probability_poisson": probability,
        "columns_log2": log2_columns,
        "per_block_x_orbit_size_log2": log2_per_block,
        "signed_point_support_per_block_log2": log2_per_block + 1,
        "relation_collection_log2": collection,
        "linear_algebra_log2": linear_algebra,
        "total_work_log2": total,
        "oracle_log2_cap_for_total_below_85": oracle_cap,
    }


def golden_minimum(function, left, right, iterations=120):
    ratio = (math.sqrt(5) - 1) / 2
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    y1, y2 = function(x1), function(x2)
    for _ in range(iterations):
        if y1 > y2:
            left, x1, y1 = x1, x2, y2
            x2 = left + ratio * (right - left)
            y2 = function(x2)
        else:
            right, x2, y2 = x2, x1, y1
            x1 = right - ratio * (right - left)
            y1 = function(x1)
    x = (left + right) / 2
    return x, function(x)


def optimize(mode, m, log2_oracle):
    def total(log2_lambda):
        return estimate(mode, m, log2_lambda, log2_oracle)["total_work_log2"]

    optimum_log2_lambda, optimum_total = golden_minimum(total, -8, 8)
    optimum = estimate(mode, m, optimum_log2_lambda, log2_oracle)
    lambda_ten = estimate(mode, m, math.log2(10), log2_oracle)
    return {
        "factor_base_mode": mode,
        "summands": m,
        "oracle_log2_assumption": log2_oracle,
        "poisson_optimized": {
            "log2_mean_decompositions": optimum_log2_lambda,
            **optimum,
            "margin_below_85_bits": TARGET_BITS - optimum_total,
        },
        "lambda_10": {
            **lambda_ten,
            "margin_below_85_bits":
                TARGET_BITS - lambda_ten["total_work_log2"],
        },
        "oracle_cost_assumptions": [
            "One oracle call costs 2^t even when the target has no decomposition.",
            "The fitted t_m is uniform in the factor-base size and representation.",
            "Sparse linear algebra on N columns costs N^2 field operations.",
        ],
    }


def optimize_all_roots(m, log2_oracle):
    """Counterfactual: one target solve enumerates every decomposition."""
    def work(log2_lambda):
        root = estimate("shared_base", m, log2_lambda, log2_oracle)
        # estimate() gives the shared-base orbit count for this lambda.
        log2_columns = root["columns_log2"]
        relation_collection = log2_columns + log2_oracle - log2_lambda
        linear_algebra = 2 * log2_columns
        return log2_sum(relation_collection, linear_algebra)

    log2_lambda, total = golden_minimum(work, -8, 16)
    root = estimate("shared_base", m, log2_lambda, log2_oracle)
    log2_columns = root["columns_log2"]
    collection = log2_columns + log2_oracle - log2_lambda
    la = 2 * log2_columns
    lam = 2 ** log2_lambda
    fixed_ten = estimate("shared_base", m, math.log2(10), log2_oracle)
    fixed_ten_collection = (
        fixed_ten["columns_log2"] + log2_oracle - math.log2(10)
    )
    fixed_ten_la = 2 * fixed_ten["columns_log2"]
    fixed_ten_collection_cap = log2_subtract(TARGET_BITS, fixed_ten_la)
    fixed_ten_max_log2_overhead = (
        fixed_ten_collection_cap - fixed_ten["columns_log2"]
        - log2_oracle + math.log2(10)
    )
    single_witness_optimum = optimize(
        "shared_base", m, log2_oracle
    )["poisson_optimized"]
    single_lambda = single_witness_optimum[
        "mean_signed_decompositions_per_target"
    ]
    single_root_gate = estimate(
        "shared_base", m, math.log2(single_lambda), log2_oracle
    )
    single_root_collection = (
        single_root_gate["columns_log2"] + log2_oracle - math.log2(single_lambda)
    )
    single_root_la = single_root_gate["linear_algebra_log2"]
    single_root_total = log2_sum(single_root_collection, single_root_la)
    if single_root_la < TARGET_BITS:
        collection_cap = log2_subtract(TARGET_BITS, single_root_la)
        max_call_overhead_log2 = (
            collection_cap - single_root_gate["columns_log2"]
            - log2_oracle + math.log2(single_lambda)
        )
    else:
        max_call_overhead_log2 = None
    return {
        "status": "counterfactual_all_roots_per_target_oracle",
        "summands": m,
        "oracle_log2_assumption": log2_oracle,
        "poisson_optimized": {
            "mean_distinct_roots_per_target": lam,
            "columns_log2": log2_columns,
            "target_solves_log2_to_collect_B_rows": log2_columns - log2_lambda,
            "relation_collection_log2": collection,
            "linear_algebra_log2": la,
            "total_work_log2": total,
        },
        "lambda_10": {
            "mean_distinct_roots_per_target": 10,
            "columns_log2": fixed_ten["columns_log2"],
            "target_solves_log2_to_collect_B_rows":
                fixed_ten["columns_log2"] - math.log2(10),
            "relation_collection_log2": fixed_ten_collection,
            "linear_algebra_log2": fixed_ten_la,
            "total_work_log2": log2_sum(fixed_ten_collection, fixed_ten_la),
            "maximum_target_solver_overhead_factor_for_sub85":
                2 ** fixed_ten_max_log2_overhead,
        },
        "at_single_witness_optimal_coverage": {
            "mean_distinct_roots_per_target": single_lambda,
            "columns_log2": single_root_gate["columns_log2"],
            "relation_collection_log2": single_root_collection,
            "linear_algebra_log2": single_root_la,
            "total_work_log2": single_root_total,
            "maximum_target_solver_overhead_factor_for_sub85":
                2 ** max_call_overhead_log2,
            "maximum_target_solver_overhead_log2": max_call_overhead_log2,
        },
        "critical_unverified_assumption": (
            "A witness-producing target solver returns all distinct roots of "
            "the S_8/factor-base system for cost 2^t, rather than charging "
            "2^t for each returned relation. It must also produce enough "
            "informative rows across target tags."
        ),
    }


def integer_partitions(total, maximum=None):
    """Yield nonincreasing integer partitions of total."""
    if maximum is None:
        maximum = total
    if total == 0:
        yield ()
        return
    for first in range(min(total, maximum), 0, -1):
        for rest in integer_partitions(total - first, first):
            yield (first,) + rest


def estimate_grouped_tagged(groups, log2_lambda, log2_oracle):
    """Shared supports within tagged blocks, with independent bases per block."""
    m = sum(groups)
    k = len(groups)
    log2_factorials = sum(
        math.lgamma(size + 1) / math.log(2) for size in groups
    )
    # lambda ~= 2^m * B^m / (n * product_j groups[j]!). Each block
    # contributes B orbit columns, so the total matrix has k*B columns.
    log2_per_block = (
        math.log2(GROUP_ORDER) + log2_factorials - m + log2_lambda
    ) / m
    log2_columns = log2_per_block + math.log2(k)
    lam = 2 ** log2_lambda
    probability = -math.expm1(-lam)
    collection = log2_columns + log2_oracle - math.log2(probability)
    linear_algebra = 2 * log2_columns
    return {
        "groups": list(groups),
        "mean_signed_decompositions_per_target": lam,
        "decomposition_success_probability_poisson": probability,
        "columns_log2": log2_columns,
        "per_block_x_orbit_size_log2": log2_per_block,
        "relation_collection_log2": collection,
        "linear_algebra_log2": linear_algebra,
        "total_work_log2": log2_sum(collection, linear_algebra),
    }


def optimize_grouped_tagged(groups, log2_oracle):
    def total(log2_lambda):
        return estimate_grouped_tagged(
            groups, log2_lambda, log2_oracle
        )["total_work_log2"]

    optimum_log2_lambda, optimum_total = golden_minimum(total, -8, 8)
    return {
        **estimate_grouped_tagged(groups, optimum_log2_lambda, log2_oracle),
        "summands": sum(groups),
        "oracle_log2_assumption": log2_oracle,
        "log2_mean_decompositions_at_optimum": optimum_log2_lambda,
        "margin_below_85_bits": TARGET_BITS - optimum_total,
    }


def build_report():
    rows = []
    for m, t in FITTED_T.items():
        rows.append({
            "summands": m,
            "shared_base": optimize("shared_base", m, t),
            "independent_tagged_bases":
                optimize("independent_tagged_bases", m, t),
        })
    degree_box = optimize(
        "shared_base", 7, FULL_DEGREE_BASIS_T7
    )
    all_roots_fitted = optimize_all_roots(7, FITTED_T[7])
    all_roots_degree_box = optimize_all_roots(7, FULL_DEGREE_BASIS_T7)
    grouped = [
        optimize_grouped_tagged(groups, FITTED_T[7])
        for groups in integer_partitions(7)
    ]
    grouped.sort(key=lambda row: row["total_work_log2"])
    return {
        "status": "conditional_cost_model_only_no_attack",
        "curve": "NIST P-256 / secp256r1",
        "group_order": GROUP_ORDER,
        "orbit_model": {
            "columns": "one column per x-coordinate orbit {P,-P}",
            "signed_point_choices_per_x_tuple": "2^m",
            "shared_base_distinct_support_count":
                "2^m * binom(B,m), hence lambda ~= 2^m*B^m/(m!*n)",
            "independent_tagged_tuple_count":
                "2^m * product(B_i), with no permutation divisor",
            "coverage_probability": "1-exp(-lambda), Poisson heuristic",
        },
        "rows": rows,
        "m7_full_coordinate_degree_box_proxy": {
            "oracle_log2_assumption": FULL_DEGREE_BASIS_T7,
            "shared_base_optimized_total_log2": degree_box[
                "poisson_optimized"
            ]["total_work_log2"],
            "shared_base_lambda_10_total_log2": degree_box[
                "lambda_10"
            ]["total_work_log2"],
        },
        "m7_all_roots_per_target_counterfactual": {
            "public_fitted_t7": all_roots_fitted,
            "full_degree_box_t7": all_roots_degree_box,
            "interpretation": (
                "This counterfactual can cross 85 only if one target solve "
                "enumerates all roots at approximately the single-witness "
                "oracle cost. The public source labels t_m as a per-relation "
                "fit and does not establish this amortization."
            ),
        },
        "m7_grouped_tagged_bases": {
            "status": "conditional_partition_sweep",
            "model": (
                "Each integer-partition block gets its own tagged x-orbit "
                "base; summands within a block share a base, so support "
                "permutations divide by the product of block factorials. "
                "The matrix has one B-column block per partition part."
            ),
            "assumptions": [
                "The fitted t7 applies unchanged to every tagged-block encoding.",
                "Different tagged bases have equal size B and negligible overlap.",
                "Each target success yields one informative row on average.",
                "Sparse linear algebra costs N^2 field operations on N columns.",
            ],
            "best_partition": grouped[0],
            "all_partitions_sorted": grouped,
            "interpretation": (
                "The shared-base partition [7] is best at the public fitted "
                "t7; no intermediate tagged-base partition crosses 85 bits."
            ),
        },
        "claim_limit": (
            "The single-witness models do not cross below 85 bits. The "
            "all-roots counterfactual is not supported by the public per-relation "
            "fit (the public code explicitly calls t6 ops per relation), and its "
            "informative-row condition is unmeasured. All t_m "
            "values are fitted, not measured; Poisson coverage is heuristic."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_x_orbit_gate.json"))
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {}
    for row in report["rows"]:
        summary[str(row["summands"])] = {
            mode: {
                "optimized_total_log2": row[mode]["poisson_optimized"][
                    "total_work_log2"
                ],
                "lambda": row[mode]["poisson_optimized"][
                    "mean_signed_decompositions_per_target"
                ],
            }
            for mode in ("shared_base", "independent_tagged_bases")
        }
    print(json.dumps({"output": str(args.output), "gates": summary}, indent=2))
    print(json.dumps({
        "m7_all_roots_counterfactual": report[
            "m7_all_roots_per_target_counterfactual"
        ]["public_fitted_t7"]["lambda_10"],
    }, indent=2))


if __name__ == "__main__":
    main()
