#!/usr/bin/env python3
"""Quantitative audit of novel algebraic extensions for P-256 index calculus.

Evaluates three structural levers beyond naive subgroup/coset factor bases:
1. Doubling-chain closed factor bases: F = U_{j=0}^{k-1} [2^j]F_0
2. Multi-target batching on the 8th variable: G_M(x_8) = 0
3. Combined doubling-chain + multi-target batching thresholds
"""

import json
import math
from pathlib import Path

P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
TARGET_WORK_BITS = 85.0
SUMMANDS = 7
FITTED_T7_LOG2 = 48.82283693721072
FULL_BASIS_T7_LOG2 = 52.203945481834296


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        return None
    return a + math.log2(1 - 2 ** (b - a))


def audit_doubling_chain(k_values=(1, 2, 3, 4, 6, 8), target_rows_per_var=2.0):
    """Count homogeneous zero sums; retained as a diagnostic, not a DLP gate."""
    results = []
    for k in k_values:
        # Set E[rows] / B_0 = target_rows_per_var:
        # (2^m * (k * B_0)^(m+1) / ((m+1)! * R)) / B_0 = target_rows_per_var
        # => B_0^m = target_rows_per_var * (m+1)! * R / (2^m * k^(m+1))
        log2_b0 = (
            math.log2(target_rows_per_var)
            + math.lgamma(SUMMANDS + 2) / math.log(2)
            + math.log2(R)
            - SUMMANDS
            - (SUMMANDS + 1) * math.log2(k)
        ) / SUMMANDS
        log2_eff_b = log2_b0 + math.log2(k)
        log2_la = 2 * log2_b0
        log2_oracle_cap = log2_subtract(TARGET_WORK_BITS, log2_la) - log2_b0
        fitted_total = log2_sum(log2_b0 + FITTED_T7_LOG2, log2_la)
        basis_total = log2_sum(log2_b0 + FULL_BASIS_T7_LOG2, log2_la)
        results.append({
            "status": "homogeneous_zero_sum_count_diagnostic_only",
            "chain_length_k": k,
            "seed_unknowns_B0_log2": round(log2_b0, 4),
            "effective_points_kB0_log2": round(log2_eff_b, 4),
            "linear_algebra_B0_sq_log2": round(log2_la, 4),
            "max_oracle_t7_for_sub85_log2": round(log2_oracle_cap, 4),
            "fitted_total_work_log2": round(fitted_total, 4),
            "full_basis_total_work_log2": round(basis_total, 4),
        })
    return results


def estimate_target_tagged_chain(k, log2_lambda, log2_oracle,
                                 rows_per_seed=2.0):
    """Target-tagged relations with logs compressed through doubling chains.

    The effective factor base has B_eff=k*B0 x-orbits, but its B0 seeds are
    the only unknown logarithms. A random target is decomposed into SUMMANDS
    effective points. Its row coefficient for seed i is the signed sum of
    2^j values for images [2^j]A_i.
    """
    log2_factorial = math.lgamma(SUMMANDS + 1) / math.log(2)
    log2_effective_base = (
        math.log2(R) + log2_factorial - SUMMANDS + log2_lambda
    ) / SUMMANDS
    log2_seed_columns = log2_effective_base - math.log2(k)
    lam = 2 ** log2_lambda
    success = -math.expm1(-lam)
    seed_columns = 2 ** log2_seed_columns
    # Under the random distinct-seed-support heuristic, each successful
    # seven-term row touches a given column with probability about 7/B0.
    # Thus c*B0 rows leave B0*exp(-7c) isolated columns in expectation.
    expected_isolated_columns = seed_columns * math.exp(
        -SUMMANDS * rows_per_seed
    )
    no_isolated_columns_probability = math.exp(-expected_isolated_columns)
    rows_for_99pct_no_isolates = (
        math.log(seed_columns) + math.log(100.0)
    ) / SUMMANDS
    log2_attempts = (
        log2_seed_columns + math.log2(rows_per_seed) - math.log2(success)
    )
    relation_log2 = log2_attempts + log2_oracle
    linear_algebra_log2 = 2 * log2_seed_columns
    total = log2_sum(relation_log2, linear_algebra_log2)
    total_with_two_bit_oracle_surcharge = log2_sum(
        relation_log2 + 2.0, linear_algebra_log2
    )
    oracle_cap = (
        log2_subtract(TARGET_WORK_BITS, linear_algebra_log2) - log2_attempts
        if linear_algebra_log2 < TARGET_WORK_BITS else None
    )
    return {
        "chain_length_k": k,
        "rows_per_seed_rank_reserve": rows_per_seed,
        "mean_signed_decompositions_per_random_target": lam,
        "target_success_probability_poisson": success,
        "effective_x_orbit_base_log2": log2_effective_base,
        "effective_signed_point_base_log2": log2_effective_base + 1,
        "unknown_seed_log_columns_log2": log2_seed_columns,
        "expected_isolated_seed_columns_random_support":
            expected_isolated_columns,
        "probability_no_isolated_seed_columns_random_support":
            no_isolated_columns_probability,
        "target_seed_isolation_probability_random_support":
            math.exp(-SUMMANDS * rows_per_seed),
        "rows_per_seed_for_99pct_no_isolates_random_support":
            rows_for_99pct_no_isolates,
        "expected_target_solver_calls_log2": log2_attempts,
        "relation_collection_log2": relation_log2,
        "linear_algebra_log2": linear_algebra_log2,
        "total_work_log2": total,
        "total_work_log2_with_two_bit_oracle_surcharge":
            total_with_two_bit_oracle_surcharge,
        "oracle_surcharge_tolerance_bits_for_sub85":
            TARGET_WORK_BITS - total,
        "oracle_t7_cap_for_total_below_85_log2": oracle_cap,
        "seed_collision_probability_per_7_summand_row_proxy":
            min(1.0, math.comb(SUMMANDS, 2) / (2 ** log2_seed_columns)),
        "oracle_log2_assumption": log2_oracle,
    }


def golden_minimum(function, left=-8.0, right=8.0, iterations=120):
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


def optimize_target_tagged_chain(k, log2_oracle, rows_per_seed=2.0):
    def objective(log2_lambda):
        return estimate_target_tagged_chain(
            k, log2_lambda, log2_oracle, rows_per_seed
        )["total_work_log2"]

    log2_lambda, total = golden_minimum(objective)
    result = estimate_target_tagged_chain(
        k, log2_lambda, log2_oracle, rows_per_seed
    )
    result["log2_lambda_at_optimum"] = log2_lambda
    result["margin_below_85_bits"] = TARGET_WORK_BITS - total
    result["preprocessing_point_generation_log2_proxy"] = result[
        "effective_x_orbit_base_log2"
    ]
    return result


def audit_target_tagged_doubling_chain(
    k_values=(1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 65536, 1048576),
    row_reserves=(2.0, 3.0, 4.0),
):
    cases = []
    for k in k_values:
        for rows_per_seed in row_reserves:
            cases.append({
                "chain_length_k": k,
                "rows_per_seed_rank_reserve": rows_per_seed,
                "public_fitted_t7": optimize_target_tagged_chain(
                    k, FITTED_T7_LOG2, rows_per_seed
                ),
                "full_coordinate_degree_proxy_t7": optimize_target_tagged_chain(
                    k, FULL_BASIS_T7_LOG2, rows_per_seed
                ),
            })
    return cases


def audit_multitarget_batching(log2_b0=38.075, batch_sizes=(1, 16, 64, 257, 771, 2048), exponents=(0.35, 0.50)):
    """Audit M-target batching on x_8 where query cost scales as t_7(M) = t_7(1) * M^alpha,
    yielding ~M candidate targets per solve (effective per-relation cost t_7(1) * M^(alpha - 1)).
    """
    log2_la = 2 * log2_b0
    results = []
    for M in batch_sizes:
        row = {"batch_size_M": M, "linear_algebra_log2": round(log2_la, 4)}
        for alpha in exponents:
            eff_t7_fitted = FITTED_T7_LOG2 + (alpha - 1.0) * math.log2(M)
            eff_t7_basis = FULL_BASIS_T7_LOG2 + (alpha - 1.0) * math.log2(M)
            tot_fitted = log2_sum(log2_b0 + eff_t7_fitted, log2_la)
            tot_basis = log2_sum(log2_b0 + eff_t7_basis, log2_la)
            row[f"alpha_{alpha:.2f}_eff_fitted_t7_log2"] = round(eff_t7_fitted, 4)
            row[f"alpha_{alpha:.2f}_fitted_total_log2"] = round(tot_fitted, 4)
            row[f"alpha_{alpha:.2f}_basis_total_log2"] = round(tot_basis, 4)
            row[f"alpha_{alpha:.2f}_sub85_fitted"] = tot_fitted < TARGET_WORK_BITS
            row[f"alpha_{alpha:.2f}_sub85_basis"] = tot_basis < TARGET_WORK_BITS
        results.append(row)
    return results


def main():
    p_plus_1 = P + 1
    v2 = (p_plus_1 & -p_plus_1).bit_length() - 1
    report = {
        "p_plus_1_two_adic_valuation": v2,
        "doubling_chain_homogeneous_diagnostic": audit_doubling_chain(),
        "doubling_chain_target_tagged_gate": {
            "status": "conditional_work_model_not_a_measured_attack",
            "relation_model": (
                "F is the union of k seed images [2^j]F0. Seed Q among the "
                "B0 unknown-log columns; choose random public targets uP. "
                "Each 7-summand decomposition gives a linear equation in "
                "the B0 seed logs, with coefficients +/-2^j."
            ),
            "coverage_model": (
                "lambda ~= 2^7*binom(k*B0,7)/r; Poisson target success "
                "1-exp(-lambda). This uses distinct x-orbit supports and "
                "drops the O(21/B0) fraction with repeated seed indices."
            ),
            "rank_model": (
                "Rows are assumed to have seven distinct, approximately "
                "uniform seed indices. At c rows per seed, random support "
                "leaves B0*exp(-7c) isolated columns in expectation. Two rows "
                "per seed may leave isolated columns when B0 is large, so the "
                "reserve must scale with log(B0). At the k=2^20 candidate, "
                "three rows per seed leave only about 1.5e-4 isolated columns "
                "in expectation. Absence of isolated columns still does not "
                "prove full matrix rank. Q itself is isolated with probability "
                "about exp(-7c), but the ECDLP only needs Q-log identifiability, "
                "so free columns outside Q's component may be harmless; the "
                "required test is whether e_Q lies in the row space."
            ),
            "doubling_orbit_bound": (
                "For P-256, a direct exact scalar scan verifies that 2^j "
                "are distinct modulo +/-r for every 0<=j<2^20; see "
                "scripts/audit_p256_doubling_orbits.py and "
                "data/p256_doubling_orbits.json."
            ),
            "cases": audit_target_tagged_doubling_chain(),
        },
        "multitarget_x8_batching_gate": audit_multitarget_batching(),
    }
    out = Path("data/p256_algebraic_extensions_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
