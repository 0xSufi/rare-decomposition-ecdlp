#!/usr/bin/env python3
"""Audit finite-work gates for Semaev index calculus below 85 bits.

This is an arithmetic audit of the explicit model used in the December 2026
public P-256 assessment.  Its t_6 value is a fitted assumption, not a measured
decomposition oracle.  The output keeps that assumption separate from the
necessary per-query thresholds implied by T = s*t + s^2.
"""

import argparse
import json
import math
from pathlib import Path


FIELD_BITS = 256
TARGET_WORK_BITS = 85.0
MODEL_T6_LOG2 = 42.6
ARITIES = (5, 6, 7, 8, 9)


def partitions_leq(n, r):
    """Number of partitions of n into at most r parts."""
    dp = [[0] * (n + 1) for _ in range(r + 1)]
    dp[0][0] = 1
    for k in range(1, r + 1):
        for total in range(n + 1):
            dp[k][total] = dp[k - 1][total]
            if total >= k:
                dp[k][total] += dp[k][total - k]
    return dp[r][n]


def symmetric_monomial_count(arity):
    """Count monomial symmetric functions through the S_(m+1) degree."""
    degree = 1 << (arity - 1)
    variables = arity + 1
    return sum(partitions_leq(total, variables)
               for total in range(degree + 1))


def log2_sum(a, b):
    """Stable log2(2**a + 2**b)."""
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    """Stable log2(2**a - 2**b), for a > b."""
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def build_report():
    sym_sizes = {m: symmetric_monomial_count(m) for m in ARITIES}
    symmetric_basis_sizes = {
        m: math.comb((1 << (m - 1)) + m + 1, m + 1)
        for m in ARITIES
    }
    reference_size = sym_sizes[6]
    basis_reference_size = symmetric_basis_sizes[6]
    rows = []
    for m in ARITIES:
        log2_base = FIELD_BITS / m
        log2_linear_algebra = 2 * log2_base
        log2_oracle_model = MODEL_T6_LOG2 + math.log2(
            sym_sizes[m] / reference_size)
        log2_relation_collection = log2_base + log2_oracle_model
        log2_total = log2_sum(log2_relation_collection,
                              log2_linear_algebra)
        log2_basis_scaled_oracle = MODEL_T6_LOG2 + math.log2(
            symmetric_basis_sizes[m] / basis_reference_size)
        log2_basis_scaled_relation = log2_base + log2_basis_scaled_oracle
        log2_basis_scaled_total = log2_sum(log2_basis_scaled_relation,
                                           log2_linear_algebra)
        log2_oracle_limit_for_target = (
            log2_subtract(TARGET_WORK_BITS, log2_linear_algebra)
            - log2_base
            if log2_linear_algebra < TARGET_WORK_BITS else None
        )
        rows.append({
            "summands": m,
            "factor_base_log2": log2_base,
            "linear_algebra_log2": log2_linear_algebra,
            "symmetric_summation_polynomial_monomials": sym_sizes[m],
            "partitions_in_coordinate_degree_box": symmetric_basis_sizes[m],
            "fitted_oracle_log2": log2_oracle_model,
            "fitted_relation_collection_log2": log2_relation_collection,
            "fitted_total_log2": log2_total,
            "max_oracle_log2_for_total_below_85": log2_oracle_limit_for_target,
            "linear_algebra_alone_below_85":
                log2_linear_algebra < TARGET_WORK_BITS,
            "fitted_model_below_85": log2_total < TARGET_WORK_BITS,
            "balanced_oracle_log2": log2_base,
            "basis_scaled_oracle_log2": log2_basis_scaled_oracle,
            "basis_scaled_total_log2": log2_basis_scaled_total,
        })

    # A relation row is an unordered support of m+1 factor-base x-values.
    # Each support has 2^m sign patterns modulo global negation. Under the
    # random-sum model E[rows] ~= 2^m * binom(s,m+1) / n. Set the factor-base
    # size to the point where this expectation reaches s rows.
    rank_aware_rows = []
    for m in ARITIES:
        log2_base = (
            FIELD_BITS + math.lgamma(m + 2) / math.log(2) - m
        ) / m
        log2_linear_algebra = 2 * log2_base
        base_row = next(row for row in rows if row["summands"] == m)
        log2_fitted_relation = log2_base + base_row["fitted_oracle_log2"]
        log2_fitted_total = log2_sum(
            log2_fitted_relation, log2_linear_algebra
        )
        log2_basis_relation = (
            log2_base + base_row["basis_scaled_oracle_log2"]
        )
        log2_basis_total = log2_sum(
            log2_basis_relation, log2_linear_algebra
        )
        log2_oracle_cap = (
            log2_subtract(TARGET_WORK_BITS, log2_linear_algebra)
            - log2_base
            if log2_linear_algebra < TARGET_WORK_BITS else None
        )
        rank_aware_rows.append({
            "summands": m,
            "factor_base_log2_for_one_expected_unique_row_per_variable":
                log2_base,
            "linear_algebra_log2": log2_linear_algebra,
            "fitted_oracle_log2": base_row["fitted_oracle_log2"],
            "fitted_total_log2": log2_fitted_total,
            "basis_scaled_oracle_log2":
                base_row["basis_scaled_oracle_log2"],
            "basis_scaled_total_log2": log2_basis_total,
            "max_oracle_log2_for_total_below_85": log2_oracle_cap,
        })

    m7 = next(row for row in rows if row["summands"] == 7)
    return {
        "status": "finite_thresholds_only_no_p256_attack",
        "curve": "NIST P-256 / secp256r1",
        "model": {
            "formula": "T = s*t_m + s^2; s = 2^(256/m)",
            "fitted_log2_t6": MODEL_T6_LOG2,
            "scaling_rule": "t_m = t_6 * S_(m+1)_symmetric_monomials / S_7_symmetric_monomials",
            "source": "December 2026 public P-256 assessment, fork.py and fork.json",
            "source_url": "https://github.com/dominant-strategies/ecc-vulnerability-research",
            "evidence_limit": "t_6 is fitted to a reported headline, and polynomial-size ratios are a model for solver cost; neither is an implementation measurement or theorem. The source's symmetric count uses total degree <= the individual-variable degree, which is not the full symmetric-monomial basis permitted by Semaev's degree theorem.",
            "distinct_relation_count_heuristic": (
                "For s factor-base x-coordinates, the random-sum estimate for "
                "distinct relation rows is 2^m*binom(s,m+1)/n. This deduplicates "
                "summand permutations and counts signs modulo global negation. "
                "The rank-aware table chooses s so this expectation reaches s."
            ),
        },
        "rows": rows,
        "rank_aware_rows": rank_aware_rows,
        "m6_gate": {
            "linear_algebra_log2": next(row["linear_algebra_log2"] for row in rows if row["summands"] == 6),
            "conclusion": "The modeled factor-base linear algebra alone exceeds 2^85 work, independent of decomposition-oracle speed.",
        },
        "m7_gate": {
            "max_oracle_log2_for_total_below_85": m7["max_oracle_log2_for_total_below_85"],
            "balanced_oracle_log2": m7["balanced_oracle_log2"],
            "fitted_oracle_log2": m7["fitted_oracle_log2"],
            "fitted_total_log2": m7["fitted_total_log2"],
            "basis_scaled_oracle_log2": m7["basis_scaled_oracle_log2"],
            "basis_scaled_total_log2": m7["basis_scaled_total_log2"],
            "conclusion": "A seven-summand route crosses 85 bits only if an actual decomposition oracle stays below the stated threshold. The published total-degree partition count is not the full symmetric-monomial basis allowed by the per-variable degree bound. Scaling by the full allowed basis dimension gives 2^88.775 total work, still only a proxy and not a measured lower bound.",
        },
        "rank_aware_m7_gate": next(
            row for row in rank_aware_rows if row["summands"] == 7
        ),
        "degree_audit": {
            "source_url": "https://www.degruyterbrill.com/de/document/doi/10.1515/jmc-2019-0029/html",
            "theorem": "For S_r, degree in each variable is 2^(r-2), and total degree is (r-1)*2^(r-2).",
            "example": "S_3 has per-variable degree 2 but contains x_1^2*x_3^2, of total degree 4; the reported count truncates partitions at total degree 2.",
            "interpretation": "The coordinate-degree-bounded symmetric basis has one monomial-symmetric basis vector per partition fitting an r by d rectangle, counted by binomial(d+r,r). This is an ambient-basis dimension, not the exact support size of S_r.",
        },
        "torsion_symmetry_audit": {
            "curve_order_source": "NIST SP 800-186, P-256 parameters: cofactor 1 and prime subgroup order n",
            "curve_order_source_url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-186.pdf#page=21",
            "subgroup_order_is_odd": True,
            "rational_nonidentity_2_torsion_over_Fp": False,
            "reason": "A group of odd prime order has no element of order 2.",
            "known_symmetrized_polynomial_requirement": "The cited odd-characteristic construction uses a rational 2-torsion point or full rational 2-torsion.",
            "symmetrized_polynomial_source_url": "https://citeseerx.ist.psu.edu/document?doi=69361f91c7f6fc2048c210621a9ca3d45e1702d8&repid=rep1&type=pdf#page=17",
            "extension_audit": "data/p256_2torsion_extension.json",
            "ordinary_semaev_term_counts_reported": {
                "S3": 5,
                "S4": 36,
                "S5": 940,
                "S6": None,
            },
            "interpretation": "The torsion translate factor-base reduction cannot apply inside E(F_p). The full 2-torsion splits over F_(p^3), and the cited normalized full-torsion coordinate becomes available over F_(p^6), but those extension-field translations do not preserve the P-256 base group. The Galois-descended quotient by all E[2] is [2]:E->E, which only relabels this odd-order group. A compact restricted-input solver remains unmeasured; the published table is not a lower bound on P-256 polynomial support.",
        },
        "claim_limit": "This identifies a numerical target for the missing finite-size oracle. No P-256 relation was collected, no oracle was measured, and no P-256 logarithm was recovered.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_sub85_gate.json"))
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "m6_linear_algebra_log2": report["m6_gate"]["linear_algebra_log2"],
        "m7_oracle_cap_log2": report["m7_gate"]["max_oracle_log2_for_total_below_85"],
        "m7_reported_count_proxy_total_log2": report["m7_gate"]["fitted_total_log2"],
        "m7_degree_box_proxy_total_log2": report["m7_gate"]["basis_scaled_total_log2"],
        "m7_rank_aware_fitted_total_log2": report[
            "rank_aware_m7_gate"
        ]["fitted_total_log2"],
    }, indent=2))


if __name__ == "__main__":
    main()
