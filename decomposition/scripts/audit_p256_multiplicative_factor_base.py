#!/usr/bin/env python3
"""Audit a multiplicative-subgroup factor-base candidate for P-256.

P-256's Solinas-shaped field prime makes 2^32-1 divide p-1. This script
constructs an exact-order subgroup generator and computes the index-calculus
work gate if curve x-coordinates in that subgroup are used as a factor base.
The relation count includes the 2^m sign choices represented by x-only
Semaev equations. No decomposition solver or attack is implemented here.
"""

import argparse
import json
import math
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
TARGET_WORK_BITS = 85.0
SUBGROUP_ORDER = (1 << 32) - 1
SUBGROUP_PRIME_FACTORS = (3, 5, 17, 257, 65537)
FITTED_T8_LOG2 = 56.74628937997329


def find_exact_order_generator():
    if (P - 1) % SUBGROUP_ORDER:
        raise ArithmeticError("candidate subgroup order does not divide p-1")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(2, 1000):
        candidate = pow(base, cofactor, P)
        if (pow(candidate, SUBGROUP_ORDER, P) == 1 and
                all(pow(candidate, SUBGROUP_ORDER // q, P) != 1
                    for q in SUBGROUP_PRIME_FACTORS)):
            return base, candidate
    raise ArithmeticError("failed to find a subgroup generator")


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    """Stable log2(2**a - 2**b), for a > b."""
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def build_report():
    base, generator = find_exact_order_generator()
    if math.prod(SUBGROUP_PRIME_FACTORS) != SUBGROUP_ORDER:
        raise ArithmeticError("incorrect factorization of candidate order")

    # A random x in H is expected to have square curve RHS with density 1/2.
    # The exact valid-x count is not computed. Each valid x gives P and -P.
    log2_h = math.log2(SUBGROUP_ORDER)
    log2_factor_base = log2_h - 1.0
    summands = 8
    log2_signed_support = log2_factor_base + 1.0
    # One Semaev zero represents sign choices modulo simultaneous negation.
    # Deduplicate permutations: a row has an unordered support of 9 x-values.
    log2_ordered_witnesses_per_target = (
        summands * log2_signed_support - math.log2(R)
    )
    log2_distinct_decompositions_per_target = (
        summands * log2_signed_support
        - math.lgamma(summands + 1) / math.log(2)
        - math.log2(R)
    )
    log2_distinct_rows_per_variable = (
        summands * log2_signed_support
        - math.lgamma(summands + 2) / math.log(2)
        - math.log2(R)
    )
    log2_expected_total_relation_rows = (
        log2_factor_base + log2_distinct_rows_per_variable
    )
    log2_linear_algebra = 2 * log2_factor_base
    log2_oracle_cap = log2_subtract(
        TARGET_WORK_BITS, log2_linear_algebra
    ) - log2_factor_base
    log2_fitted_relation_collection = log2_factor_base + FITTED_T8_LOG2
    log2_fitted_total = log2_sum(
        log2_fitted_relation_collection, log2_linear_algebra
    )
    mean_target_decompositions = 2 ** log2_distinct_decompositions_per_target
    target_success_probability = -math.expm1(-mean_target_decompositions)
    target_tagged_collection = (
        log2_factor_base + FITTED_T8_LOG2
        - math.log2(target_success_probability)
    )
    target_tagged_total = log2_sum(
        target_tagged_collection, log2_linear_algebra
    )

    if pow(generator, SUBGROUP_ORDER, P) != 1:
        raise ArithmeticError("generator does not lie in the claimed subgroup")
    if any(pow(generator, SUBGROUP_ORDER // q, P) == 1
           for q in SUBGROUP_PRIME_FACTORS):
        raise ArithmeticError("generator has a proper subgroup order")

    return {
        "status": "candidate_fails_relation_rank_gate_no_p256_attack",
        "curve": "NIST P-256 / secp256r1",
        "field_prime_hex": hex(P),
        "subgroup_order": SUBGROUP_ORDER,
        "subgroup_order_hex": hex(SUBGROUP_ORDER),
        "subgroup_order_factorization": {
            str(q): 1 for q in SUBGROUP_PRIME_FACTORS
        },
        "p_minus_1_divisible_by_subgroup_order": True,
        "witness_base": base,
        "exact_order_generator_hex": hex(generator),
        "exact_order_verified": True,
        "factor_base_candidate": {
            "selection": "x in H with x^3-3*x+b a square in F_p",
            "selector_polynomial": f"X^{SUBGROUP_ORDER}-1",
            "selector_monomial_count": 2,
            "curve_point_density_assumption": 0.5,
            "expected_factor_base_log2": log2_factor_base,
            "expected_signed_group_support_log2": log2_signed_support,
            "exact_valid_x_count_computed": False,
        },
        "eight_summand_gate": {
            "relation_polynomial": "S_9(x_1,...,x_8,x_Q)",
            "ordered_witnesses_per_target_log2":
                log2_ordered_witnesses_per_target,
            "distinct_decompositions_per_target_log2":
                log2_distinct_decompositions_per_target,
            "distinct_relation_rows_per_variable_log2":
                log2_distinct_rows_per_variable,
            "distinct_relation_rows_per_variable":
                2 ** log2_distinct_rows_per_variable,
            "expected_total_relation_rows_log2":
                log2_expected_total_relation_rows,
            "linear_algebra_log2": log2_linear_algebra,
            "arithmetic_oracle_cap_log2_if_rank_gate_met": log2_oracle_cap,
            "rank_gate_sufficient_by_expected_unique_row_count":
                log2_distinct_rows_per_variable >= 0,
            "fitted_t8_log2": FITTED_T8_LOG2,
            "fitted_relation_collection_log2":
                log2_fitted_relation_collection,
            "fitted_total_log2": log2_fitted_total,
            "interpretation": (
                "The ordered tuple count is about one witness per target, but "
                "permutations give duplicate equations. After deduplication, "
                "the expected distinct rows are far below the factor-base "
                "size, so the arithmetic oracle cap is inapplicable. The "
                "fitted t8 proxy is also above the sub-85 gate, and the "
                "binomial selector does not itself provide a solver."
            ),
        },
        "target_tagged_gate": {
            "mean_distinct_decompositions_per_target_log2":
                log2_distinct_decompositions_per_target,
            "mean_distinct_decompositions_per_target":
                mean_target_decompositions,
            "poisson_success_probability": target_success_probability,
            "relation_collection_log2": target_tagged_collection,
            "linear_algebra_log2": log2_linear_algebra,
            "total_work_log2": target_tagged_total,
            "interpretation": (
                "The fixed-target decomposition mean deduplicates summand "
                "permutations. With the fitted t8 and target retries, this "
                "subgroup is far above the sub-85 gate."
            ),
        },
        "claim_limit": (
            "The subgroup and sparse selector are exact. The point count in "
            "H, relation rank, restricted-input S_9 solver cost, relation "
            "certificates, and full logarithm recovery have not been computed."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_multiplicative_factor_base.json"))
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "subgroup_order": report["subgroup_order"],
        "factor_base_log2": report["factor_base_candidate"][
            "expected_factor_base_log2"
        ],
        "distinct_rows_per_variable": report["eight_summand_gate"][
            "distinct_relation_rows_per_variable"
        ],
        "fitted_total_log2": report["eight_summand_gate"][
            "fitted_total_log2"
        ],
            "conditional_oracle_cap_log2": report["eight_summand_gate"][
            "arithmetic_oracle_cap_log2_if_rank_gate_met"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
