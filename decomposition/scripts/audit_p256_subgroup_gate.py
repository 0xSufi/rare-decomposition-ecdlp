#!/usr/bin/env python3
"""Audit a rank-aware seven-summand P-256 subgroup factor-base gate.

The candidate subgroup has exact order 578943015663 in F_p^*. The relation
count treats the m summands as an unordered support and counts sign patterns
modulo global negation, so permutations do not inflate the number of distinct
linear equations. The sub-85 estimate is conditional on a faster restricted-
input solver; no such solver or attack is implemented here.
"""

import argparse
import json
import math
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
TARGET_WORK_BITS = 85.0
SUMMANDS = 7
SUBGROUP_ORDER = 578_943_015_663
SUBGROUP_PRIME_FACTORIZATION = {3: 1, 257: 1, 1531: 1, 490_463: 1}
SUBGROUP_PRIME_FACTORS = tuple(SUBGROUP_PRIME_FACTORIZATION)
CURVE_X_DENSITY = 0.5
FITTED_T7_LOG2 = 48.82283693721072
FULL_COORDINATE_BASIS_T7_LOG2 = 52.203945481834296


def is_prime_by_trial_division(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


def find_generator():
    if (P - 1) % SUBGROUP_ORDER:
        raise ArithmeticError("subgroup order does not divide p-1")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(2, 1000):
        candidate = pow(base, cofactor, P)
        if (pow(candidate, SUBGROUP_ORDER, P) == 1 and
                all(pow(candidate, SUBGROUP_ORDER // q, P) != 1
                    for q in SUBGROUP_PRIME_FACTORS)):
            return base, candidate
    raise ArithmeticError("failed to find exact-order subgroup generator")


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def build_report():
    factor_product = math.prod(
        q ** exponent
        for q, exponent in SUBGROUP_PRIME_FACTORIZATION.items()
    )
    if factor_product != SUBGROUP_ORDER:
        raise ArithmeticError("incorrect subgroup-order factorization")
    if not all(is_prime_by_trial_division(q)
               for q in SUBGROUP_PRIME_FACTORS):
        raise ArithmeticError("subgroup-order factor is not prime")

    witness_base, generator = find_generator()
    if pow(generator, SUBGROUP_ORDER, P) != 1:
        raise ArithmeticError("generator order verification failed")
    if any(pow(generator, SUBGROUP_ORDER // q, P) == 1
           for q in SUBGROUP_PRIME_FACTORS):
        raise ArithmeticError("generator lies in a proper subgroup")

    log2_order = math.log2(SUBGROUP_ORDER)
    log2_density = math.log2(CURVE_X_DENSITY)
    log2_factor_base = log2_order + log2_density
    log2_signed_support = log2_factor_base + 1.0
    # A distinct relation row is an unordered set of m+1 x-coordinates plus
    # one of 2^m sign patterns modulo global negation. Thus
    # E[rows] ~= 2^m * binom(B,m+1) / n. Divide by B for rows per unknown.
    log2_rows_per_variable = (
        SUMMANDS * log2_signed_support
        - math.lgamma(SUMMANDS + 2) / math.log(2)
        - math.log2(R)
    )
    log2_expected_rows = log2_factor_base + log2_rows_per_variable
    log2_fixed_target_decompositions = (
        SUMMANDS * log2_signed_support
        - math.lgamma(SUMMANDS + 1) / math.log(2)
        - math.log2(R)
    )
    log2_linear_algebra = 2 * log2_factor_base
    log2_oracle_cap = (
        log2_subtract(TARGET_WORK_BITS, log2_linear_algebra)
        - log2_factor_base
    )

    def total_for_oracle(log2_oracle):
        log2_collection = log2_factor_base + log2_oracle
        return log2_collection, log2_sum(
            log2_collection, log2_linear_algebra
        )

    fitted_collection, fitted_total = total_for_oracle(FITTED_T7_LOG2)
    basis_collection, basis_total = total_for_oracle(
        FULL_COORDINATE_BASIS_T7_LOG2
    )
    mean_target_decompositions_log2 = log2_fixed_target_decompositions
    mean_target_decompositions = 2 ** mean_target_decompositions_log2
    target_success_probability = -math.expm1(-mean_target_decompositions)
    log2_target_success_probability = math.log2(target_success_probability)
    target_tagged_collection = (
        log2_factor_base + FITTED_T7_LOG2 - log2_target_success_probability
    )
    target_tagged_total = log2_sum(
        target_tagged_collection, log2_linear_algebra
    )
    target_tagged_oracle_cap = (
        log2_subtract(TARGET_WORK_BITS, log2_linear_algebra)
        - log2_factor_base + log2_target_success_probability
    )
    rho_for_two_rows_per_variable = 0.5 * 2 ** (
        (2.0 - log2_rows_per_variable) / SUMMANDS
    )

    return {
        "status": "conditional_sub85_gate_candidate_not_an_attack",
        "curve": "NIST P-256 / secp256r1",
        "field_prime_hex": hex(P),
        "summands": SUMMANDS,
        "subgroup": {
            "order": SUBGROUP_ORDER,
            "order_hex": hex(SUBGROUP_ORDER),
            "prime_factorization": {
                str(q): exponent
                for q, exponent in SUBGROUP_PRIME_FACTORIZATION.items()
            },
            "factorization_primes_trial_division_verified": True,
            "p_minus_1_divisible_by_order": True,
            "selector_polynomial": f"X^{SUBGROUP_ORDER}-1",
            "selector_monomial_count": 2,
            "generator_witness_base": witness_base,
            "exact_order_generator_hex": hex(generator),
            "exact_order_verified": True,
        },
        "factor_base_model": {
            "candidate": "x in H with x^3-3*x+b a square in F_p",
            "assumed_curve_point_density": CURVE_X_DENSITY,
            "exact_valid_x_count_computed": False,
            "factor_base_log2": log2_factor_base,
            "signed_group_support_log2": log2_signed_support,
        },
        "relation_model": {
            "polynomial": "S_8(x_1,...,x_7,x_Q)",
            "sign_choices_included": True,
            "distinct_relation_row_formula":
                "2^m * binom(B,m+1) / n; summand permutations are deduplicated",
            "expected_distinct_relation_rows_per_variable_log2":
                log2_rows_per_variable,
            "expected_distinct_relation_rows_per_variable":
                2 ** log2_rows_per_variable,
            "curve_x_density_needed_for_two_rows_per_variable":
                rho_for_two_rows_per_variable,
            "distinct_decompositions_for_fixed_target_log2":
                log2_fixed_target_decompositions,
            "distinct_decompositions_for_fixed_target":
                2 ** log2_fixed_target_decompositions,
            "expected_total_relation_rows_log2": log2_expected_rows,
            "interpretation": (
                "Heuristic random-sum count after removing permutation "
                "duplicates. Rows may still be dependent; rank is unmeasured."
            ),
        },
        "work_gate": {
            "formula": "T = B*t_7 + B^2",
            "linear_algebra_log2": log2_linear_algebra,
            "max_oracle_log2_for_total_below_85": log2_oracle_cap,
            "public_fitted_t7_log2": FITTED_T7_LOG2,
            "public_fitted_relation_collection_log2": fitted_collection,
            "public_fitted_total_log2": fitted_total,
            "full_coordinate_basis_proxy_t7_log2":
                FULL_COORDINATE_BASIS_T7_LOG2,
            "full_coordinate_basis_relation_collection_log2":
                basis_collection,
            "full_coordinate_basis_total_log2": basis_total,
            "interpretation": (
                "This base has several expected distinct relation rows per "
                "unknown under the random-sum model. The public fitted t7 "
                "proxy does not meet the sub-85 gate; an actual restricted-" 
                "input solver must beat the reported oracle threshold. Neither proxy "
                "measures that solver, so this is a research gate, not an "
                "attack."
            ),
        },
        "target_tagged_work_gate": {
            "factor_base_columns_are_x_orbits": True,
            "mean_distinct_decompositions_per_target_log2":
                mean_target_decompositions_log2,
            "mean_distinct_decompositions_per_target":
                mean_target_decompositions,
            "poisson_success_probability": target_success_probability,
            "relation_collection_log2": target_tagged_collection,
            "linear_algebra_log2": log2_linear_algebra,
            "total_work_log2": target_tagged_total,
            "oracle_log2_cap_for_total_below_85": target_tagged_oracle_cap,
            "interpretation": (
                "For a shared base, the target mean includes the m! support "
                "permutation correction. The public fitted t7 does not meet "
                "this sub-85 gate."
            ),
        },
        "claim_limit": (
            "The subgroup order, generator, and sparse selector are exact. "
            "The subgroup's valid curve-x count, relation rank, restricted-" 
            "input S_8 solver, verified relation collection, and logarithm "
            "recovery are not established. The homogeneous zero-sum row count "
            "is not a target-tagged DLP row-count criterion."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_subgroup_gate.json"))
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "subgroup_order": report["subgroup"]["order"],
        "factor_base_log2": report["factor_base_model"]["factor_base_log2"],
        "distinct_relation_rows_per_variable": report["relation_model"][
            "expected_distinct_relation_rows_per_variable"
        ],
        "fitted_total_log2": report["work_gate"][
            "public_fitted_total_log2"
        ],
        "full_basis_total_log2": report["work_gate"][
            "full_coordinate_basis_total_log2"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
