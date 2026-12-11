#!/usr/bin/env python3
"""Audit subgroup-size tradeoffs for the six-parameter P-256 RR encoding.

This explores small multiples of the sparse order used by
audit_p256_riemann_roch_gate.py. The quasilinear preprocessing and dense
linear-algebra costs are field-operation proxies, not implementations or an
ECDLP solver.
"""

import argparse
import json
import math
import random
from pathlib import Path

from audit_p256_riemann_roch_gate import (
    B_CURVE,
    P,
    R,
    SAMPLE_SEED,
    SUBGROUP_FACTORS,
    SUBGROUP_ORDER,
    TARGET_BITS,
    is_prime_by_trial_division,
    log2_subtract,
    log2_sum,
    wilson_interval,
)


MULTIPLIER_PRIMES = (2, 3, 5, 5)
MULTIPLIER_CHAIN_COST = {1: 0, 2: 1, 3: 2, 5: 3, 6: 3, 10: 4}
MULTIPLIER_ADDITION_CHAINS = {
    1: [1],
    2: [1, 2],
    3: [1, 2, 3],
    5: [1, 2, 3, 5],
    6: [1, 2, 3, 6],
    10: [1, 2, 3, 5, 10],
}
FITTED_ONE_WITNESS_T7_LOG2 = 48.82283693721072
SUMMANDS = 7


def candidate_multipliers():
    products = {1}
    for q in MULTIPLIER_PRIMES:
        products |= {n * q for n in tuple(products)}
    # Keep log2(d) below 43.5, leaving the dense B^2 proxy below 2^85.
    ceiling = 2 ** (43.5 - math.log2(SUBGROUP_ORDER))
    return sorted(m for m in products if m <= ceiling)


def factorization_for_multiplier(multiplier):
    factors = list(SUBGROUP_FACTORS)
    value = multiplier
    for q in MULTIPLIER_PRIMES:
        if value % q == 0:
            factors.append(q)
            value //= q
    if value != 1:
        raise ArithmeticError("multiplier factorization is incomplete")
    return tuple(sorted(factors))


def find_generator(order, factors):
    if (P - 1) % order:
        raise ArithmeticError("candidate subgroup order does not divide p-1")
    if math.prod(factors) != order:
        raise ArithmeticError("candidate subgroup factorization is incorrect")
    if not all(is_prime_by_trial_division(q) for q in set(factors)):
        raise ArithmeticError("candidate subgroup factors are not prime")
    cofactor = (P - 1) // order
    for base in range(2, 1000):
        generator = pow(base, cofactor, P)
        if (pow(generator, order, P) == 1
                and all(pow(generator, order // q, P) != 1
                        for q in set(factors))):
            return base, generator
    raise ArithmeticError("failed to find exact-order subgroup generator")


def sample_curve_x_density(generator, order, sample_size):
    rng = random.Random(SAMPLE_SEED)
    valid = zero = 0
    for _ in range(sample_size):
        x = pow(generator, rng.randrange(order), P)
        rhs = (pow(x, 3, P) - 3 * x + B_CURVE) % P
        if rhs == 0:
            zero += 1
        elif pow(rhs, (P - 1) // 2, P) == 1:
            valid += 1
    return {
        "sample_size": sample_size,
        "seed": SAMPLE_SEED,
        "valid_x_samples": valid,
        "zero_rhs_samples": zero,
        "estimated_density": valid / sample_size,
        "wilson_95_interval": wilson_interval(valid, sample_size),
        "status": "sample_only_not_an_exact_subgroup_point_count",
    }


def preprocessing_proxies(order, factors):
    log2_d = math.log2(order)
    legendre_exponent = (P - 1) // 2
    legendre_multiplies = (
        legendre_exponent.bit_length() + legendre_exponent.bit_count() - 2
    )

    # M(d)=O(d log d) for cyclic polynomial products and a fast gcd.
    log2_power_fast = (
        math.log2(legendre_multiplies) + log2_d + math.log2(log2_d)
    )
    log2_gcd_fast = log2_d + 2 * math.log2(log2_d)
    log2_fast_total = log2_sum(log2_power_fast, log2_gcd_fast)

    # Explicit mixed-radix transforms with direct prime-radix DFTs, plus a
    # classical quadratic gcd. This is deliberately a conservative proxy.
    radix_sum = sum(factors)
    direct_dft_ops = order * radix_sum
    direct_convolution_ops = 3 * direct_dft_ops + order
    direct_power_ops = legendre_multiplies * direct_convolution_ops
    direct_gcd_ops = order * order
    log2_explicit_total = log2_sum(
        math.log2(direct_power_ops), math.log2(direct_gcd_ops)
    )
    return {
        "legendre_power_quotient_multiplications": legendre_multiplies,
        "quasilinear_model": "M(d)=O(d log d); omits constants and bit costs",
        "quasilinear_power_log2_proxy": log2_power_fast,
        "fast_gcd_log2_proxy": log2_gcd_fast,
        "combined_quasilinear_log2_proxy": log2_fast_total,
        "explicit_direct_radix_plus_quadratic_gcd_log2_proxy":
            log2_explicit_total,
        "mixed_radix_prime_factors": list(factors),
        "sum_of_prime_radices": radix_sum,
    }


def candidate_report(multiplier, sample_size=None):
    order = multiplier * SUBGROUP_ORDER
    factors = factorization_for_multiplier(multiplier)
    generator_base, generator = find_generator(order, factors)
    log2_d = math.log2(order)
    log2_base = log2_d - 1  # analytic valid-x density rho=1/2
    log2_roots = (
        SUMMANDS * log2_base + SUMMANDS
        - math.lgamma(SUMMANDS + 1) / math.log(2) - math.log2(R)
    )
    log2_calls = log2_base - log2_roots
    log2_linear_algebra = 2 * log2_base
    preprocessing = preprocessing_proxies(order, factors)
    log2_preprocessing = preprocessing["combined_quasilinear_log2_proxy"]
    log2_collection_budget = log2_subtract(
        log2_subtract(TARGET_BITS, log2_preprocessing),
        log2_linear_algebra,
    )
    log2_all_roots_cap = log2_collection_budget - log2_calls
    log2_relation_work_at_fit = log2_calls + FITTED_ONE_WITNESS_T7_LOG2
    log2_total_at_fit = log2_sum(
        log2_sum(log2_preprocessing, log2_linear_algebra),
        log2_relation_work_at_fit,
    )
    exponent_chain = 42 + MULTIPLIER_CHAIN_COST[multiplier]
    bytes_per_coefficient = (P.bit_length() + 7) // 8
    result = {
        "multiplier": multiplier,
        "subgroup_order": order,
        "subgroup_order_hex": hex(order),
        "subgroup_factorization": {str(q): factors.count(q) for q in sorted(set(factors))},
        "divides_p_minus_1": (P - 1) % order == 0,
        "generator_search_base": generator_base,
        "exact_order_generator_hex": hex(generator),
        "exact_order_verified": True,
        "log2_d": log2_d,
        "log2_factor_base_at_density_half": log2_base,
        "expected_unordered_decompositions_per_target_log2": log2_roots,
        "all_roots_calls_for_one_row_per_column_log2": log2_calls,
        "linear_algebra_B_squared_proxy_log2": log2_linear_algebra,
        "subgroup_power_chain_multiplications_upper_bound": exponent_chain,
        "subgroup_power_chain_note": (
            "42 for the base order, followed by the listed multiplier's "
            "short addition chain; no global minimality claim"
        ),
        "multiplier_addition_chain": MULTIPLIER_ADDITION_CHAINS[multiplier],
        "preprocessing": preprocessing,
        "max_all_roots_call_log2_under_85": log2_all_roots_cap,
        "conditional_total_log2_if_fitted_t7_is_all_roots": log2_total_at_fit,
        "memory": {
            "one_dense_length_d_array_TiB":
                order * bytes_per_coefficient / 2 ** 40,
            "expected_degree_B_output_array_TiB":
                order / 2 * bytes_per_coefficient / 2 ** 40,
        },
    }
    if sample_size is not None:
        result["curve_x_density_sample"] = sample_curve_x_density(
            generator, order, sample_size
        )
    return result


def build_report(sample_size):
    multipliers = candidate_multipliers()
    if multipliers != [1, 2, 3, 5, 6, 10]:
        raise ArithmeticError("unexpected small-multiplier frontier")
    candidates = [
        candidate_report(m, sample_size if m == 10 else None)
        for m in multipliers
    ]
    selected = max(
        candidates,
        key=lambda c: c["max_all_roots_call_log2_under_85"],
    )
    return {
        "status": "subgroup_size_frontier_audit_solver_still_open",
        "curve": "NIST P-256 / secp256r1",
        "scope": (
            "Small multiples of the sparse Riemann-Roch subgroup order; "
            "this is an operation-count tradeoff, not an attack."
        ),
        "density_assumption": 0.5,
        "candidate_selection_limit": (
            "Enumerates multipliers built from the remaining factors 2, 3, "
            "5^2 with log2(d)<43.5. This is not a full divisor search of p-1."
        ),
        "cost_model": (
            "Quasilinear factor-base preprocessing M(d)=O(d log d), dense "
            "B^2 linear algebra, and mean unordered 7-sum counts."
        ),
        "candidate_count": len(candidates),
        "frontier_candidate_maximizing_affordable_call_cost":
            selected["multiplier"],
        "candidates": candidates,
        "claim_limit": (
            "The larger subgroup raises the all-roots call gate only under "
            "the stated quasilinear preprocessing and dense linear-algebra "
            "models. No solver for the six-parameter system, relation-rank "
            "check, or P-256 logarithm recovery is provided."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_rr_subgroup_frontier.json"),
    )
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    report = build_report(args.sample_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    selected = next(
        item for item in report["candidates"]
        if item["multiplier"] == report[
            "frontier_candidate_maximizing_affordable_call_cost"
        ]
    )
    print(json.dumps({
        "output": str(args.output),
        "candidate_count": report["candidate_count"],
        "selected_multiplier": selected["multiplier"],
        "selected_order": selected["subgroup_order"],
        "selected_log2_B": selected["log2_factor_base_at_density_half"],
        "selected_all_roots_call_cap_log2": selected[
            "max_all_roots_call_log2_under_85"
        ],
        "selected_linear_algebra_log2": selected[
            "linear_algebra_B_squared_proxy_log2"
        ],
        "solver_status": report["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
