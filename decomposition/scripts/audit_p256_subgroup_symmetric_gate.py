#!/usr/bin/env python3
"""Audit a symmetric all-roots P-256 subgroup decomposition candidate.

The subgroup order is a divisor of p-1 with substantially more expected
seven-point decompositions per target than the earlier candidate. This file
records the conditional work threshold and an unordered polynomial encoding;
it does not implement an S_8 solver or an ECDLP attack.
"""

import argparse
import json
import math
import random
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
B_CURVE = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
SUBGROUP_ORDER = 1_092_878_103_454
SUBGROUP_FACTORS = (2, 17, 65_537, 490_463)
GENERATOR_SEARCH_BASE = 3
SUMMANDS = 7
FITTED_ONE_WITNESS_T7_LOG2 = 48.82283693721072
TARGET_BITS = 85.0
SAMPLE_SEED = 20_261_208
Z_95 = 1.959963984540054


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def log2_add_many(*values):
    total = values[0]
    for value in values[1:]:
        total = log2_sum(total, value)
    return total


def wilson_interval(successes, trials):
    estimate = successes / trials
    z2 = Z_95 * Z_95
    denominator = 1 + z2 / trials
    center = (estimate + z2 / (2 * trials)) / denominator
    half = Z_95 * math.sqrt(
        estimate * (1 - estimate) / trials + z2 / (4 * trials * trials)
    ) / denominator
    return [center - half, center + half]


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
    if math.prod(SUBGROUP_FACTORS) != SUBGROUP_ORDER:
        raise ArithmeticError("incorrect subgroup-order factorization")
    if not all(is_prime_by_trial_division(q) for q in SUBGROUP_FACTORS):
        raise ArithmeticError("subgroup-order factors are not all prime")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(GENERATOR_SEARCH_BASE, 1000):
        candidate = pow(base, cofactor, P)
        if (pow(candidate, SUBGROUP_ORDER, P) == 1 and
                all(pow(candidate, SUBGROUP_ORDER // q, P) != 1
                    for q in SUBGROUP_FACTORS)):
            return base, candidate
    raise ArithmeticError("failed to find exact-order subgroup generator")


def sample_density(generator, sample_size):
    rng = random.Random(SAMPLE_SEED)
    valid = zero_rhs = 0
    legendre_exponent = (P - 1) // 2
    for _ in range(sample_size):
        x = pow(generator, rng.randrange(SUBGROUP_ORDER), P)
        rhs = (x * x % P * x - 3 * x + B_CURVE) % P
        symbol = pow(rhs, legendre_exponent, P)
        zero_rhs += symbol == 0
        valid += symbol in (0, 1)
    return {
        "method": "uniform exponents in the exact-order subgroup, sampled with replacement",
        "seed": SAMPLE_SEED,
        "sample_size": sample_size,
        "valid_x_samples": valid,
        "zero_curve_rhs_samples": zero_rhs,
        "estimated_density": valid / sample_size,
        "wilson_95_interval": wilson_interval(valid, sample_size),
        "status": "sample_only_not_an_exact_subgroup_point_count",
    }


def build_report(sample_size):
    base, generator = find_generator()
    density = sample_density(generator, sample_size)

    # Keep rho=1/2 for the analytic gate; the sample is recorded separately.
    log2_d = math.log2(SUBGROUP_ORDER)
    log2_factor_base = log2_d - 1.0
    log2_mean_roots = (
        SUMMANDS * log2_d
        - math.lgamma(SUMMANDS + 1) / math.log(2)
        - math.log2(R)
    )
    log2_linear_algebra = 2 * log2_factor_base
    # Include an explicit one-time factor-base construction estimate: 381
    # cyclic NTT convolutions modulo X^d-1 and a classical O(d^2) gcd.
    exponent = (P - 1) // 2
    exponent_multiplications = exponent.bit_length() + exponent.bit_count() - 2
    direct_dft_ops = SUBGROUP_ORDER * sum(SUBGROUP_FACTORS)
    direct_convolution_ops = 3 * direct_dft_ops + SUBGROUP_ORDER
    direct_power_ops = exponent_multiplications * direct_convolution_ops
    direct_gcd_ops = SUBGROUP_ORDER * SUBGROUP_ORDER
    log2_preprocessing = log2_add_many(
        math.log2(direct_power_ops), math.log2(direct_gcd_ops)
    )
    log2_collection_budget = log2_subtract(
        log2_subtract(TARGET_BITS, log2_preprocessing),
        log2_linear_algebra,
    )
    log2_all_roots_cap = (
        log2_collection_budget - log2_factor_base + log2_mean_roots
    )
    log2_collection_at_fit = (
        log2_factor_base + FITTED_ONE_WITNESS_T7_LOG2 - log2_mean_roots
    )
    log2_total_at_fit = log2_sum(
        log2_collection_at_fit, log2_linear_algebra
    )
    log2_complete_total_at_fit = log2_sum(
        log2_preprocessing, log2_total_at_fit
    )

    log2_permutation_factor = math.lgamma(SUMMANDS + 1) / math.log(2)
    log2_ordered_tuples = log2_mean_roots + log2_permutation_factor
    ordered_tuple_count = 2 ** log2_ordered_tuples
    unordered_tuple_bytes = (
        2 ** log2_mean_roots * SUMMANDS * 32
    )
    ordered_tuple_bytes = ordered_tuple_count * SUMMANDS * 32
    log2_ordered_oracle = (
        FITTED_ONE_WITNESS_T7_LOG2 + log2_permutation_factor
    )
    log2_ordered_collection = (
        log2_factor_base + log2_ordered_oracle - log2_mean_roots
    )
    log2_ordered_total = log2_sum(
        log2_ordered_collection, log2_linear_algebra
    )
    log2_complete_ordered_total = log2_sum(
        log2_preprocessing, log2_ordered_total
    )

    # Binary square-and-multiply counts for the two quotient-ring constraints.
    subgroup_power_multiplies = (
        SUBGROUP_ORDER.bit_length() + SUBGROUP_ORDER.bit_count() - 2
    )
    qr_exponent = (P - 1) // 2
    qr_power_multiplies = qr_exponent.bit_length() + qr_exponent.bit_count() - 2

    return {
        "status": "conditional_symmetric_all_roots_candidate_not_an_attack",
        "curve": "NIST P-256 / secp256r1",
        "subgroup": {
            "order": SUBGROUP_ORDER,
            "order_hex": hex(SUBGROUP_ORDER),
            "order_factorization": {
                str(q): 1 for q in SUBGROUP_FACTORS
            },
            "divides_p_minus_1": (P - 1) % SUBGROUP_ORDER == 0,
            "selector_polynomial": f"X^{SUBGROUP_ORDER}-1",
            "selector_monomials": 2,
            "generator_search_base": base,
            "exact_order_generator_hex": hex(generator),
            "exact_order_verified": True,
        },
        "factor_base_density_sample": density,
        "work_model": {
            "curve_x_density_assumption": 0.5,
            "factor_base_log2": log2_factor_base,
            "mean_distinct_decompositions_per_target_log2": log2_mean_roots,
            "mean_distinct_decompositions_per_target": 2 ** log2_mean_roots,
            "linear_algebra_log2": log2_linear_algebra,
            "conservative_factor_base_preprocessing_log2":
                log2_preprocessing,
            "fitted_one_witness_t7_log2": FITTED_ONE_WITNESS_T7_LOG2,
            "max_symmetric_all_roots_call_log2_for_total_below_85":
                log2_all_roots_cap,
            "all_roots_call_headroom_over_fitted_t7_factor":
                2 ** (log2_all_roots_cap - FITTED_ONE_WITNESS_T7_LOG2),
            "conditional_total_if_symmetric_all_roots_costs_fitted_t7_log2":
                log2_total_at_fit,
            "conditional_total_including_preprocessing_log2":
                log2_complete_total_at_fit,
            "ordered_solver_output_linear_cost_log2": log2_ordered_oracle,
            "conditional_total_if_ordered_solver_costs_7_factorial_per_witness_log2":
                log2_ordered_total,
            "conditional_ordered_total_including_preprocessing_log2":
                log2_complete_ordered_total,
            "ordered_solver_fails_85_gate": log2_ordered_total >= TARGET_BITS,
            "interpretation": (
                "The fitted t7 is only a per-relation proxy. Treating it as a "
                "symmetric all-roots solve is a counterfactual. The 85-bit "
                "cap includes a conservative one-time subgroup factor-base "
                "preprocessing estimate. Enumerating "
                "all 7! variable permutations at linear output cost exceeds "
                "the available overhead; a solver must quotient the symmetry."
            ),
        },
        "all_roots_output": {
            "unordered_relation_supports_per_target": 2 ** log2_mean_roots,
            "ordered_tuple_count_log2": log2_ordered_tuples,
            "ordered_tuple_count": ordered_tuple_count,
            "bytes_if_unordered_supports_are_streamed": unordered_tuple_bytes,
            "bytes_if_ordered_tuples_are_materialized": ordered_tuple_bytes,
            "permutation_factor_log2": log2_permutation_factor,
        },
        "symmetric_polynomial_encoding": {
            "support_polynomial": "P(T)=T^7-e1*T^6+e2*T^5-...-e7",
            "unknowns": "the seven elementary symmetric coefficients e1,...,e7",
            "conditions": [
                "P divides T^d-1, so every root lies in H.",
                "P divides (T^3-3*T+b)^((p-1)/2)-1, so every root has a nonzero square curve RHS.",
                "S_8(x_1,...,x_7,x_Q)=0, expressed as a symmetric polynomial in e1,...,e7.",
            ],
            "exactness_note": (
                "Since d divides p-1, T^d-1 splits over F_p. For squarefree "
                "P (automatically squarefree because p does not divide d), "
                "the two divisibility tests impose subgroup membership and "
                "quadratic-residue curve-point validity on each root without "
                "choosing an ordering. A returned support still needs a signed "
                "point-sum certificate."
            ),
            "quotient_ring_powering": {
                "binary_multiplications_for_T_to_d": subgroup_power_multiplies,
                "binary_multiplications_for_curve_rhs_legendre_test":
                    qr_power_multiplies,
                "total_degree_seven_quotient_multiplications":
                    subgroup_power_multiplies + qr_power_multiplies,
                "limitation": (
                    "These are arithmetic-circuit counts, not a solving-time "
                    "bound. Auxiliary-variable encoding yields a large sparse "
                    "polynomial system whose finite-field solving cost is unknown."
                ),
            },
        },
        "claim_limit": (
            "The subgroup and generator are exact, while the density is sampled. "
            "No symmetric circuit solver, full-root P-256 solve, relation-rank "
            "measurement, or logarithm recovery has been demonstrated."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_subgroup_symmetric_gate.json"),
    )
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    report = build_report(args.sample_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "subgroup_order": report["subgroup"]["order"],
        "sampled_curve_x_density": report["factor_base_density_sample"][
            "estimated_density"
        ],
        "mean_roots_per_target": report["work_model"][
            "mean_distinct_decompositions_per_target"
        ],
        "all_roots_call_cap_log2": report["work_model"][
            "max_symmetric_all_roots_call_log2_for_total_below_85"
        ],
        "symmetric_counterfactual_total_log2": report["work_model"][
            "conditional_total_including_preprocessing_log2"
        ],
        "ordered_counterfactual_total_log2": report["work_model"][
            "conditional_ordered_total_including_preprocessing_log2"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
