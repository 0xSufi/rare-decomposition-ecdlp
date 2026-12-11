#!/usr/bin/env python3
"""Estimate construction cost for the exact P-256 subgroup factor base.

The report describes, but does not allocate, the dense polynomial selecting
subgroup x-coordinates with square curve RHS. Costs use a quasilinear
polynomial-multiplication model and are asymptotic proxies, not benchmarked
wall-clock or bit-operation counts.
"""

import argparse
import json
import math
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
B_CURVE = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
SUBGROUP_ORDER = 1_092_878_103_454
SUBGROUP_FACTORS = (2, 17, 65_537, 490_463)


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
        raise ArithmeticError("subgroup-order factors are not prime")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(2, 1000):
        candidate = pow(base, cofactor, P)
        if (pow(candidate, SUBGROUP_ORDER, P) == 1 and
                all(pow(candidate, SUBGROUP_ORDER // q, P) != 1
                    for q in SUBGROUP_FACTORS)):
            return base, candidate
    raise ArithmeticError("failed to find exact-order subgroup generator")


def build_report():
    base, generator = find_generator()
    if R % 2 == 0:
        raise ArithmeticError("P-256 subgroup order must be odd")
    d = SUBGROUP_ORDER
    log2_d = math.log2(d)
    log2_log_d = math.log2(log2_d)
    exponent = (P - 1) // 2
    exponent_multiplications = exponent.bit_length() + exponent.bit_count() - 2
    bytes_per_coefficient = (P.bit_length() + 7) // 8
    raw_selector_array_bytes = d * bytes_per_coefficient
    expected_base_degree = d / 2
    raw_base_polynomial_bytes = expected_base_degree * bytes_per_coefficient

    # Naive binary powering in F_p[X]/(X^d-1), one cyclic polynomial
    # multiplication per square-and-multiply step.
    log2_power_proxy = (
        math.log2(exponent_multiplications) + log2_d + log2_log_d
    )
    # Fast half-GCD is O(M(d) log d); with M(d)=O(d log d), this is
    # O(d log^2 d), ignoring constants and field-operation bit cost.
    log2_gcd_proxy = log2_d + 2 * log2_log_d
    log2_total_proxy = max(log2_power_proxy, log2_gcd_proxy) + math.log2(
        1 + 2 ** (min(log2_power_proxy, log2_gcd_proxy) -
                  max(log2_power_proxy, log2_gcd_proxy))
    )

    # A fully explicit but slower transform model: d is smooth enough for a
    # mixed-radix DFT over F_p, and each prime-radix q transform can be done
    # directly in q^2 field operations. Three transforms make a cyclic
    # convolution. The gcd may use the classical O(d^2) Euclidean algorithm.
    transform_factors_sum = sum(SUBGROUP_FACTORS)
    direct_dft_ops = d * transform_factors_sum
    direct_convolution_ops = 3 * direct_dft_ops + d
    direct_power_ops = exponent_multiplications * direct_convolution_ops
    direct_gcd_ops_proxy = d * d
    log2_direct_power_proxy = math.log2(direct_power_ops)
    log2_direct_gcd_proxy = math.log2(direct_gcd_ops_proxy)
    log2_direct_total_proxy = max(
        log2_direct_power_proxy, log2_direct_gcd_proxy
    ) + math.log2(
        1 + 2 ** (min(log2_direct_power_proxy, log2_direct_gcd_proxy) -
                  max(log2_direct_power_proxy, log2_direct_gcd_proxy))
    )

    return {
        "status": "factor_base_polynomial_preprocessing_estimate_not_a_solver",
        "curve": "NIST P-256 / secp256r1",
        "subgroup": {
            "order": d,
            "order_factorization": {str(q): 1 for q in SUBGROUP_FACTORS},
            "divides_p_minus_1": (P - 1) % d == 0,
            "generator_search_base": base,
            "exact_order_generator_hex": hex(generator),
            "exact_order_verified": True,
        },
        "factor_base_polynomial": {
            "curve_rhs": "f(X)=X^3-3X+b",
            "subgroup_selector": "A(X)=X^d-1",
            "construction": "G(X)=gcd(A(X), f(X)^((p-1)/2)-1) over F_p",
            "validity": (
                "A is squarefree and splits over F_p because d divides p-1. "
                "Its roots are H; Euler's criterion makes the gcd retain "
                "exactly those roots with nonzero square curve RHS. A zero "
                "curve RHS would give rational 2-torsion, impossible in the "
                "odd-order P-256 group, so this is the full valid factor base."
            ),
            "p256_group_order_is_odd": True,
            "selector_degree": d,
            "expected_base_degree_at_density_1_over_2": expected_base_degree,
            "polynomial_is_not_materialized_by_this_script": True,
        },
        "construction_cost_proxy": {
            "binary_multiplications_for_legendre_exponent":
                exponent_multiplications,
            "quotient_ring": f"F_p[X]/(X^{d}-1), cyclic convolution length d",
            "multiplication_model": "M(d)=O(d log d) field operations",
            "powering_log2_field_operation_proxy": log2_power_proxy,
            "fast_gcd_log2_field_operation_proxy": log2_gcd_proxy,
            "combined_log2_field_operation_proxy": log2_total_proxy,
            "explicit_transform_model": {
                "d_has_exact_order_d_root_in_Fp": (P - 1) % d == 0,
                "mixed_radix_prime_factors": list(SUBGROUP_FACTORS),
                "sum_of_prime_radices": transform_factors_sum,
                "one_length_d_dft_ops_upper_proxy": direct_dft_ops,
                "one_cyclic_convolution_ops_upper_proxy":
                    direct_convolution_ops,
                "powering_log2_field_operation_proxy":
                    log2_direct_power_proxy,
                "classical_quadratic_gcd_ops_proxy": direct_gcd_ops_proxy,
                "gcd_log2_field_operation_proxy": log2_direct_gcd_proxy,
                "combined_log2_field_operation_proxy":
                    log2_direct_total_proxy,
                "interpretation": (
                    "Cooley-Tukey uses each prime radix; direct q-point DFTs "
                    "cost q^2, giving O(d*sum(q)) per length-d transform. "
                    "This is an operation-count proxy, not an implementation "
                    "or wall-clock estimate."
                ),
            },
            "asymptotic_caveat": (
                "The proxy omits constants, extension-field/FFT details, "
                "field-operation bit cost, data movement, and the cost of "
                "allocating or writing the dense arrays."
            ),
        },
        "memory": {
            "bytes_per_coefficient": bytes_per_coefficient,
            "one_length_d_dense_array_bytes": raw_selector_array_bytes,
            "one_length_d_dense_array_TiB":
                raw_selector_array_bytes / 2 ** 40,
            "expected_degree_B_output_array_bytes": raw_base_polynomial_bytes,
            "expected_degree_B_output_array_TiB":
                raw_base_polynomial_bytes / 2 ** 40,
            "note": "A real fast multiplication/gcd implementation needs several working arrays.",
        },
        "claim_limit": (
            "This shows only that exact factor-base polynomial construction has "
            "a quasilinear-work formulation. It neither solves the S_8 "
            "restricted decomposition problem nor validates the fitted oracle "
            "cost or relation rank."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_subgroup_factor_polynomial.json"),
    )
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "log2_power_cost_proxy": report["construction_cost_proxy"][
            "powering_log2_field_operation_proxy"
        ],
        "log2_gcd_cost_proxy": report["construction_cost_proxy"][
            "fast_gcd_log2_field_operation_proxy"
        ],
        "explicit_ntt_power_log2_proxy": report["construction_cost_proxy"][
            "explicit_transform_model"]["powering_log2_field_operation_proxy"
        ],
        "explicit_ntt_plus_quadratic_gcd_log2_proxy": report[
            "construction_cost_proxy"
        ]["explicit_transform_model"]["combined_log2_field_operation_proxy"],
        "length_d_array_TiB": report["memory"][
            "one_length_d_dense_array_TiB"
        ],
        "base_polynomial_TiB": report["memory"][
            "expected_degree_B_output_array_TiB"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
