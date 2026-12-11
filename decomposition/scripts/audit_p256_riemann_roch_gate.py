#!/usr/bin/env python3
"""Record a six-parameter Riemann--Roch encoding for P-256 7-sums.

This audit derives the degree-seven norm polynomial for a fixed nonidentity
target and counts the quotient-ring powering circuit for the audited
multiplicative subgroup. It does not implement or time a solver for the
resulting multivariate finite-field system.
"""

import argparse
import json
import math
import random
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
B_CURVE = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
SUBGROUP_ORDER = 1_103_806_595_329
SUBGROUP_FACTORS = (257, 641, 6_700_417)
P_MINUS_1_SMALL_PRIME_FACTORS = (
    2, 3, 5, 5, 17, 257, 641, 1_531, 65_537, 490_463, 6_700_417,
)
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


def wilson_interval(successes, trials):
    estimate = successes / trials
    z2 = Z_95 * Z_95
    denominator = 1 + z2 / trials
    center = (estimate + z2 / (2 * trials)) / denominator
    half = Z_95 * math.sqrt(
        estimate * (1 - estimate) / trials + z2 / (4 * trials * trials)
    ) / denominator
    return [center - half, center + half]


def sparse_order_selection_report():
    divisors = {1}
    for factor in P_MINUS_1_SMALL_PRIME_FACTORS:
        divisors |= {value * factor for value in tuple(divisors)}
    target_log2_order = 40.0  # B ~= 2^39 after the rho=1/2 curve filter.
    candidates = [
        value for value in divisors
        if target_log2_order - 0.5 <= math.log2(value)
        <= target_log2_order + 0.5
    ]
    candidates.sort(key=lambda value: (
        value.bit_length() + value.bit_count() - 2,
        abs(math.log2(value) - target_log2_order),
        value,
    ))
    if not candidates or candidates[0] != SUBGROUP_ORDER:
        raise ArithmeticError("sparse subgroup order is not the selected divisor")
    return {
        "small_prime_factors_used": list(P_MINUS_1_SMALL_PRIME_FACTORS),
        "search_window_log2_d": [target_log2_order - 0.5,
                                  target_log2_order + 0.5],
        "candidate_count_in_window": len(candidates),
        "selection_rule": (
            "minimize direct binary quotient-ring multiplications, then "
            "distance from log2(d)=40"
        ),
        "selected_order": candidates[0],
        "selected_direct_binary_multiplications": (
            candidates[0].bit_length() + candidates[0].bit_count() - 2
        ),
    }


def structured_power_chain_report():
    # d=(2^8+1)(2^32+1). Compute X^(2^8+1), then raise that
    # result to 2^32+1, saving one multiplication over direct binary powering.
    first_exponent = (1 << 8) + 1
    second_exponent = (1 << 32) + 1
    if first_exponent * second_exponent != SUBGROUP_ORDER:
        raise ArithmeticError("structured exponent chain does not reach d")
    first_cost = first_exponent.bit_length() + first_exponent.bit_count() - 2
    second_cost = second_exponent.bit_length() + second_exponent.bit_count() - 2
    return {
        "factorization": [first_exponent, second_exponent],
        "identity": "d=(2^8+1)*(2^32+1)=257*4294967297",
        "chain": [
            "compute X^(2^8+1) by 8 squarings and 1 multiplication",
            "raise that result to 2^32+1 by 32 squarings and 1 multiplication",
        ],
        "first_stage_multiplications": first_cost,
        "second_stage_multiplications": second_cost,
        "total_multiplications": first_cost + second_cost,
        "optimality_status": "explicit addition chain; not proven minimal",
    }


def subgroup_report(sample_size):
    if math.prod(SUBGROUP_FACTORS) != SUBGROUP_ORDER:
        raise ArithmeticError("incorrect sparse subgroup factorization")
    if not all(is_prime_by_trial_division(q) for q in SUBGROUP_FACTORS):
        raise ArithmeticError("subgroup factors failed trial-division primality")
    if (P - 1) % SUBGROUP_ORDER:
        raise ArithmeticError("audited subgroup order must divide p-1")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(2, 1000):
        generator = pow(base, cofactor, P)
        if (pow(generator, SUBGROUP_ORDER, P) == 1
                and all(pow(generator, SUBGROUP_ORDER // q, P) != 1
                        for q in SUBGROUP_FACTORS)):
            break
    else:
        raise ArithmeticError("failed to find an exact-order subgroup generator")

    rng = random.Random(SAMPLE_SEED)
    valid = zero = 0
    legendre_exponent = (P - 1) // 2
    for _ in range(sample_size):
        x = pow(generator, rng.randrange(SUBGROUP_ORDER), P)
        rhs = (x*x % P * x - 3*x + B_CURVE) % P
        symbol = pow(rhs, legendre_exponent, P)
        zero += symbol == 0
        valid += symbol in (0, 1)
    return {
        "order": SUBGROUP_ORDER,
        "order_hex": hex(SUBGROUP_ORDER),
        "prime_factorization": {str(q): 1 for q in SUBGROUP_FACTORS},
        "divides_p_minus_1": True,
        "generator_search_base": base,
        "generator_hex": hex(generator),
        "exact_order_verified": True,
        "curve_x_density_sample": {
            "sample_size": sample_size,
            "seed": SAMPLE_SEED,
            "valid_x_samples": valid,
            "zero_rhs_samples": zero,
            "estimated_density": valid / sample_size,
            "wilson_95_interval": wilson_interval(valid, sample_size),
            "status": "sample_only_not_an_exact_subgroup_point_count",
        },
    }


def work_gate(sample_size):
    subgroup = subgroup_report(sample_size)
    log2_d = math.log2(SUBGROUP_ORDER)
    log2_base = log2_d - 1.0  # analytic valid-x density rho=1/2
    log2_roots = (
        SUMMANDS * log2_base
        + SUMMANDS
        - math.lgamma(SUMMANDS + 1) / math.log(2)
        - math.log2(R)
    )
    log2_linear_algebra = 2 * log2_base

    # Conservative one-time factor-base construction proxy: 381 direct-radix
    # cyclic convolutions followed by a classical quadratic polynomial gcd.
    legendre_exponent = (P - 1) // 2
    legendre_multiplies = (
        legendre_exponent.bit_length() + legendre_exponent.bit_count() - 2
    )
    direct_dft_ops = SUBGROUP_ORDER * sum(SUBGROUP_FACTORS)
    direct_convolution_ops = 3 * direct_dft_ops + SUBGROUP_ORDER
    direct_power_ops = legendre_multiplies * direct_convolution_ops
    direct_gcd_ops = SUBGROUP_ORDER * SUBGROUP_ORDER
    log2_preprocessing = log2_sum(
        math.log2(direct_power_ops), math.log2(direct_gcd_ops)
    )
    log2_collection_budget = log2_subtract(
        log2_subtract(TARGET_BITS, log2_preprocessing),
        log2_linear_algebra,
    )
    log2_calls = log2_base - log2_roots
    log2_all_roots_cap = log2_collection_budget - log2_calls
    log2_relation_collection_at_fit = (
        log2_calls + FITTED_ONE_WITNESS_T7_LOG2
    )
    log2_total_at_fit = log2_sum(
        log2_sum(log2_relation_collection_at_fit, log2_linear_algebra),
        log2_preprocessing,
    )
    return subgroup, {
        "curve_x_density_assumption": 0.5,
        "factor_base_log2": log2_base,
        "mean_unordered_decompositions_per_target_log2": log2_roots,
        "mean_unordered_decompositions_per_target": 2 ** log2_roots,
        "linear_algebra_log2": log2_linear_algebra,
        "conservative_factor_base_preprocessing_log2": log2_preprocessing,
        "legendre_power_quotient_multiplications": legendre_multiplies,
        "fitted_one_witness_t7_log2": FITTED_ONE_WITNESS_T7_LOG2,
        "all_roots_calls_to_collect_one_row_per_column_log2": log2_calls,
        "max_symmetric_all_roots_call_log2_for_total_below_85":
            log2_all_roots_cap,
        "conditional_total_if_fitted_t7_proxy_is_all_roots_log2":
            log2_total_at_fit,
    }


def toy_spot_check():
    """Check the divisor/norm identities once on the existing p=509 curve."""
    from relation_oracle import Arithmetic, CURVES

    curve = CURVES[0]
    p, a, b = curve.p, curve.a, curve.b
    arithmetic = Arithmetic(curve)
    target = arithmetic.mul(13, curve.generator)
    r, s = target
    rng = random.Random(8_821)

    while True:
        points = [
            arithmetic.mul(rng.randrange(1, curve.order), curve.generator)
            for _ in range(6)
        ]
        last = target
        for point in points:
            last = arithmetic.add(last, arithmetic.neg(point))
        points.append(last)
        if (all(point is not None for point in points)
                and len({point[0] for point in points}) == SUMMANDS
                and r not in [point[0] for point in points]):
            break

    rows = []
    for x, y in points:
        h = (y + s) * pow((x - r) % p, -1, p) % p
        rows.append([
            1, x, y, x*x % p, x*y % p, h, -pow(x, 3, p) % p,
        ])
    matrix = [row[:] for row in rows[:6]]
    for column in range(6):
        pivot = next((row for row in range(column, 6)
                      if matrix[row][column] % p), None)
        if pivot is None:
            raise ArithmeticError("toy section interpolation matrix is singular")
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        inverse = pow(matrix[column][column], -1, p)
        matrix[column] = [value * inverse % p for value in matrix[column]]
        for row in range(6):
            if row == column:
                continue
            factor = matrix[row][column] % p
            matrix[row] = [
                left - factor * right % p
                for left, right in zip(matrix[row], matrix[column])
            ]
            matrix[row] = [value % p for value in matrix[row]]
    c0, c1, c2, c3, c4, c5 = [matrix[i][6] % p for i in range(6)]
    if any(sum(coef * value for coef, value in zip(row[:6],
                                                   (c0, c1, c2, c3, c4, c5)))
              % p != row[6] % p for row in rows):
        raise ArithmeticError("the seventh toy divisor point did not interpolate")

    def padd(left, right):
        result = [0] * max(len(left), len(right))
        for i, value in enumerate(left):
            result[i] = (result[i] + value) % p
        for i, value in enumerate(right):
            result[i] = (result[i] + value) % p
        while len(result) > 1 and result[-1] == 0:
            result.pop()
        return result

    def pmul(left, right):
        result = [0] * (len(left) + len(right) - 1)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                result[i+j] = (result[i+j] + x*y) % p
        while len(result) > 1 and result[-1] == 0:
            result.pop()
        return result

    def pscale(poly, scalar):
        return [value * scalar % p for value in poly]

    A, C = [c0, c1, c3, 1], [c2, c4]
    linear = [-r % p, 1]
    U = padd(pmul(linear, A), [c5 * s % p])
    V = padd(pmul(linear, C), [c5])
    norm = padd(pmul(U, U), pscale(pmul([b, a, 0, 1], pmul(V, V)), -1))
    quotient = [0] * (len(norm) - 1)
    quotient[-1] = norm[-1]
    for i in range(len(quotient) - 1, 0, -1):
        quotient[i-1] = (norm[i] + r * quotient[i]) % p
    if (norm[0] + r * quotient[0]) % p:
        raise ArithmeticError("toy norm was not divisible by X-r")
    roots = [
        x for x in range(p)
        if sum(value * pow(x, i, p)
               for i, value in enumerate(quotient)) % p == 0
    ]
    expected = {point[0] for point in points}
    if len(quotient) != 8 or quotient[-1] != 1 or set(roots) != expected:
        raise ArithmeticError("toy norm roots did not match the divisor")
    for x, y in points:
        psi = (sum(value * pow(x, i, p) for i, value in enumerate(U))
               + y * sum(value * pow(x, i, p)
                         for i, value in enumerate(V))) % p
        if psi:
            raise ArithmeticError("toy divisor point is not a section zero")

    point_sum = None
    for point in points:
        point_sum = arithmetic.add(point_sum, point)
    if point_sum != target:
        raise ArithmeticError("toy divisor does not sum to the target")
    return {
        "curve": "existing p=509, order-541 toy curve y^2=x^3+3*x+3",
        "target": list(target),
        "section_coefficients_c0_to_c5": [c0, c1, c2, c3, c4, c5],
        "seven_point_sum_verified": True,
        "norm_roots_match_the_seven_x_coordinates": True,
        "roots": roots,
        "scope": "single small-field identity check; no P-256 solver scaling evidence",
    }


def sliding_window_count(exponent, width):
    """Count multiplies for left-to-right odd-power sliding-window powering."""
    bits = bin(exponent)[2:]
    windows = 0
    i = 1  # The most-significant one initializes the accumulator.
    while i < len(bits):
        if bits[i] == "0":
            i += 1
            continue
        end = min(i + width, len(bits))
        while bits[end - 1] == "0":
            end -= 1
        windows += 1
        i = end
    precomputation = 1 << (width - 1)  # x^2 and the needed odd powers.
    return (len(bits) - 1) + windows + precomputation, windows, precomputation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-size", type=int, default=100_000,
        help="number of subgroup elements used for the curve-x density sample",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_riemann_roch_gate.json"),
    )
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    subgroup, gate = work_gate(args.sample_size)
    binary_multiplies = (
        SUBGROUP_ORDER.bit_length() + SUBGROUP_ORDER.bit_count() - 2
    )
    window_multiplies, window_count, window_precomputation = (
        sliding_window_count(SUBGROUP_ORDER, 3)
    )
    factorwise_multiplies = sum(
        factor.bit_length() + factor.bit_count() - 2
        for factor in SUBGROUP_FACTORS
    )
    structured_chain = structured_power_chain_report()
    multiplies = min(binary_multiplies, window_multiplies,
                     factorwise_multiplies,
                     structured_chain["total_multiplications"])
    report = {
        "status": "six_parameter_encoding_conditional_solver_open",
        "curve": "NIST P-256 / secp256r1",
        "field_prime_hex": hex(P),
        "curve_order_hex": hex(R),
        "field_prime_log2": math.log2(P),
        "curve_order_log2": math.log2(R),
        "curve_model": "y^2 = x^3 - 3*x + b over F_p",
        "subgroup_order": SUBGROUP_ORDER,
        "sparse_order_selection": sparse_order_selection_report(),
        "subgroup": subgroup,
        "target_scope": "a fixed nonidentity point Q=(r,s); target identity is excluded",
        "linear_system": {
            "divisor_class": "D ~ 6*O + Q, equivalently sum(D)=Q",
            "line_bundle_dimension": 7,
            "basis": [
                "1", "x", "y", "x^2", "x*y", "x^3",
                "h_Q=(y+s)/(x-r)",
            ],
            "normalized_section": (
                "phi = A(x) + C(x)*y + c5*h_Q, where "
                "A(X)=X^3+c3*X^2+c1*X+c0 and C(X)=c4*X+c2"
            ),
            "affine_unknowns": ["c0", "c1", "c2", "c3", "c4", "c5"],
            "unknown_count": 6,
            "chart_condition": (
                "The x^3 coefficient can be normalized to one for a zero "
                "divisor with seven finite leaves; a zero at O lies outside "
                "the nonzero-x factor base."
            ),
            "divisor_argument": (
                "The zeros D of the section have degree seven and class "
                "6*O+Q. Hence D-7*O is linearly equivalent to Q-O, so the "
                "elliptic-curve sum of the seven zeros is Q."
            ),
        },
        "norm_encoding": {
            "cleared_denominator": "(X-r)*phi = U(X) + V(X)*y",
            "U": "(X-r)*A(X) + c5*s",
            "V": "(X-r)*C(X) + c5",
            "norm": "N(X)=U(X)^2-(X^3-3*X+b)*V(X)^2",
            "target_factor_identity": (
                "N(r)=0 because s^2=r^3-3*r+b; therefore "
                "u(X)=N(X)/(X-r) is a polynomial."
            ),
            "support_polynomial": "u(X)=N(X)/(X-r), monic of degree 7",
            "subgroup_condition": "u(X) divides X^d-1",
            "unknown_equations": 7,
            "equation_encoding": (
                "Compute X^d modulo the monic degree-seven u in "
                "F_p[c0,c1,c2,c3,c4,c5][X]/(u); set its seven remainder "
                "coefficients equal to zero."
            ),
                "multiplication_count": {
                    "selected_quotient_ring_multiplications_for_X_to_d": multiplies,
                "direct_binary_square_and_multiply": binary_multiplies,
                "width_three_sliding_window": {
                    "multiplications": window_multiplies,
                    "window_multiplications": window_count,
                    "precomputation_multiplications": window_precomputation,
                    "squarings": SUBGROUP_ORDER.bit_length() - 1,
                },
                "factorwise_binary_powering": factorwise_multiplies,
                "structured_addition_chain": structured_chain,
                "d_bit_length": SUBGROUP_ORDER.bit_length(),
                "d_popcount": SUBGROUP_ORDER.bit_count(),
                "interpretation": (
                "These are arithmetic-circuit counts for quotient-ring "
                    "powering. The selected chain exploits "
                    "d=(2^8+1)(2^32+1). Coefficient "
                    "polynomials in the six unknowns grow to very high degree; "
                    "the count is not a root-solver runtime."
                ),
            },
            "validity_and_exceptions": [
                "Since d divides p-1 and p does not divide d, X^d-1 is squarefree and splits over F_p; a degree-seven divisor u therefore has seven distinct roots in the subgroup.",
                "At a root alpha other than r, N(alpha)=0. If V(alpha)=0 then U(alpha)=0 too, making alpha a repeated root; squarefreeness rules this out. Thus y=-U(alpha)/V(alpha) is a unique rational curve point and a zero of phi.",
                "If r is a subgroup root, c5=0 represents the exceptional section whose divisor contains Q. For c5 nonzero, a root at r represents -Q. These signs are recoverable directly; if r is outside the subgroup, neither case passes divisibility.",
                "Repeated x-coordinates are excluded by squarefreeness, matching a factor base indexed by distinct x values.",
            ],
        },
        "shared_work_gate": {
            **gate,
            "interpretation": (
                "This encoding replaces the seven elementary-symmetric "
                "unknowns plus the Legendre circuit with six section "
                "coefficients and a single subgroup-membership remainder. "
                "The subgroup order was selected among divisors of p-1 for "
                "a sparse exponent while keeping the factor-base size near "
                "2^39. The explicit chain is not proven minimal. No all-roots "
                "solver cost has been established."
            ),
        },
        "previous_subgroup_comparison": {
            "previous_order": 1_092_878_103_454,
            "previous_factor_base_log2": math.log2(1_092_878_103_454) - 1,
            "previous_selected_quotient_ring_multiplications": 53,
            "new_selected_quotient_ring_multiplications": multiplies,
            "multiplications_saved": 53 - multiplies,
            "scope": (
                "The new order keeps the factor-base size essentially fixed; "
                "this is a circuit-size refinement, not a solver-runtime result."
            ),
        },
        "toy_spot_check": toy_spot_check(),
        "claim_limit": (
            "The divisor and norm identities give an exact compact "
            "parameterization on the stated chart. Solving the six-variable "
            "remainder system, enumerating its roots within the 2^"
            f"{gate['max_symmetric_all_roots_call_log2_for_total_below_85']:.3f} call "
            "gate, checking relation rank, and recovering a logarithm remain "
            "open. This is not a demonstrated sub-85-bit P-256 attack."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "subgroup_order": SUBGROUP_ORDER,
        "generator": subgroup["generator_hex"],
        "sampled_curve_x_density": subgroup["curve_x_density_sample"][
            "estimated_density"
        ],
        "unknown_count": report["linear_system"]["unknown_count"],
        "remainder_equations": report["norm_encoding"]["unknown_equations"],
        "quotient_ring_multiplications": multiplies,
        "all_roots_call_cap_log2": report["shared_work_gate"][
            "max_symmetric_all_roots_call_log2_for_total_below_85"
        ],
        "solver_status": report["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
