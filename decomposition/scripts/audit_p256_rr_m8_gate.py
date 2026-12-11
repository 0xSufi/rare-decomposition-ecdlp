#!/usr/bin/env python3
"""Audit the eight-summand Riemann--Roch P-256 candidate.

The audit derives the seven-coefficient section and degree-eight norm
polynomial, checks the identity on a small toy curve, and computes the
conditional work gate. It does not solve the P-256 all-roots system.
"""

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
)
from audit_p256_rr_subgroup_frontier import (
    factorization_for_multiplier,
    find_generator,
    preprocessing_proxies,
)


SUMMANDS = 8
ROWS_PER_COLUMN = 2


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1.0 + 2.0 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1.0 - 2.0 ** (b - a))


def poly_add(left, right, p):
    out = [0] * max(len(left), len(right))
    for i, value in enumerate(left):
        out[i] = (out[i] + value) % p
    for i, value in enumerate(right):
        out[i] = (out[i] + value) % p
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_mul(left, right, p):
    out = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i + j] = (out[i + j] + a * b) % p
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_scale(poly, scalar, p):
    out = [value * scalar % p for value in poly]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def solve_square_mod(matrix, p):
    n = len(matrix)
    a = [[value % p for value in row] for row in matrix]
    for col in range(n):
        pivot = next((row for row in range(col, n) if a[row][col]), None)
        if pivot is None:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        inv = pow(a[col][col], -1, p)
        a[col] = [value * inv % p for value in a[col]]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            a[row] = [
                (x - factor * y) % p for x, y in zip(a[row], a[col])
            ]
    return [a[i][-1] for i in range(n)]


def toy_spot_check():
    """Verify the m=8 divisor/norm identity on the repository toy curve."""
    from relation_oracle import Arithmetic, CURVES

    curve = CURVES[0]
    p, a_curve, b_curve = curve.p, curve.a, curve.b
    arithmetic = Arithmetic(curve)
    target = arithmetic.mul(29, curve.generator)
    r, s = target
    rng = random.Random(8_820_026)

    while True:
        points = [
            arithmetic.mul(rng.randrange(1, curve.order), curve.generator)
            for _ in range(SUMMANDS - 1)
        ]
        last = target
        for point in points:
            last = arithmetic.add(last, arithmetic.neg(point))
        points.append(last)
        if (
            all(point is not None for point in points)
            and len({point[0] for point in points}) == SUMMANDS
            and r not in [point[0] for point in points]
        ):
            break

    # Unknowns are a0,a1,a2,a3,c0,c1,h; the coefficient of x^2*y is 1.
    matrix = []
    for x, y in points[:7]:
        xm = (x - r) % p
        matrix.append([
            xm,
            x * xm % p,
            x * x * xm % p,
            pow(x, 3, p) * xm % p,
            y * xm % p,
            x * y * xm % p,
            (y + s) % p,
            -pow(x, 2, p) * y * xm % p,
        ])
    coeffs = solve_square_mod(matrix, p)
    if coeffs is None:
        raise ArithmeticError("toy seven-point interpolation matrix is singular")
    for x, y in points[7:]:
        xm = (x - r) % p
        lhs = (
            coeffs[0] * xm
            + coeffs[1] * x * xm
            + coeffs[2] * x * x * xm
            + coeffs[3] * pow(x, 3, p) * xm
            + coeffs[4] * y * xm
            + coeffs[5] * x * y * xm
            + coeffs[6] * (y + s)
            + pow(x, 2, p) * y * xm
        ) % p
        if lhs:
            raise ArithmeticError("eighth toy point did not interpolate")

    a0, a1, a2, a3, c0, c1, h = coeffs
    A = [a0, a1, a2, a3]
    C = [c0, c1, 1]
    xm_poly = [(-r) % p, 1]
    U = poly_add(poly_mul(xm_poly, A, p), [h * s % p], p)
    V = poly_add(poly_mul(xm_poly, C, p), [h], p)
    curve_poly = [b_curve % p, a_curve % p, 0, 1]
    norm = poly_add(
        poly_mul(U, U, p),
        poly_scale(poly_mul(curve_poly, poly_mul(V, V, p), p), -1, p),
        p,
    )
    if (sum(value * pow(r, i, p) for i, value in enumerate(norm))) % p:
        raise ArithmeticError("toy norm did not vanish at the target x")

    # Divide N(X) by X-r, then negate to get a monic degree-eight u(X).
    quotient = [0] * (len(norm) - 1)
    quotient[-1] = norm[-1]
    for i in range(len(quotient) - 1, 0, -1):
        quotient[i - 1] = (norm[i] + r * quotient[i]) % p
    if (norm[0] + r * quotient[0]) % p:
        raise ArithmeticError("toy norm was not divisible by X-r")
    support = [(-value) % p for value in quotient]
    roots = [
        x for x in range(p)
        if sum(value * pow(x, i, p) for i, value in enumerate(support)) % p == 0
    ]
    expected = {point[0] for point in points}
    if (
        len(support) != SUMMANDS + 1
        or support[-1] != 1
        or set(roots) != expected
    ):
        raise ArithmeticError("toy norm roots did not match the eight x-values")

    for x, y in points:
        section_numerator = (
            sum(A[i] * pow(x, i, p) for i in range(len(A))) * (x - r)
            + sum(C[i] * pow(x, i, p) for i in range(len(C))) * y * (x - r)
            + h * (y + s)
        ) % p
        if section_numerator:
            raise ArithmeticError("a toy divisor point is not a section zero")
    point_sum = None
    for point in points:
        point_sum = arithmetic.add(point_sum, point)
    if point_sum != target:
        raise ArithmeticError("the eight toy points do not sum to Q")
    return {
        "curve": "repository p=509, order-541 toy curve",
        "target": list(target),
        "eight_point_sum_verified": True,
        "section_vanishes_on_all_eight_points": True,
        "monic_norm_support_roots_match_eight_x_values": True,
        "support_polynomial_degree": len(support) - 1,
        "scope": "small-field identity check only; no P-256 solver scaling evidence",
    }


def build_report():
    factors = factorization_for_multiplier(1)
    base, generator = find_generator(SUBGROUP_ORDER, factors)
    if math.prod(factors) != SUBGROUP_ORDER or pow(generator, SUBGROUP_ORDER, P) != 1:
        raise ArithmeticError("subgroup generator/factorization check failed")

    log2_order = math.log2(SUBGROUP_ORDER)
    log2_base = log2_order - 1.0
    log2_roots = (
        SUMMANDS * log2_base
        + SUMMANDS
        - math.lgamma(SUMMANDS + 1) / math.log(2)
        - math.log2(R)
    )
    log2_requested_rows = log2_base + math.log2(ROWS_PER_COLUMN)
    if log2_roots < log2_requested_rows:
        raise ArithmeticError("one target is not expected to supply the row margin")

    prep = preprocessing_proxies(SUBGROUP_ORDER, factors)
    log2_la = 2.0 * log2_base
    log2_non_solver = log2_sum(
        prep["combined_quasilinear_log2_proxy"], log2_la
    )
    log2_solver_cap = log2_subtract(TARGET_BITS, log2_non_solver)

    # d=(2^8+1)(2^32+1), powering chain inherited from the m=7 audit.
    chain_multiplies = 42
    return {
        "status": "conditional_m8_sub85_candidate_solver_and_rank_open",
        "curve": "NIST P-256 / secp256r1",
        "summands": SUMMANDS,
        "subgroup": {
            "order": SUBGROUP_ORDER,
            "prime_factorization": {
                str(q): factors.count(q) for q in sorted(set(factors))
            },
            "generator_search_base": base,
            "exact_order_generator_hex": hex(generator),
            "subgroup_power_chain_quotient_ring_multiplications":
                chain_multiplies,
            "curve_x_density_assumption": 0.5,
            "factor_base_log2": log2_base,
        },
        "riemann_roch_parameterization": {
            "divisor_class": "D ~ 7*O + Q; the eight zeros of the section sum to Q",
            "line_bundle_dimension": 8,
            "basis": [
                "1", "x", "y", "x^2", "x*y", "x^3", "x^2*y",
                "h_Q=(y+s)/(x-r)",
            ],
            "normalized_section": (
                "phi=A(x)+C(x)*y+h*h_Q, with A degree <=3, "
                "C(x)=c0+c1*x+x^2"
            ),
            "projective_normalization": "coefficient of x^2*y is one",
            "affine_unknowns": ["a0", "a1", "a2", "a3", "c0", "c1", "h"],
            "unknown_count": SUMMANDS - 1,
            "cleared_denominator": "(X-r)*phi=U(X)+V(X)*y",
            "U": "U=(X-r)*A(X)+h*s",
            "V": "V=(X-r)*C(X)+h",
            "norm": "N(X)=U(X)^2-(X^3-3*X+b)*V(X)^2",
            "target_factor": "N(r)=0; u(X)=-N(X)/(X-r) is monic of degree 8",
            "subgroup_membership": "u(X) divides X^d-1",
            "remainder_system": (
                "Set the eight coefficients of X^d mod u to zero: eight "
                "equations in seven affine section coefficients."
            ),
            "quotient_ring_multiplication_count_for_X_to_d": chain_multiplies,
        },
        "relation_and_work_gate": {
            "expected_unordered_decompositions_per_target_log2": log2_roots,
            "expected_unordered_decompositions_per_target": 2.0**log2_roots,
            "rows_per_column_target": ROWS_PER_COLUMN,
            "expected_rows_per_column_from_one_target_log2": log2_roots - log2_base,
            "one_target_exceeds_row_target_in_mean": True,
            "dense_B_squared_linear_algebra_log2": log2_la,
            "preprocessing": prep,
            "max_one_target_all_roots_solver_cost_log2_under_85":
                log2_solver_cap,
            "output_only_total_work_floor_log2": log2_sum(
                log2_non_solver, log2_roots
            ),
            "materialized_unordered_support_bytes_log2": (
                log2_roots + math.log2(SUMMANDS * 32)
            ),
            "materialized_output_memory_note": (
                "The full root set is about 2^48.746 supports and cannot be "
                "materialized economically; a viable solver must stream roots "
                "or stop after enough independent rows."
            ),
        },
        "toy_spot_check": toy_spot_check(),
        "rank_caveat": (
            "The expected root count is not a rank proof. Supports from one "
            "target may be dependent; the relation matrix must achieve rank "
            "equal to the factor-base size, preferably before consuming the "
            "full expected root set."
        ),
        "claim_limit": (
            "This candidate raises the per-target all-roots solver budget to "
            "about 2^84.989 operations under the quasilinear preprocessing "
            "model, while increasing the RR system to seven unknowns. No "
            "P-256 solver, relation-rank result, or logarithm recovery is "
            "provided; this is not a demonstrated sub-85-bit attack."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_rr_m8_gate.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    work = report["relation_and_work_gate"]
    print(json.dumps({
        "output": str(output),
        "factor_base_log2": report["subgroup"]["factor_base_log2"],
        "decompositions_per_target_log2": work[
            "expected_unordered_decompositions_per_target_log2"
        ],
        "linear_algebra_log2": work["dense_B_squared_linear_algebra_log2"],
        "all_roots_solver_cap_log2": work[
            "max_one_target_all_roots_solver_cost_log2_under_85"
        ],
        "output_floor_log2": work["output_only_total_work_floor_log2"],
        "solver_status": report["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
