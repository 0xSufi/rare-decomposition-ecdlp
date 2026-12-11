#!/usr/bin/env python3
"""Compute the 2-torsion splitting-field and normalized-map audit for P-256.

This exact finite-field calculation checks whether the full rational 2-torsion
symmetry used by symmetrized summation polynomials becomes available after a
small constant-degree extension. It is a structural audit, not an ECDLP attack
or a decomposition-oracle benchmark.
"""

import argparse
import itertools
import json
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
A = P - 3
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
CURVE_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

# Elements of F_(p^3) are low-to-high coefficient triples in
# F_p[t]/(t^3 + A*t + B). The P-256 group order is odd prime, so the cubic has
# no F_p root and is irreducible; hence this quotient is a field.
ZERO = (0, 0, 0)
ONE = (1, 0, 0)
T = (0, 1, 0)


def add(x, y):
    return tuple((u + v) % P for u, v in zip(x, y))


def neg(x):
    return tuple((-u) % P for u in x)


def sub(x, y):
    return add(x, neg(y))


def mul(x, y):
    c = [0] * 5
    for i, u in enumerate(x):
        for j, v in enumerate(y):
            c[i + j] = (c[i + j] + u * v) % P
    # t^3 = -A*t-B and t^4 = -A*t^2-B*t.
    c[2] = (c[2] - A * c[4]) % P
    c[1] = (c[1] - A * c[3] - B * c[4]) % P
    c[0] = (c[0] - B * c[3]) % P
    return tuple(c[:3])


def power(x, exponent):
    result = ONE
    while exponent:
        if exponent & 1:
            result = mul(result, x)
        x = mul(x, x)
        exponent >>= 1
    return result


def inverse(x):
    if x == ZERO:
        raise ZeroDivisionError("zero has no multiplicative inverse")
    return power(x, P**3 - 2)


def divide(x, y):
    return mul(x, inverse(y))


def quadratic_character_over_p3(x):
    if x == ZERO:
        return "zero"
    value = power(x, (P**3 - 1) // 2)
    if value == ONE:
        return "square"
    if value == neg(ONE):
        return "nonsquare"
    raise ArithmeticError("Euler criterion did not return +/-1")


def build_report():
    discriminant = (-4 * A**3 - 27 * B**2) % P
    discriminant_character = pow(discriminant, (P - 1) // 2, P)
    if discriminant == 0:
        raise ArithmeticError("P-256 curve is singular")
    if discriminant_character != 1:
        raise ArithmeticError("unexpected nonsquare 2-division discriminant")

    roots = [T, power(T, P), power(T, P * P)]
    if len(set(roots)) != 3 or add(add(roots[0], roots[1]), roots[2]) != ZERO:
        raise ArithmeticError("failed to obtain the three distinct roots")

    cross_ratio_audits = []
    for i, (r0, r1, r2) in enumerate(itertools.permutations(roots)):
        lam = divide(sub(r2, r0), sub(r1, r0))
        deltas = [lam, sub(ONE, lam), neg(mul(lam, sub(ONE, lam)))]
        cross_ratio_audits.append({
            "root_order": i,
            "delta_square_statuses_over_Fp3": [
                quadratic_character_over_p3(delta) for delta in deltas
            ],
        })

    return {
        "status": "structural_extension_audit_only_no_p256_attack",
        "curve": "NIST P-256 / secp256r1",
        "2_division_polynomial": "x^3 + A*x + B",
        "discriminant_is_nonzero_square_over_Fp": True,
        "cubic_irreducible_over_Fp": True,
        "irreducibility_reason": (
            "A root would give a nonidentity F_p-rational point of order 2, "
            "contradicting P-256's odd prime group order."
        ),
        "splitting_field_degree": 3,
        "full_2_torsion_field": "F_(p^3)",
        "p_mod_4": P % 4,
        "p_cubed_mod_4": pow(P, 3, 4),
        "legendre_cross_ratio_checks": cross_ratio_audits,
        "normalized_full_2_torsion_coordinate_available_over_Fp3": False,
        "normalized_coordinate_reason": (
            "For all six root orderings, lambda, 1-lambda, and "
            "-lambda*(1-lambda) are nonsquares in F_(p^3); the cited "
            "Legendre-form criterion needs at least two squares."
        ),
        "normalized_full_2_torsion_coordinate_available_over_Fp6": True,
        "Fp6_reason": (
            "Every nonzero element of F_(p^3) becomes a square in its "
            "quadratic extension F_(p^6)."
        ),
        "factor_base_shrink_from_torsion_translates": False,
        "factor_base_reason": (
            "E(F_p) has odd prime order and intersects E[2] only in O; "
            "nontrivial 2-torsion translates leave the target group."
        ),
        "galois_descended_quotient_by_full_2_torsion": "[2]: E -> E",
        "galois_descended_coordinate": "x([2]P)",
        "descended_factor_base_equivalence": (
            "Because [2] is a bijection on E(F_p), selecting points by "
            "x([2]P) in V is the ordinary x-coordinate factor base "
            "relabeled by Q=[2]P; the target is relabeled by [2] as well."
        ),
        "possible_remaining_use": (
            "An extension-defined degree-2 coordinate can give a different "
            "representation of the same signed-sum relation predicate. "
            "After restricting inputs to F_p, any solver benefit requires a "
            "new cost analysis or measurement. The Galois-descended quotient "
            "coordinate itself gives no such benefit, and no S_8 count or "
            "oracle cost follows from the torsion symmetry alone."
        ),
        "curve_order": hex(CURVE_ORDER),
        "curve_order_is_odd": CURVE_ORDER % 2 == 1,
        "sources": {
            "p256_parameters": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-186.pdf#page=21",
            "torsion_symmetry_paper": "https://iacr.org/archive/eurocrypt2014/84410158/84410158.pdf",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_2torsion_extension.json"))
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "splitting_field_degree": report["splitting_field_degree"],
        "delta_statuses": report["legendre_cross_ratio_checks"][0][
            "delta_square_statuses_over_Fp3"
        ],
        "normalized_coordinate_available_over_Fp6": report[
            "normalized_full_2_torsion_coordinate_available_over_Fp6"
        ],
        "factor_base_shrink": report["factor_base_shrink_from_torsion_translates"],
    }, indent=2))


if __name__ == "__main__":
    main()
