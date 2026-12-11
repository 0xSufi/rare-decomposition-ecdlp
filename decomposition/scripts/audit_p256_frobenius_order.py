#!/usr/bin/env python3
"""Exact norm bound for Frobenius-polynomial endomorphisms on P-256.

For pi = Frobenius, Z[pi] has norm form a^2 + t*a*b + p*b^2, where
t = p+1-#E(F_p). On E(F_p), pi is the identity. Thus every element
a+b*pi acts on the prime-order subgroup as the scalar a+b. This audit checks
whether a non-scalar element of this explicit order can have small degree.
It does not compute the full endomorphism ring or its conductor.
"""

import json
import math
from pathlib import Path


P = int("FFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF", 16)
A = P - 3
B = int("5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B", 16)
N = int("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551", 16)
def audit():
    trace = P + 1 - N
    discriminant_magnitude = 4 * P - trace * trace
    # For nonzero b, 4*Norm(a+b*pi)=(2a+t*b)^2+D*b^2. Since t is odd,
    # b odd gives the minimum (D+1)/4 at b=+/-1; even b has norm >=D.
    minimum_non_scalar_degree = (discriminant_magnitude + 1) // 4
    j_numerator = 1728 * 4 * pow(A, 3, P)
    j_denominator = (4 * pow(A, 3, P) + 27 * pow(B, 2, P)) % P
    j = j_numerator * pow(j_denominator, -1, P) % P
    return {
        "status": "exact_restricted_to_Z_pi_not_full_endomorphism_ring",
        "curve": "NIST P-256 / secp256r1",
        "trace": trace,
        "trace_bits": trace.bit_length(),
        "frobenius_discriminant": -discriminant_magnitude,
        "frobenius_discriminant_abs_bits": discriminant_magnitude.bit_length(),
        "minimum_degree_of_a_plus_b_pi_with_b_nonzero": minimum_non_scalar_degree,
        "minimum_degree_bits": math.log2(minimum_non_scalar_degree),
        "minimum_degree_over_field_size": minimum_non_scalar_degree / P,
        "j_invariant": j,
        "j_is_0_or_1728": j in (0, 1728),
        "interpretation": (
            "Within Z[pi], every non-scalar Frobenius polynomial has degree "
            "at least about 0.983*p and acts on E(F_p) as an ordinary scalar. "
            "This rules out a low-degree map from this explicit order, not "
            "elements in a larger endomorphism order or other coordinate algorithms."
        ),
        "derivation": {
            "degree_norm": "Norm(a+b*pi)=a^2+t*a*b+p*b^2",
            "completed_square": "4*Norm=(2*a+t*b)^2+(4*p-t^2)*b^2",
            "minimum_for_b_nonzero": "(4*p-t^2+1)/4, attained at b=+/-1 and nearest integer a",
            "frobenius_action_on_rational_points": "pi(P)=P, hence (a+b*pi)(P)=[a+b]P",
        },
    }


def main():
    report = audit()
    output = Path("data/p256_frobenius_order_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        key: report[key] for key in (
            "status", "trace", "frobenius_discriminant_abs_bits",
            "minimum_degree_of_a_plus_b_pi_with_b_nonzero",
            "minimum_degree_bits", "minimum_degree_over_field_size",
            "j_is_0_or_1728",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
