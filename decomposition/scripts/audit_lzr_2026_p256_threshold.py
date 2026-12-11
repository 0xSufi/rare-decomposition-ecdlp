#!/usr/bin/env python3
"""Audit finite parameter values in Liu-Zhang-Ren's 2026 DLP preprint.

This checks the published explicit m/T/k/d_* schedules at P-256 size. It is
not a DLP solver and does not refute the asymptotic theorem.
"""

import json
from math import isqrt, log2
from pathlib import Path


P = int("FFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF", 16)
R = int("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551", 16)


def ceil_sqrt(n: int) -> int:
    root = isqrt(n)
    return root if root * root == n else root + 1


def ceil_fourth_root(n: int) -> int:
    value = 1
    while value ** 4 < n:
        value += 1
    return value


def audit() -> dict:
    b = P.bit_length()
    # The paper's table uses ceil(log2(b+2)); for b=256 this is exactly 9.
    inner = (b + 2 - 1).bit_length()
    m = max(2, ceil_fourth_root(inner))
    w = 2 * m

    # Theorem 3.1, general regime: n = |G|-1, q_* = max(4096m,
    # ceil((16|G|)^(1/m))), T = floor(p*q_*/n).
    n = R - 1
    q_star = max(4096 * m, ceil_sqrt(16 * R))
    T = (P * q_star) // n
    two_T = 2 * T
    # The paper has a one-bit notation discrepancy: Table 2 says floor, while
    # the construction at line 608 uses ceil(log2(2T)).
    k_floor = two_T.bit_length() - 1
    k_ceil = (two_T - 1).bit_length()
    beta_floor = 4 * m * k_floor
    beta_ceil = 4 * m * k_ceil
    d_star = 0
    while 32 ** (d_star + 1) <= 4 * m:
        d_star += 1

    epsilon_denominator = 128 * 1024
    minimum_lambda_for_first_grouping = epsilon_denominator ** 5
    # For m=2, |F_1+F_2| >= 7R/8 implies |F_1||F_2| >= 7R/8.
    # AM-GM then forces N0=|F_1|+|F_2| >= sqrt(7R/2).
    n0_lower_bound = isqrt((7 * R) // 2)
    if 2 * n0_lower_bound * n0_lower_bound < 7 * R:
        n0_lower_bound += 1
    return {
        "status": "finite_threshold_audit_not_an_attack",
        "source": "Liu, Zhang, Ren, A Deterministic Subexponential-time Algorithm for the Discrete Logarithm Problem, 2026, ePrint 2026/3020",
        "source_url": "https://opencryptology.org/2026/3020.pdf",
        "curve": "NIST P-256 / secp256r1",
        "input": {"p": P, "group_order": R, "b": b},
        "published_parameter_schedule": {
            "inner_ceil_log2_b_plus_2": inner,
            "m": m,
            "tuple_length_w": w,
            "q_star": q_star,
            "q_star_bits": q_star.bit_length(),
            "n_group_order_minus_one": n,
            "T": T,
            "T_bits": T.bit_length(),
            "k_floor_from_table_2": k_floor,
            "k_ceil_from_section_3_1": k_ceil,
            "beta_if_floor_k": beta_floor,
            "beta_if_ceil_k": beta_ceil,
            "partial_core_depth_d_star": d_star,
        },
        "explicit_factor_base_output_lower_bound": {
            "coverage": "|F_1+F_2| >= 7r/8",
            "pair_count_inequality": "|F_1|*|F_2| >= 7r/8",
            "N0_lower_bound_formula": "|F_1|+|F_2| >= ceil(sqrt(7r/2))",
            "N0_lower_bound": n0_lower_bound,
            "log2_N0_lower_bound": log2(n0_lower_bound),
            "consequence": (
                "Because Theorem 3.1 explicitly enumerates every F_i element, "
                "this schedule must emit at least N0 point records before its "
                "log-recovery stage; that output alone exceeds 2^85."
            ),
        },
        "finite_contraction_observation": {
            "partial_core_expansion_levels": d_star,
            "residual_scalar_contraction_rho_claim": "Theta(log m) = Theta(1) because m=2",
            "bound_is_finite_for_b_256": False,
            "reason": (
                "The explicit schedule has d_*=0, so Lemma 5.3 performs no core-unrolling level. "
                "The remaining scalar-contraction theorem hides constants and its rho is only Theta(log m); "
                "it supplies no evaluated <2^85 bit-operation bound at this input size."
            ),
        },
        "asymptotic_threshold": {
            "epsilon": f"1/{epsilon_denominator}",
            "proof_condition": "u_0=floor(epsilon*lambda) >= lambda^(4/5)",
            "minimum_lambda_satisfying_condition": minimum_lambda_for_first_grouping,
            "minimum_lambda_bits": minimum_lambda_for_first_grouping.bit_length(),
            "interpretation": (
                "For any positive partial-contraction depth, the proof's stated u_0 inequality requires "
                "lambda >= (1/epsilon)^5 = 2^85. The preprint leaves the finite b_0 and hidden constants unspecified."
            ),
        },
        "notation_discrepancy": (
            "Table 2 defines lambda=floor(log2 S), while Lemmas 5.2/5.3 use ceil(log2 S); "
            "Table 2 gives k=floor(log2(2T)), while Section 3.1 gives k=ceil(log2(2T)). "
            "This audit reports both k values."
        ),
        "claim_limit": (
            "This shows the preprint's asymptotic result is not a concrete sub-85 P-256 cost estimate under its displayed schedule. "
            "It does not refute the conditional asymptotic theorem or establish a lower bound for other algorithms."
        ),
    }


def main() -> None:
    report = audit()
    output = Path("data/lzr_2026_p256_threshold_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    row = report["published_parameter_schedule"]
    print(json.dumps({
        "output": str(output),
        "m": row["m"],
        "w": row["tuple_length_w"],
        "T_bits": row["T_bits"],
        "k_floor": row["k_floor_from_table_2"],
        "k_ceil": row["k_ceil_from_section_3_1"],
        "beta_floor": row["beta_if_floor_k"],
        "beta_ceil": row["beta_if_ceil_k"],
        "d_star": row["partial_core_depth_d_star"],
        "log2_factor_base_output_lower_bound": report[
            "explicit_factor_base_output_lower_bound"
        ]["log2_N0_lower_bound"],
        "minimum_lambda_for_u0": report["asymptotic_threshold"]["minimum_lambda_satisfying_condition"],
    }, indent=2))


if __name__ == "__main__":
    main()
