#!/usr/bin/env python3
"""Finite-size checks for generic and sparse solvers on the P-256 H^7 gate.

This compares the candidate target decomposition with off-the-shelf
generalized-birthday and sparse-polynomial guarantees. It does not model a
Semaev-specific solver and does not claim an ECDLP attack.
"""

import argparse
import json
import math
from pathlib import Path


FIELD_SIZE = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
GROUP_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
SUBGROUP_ORDER = 578_943_015_663
SUMMANDS = 7


def build_report():
    if (FIELD_SIZE - 1) % SUBGROUP_ORDER:
        raise ArithmeticError("subgroup order does not divide p-1")

    log2_group = math.log2(GROUP_ORDER)
    log2_signed_pool = math.log2(SUBGROUP_ORDER)
    # For distinct x-orbit supports and sign choices, the expected number of
    # target decompositions is approximately C(2B, 7)/|E|, where 2B ~= |H|.
    log2_decompositions = (
        SUMMANDS * log2_signed_pool
        - math.lgamma(SUMMANDS + 1) / math.log(2)
        - log2_group
    )
    log2_k_sum_choices = (
        SUMMANDS * log2_signed_pool
        - math.lgamma(SUMMANDS + 1) / math.log(2)
    )
    density = log2_k_sum_choices / log2_group

    # The standard K-tree list-size/time scale is N^(1/(1+floor(log2 K)))
    # for a K-list instance. K=7 needs three group-bit blocks. The finite H
    # support is only about 2^39 per list.
    k_tree_list_log2 = log2_group / (1 + math.floor(math.log2(SUMMANDS)))

    # Ordinary 3-vs-4 meet-in-the-middle enumerates subsets of the signed
    # pool; divide by k! for unordered supports. The paired +/- elements from
    # a single x-orbit make only a negligible correction at this pool size.
    mitm_3_log2 = sum(
        math.log2(SUBGROUP_ORDER - i) for i in range(3)
    ) - math.lgamma(4) / math.log(2)
    mitm_4_log2 = sum(
        math.log2(SUBGROUP_ORDER - i) for i in range(4)
    ) - math.lgamma(5) / math.log(2)

    # Encode S_8=0 as nonzeros of g=1-S_8^(p-1). Aichinger-Grunbacher-Hametner
    # Theorem 3.1 on H^7 uses t=d/(d-1), since all element ratios have order
    # at most d. For a nonconstant indicator g, M(g)>=2, so the guaranteed
    # radius is at least log_t(2).
    log2_t = math.log2(SUBGROUP_ORDER / (SUBGROUP_ORDER - 1))
    radius_at_two_terms = 1 / log2_t

    return {
        "status": "generic_routes_do_not_close_sub85_gate",
        "curve": "NIST P-256 / secp256r1",
        "domain": {
            "field_prime_bits": math.log2(FIELD_SIZE),
            "curve_group_order_bits": log2_group,
            "multiplicative_subgroup_order": SUBGROUP_ORDER,
            "subgroup_order_bits": log2_signed_pool,
            "summands": SUMMANDS,
            "signed_support_model": "2B ~= |H|, with B ~= |H|/2 valid curve x-orbits",
        },
        "target_decomposition_model": {
            "expected_distinct_decompositions_log2": log2_decompositions,
            "expected_distinct_decompositions": 2 ** log2_decompositions,
            "k_sum_density": density,
            "density_definition": "log2(binomial(|H|,7))/log2(|E(F_p)|), up to negligible finite-size correction",
        },
        "generic_k_sum": {
            "standard_mitm_three_sum_work_log2": mitm_3_log2,
            "standard_mitm_four_sum_work_log2": mitm_4_log2,
            "wagner_k_tree_required_list_log2": k_tree_list_log2,
            "candidate_pool_log2": log2_signed_pool,
            "wagner_list_shortfall_bits": k_tree_list_log2 - log2_signed_pool,
            "wagner_partial_group_filter_available": False,
            "interpretation": (
                "The ordinary 3-vs-4 meet-in-the-middle scale is far above 85. "
                "The K=7 Wagner tree requires lists much larger than the finite "
                "signed subgroup pool, and its partial-sum filtering requires "
                "quotient maps from a subgroup chain. P-256's prime-order curve "
                "group has no nontrivial subgroup chain. This is not a lower bound "
                "against Semaev-specific algebra."
            ),
        },
        "sparse_polynomial_theorem": {
            "source_theorem": "Aichinger-Grunbacher-Hametner, Theorem 3.1",
            "domain_ratio_order_bound": SUBGROUP_ORDER,
            "t": "d/(d-1)",
            "minimum_radius_if_indicator_is_nonconstant": radius_at_two_terms,
            "variables": SUMMANDS,
            "search_ball_covers_entire_domain": radius_at_two_terms >= SUMMANDS,
            "interpretation": (
                "Apply the theorem to the nonzero indicator for S_8=0. It "
                "guarantees proximity in Hamming distance, not a fast witness. "
                "For this subgroup its radius already exceeds all seven "
                "coordinates when the indicator is nonconstant; "
                "the resulting test set is the full H^7 domain. The paper's "
                "quasi-polynomial statement fixes the field and does not give "
                "a finite P-256 bound."
            ),
        },
        "claim_limit": (
            "These checks rule out only direct use of the cited generic "
            "algorithms/theorem as a sub-85 solver. A successful route still "
            "could exploit the specific Semaev polynomial, subgroup encoding, "
            "or a new relation-collection method."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/p256_subgroup_solver_routes.json"),
    )
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "expected_target_decompositions_log2": report[
            "target_decomposition_model"
        ]["expected_distinct_decompositions_log2"],
        "k_sum_density": report["target_decomposition_model"]["k_sum_density"],
        "mitm_four_sum_work_log2": report["generic_k_sum"][
            "standard_mitm_four_sum_work_log2"
        ],
        "wagner_list_shortfall_bits": report["generic_k_sum"][
            "wagner_list_shortfall_bits"
        ],
        "sparse_theorem_radius": report["sparse_polynomial_theorem"][
            "minimum_radius_if_indicator_is_nonconstant"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
