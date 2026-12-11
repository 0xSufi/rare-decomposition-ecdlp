#!/usr/bin/env python3
"""Audit the finite generic contraction bound for a direct S5 factor.

The network replaces the three-node four-leaf S3 tree by the single
resultant-defined S5 predicate.  This is a parameter audit only: it does not
run contractions or claim that the resulting oracle meets the P-256 gate.
"""

import argparse
import json
import math
from pathlib import Path

try:
    from .build_p256_binary_s5_oracle import build_spec
except ImportError:
    from build_p256_binary_s5_oracle import build_spec


FIELD_BITS = 256


def minimum_edges_for_degree(max_degree, lower_bound):
    """Smallest integer s >= lower_bound with max_degree <= s^0.9."""
    edges = lower_bound
    while max_degree**10 > edges**9:
        edges += 1
    return edges


def build_report():
    spec = build_spec()
    raw_edges = 2*4*FIELD_BITS
    raw_max_degree = 4*FIELD_BITS
    raw_minimum_edges = minimum_edges_for_degree(raw_max_degree, raw_edges)
    raw_lam = math.ceil(math.log2(raw_minimum_edges))
    raw_leaf_divisor = math.isqrt(raw_lam)
    raw_leaf_cap = (raw_minimum_edges+raw_leaf_divisor-1)//raw_leaf_divisor
    network = spec["decomposition_network"]
    edge_count = network["edge_count"]
    lam = math.ceil(math.log2(edge_count))
    leaf_divisor = math.isqrt(lam)
    leaf_cap = (edge_count+leaf_divisor-1)//leaf_divisor
    gate = spec["P256_work_gate_leading_exponents"]
    oracle_budget = gate["log2_max_oracle_D_for_pollard_rho_comparison"]
    prefix_queries = network["witness_extraction"]["contraction_queries"]
    count_precision = network["ring_precision_bits_P0"]
    delta = network["OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9"]
    recursion_label_pairs_lower = 17**(2*4)  # u_0 >= 2 implies a_0 >= 4
    finite_condition_rhs_lower = 2*recursion_label_pairs_lower**2*delta
    return {
        "status": "coset_parameterized_s5_generic_bound_does_not_certify_p256",
        "scope": "direct S5 factor with four 53-bit affine syndrome-coset indices",
        "raw_256_bit_encoding": {
            "edge_count": raw_edges,
            "maximum_degree": raw_max_degree,
            "degree_condition_holds": raw_max_degree**10 <= raw_edges**9,
            "minimum_edges_after_trivial_padding": raw_minimum_edges,
            "formal_asymptotic_leaf_threshold_after_padding_H": raw_leaf_cap,
        },
        "coset_parameterized_encoding": {
            "index_bits_per_leaf": network["index_bits_per_leaf"],
            "edge_count": edge_count,
            "maximum_degree": network["maximum_degree"],
            "degree_limit_ceil_s_0_9": network["OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9"],
            "degree_condition_holds": network["degree_condition_holds"],
            "lambda_ceil_log2_edges": lam,
            "formal_asymptotic_leaf_threshold_H": leaf_cap,
            "leaf_divisor_floor_sqrt_lambda": leaf_divisor,
            "ring_precision_bits_P0": count_precision,
            "P0_less_than_edge_count": count_precision < edge_count,
            "prefix_self_reduction_contractions": prefix_queries,
        },
        "finite_recursion_audit": {
            "finite_theorem_requires_u_d_at_least": 2,
            "active_root_call_edge_cap_M": leaf_cap,
            "minimum_a0_if_u0_at_least_2": 4,
            "r": 17,
            "minimum_D_arr": recursion_label_pairs_lower,
            "condition_2_requires_M_at_least_2_D_arr_squared_Delta": finite_condition_rhs_lower,
            "finite_recursion_conditions_possible_at_this_size":
                leaf_cap >= finite_condition_rhs_lower,
            "fallback_edge_assignments_if_using_direct_sum": 1 << edge_count,
            "fallback_work_exponent_minus_oracle_budget_bits": edge_count-oracle_budget,
            "interpretation": "the stated finite recursion cannot be instantiated here; direct summation is only a generic fallback, not a lower bound on other solvers",
        },
        "work_gate": {
            "log2_max_oracle_D_for_pollard_rho_comparison": oracle_budget,
            "log2_max_single_contraction_if_all_prefix_queries_cost_the_same":
                gate["log2_max_single_contraction_if_all_prefix_queries_have_same_cost"],
            "interpretation": "work allowance from the index-calculus balance; no contraction cost below this allowance has been established",
        },
        "claim_limit": "Coset parameterization reduces the S5 network to 424 edges and meets the degree condition, but the resulting generic finite theorem still does not certify a query cost below the P-256 gate.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report()
    encoded = json.dumps(report, indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
