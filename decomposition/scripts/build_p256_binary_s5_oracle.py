#!/usr/bin/env python3
"""Build a coset-parameterized P-256 S5 Boolean-tensor oracle template.

Each four-leaf relation uses the direct S5 predicate.  Leaf coordinates are
represented by the 53 free bits of their affine syndrome cosets, rather than
by 256-bit field variables.  This writes the exact seed and tensor topology;
it does not run a contraction or recover a P-256 logarithm.
"""

import argparse
import json
import math
from pathlib import Path
import random

try:
    from .binary_hashed_s3_oracle import random_partitioned_binary_bases
    from .build_p256_binary_orbit_oracle import A, B, GX, GY, P, R
    from .relation_oracle import Curve
except ImportError:
    from binary_hashed_s3_oracle import random_partitioned_binary_bases
    from build_p256_binary_orbit_oracle import A, B, GX, GY, P, R
    from relation_oracle import Curve


def integer_nth_root(value, degree):
    lo, hi = 0, 1 << ((value.bit_length()+degree-1)//degree)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if mid**degree <= value:
            lo = mid
        else:
            hi = mid
    return lo


def build_spec(seed=256):
    curve = Curve(P, A, B, R, (GX, GY))
    field_bits, arity = P.bit_length(), 4
    requested_base_size = integer_nth_root(R, arity+1)
    rng = random.Random(seed)
    tag_hash, bases = random_partitioned_binary_bases(
        curve, requested_base_size, rng, arity=arity, tag_bits=2)
    total_k = bases[0].k
    if any(base.k != total_k or base.syndrome.rank != base.syndrome.k
           for base in bases):
        raise AssertionError("the four hashes must have one full-rank dimension")

    leaves = []
    for base in bases:
        particular, kernel = base.syndrome.solution_space()
        if particular is None or len(kernel) != field_bits-base.syndrome.k:
            raise AssertionError("unexpected affine syndrome-coset dimension")
        leaves.append({
            "partition": base.partition,
            "index_bits": len(kernel),
            "particular_hex": f"{particular:0{(field_bits+3)//4}x}",
            "xor_basis_hex": [f"{value:0{(field_bits+3)//4}x}" for value in kernel],
            "syndrome_k": base.syndrome.k,
            "syndrome_offset_hex": f"{base.syndrome.offset:0{(base.syndrome.k+3)//4}x}",
            "syndrome_rows_hex": [
                f"{row:0{(field_bits+3)//4}x}" for row in base.syndrome.rows],
        })

    index_bits = leaves[0]["index_bits"]
    if any(leaf["index_bits"] != index_bits for leaf in leaves):
        raise AssertionError("leaf index dimensions must agree")
    expected_base_size = (R-1)/(1 << total_k)
    edge_count = 2*arity*index_bits
    max_degree = arity*index_bits
    degree_limit = math.ceil(edge_count**0.9)
    precision = arity*index_bits+1
    witness_contractions = arity*index_bits+1
    log_r = math.log2(R)
    log_expected_base = math.log2(expected_base_size)
    relation_log = log_r-3*log_expected_base
    linear_algebra_log = 2*log_expected_base
    oracle_budget_log = 0.5*log_r-relation_log

    return {
        "status": "conditional_template_only",
        "curve": {
            "name": "NIST P-256 / secp256r1",
            "p_hex": f"{P:064x}", "a_hex": f"{A:064x}",
            "b_hex": f"{B:064x}", "r_hex": f"{R:064x}",
            "generator_x_hex": f"{GX:064x}", "generator_y_hex": f"{GY:064x}",
            "target": "public nonidentity Q is supplied per query; S5 is specialized to x(Q)",
        },
        "factor_bases": {
            "selection": "four sign-closed bases from a shared 8-wise-independent 2-bit tag and independent full-rank binary syndromes",
            "total_hash_bits": total_k,
            "expected_full_point_size": f"(r-1)/2^{total_k}",
            "expected_size_log2": log_expected_base,
            "requested_size_log2": math.log2(requested_base_size),
            "shared_tag_hash": {
                "field": "GF(2^256) represented modulo the irreducible binary polynomial",
                "modulus_hex": f"{tag_hash.modulus:065x}",
                "degree": tag_hash.degree,
                "output_bits": tag_hash.output_bits,
                "coefficients_hex": [f"{value:064x}" for value in tag_hash.coefficients],
                "independence": "8-wise uniform labels on distinct x-values by Vandermonde interpolation",
            },
            "coset_dimension": index_bits,
            "candidate_enumeration_per_base": 1 << index_bits,
            "enumeration_cost": "O(B poly(256)); enumerate the syndrome coset, then filter tag, x<p, and quadratic residuosity",
            "selection_predicates": "tag(x)=partition, x<p, and x^3+a*x+b is zero or a quadratic residue",
            "seed_filter": "distinct tag values make the four x-orbit sets disjoint without overlap enumeration",
            "bases": leaves,
        },
        "decomposition_network": {
            "predicate": "S5(x_1,x_2,x_3,x_4,x_Q)=0 with all four leaves rational and sign closed",
            "leaf_variables": arity,
            "index_bits_per_leaf": index_bits,
            "field_bits_per_abscissa": field_bits,
            "abscissa_map": "x_i = particular_i XOR XOR_j(index_i[j] * xor_basis_i[j])",
            "target_x_is_fixed_tensor_parameter": True,
            "factor_vertices": {
                "membership": arity,
                "S5": 1,
                "equality": arity*index_bits,
            },
            "vertex_count": arity+1+arity*index_bits,
            "edge_count": edge_count,
            "maximum_degree": max_degree,
            "OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9": degree_limit,
            "degree_condition_holds": max_degree <= degree_limit,
            "ring_precision_bits_P0": precision,
            "ring_ell": 1,
            "P0_less_than_edge_count": precision < edge_count,
            "max_assignments": f"2^{arity*index_bits}; count modulo 2^{precision} is exact",
            "tensor_entries": {
                "membership": "affine 256-bit x reconstruction, two-bit GF(2^256) tag, x<p, and exact Euler-criterion quadratic-residue test",
                "S5": "exact fixed-arity resultant recursion over F_p; polynomial-time entry evaluation",
                "equality": "Boolean equality tensor on each free index bit",
            },
            "witness_extraction": {
                "method": "prefix self-reduction on the four syndrome-coset indices; then test all 16 leaf sign choices",
                "contraction_queries": witness_contractions,
            },
        },
        "P256_work_gate_leading_exponents": {
            "log2_r": log_r,
            "log2_B_effective": log_expected_base,
            "log2_coverage_mu": 4*log_expected_base-log_r,
            "log2_relation_attempts_suppressed_constants": relation_log,
            "log2_sparse_linear_algebra_suppressed_constants": linear_algebra_log,
            "log2_max_oracle_D_for_pollard_rho_comparison": oracle_budget_log,
            "log2_max_single_contraction_if_all_prefix_queries_have_same_cost":
                oracle_budget_log-math.log2(witness_contractions),
            "note": "leading exponents suppress frozen-seed constants, preprocessing, and operation-type costs",
        },
        "not_yet_provided": [
            f"execution of the exact count contraction on this {edge_count}-edge network",
            "a measured end-to-end oracle cost below the P-256 work gate",
            "a full P-256 discrete-log recovery",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=256)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_binary_s5_oracle.json"))
    args = parser.parse_args()
    report = build_spec(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    network = report["decomposition_network"]
    print(json.dumps({key: network[key] for key in (
        "index_bits_per_leaf", "edge_count", "maximum_degree",
        "OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9",
        "ring_precision_bits_P0")}, indent=2))
    print(json.dumps(report["P256_work_gate_leading_exponents"], indent=2))


if __name__ == "__main__":
    main()
