#!/usr/bin/env python3
"""Build a P-256 Boolean-tensor oracle template from binary x-orbit hashes.

This generates a shared 8-wise-independent four-class tag hash, independent
full-rank syndrome seeds, and the tensor topology. The bases are disjoint by
construction. It does not enumerate the 2^53 syndrome-coset candidates or run
a contraction.
The resulting JSON is a concrete conditional-oracle input specification, not
a claim that its finite contraction budget is currently met.
"""

import argparse
import json
import math
from pathlib import Path
import random

if __package__:
    from .binary_hashed_s3_oracle import random_partitioned_binary_bases
    from .relation_oracle import Curve
else:
    from binary_hashed_s3_oracle import random_partitioned_binary_bases
    from relation_oracle import Curve


P = int("FFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF", 16)
A = P-3
B = int("5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B", 16)
R = int("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551", 16)
GX = int("6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296", 16)
GY = int("4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5", 16)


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
    n = P.bit_length()
    m = 4
    base_size = integer_nth_root(R, 5)
    rng = random.Random(seed)
    tag_hash, hashes = random_partitioned_binary_bases(
        curve, base_size, rng, arity=m, tag_bits=2)
    k = hashes[0].k
    if any(base.k != k or base.syndrome.rank != base.syndrome.k
           for base in hashes):
        raise AssertionError("hash syndromes do not share a full-rank dimension")
    tag_hash.validate()
    # Each valid x-coordinate represents two group elements. The two-bit tag
    # and residual syndrome jointly select with probability 2^-k, so the
    # expected full-point base size is (r-1)/2^k. Use that effective size in
    # every work estimate; integer k rounds the requested r^(1/5) size by a
    # constant factor.
    expected_base_size = (R-1)/(1 << k)

    field_words = m+2  # four leaves and two internal S3 abscissae
    field_bits = field_words*n
    edges = 2*field_bits  # each bit wire is subdivided by an equality tensor
    max_degree = 3*n
    degree_limit = math.ceil(edges**0.9)
    precision = 6*n+1  # > log2(p^6), so the exact count cannot wrap
    witness_contractions = m*n+1  # one count plus m*n prefix decisions
    log_r, log_base = math.log2(R), math.log2(base_size)
    log_expected_base = math.log2(expected_base_size)
    query_log = log_r-3*log_expected_base
    oracle_budget_log = 0.5*log_r-query_log

    return {
        "status": "conditional_template_only",
        "curve": {
            "name": "NIST P-256 / secp256r1",
            "p_hex": f"{P:064x}", "a_hex": f"{A:064x}",
            "b_hex": f"{B:064x}", "r_hex": f"{R:064x}",
            "generator_x_hex": f"{GX:064x}", "generator_y_hex": f"{GY:064x}",
            "target": "public nonidentity Q is supplied per query; root tensor is specialized to x(Q)",
        },
        "factor_bases": {
            "selection": "F_i contains both signs of rational x-orbits with shared tag(x)=i and independent syndrome M_i*x+c_i=0",
            "expected_full_point_size": f"(r-1)/2^{k}",
            "expected_size_log2": log_expected_base,
            "requested_size_log2": log_base,
            "tag_hash": {
                "field": "GF(2^256) represented modulo the irreducible binary polynomial",
                "modulus_hex": f"{tag_hash.modulus:065x}",
                "degree": tag_hash.degree,
                "output_bits": tag_hash.output_bits,
                "coefficients_hex": [f"{value:064x}" for value in tag_hash.coefficients],
                "independence": "8-wise uniform labels on distinct x-values by Vandermonde interpolation",
            },
            "candidate_affine_subspace_dimension": n-(k-tag_hash.output_bits),
            "candidate_enumeration_per_base": 1 << (n-k+tag_hash.output_bits),
            "enumeration_cost": "O(B poly(256)); enumerate the syndrome coset, filter tag, x<p and quadratic residues",
            "seed_filter": "the four distinct tag labels make orbit sets disjoint by construction; no overlap enumeration or rejection",
            "expected_overlap_log2_upper_scale": None,
            "hashes": [
                {"n": base.n, "partition": base.partition,
                 "syndrome_k": base.syndrome.k,
                 "offset_hex": f"{base.syndrome.offset:0{(base.syndrome.k+3)//4}x}",
                 "rows_hex": [f"{row:0{(base.n+3)//4}x}"
                              for row in base.syndrome.rows]}
                for base in hashes
            ],
        },
        "decomposition_network": {
            "arity": m,
            "leaf_variables": m,
            "middle_variables": 2,
            "field_bits_per_variable": n,
            "target_x_is_fixed_tensor_parameter": True,
            "factor_vertices": {
                "binary_hash": 4,
                "bottom_S3": 2,
                "target_S3": 1,
                "equality": field_bits,
            },
            "vertex_count": 7+field_bits,
            "edge_count": edges,
            "maximum_degree": max_degree,
            "OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9": degree_limit,
            "degree_condition_holds": max_degree <= degree_limit,
            "ring_precision_bits_P0": precision,
            "ring_ell": 1,
            "P0_less_than_edge_count": precision <= edges,
            "max_assignments": "p^6 < 2^1536; count modulo 2^1537 is exact",
            "tensor_entries": {
                "hash": "degree-7 GF(2^256) tag plus 203 syndrome parity checks; O(n^2+k*n) bit operations per local entry",
                "S3": "finite-field S3 zero test on three canonical 256-bit values; polynomial-time entry evaluation",
                "equality": "Boolean equality tensor",
            },
            "witness_extraction": {
                "method": "self-reduction on the four leaf x-coordinates; then test all 16 sign choices",
                "contraction_queries": witness_contractions,
            },
        },
        "P256_work_gate_leading_exponents": {
            "log2_r": log_r,
            "log2_B_effective": log_expected_base,
            "log2_coverage_mu": 4*log_expected_base-log_r,
            "log2_relation_attempts_suppressed_constants": query_log,
            "log2_sparse_linear_algebra_suppressed_constants": 2*log_expected_base,
            "log2_max_oracle_D_for_pollard_rho_comparison": oracle_budget_log,
            "log2_max_single_contraction_if_all_prefix_queries_have_same_cost":
                oracle_budget_log-math.log2(witness_contractions),
            "note": "leading exponents suppress frozen-seed constants, preprocessing, and operation-type costs; these must also fit below 2^128",
        },
        "not_yet_provided": [
            f"execution of the Boolean tensor contraction on this {edges}-edge network",
            "a measured end-to-end oracle cost below the P-256 work gate",
            "a full P-256 discrete-log recovery",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=256)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_binary_orbit_oracle.json"))
    args = parser.parse_args()
    report = build_spec(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: report["decomposition_network"][key]
                      for key in ("edge_count", "maximum_degree",
                                  "OpenAI_Cauchy_Hermite_degree_limit_ceil_s_0_9",
                                  "ring_precision_bits_P0")}))
    print(json.dumps(report["P256_work_gate_leading_exponents"], indent=2))


if __name__ == "__main__":
    main()
