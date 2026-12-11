#!/usr/bin/env python3
"""Audit one filtered algebraic batch for many shifted m=16 targets.

The system ranges over Q + [j]G for every 20-bit tag j, and imposes eight
random affine fifth-power-subgroup filters on the normalized RR section and
target coordinates. The report gives expected counts and a work gate only;
the combined root solver and relation rank are open.
"""

import json
import math
from pathlib import Path

from audit_p256_riemann_roch_gate import P, R
from audit_p256_rr_m8_subgroup_frontier import (
    binary_power_multiplications,
    log2_subtract,
    log2_sum,
)


ROOT = Path(__file__).resolve().parents[1]
FRONTIER_PATH = ROOT / "data/p256_rr_m8_to16_frontier.json"
OUTPUT_PATH = ROOT / "data/p256_rr_m16_batched_target_gate.json"
TARGET_LOG2_WORK = 85.0
SCHOOLBOOK_FIELD_BIT_CHARGE_LOG2 = 16.0
TAG_BITS = 20
HASH_INDEX = 5
HASH_TESTS = 8


def build_report():
    frontier = json.loads(FRONTIER_PATH.read_text())
    candidate = next(
        row for row in frontier["candidates"] if row["summands"] == 16
    )
    m = candidate["summands"]
    subgroup = candidate["subgroup"]
    relation = candidate["relation_model"]
    work = candidate["work_gate"]
    order = subgroup["order"]
    log2_base = subgroup["factor_base_log2"]
    field_p_minus_1 = P - 1
    if field_p_minus_1 % HASH_INDEX:
        raise ArithmeticError("the requested hash index does not divide p-1")

    # H = {z in F_p^* : z^((p-1)/5)=1}; its exact density is 1/5.
    hash_exponent = field_p_minus_1 // HASH_INDEX
    exponent_multiplications = binary_power_multiplications(hash_exponent)
    log2_acceptance_probability = HASH_TESTS * (
        math.log2(field_p_minus_1)
        - math.log2(HASH_INDEX)
        - math.log2(P)
    )
    log2_roots_per_target = relation[
        "expected_factor_base_only_decompositions_log2"
    ]
    log2_unfiltered_batch_roots = TAG_BITS + log2_roots_per_target
    log2_selected_roots_per_target = (
        log2_roots_per_target + log2_acceptance_probability
    )
    selected_roots_per_target = 2.0 ** log2_selected_roots_per_target
    log2_tag_count = float(TAG_BITS)
    log2_expected_rows = log2_tag_count + log2_selected_roots_per_target
    expected_rows = 2.0 ** log2_expected_rows
    relative_row_sd_bound = 2.0 ** (-0.5 * log2_expected_rows)
    one_percent_tail_bound = min(
        1.0, 1.0 / (0.01**2 * expected_rows)
    )
    expected_empty_tags = math.exp(-selected_roots_per_target) * 2**TAG_BITS

    log2_columns = log2_sum(log2_base, 0.0)  # B+1 columns
    log2_rows_per_column = log2_expected_rows - log2_base
    rows_per_column = 2.0 ** log2_rows_per_column
    log2_isolated_expectation = (
        math.log(2.0) * log2_base - m * rows_per_column
    ) / math.log(2.0)
    expected_isolated = (
        0.0 if log2_isolated_expectation < -1074
        else 2.0 ** log2_isolated_expectation
    )
    no_isolated_probability = math.exp(-expected_isolated)

    # Relation rows have m factor-base entries and one target-log entry.
    log2_nnz = log2_expected_rows + math.log2(m + 1)
    log2_la_products = log2_columns + log2_nnz + math.log2(6.0)
    log2_la_scalar = 2.0 * log2_columns
    log2_la = log2_sum(log2_la_products, log2_la_scalar)
    prep_explicit = work["preprocessing"][
        "explicit_direct_radix_plus_quadratic_gcd_log2_proxy"
    ]
    baseline_explicit = log2_sum(prep_explicit, log2_la)
    field_cap = log2_subtract(TARGET_LOG2_WORK, baseline_explicit)
    bit_field_budget = TARGET_LOG2_WORK - SCHOOLBOOK_FIELD_BIT_CHARGE_LOG2
    bit_cap = log2_subtract(bit_field_budget, baseline_explicit)

    # Each support is serialized as m 32-byte x coordinates; this is an
    # output estimate, not the packed coefficient-matrix size.
    log2_support_output_bytes = log2_expected_rows + math.log2(m * 32)
    log2_matrix_bytes = log2_expected_rows + math.log2(
        m * (math.ceil(log2_base) + 1) / 8
    )

    return {
        "status": "conditional_m16_batched_target_gate_solver_and_rank_open",
        "curve": "NIST P-256 / secp256r1",
        "summands": m,
        "subgroup_order": order,
        "subgroup_order_factorization": subgroup["prime_factorization"],
        "factor_base_log2": log2_base,
        "riemann_roch_section_unknowns": m - 1,
        "tag_domain": {
            "tag_bits": TAG_BITS,
            "tag_count": 1 << TAG_BITS,
            "tags": "j=0,...,2^20-1",
            "target": "T_j = Q + [j]G",
            "target_circuit": (
                "20-bit double-and-add circuit using precomputed [2^i]G; "
                "requires canonical intermediate representations (or affine "
                "coordinates), plus exact handling of identity and exceptional cases"
            ),
            "relation_rhs": "j mod R",
        },
        "filtered_rr_system": {
            "fixed_target_rr_variables": m - 1,
            "target_point_variables": 2,
            "target_tag_boolean_variables": TAG_BITS,
            "support_polynomial_degree": m,
            "subgroup_condition": "u | X^d-1",
            "section_chart": {
                "line_bundle": "L(15O+T), with T=(r,s)",
                "basis": (
                    "1,X,...,X^7,Y,XY,...,X^6Y,h_T=(Y+s)/(X-r)"
                ),
                "normalized_section": (
                    "phi=A(X)+C(X)Y+c_h*h_T, deg(A)<=7, deg(C)<=6, "
                    "coefficient of X^6Y fixed to 1"
                ),
                "cleared_denominator": (
                    "U=(X-r)A+c_h*s; V=(X-r)C+c_h; "
                    "u=(-1)^(m+1)*(U^2-(X^3-3X+b)*V^2)/(X-r)"
                ),
                "chart_exceptions": (
                "The target circuit must handle T=O and x(T) in H, and "
                "the cleared-denominator chart must handle/saturate its "
                "exceptional branches. Projective auxiliary points must be "
                "canonicalized to avoid duplicate algebraic roots. These public "
                "tags can be enumerated and routed separately for each concrete "
                "ECDLP instance."
                ),
            },
            "subgroup_power_chain_multiplications": subgroup[
                "subgroup_power_chain"
            ]["quotient_ring_multiplications"],
            "normalization": candidate["normalized_basis_element"],
            "hash_key": "(15 normalized section coefficients, x(T_j), y(T_j))",
            "hash_family": (
                "Eight independent random affine forms L_i over F_p; retain a "
                "root iff L_i^((p-1)/5)=1 for every i. Each test selects the "
                "index-5 subgroup of fifth powers in F_p^*. Encode these as "
                "constraints in the joint solve; enumerating unfiltered roots "
                "first is infeasible at the modeled root count."
            ),
            "hash_index": HASH_INDEX,
            "hash_tests": HASH_TESTS,
            "hash_exponent": hash_exponent,
            "binary_multiplications_per_hash_test": exponent_multiplications,
            "hash_exponentiation_multiplications_total":
                HASH_TESTS * exponent_multiplications,
            "affine_hash_pairwise_independence": (
                "For distinct keys, one uniformly random affine form has "
                "independent uniform outputs; independent forms give pairwise "
                "independent root-acceptance indicators."
            ),
        },
        "relation_model": {
            "unfiltered_roots_per_target_log2": log2_roots_per_target,
            "unfiltered_total_roots_across_tags_log2":
                log2_unfiltered_batch_roots,
            "hash_acceptance_probability_log2":
                log2_acceptance_probability,
            "expected_filtered_roots_per_target_log2":
                log2_selected_roots_per_target,
            "expected_filtered_roots_per_target": selected_roots_per_target,
            "expected_empty_target_tags_poisson": expected_empty_tags,
            "empty_tag_estimate_caveat": (
                "Poisson approximation only; pairwise-independent hash "
                "filters determine the exact expected total row count but do "
                "not determine the exact empty-tag probability."
            ),
            "expected_total_rows_log2": log2_expected_rows,
            "expected_total_rows": expected_rows,
            "conditional_hash_row_relative_sd_upper_bound":
                relative_row_sd_bound,
            "conditional_hash_row_probability_over_1pct_from_mean_upper_bound_chebyshev":
                one_percent_tail_bound,
            "expected_rows_per_factor_base_column": rows_per_column,
            "expected_isolated_columns_random_support_model":
                expected_isolated,
            "modeled_probability_of_no_isolated_columns":
                no_isolated_probability,
            "relation_equation": (
                "sum(sign_i*log(P_i)) - log(Q) = j mod R for a root with tag j"
            ),
            "rank_caveat": (
                "Hashing and no-isolate estimates do not prove full column rank "
                "or that the filtered supports are independent."
            ),
        },
        "work_gate": {
            "wiedemann_model": (
                "3N applications of A^T D A, each using sparse A and A^T passes, "
                "plus O(N^2) scalar arithmetic; conditional on full column rank"
            ),
            "sparse_wiedemann_log2_proxy": log2_la,
            "sparse_wiedemann_products_log2_proxy": log2_la_products,
            "sparse_wiedemann_scalar_overhead_log2_proxy": log2_la_scalar,
            "explicit_preprocessing_log2_proxy": prep_explicit,
            "explicit_output_only_floor_log2": log2_sum(
                baseline_explicit, log2_expected_rows
            ),
            "single_batched_root_solver_cap_log2_under_85_field_ops":
                field_cap,
            "single_batched_root_solver_cap_log2_field_ops_with_2pow16_bit_charge":
                bit_cap,
            "packed_relation_matrix_bytes_log2_proxy": log2_matrix_bytes,
            "full_support_output_bytes_log2_proxy": log2_support_output_bytes,
            "scope": (
                "Field-operation proxies; solver operation count, target-circuit "
                "encoding, hash-circuit integration, memory traffic, and full "
                "rank remain unmeasured. The solver cap applies to the complete "
                "tagged and hash-constrained system."
            ),
        },
        "limitations": [
            "The expected decomposition count uses the rho=1/2 random-support model.",
            "Conditional on a fixed finite set of distinct solution keys, the expected filtered count is exact over the random affine maps, and the pairwise-independent indicators give variance at most the mean; the finite P-256 root count itself is unmeasured.",
            "The RR system with a variable target and 20-bit scalar circuit has not been constructed as an executable root solver. Any projective circuit variables must be canonicalized or they create large duplicate root families.",
            "The 8 hash predicates require roughly 2,912 field multiplications in their addition-chain circuits; their integration into a multivariate solver and its added complexity are unmeasured. The unfiltered batch has about 2^41.15 roots under the model and cannot be enumerated first.",
            "No full-rank matrix or recovered P-256 logarithm has been produced.",
        ],
    }


def main():
    report = build_report()
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "status": report["status"],
        "expected_rows_log2": report["relation_model"][
            "expected_total_rows_log2"
        ],
        "rows_per_column": report["relation_model"][
            "expected_rows_per_factor_base_column"
        ],
        "empty_tag_estimate": report["relation_model"][
            "expected_empty_target_tags_poisson"
        ],
        "linear_algebra_log2": report["work_gate"][
            "sparse_wiedemann_log2_proxy"
        ],
        "explicit_floor_log2": report["work_gate"][
            "explicit_output_only_floor_log2"
        ],
        "solver_cap_field_ops_log2": report["work_gate"][
            "single_batched_root_solver_cap_log2_under_85_field_ops"
        ],
        "solver_cap_with_2pow16_field_cost_log2": report["work_gate"][
            "single_batched_root_solver_cap_log2_field_ops_with_2pow16_bit_charge"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
