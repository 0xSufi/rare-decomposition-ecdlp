#!/usr/bin/env python3
"""Compare m=8,9,10 Riemann--Roch subgroup gates for P-256.

Orders are products of the documented small factors of p-1. Each summand
count selects the smallest order whose random-support model gives at least
99.9% probability of no isolated factor-base columns. All solver and full-rank
costs remain open.
"""

import json
import math
from collections import Counter
from pathlib import Path

from audit_p256_riemann_roch_gate import (
    B_CURVE,
    P,
    P_MINUS_1_SMALL_PRIME_FACTORS,
    R,
)
from audit_p256_rr_m8_subgroup_frontier import (
    binary_power_multiplications,
    factored_power_chain,
    log2_subtract,
    log2_sum,
)
from audit_p256_rr_subgroup_frontier import (
    find_generator,
    preprocessing_proxies,
    sample_curve_x_density,
)
from build_p256_binary_orbit_oracle import GX, GY


SUMMAND_RANGE = range(8, 11)
MAX_LOG2_ORDER = 43.5
MIN_NO_ISOLATED_PROBABILITY = 0.999
CURVE_X_DENSITY = 0.5
SAMPLE_SIZE = 100_000


def all_small_factor_orders():
    powers = Counter(P_MINUS_1_SMALL_PRIME_FACTORS)
    primes = tuple(sorted(powers))
    out = []

    def visit(index, order, factors):
        if index == len(primes):
            if math.log2(order) < MAX_LOG2_ORDER:
                out.append((order, tuple(factors)))
            return
        prime = primes[index]
        value = order
        for exponent in range(powers[prime] + 1):
            if value < 2 ** MAX_LOG2_ORDER:
                visit(index + 1, value, factors + [prime] * exponent)
            value *= prime

    visit(0, 1, [])
    out.sort(key=lambda entry: entry[0])
    return out


def basis_for_m(m):
    """List a pole-order basis for L((m-1)O+Q), then its normalization."""
    n = m - 1
    terms = []
    for i in range(n // 2 + 1):
        terms.append((2 * i, "1" if i == 0 else f"x^{i}"))
    if n >= 3:
        for i in range((n - 3) // 2 + 1):
            terms.append((2 * i + 3, "y" if i == 0 else f"x^{i}*y"))
    terms.sort(key=lambda term: term[0])
    basis = [name for _, name in terms] + ["h_Q=(y+s)/(x-r)"]
    if len(basis) != m:
        raise ArithmeticError("Riemann--Roch basis has the wrong dimension")
    normalized = max(terms, key=lambda term: term[0])[1]
    return basis, normalized


def metrics_for(m, order, factors, include_density_sample=False):
    log2_base = math.log2(order) - 1.0
    log2_roots = (
        m * log2_base
        + m
        - math.lgamma(m + 1) / math.log(2)
        - math.log2(R)
    )
    log2_rows_per_column = log2_roots - log2_base
    rows_per_column = 2.0 ** log2_rows_per_column
    expected_isolated = math.exp(
        math.log(2.0) * log2_base - m * rows_per_column
    )
    no_isolated_probability = math.exp(-expected_isolated)

    base, generator = find_generator(order, factors)
    if (P - 1) % order or math.prod(factors) != order:
        raise ArithmeticError("subgroup order/factorization check failed")
    if pow(generator, order, P) != 1 or any(
        pow(generator, order // q, P) == 1 for q in set(factors)
    ):
        raise ArithmeticError("subgroup generator has an incorrect order")
    if pow(GX, order, P) == 1:
        raise ArithmeticError("standard generator x unexpectedly lies in H")
    if (GY * GY - (GX * GX % P * GX - 3 * GX + B_CURVE)) % P:
        raise ArithmeticError("known-log point is not on P-256")

    # One exceptional known-log orbit contributes m signs/support choices with
    # m-1 ordinary factor-base x-orbits, and therefore m*R/B expected rows.
    log2_anchor_roots = (
        m
        + (m - 1) * log2_base
        - math.lgamma(m) / math.log(2)
        - math.log2(R)
    )
    log2_total_roots = log2_sum(log2_roots, log2_anchor_roots)

    # Augmented matrix has B factor-base log columns and one target-log column.
    log2_nnz = log2_sum(
        log2_roots + math.log2(m + 1),
        log2_anchor_roots + math.log2(m),
    )
    # Wiedemann solves the square normal-equation system in O(N^2) field
    # arithmetic and at most 3N black-box applications. Each application of
    # A^T D A costs one sparse A pass and one sparse A^T pass. Keep both terms
    # in the estimate instead of hiding the 3N factor in O(N*nnz(A)).
    log2_columns = log2_sum(log2_base, 0.0)  # N = B + 1
    log2_normal_operator_products = (
        log2_columns + log2_nnz + math.log2(6.0)
    )
    log2_wiedemann_scalar_overhead = 2.0 * log2_columns
    log2_sparse_la = log2_sum(
        log2_normal_operator_products,
        log2_wiedemann_scalar_overhead,
    )

    prep = preprocessing_proxies(order, factors)
    fast_baseline = log2_sum(
        prep["combined_quasilinear_log2_proxy"], log2_sparse_la
    )
    explicit_baseline = log2_sum(
        prep["explicit_direct_radix_plus_quadratic_gcd_log2_proxy"],
        log2_sparse_la,
    )
    caps = {
        "quasilinear_preprocessing_model": log2_subtract(85.0, fast_baseline),
        "explicit_radix_quadratic_gcd_model": log2_subtract(
            85.0, explicit_baseline
        ),
    }

    # An alternative to returning every root for one target is to ask for a
    # single witness for each known shift Q+jG. Choose enough rows to retain
    # the same >=99.9% no-isolated-column model, with a two-rows/column floor.
    # The known offset j becomes the RHS, removing the homogeneous scale
    # ambiguity without a special known-generator support.
    shifted_rows_per_column = max(
        2.0,
        (math.log(2.0) * log2_base + math.log(1000.0)) / m,
    )
    shifted_expected_isolated = math.exp(
        math.log(2.0) * log2_base - m * shifted_rows_per_column
    )
    shifted_no_isolated_probability = math.exp(-shifted_expected_isolated)
    log2_columns = log2_sum(log2_base, 0.0)
    log2_shifted_rows = log2_base + math.log2(shifted_rows_per_column)
    log2_shifted_nnz = log2_shifted_rows + math.log2(m + 1)
    log2_shifted_la = log2_sum(
        log2_columns + log2_shifted_nnz + math.log2(6.0),
        2.0 * log2_columns,
    )
    shifted_fast_baseline = log2_sum(
        prep["combined_quasilinear_log2_proxy"], log2_shifted_la
    )
    shifted_explicit_baseline = log2_sum(
        prep["explicit_direct_radix_plus_quadratic_gcd_log2_proxy"],
        log2_shifted_la,
    )
    log2_shifted_calls = log2_shifted_rows
    shifted_solver_cap = {
        "quasilinear_preprocessing_model": (
            log2_subtract(85.0, shifted_fast_baseline)
            - log2_shifted_calls
        ),
        "explicit_radix_quadratic_gcd_model": (
            log2_subtract(85.0, shifted_explicit_baseline)
            - log2_shifted_calls
        ),
    }
    schoolbook_field_bit_cost = 16.0  # 256x256 bit products plus reduction
    bit_budget_for_field_ops = 85.0 - schoolbook_field_bit_cost
    def bit_solver_cap(baseline_log2, call_count_log2=0.0):
        if baseline_log2 >= bit_budget_for_field_ops:
            return None
        return log2_subtract(
            bit_budget_for_field_ops, baseline_log2
        ) - call_count_log2

    all_roots_bit_solver_cap = {
        "explicit_radix_quadratic_gcd_model": bit_solver_cap(
            explicit_baseline
        ),
    }
    shifted_bit_solver_cap = {
        "explicit_radix_quadratic_gcd_model": bit_solver_cap(
            shifted_explicit_baseline, log2_shifted_calls
        ),
    }
    basis, normalized = basis_for_m(m)
    chain = factored_power_chain(factors)

    return {
        "summands": m,
        "riemann_roch_unknown_count": m - 1,
        "riemann_roch_equation_count": m,
        "line_bundle_basis": basis,
        "normalized_basis_element": normalized,
        "monic_support_polynomial": {
            "norm": "N=U^2-(X^3-3X+b)V^2",
            "formula": "u=(-1)^(m+1)*N/(X-r)",
            "degree": m,
        },
        "subgroup": {
            "order": order,
            "order_hex": hex(order),
            "prime_factorization": {
                str(q): factors.count(q) for q in sorted(set(factors))
            },
            "divides_p_minus_1": True,
            "generator_search_base": base,
            "exact_order_generator_hex": hex(generator),
            "subgroup_power_chain": chain,
            "known_P_x_outside_H": True,
            "curve_x_density_assumption": CURVE_X_DENSITY,
            "factor_base_log2": log2_base,
            "density_sample": sample_curve_x_density(
                generator, order, SAMPLE_SIZE
            ) if include_density_sample else None,
        },
        "relation_model": {
            "expected_factor_base_only_decompositions_log2": log2_roots,
            "expected_total_decompositions_with_known_P_anchor_log2":
                log2_total_roots,
            "expected_known_P_anchor_decompositions":
                2.0 ** log2_anchor_roots,
            "expected_rows_per_factor_base_column": rows_per_column,
            "expected_isolated_factor_base_columns": expected_isolated,
            "modeled_probability_of_no_isolated_columns":
                no_isolated_probability,
            "isolation_model": "B*exp(-mR/B), with R factor-base-only target supports",
            "known_log_anchor": {
                "point": "standard P-256 generator P, log_P(P)=1",
                "selector": "u | (X^d-1)*(X-x_P)",
                "expected_count": 2.0 ** log2_anchor_roots,
                "poisson_probability_of_no_anchor": math.exp(
                    -(2.0 ** log2_anchor_roots)
                ),
            },
            "rank_caveat": (
                "The no-isolated-column estimate is heuristic and does not "
                "prove the augmented B+1 column matrix has full rank."
            ),
        },
        "work_gate": {
            "sparse_wiedemann_normal_equation_proxy_log2": log2_sparse_la,
            "sparse_wiedemann_model": (
                "3N black-box applications of A^T D A, each using one sparse A "
                "and one sparse A^T pass, plus O(N^2) Wiedemann scalar work; "
                "conditional on full column rank and a random diagonal D"
            ),
            "sparse_wiedemann_normal_operator_products_log2_proxy":
                log2_normal_operator_products,
            "sparse_wiedemann_scalar_overhead_log2_proxy":
                log2_wiedemann_scalar_overhead,
            "random_diagonal_rank_failure_bound": {
                "bound": "N/R by Schwartz-Zippel, conditional on A having full column rank",
                "field_order": R,
                "field_order_bits": math.log2(R),
                "unknown_columns_log2_approximation": log2_columns,
                "probability_log2_approximation":
                    log2_columns - math.log2(R),
                "justification": (
                    "Cauchy-Binet writes det(A^T D A) as a nonzero degree-N "
                    "polynomial in independent diagonal entries of D when A "
                    "has full column rank."
                ),
            },
            "preprocessing": prep,
            "output_only_total_work_floor_log2": {
                "quasilinear_preprocessing_model": log2_sum(
                    fast_baseline, log2_total_roots
                ),
                "explicit_radix_quadratic_gcd_model": log2_sum(
                    explicit_baseline, log2_total_roots
                ),
            },
            "max_one_target_all_roots_solver_cost_log2_under_85": caps,
            "schoolbook_bit_cost_sensitivity": {
                "assumed_bit_operations_per_field_operation_log2":
                    schoolbook_field_bit_cost,
                "model": (
                    "Grade-school 256x256-bit multiplication plus modular "
                    "reduction; a sensitivity bound, not a machine benchmark."
                ),
                "all_roots_solver_field_operation_cap_log2":
                    all_roots_bit_solver_cap,
                "shifted_one_witness_solver_field_operation_cap_per_call_log2":
                    shifted_bit_solver_cap,
                "all_roots_total_work_floor_bit_log2": {
                    "quasilinear_preprocessing_model": (
                        log2_sum(fast_baseline, log2_total_roots)
                        + schoolbook_field_bit_cost
                    ),
                    "explicit_radix_quadratic_gcd_model": (
                        log2_sum(explicit_baseline, log2_total_roots)
                        + schoolbook_field_bit_cost
                    ),
                },
                "shifted_total_work_floor_bit_log2": {
                    "quasilinear_preprocessing_model": (
                        log2_sum(shifted_fast_baseline, log2_shifted_rows)
                        + schoolbook_field_bit_cost
                    ),
                    "explicit_radix_quadratic_gcd_model": (
                        log2_sum(shifted_explicit_baseline, log2_shifted_rows)
                        + schoolbook_field_bit_cost
                    ),
                },
            },
            "shifted_target_one_witness_gate": {
                "relation": (
                    "Query one decomposition of Q+jG for distinct known j; "
                    "each row is sum(sign_i*log(P_i))-log(Q)=j over F_R."
                ),
                "known_log_generator": "standard P-256 generator G, log_G(G)=1",
                "rows_per_factor_base_column": shifted_rows_per_column,
                "expected_isolated_factor_base_columns": shifted_expected_isolated,
                "modeled_probability_of_no_isolated_columns":
                    shifted_no_isolated_probability,
                "target_queries_log2": log2_shifted_calls,
                "sparse_wiedemann_log2_proxy": log2_shifted_la,
                "output_only_total_work_floor_log2": {
                    "quasilinear_preprocessing_model": log2_sum(
                        shifted_fast_baseline, log2_shifted_rows
                    ),
                    "explicit_radix_quadratic_gcd_model": log2_sum(
                        shifted_explicit_baseline, log2_shifted_rows
                    ),
                },
                "max_one_witness_solver_cost_per_call_log2_under_85":
                    shifted_solver_cap,
                "rank_caveat": (
                    "The no-isolated-column model does not prove full column "
                    "rank; distinct target tags only remove the scale ambiguity."
                ),
                "scope": (
                    "Heuristic target coverage and random support rows. Each "
                    "target shift needs a separate witness-producing solve; "
                    "its cost and the resulting matrix rank are unknown."
                ),
            },
            "packed_sparse_relation_matrix_bytes_log2": log2_sum(
                log2_roots + math.log2(
                    m * (math.ceil(log2_base) + 1) / 8
                ),
                log2_anchor_roots + math.log2(
                    (m - 1) * (math.ceil(log2_base) + 1) / 8
                ),
            ),
            "full_unordered_support_output_bytes_log2": log2_total_roots
                + math.log2(m * 32),
            "scope": (
                "Field-operation proxies; uses 3N scalar Wiedemann applications "
                "and O(N^2) sequence arithmetic, but excludes finite-field bit "
                "costs, memory traffic, block factors, and the unknown all-roots solver."
            ),
        },
    }


def build_report():
    products = all_small_factor_orders()
    output = []
    for m in SUMMAND_RANGE:
        eligible = []
        for order, factors in products:
            log2_base = math.log2(order) - 1.0
            log2_roots = (
                m * log2_base + m
                - math.lgamma(m + 1) / math.log(2) - math.log2(R)
            )
            ratio = 2.0 ** (log2_roots - log2_base)
            expected_isolated = math.exp(
                math.log(2.0) * log2_base - m * ratio
            )
            if math.exp(-expected_isolated) >= MIN_NO_ISOLATED_PROBABILITY:
                eligible.append((order, factors))
        if not eligible:
            raise ArithmeticError(f"no m={m} subgroup met the isolation threshold")
        order, factors = eligible[0]
        output.append(metrics_for(
            m, order, factors, include_density_sample=True
        ))

    return {
        "status": "conditional_m8_m10_frontier_all_roots_solver_open",
        "curve": "NIST P-256 / secp256r1",
        "search_scope": {
            "summand_counts": list(SUMMAND_RANGE),
            "small_prime_factors_used": list(P_MINUS_1_SMALL_PRIME_FACTORS),
            "strict_upper_bound_log2_subgroup_order": MAX_LOG2_ORDER,
            "selection": (
                "For each m, select the smallest listed-factor product with "
                "modeled probability >=99.9% of no isolated factor-base column."
            ),
            "scope_caveat": (
                "The subgroup search is limited to products of the listed "
                "small factors, and the relation/rank model is heuristic."
            ),
        },
        "candidates": output,
        "shared_parameterization": {
            "divisor_class": "D ~ (m-1)*O + Q; its m zeros sum to Q",
            "norm": "Clear x-r in the section, take N=U^2-(X^3-3X+b)V^2, then u=(-1)^(m+1)*N/(X-r) is monic degree m",
            "membership_condition": "u | (X^d-1)*(X-x_P), adding one known-log support orbit",
            "system": "m remainder equations in m-1 normalized section coefficients",
            "known_log_anchor": "The standard generator has log 1; the selected x_P is outside each H and its sign is recovered from the section.",
        },
        "claim_limit": (
            "The frontier shows lower conditional relation-output and sparse "
            "linear-algebra work as m rises from 8 to 10, while the section "
            "solver gains variables and its actual cost is unknown. No candidate "
            "is a demonstrated sub-85-bit ECDLP method."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_rr_m8_to10_frontier.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "candidates": [{
            "m": item["summands"],
            "order": item["subgroup"]["order"],
            "factor_base_log2": item["subgroup"]["factor_base_log2"],
            "decompositions_log2": item["relation_model"][
                "expected_factor_base_only_decompositions_log2"
            ],
            "rows_per_column": item["relation_model"][
                "expected_rows_per_factor_base_column"
            ],
            "sparse_la_log2": item["work_gate"][
                "sparse_wiedemann_normal_equation_proxy_log2"
            ],
            "unknowns": item["riemann_roch_unknown_count"],
            "solver_cap_log2": item["work_gate"][
                "max_one_target_all_roots_solver_cost_log2_under_85"
            ],
        } for item in report["candidates"]],
        "status": report["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
