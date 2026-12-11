#!/usr/bin/env python3
"""Search small-factor P-256 multiplicative subgroups for the m=8 RR gate.

The search enumerates divisors assembled from the documented small factors of
p-1, keeps orders whose density-half model gives at least two target-tagged
rows per factor-base column in expectation, and reports the smallest such
order. Solver cost and matrix rank remain unmeasured.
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
    TARGET_BITS,
)
from audit_p256_rr_m8_gate import (
    ROWS_PER_COLUMN,
    SUMMANDS,
    log2_subtract,
    log2_sum,
    toy_spot_check,
)
from audit_p256_rr_subgroup_frontier import (
    find_generator,
    preprocessing_proxies,
    sample_curve_x_density,
)
from build_p256_binary_orbit_oracle import GX, GY


MAX_LOG2_ORDER = 43.5
DENSITY = 0.5
SAMPLE_SIZE = 100_000
MIN_NO_ISOLATED_COLUMN_PROBABILITY = 0.999


def binary_power_multiplications(exponent):
    if exponent < 1:
        raise ValueError("exponent must be positive")
    return exponent.bit_length() + exponent.bit_count() - 2


def factored_power_chain(factors):
    """Minimize binary-power stages over partitions of the prime factors."""
    factors = tuple(factors)
    n = len(factors)

    def product_for(mask):
        return math.prod(factors[i] for i in range(n) if mask & (1 << i))

    memo = {0: (0, ())}

    def solve(mask):
        if mask in memo:
            return memo[mask]
        first = mask & -mask
        subset = mask
        best = None
        while subset:
            if subset & first:
                stage_exponent = product_for(subset)
                remainder_cost, remainder_stages = solve(mask ^ subset)
                cost = binary_power_multiplications(stage_exponent)
                candidate = (
                    cost + remainder_cost,
                    (stage_exponent,) + remainder_stages,
                )
                if best is None or candidate[0] < best[0]:
                    best = candidate
            subset = (subset - 1) & mask
        memo[mask] = best
        return best

    cost, stages = solve((1 << n) - 1)
    if math.prod(stages) != math.prod(factors):
        raise ArithmeticError("factored power chain does not reach subgroup order")
    return {
        "quotient_ring_multiplications": cost,
        "stage_exponents": list(stages),
        "stage_binary_multiplications": [
            binary_power_multiplications(exponent) for exponent in stages
        ],
        "method": (
            "successive binary exponentiation by grouped prime-factor products; "
            "an explicit upper bound, not a minimal addition-chain proof"
        ),
    }


def enumerate_orders():
    """Enumerate products from the known small-prime factor list."""
    prime_multiplicities = Counter(P_MINUS_1_SMALL_PRIME_FACTORS)
    primes = tuple(sorted(prime_multiplicities))
    orders = []

    def visit(index, order, factors):
        if index == len(primes):
            log2_order = math.log2(order)
            if log2_order >= MAX_LOG2_ORDER:
                return
            log2_base = log2_order + math.log2(DENSITY)
            # B is the expected number of valid x-orbits: rho*d/2.
            log2_roots = (
                SUMMANDS * log2_base
                + SUMMANDS
                - math.lgamma(SUMMANDS + 1) / math.log(2)
                - math.log2(R)
            )
            log2_rows_per_column = log2_roots - log2_base
            if log2_rows_per_column >= math.log2(ROWS_PER_COLUMN):
                orders.append((order, tuple(factors), log2_base,
                               log2_roots, log2_rows_per_column))
            return

        prime = primes[index]
        multiplicity = prime_multiplicities[prime]
        value = order
        for exponent in range(multiplicity + 1):
            if value < 2 ** MAX_LOG2_ORDER:
                visit(index + 1, value, factors + [prime] * exponent)
            value *= prime

    visit(0, 1, [])
    orders.sort(key=lambda row: row[0])
    return orders


def candidate_report(order, factors, log2_base, log2_roots,
                     log2_rows_per_column, include_density_sample=False):
    base, generator = find_generator(order, factors)
    if (P - 1) % order or math.prod(factors) != order:
        raise ArithmeticError("subgroup order/factorization check failed")
    if pow(generator, order, P) != 1 or any(
        pow(generator, order // q, P) == 1 for q in set(factors)
    ):
        raise ArithmeticError("subgroup generator does not have exact order")

    prep = preprocessing_proxies(order, factors)
    chain = factored_power_chain(factors)
    log2_factor_base_roots = log2_roots
    gx_in_subgroup = pow(GX, order, P) == 1
    if gx_in_subgroup:
        raise ArithmeticError(
            "selected known-log generator x is already in the subgroup; "
            "the exceptional-orbit count needs the in-base case"
        )
    if (GY * GY - (GX * GX % P * GX - 3 * GX + B_CURVE)) % P:
        raise ArithmeticError("the known-log generator is not on P-256")

    # Add the standard generator's known x-orbit as one exceptional selector
    # root. Its two signs have known logarithms +/-1. For a support containing
    # this orbit, the other seven x-orbits come from the random factor base.
    log2_anchor_roots = (
        SUMMANDS
        + (SUMMANDS - 1) * log2_base
        - math.lgamma(SUMMANDS) / math.log(2)
        - math.log2(R)
    )
    log2_total_roots = log2_sum(log2_factor_base_roots, log2_anchor_roots)
    log2_rows_per_column = log2_factor_base_roots - log2_base

    # For the augmented logarithm system, ordinary rows have eight factor-base
    # entries plus the target-log column; anchor rows have seven plus target.
    log2_nnz = log2_sum(
        log2_factor_base_roots + math.log2(SUMMANDS + 1),
        log2_anchor_roots + math.log2(SUMMANDS),
    )
    # Solve the tall relation system through randomized normal equations
    # A^T D A x = A^T D b, applying the Gram operator as A then A^T. This
    # avoids materializing the denser Gram matrix, but assumes A has full
    # column rank.
    # Scalar Wiedemann uses at most 3N black-box applications and O(N^2)
    # field arithmetic for a nonsingular square system. Each application of
    # A^T D A performs one sparse pass over A and one over A^T.
    log2_columns = log2_sum(log2_base, 0.0)  # N = B + 1
    log2_normal_operator_products = (
        log2_columns + log2_nnz + math.log2(6.0)
    )
    log2_wiedemann_scalar_overhead = 2.0 * log2_columns
    log2_la_sparse = log2_sum(
        log2_normal_operator_products,
        log2_wiedemann_scalar_overhead,
    )
    expected_isolated = math.exp(
        math.log(2.0) * log2_base
        - SUMMANDS * 2.0 ** log2_rows_per_column
    )
    no_isolated_probability = math.exp(-expected_isolated)
    log2_la_dense_proxy = 2.0 * log2_base
    log2_non_solver_fast = log2_sum(
        prep["combined_quasilinear_log2_proxy"], log2_la_sparse
    )
    log2_non_solver_explicit = log2_sum(
        prep["explicit_direct_radix_plus_quadratic_gcd_log2_proxy"],
        log2_la_sparse,
    )
    log2_solver_cap_fast = log2_subtract(TARGET_BITS, log2_non_solver_fast)
    log2_solver_cap_explicit = log2_subtract(
        TARGET_BITS, log2_non_solver_explicit
    )

    result = {
        "order": order,
        "order_hex": hex(order),
        "prime_factorization": {
            str(q): factors.count(q) for q in sorted(set(factors))
        },
        "divides_p_minus_1": True,
        "generator_search_base": base,
        "exact_order_generator_hex": hex(generator),
        "exact_order_verified": True,
        "subgroup_power_chain": chain,
        "factor_base_model": {
            "curve_x_density_assumption": DENSITY,
            "factor_base_log2": log2_base,
            "sample": sample_curve_x_density(generator, order, SAMPLE_SIZE)
            if include_density_sample else None,
        },
        "relation_model": {
            "summands": SUMMANDS,
            "expected_factor_base_only_decompositions_per_target_log2":
                log2_factor_base_roots,
            "expected_known_generator_anchor_decompositions_log2":
                log2_anchor_roots,
            "expected_known_generator_anchor_decompositions":
                2.0 ** log2_anchor_roots,
            "expected_total_decompositions_per_target_log2": log2_total_roots,
            "expected_total_decompositions_per_target": 2.0 ** log2_total_roots,
            "expected_rows_per_column_from_one_target_log2":
                log2_rows_per_column,
            "expected_rows_per_column_from_one_target":
                2.0 ** log2_rows_per_column,
            "at_least_two_rows_per_column_in_mean":
                log2_rows_per_column >= math.log2(ROWS_PER_COLUMN),
            "formula": "2^m * binom(B,m) / r; unordered supports deduplicate m! permutations",
            "known_log_anchor": {
                "point": "standard P-256 generator P",
                "known_log": 1,
                "x_coordinate_hex": hex(GX),
                "x_coordinate_is_in_H": False,
                "extended_selector": "(X^d-1)*(X-x_P)",
                "selector_evaluation": (
                    "Compute X^d mod u with the listed 52-multiplication chain, "
                    "subtract 1, then multiply/reduce by the fixed linear factor X-x_P."
                ),
                "purpose": (
                    "Q-only decompositions give a homogeneous scale ambiguity; "
                    "a support containing known +/-P contributes a known +/-1 "
                    "offset and can normalize the target logarithm."
                ),
                "anchor_probability_model": "Poisson with the expected fixed-P support count",
                "expected_anchor_count": 2.0 ** log2_anchor_roots,
                "poisson_probability_of_no_anchor": math.exp(
                    -(2.0 ** log2_anchor_roots)
                ),
            },
            "caveat": "Counts and the anchor probability are heuristic; expected rows do not establish full rank.",
        },
        "work_gate": {
            "dense_B_squared_diagnostic_log2": log2_la_dense_proxy,
            "sparse_wiedemann_proxy": {
                "unknown_columns": "B+1 (factor-base logarithms plus target logarithm)",
                "nonzero_count_model": "9 per ordinary row (8 support entries plus target coefficient), 8 per known-P anchor row",
                "estimated_nonzeros_log2": log2_nnz,
                "rectangular_system_method": (
                    "Random diagonal normal equations A^T D A x=A^T D b; "
                    "for full-column-rank A, det(A^T D A) is a nonzero "
                    "polynomial in D's diagonal entries."
                ),
                "operator_application": "Apply A and A^T as two sparse matrix-vector products; do not materialize A^T D A.",
                "operation_model": (
                    "3N scalar Wiedemann applications of A^T D A, each using "
                    "one sparse A and one sparse A^T pass, plus O(N^2) "
                    "Wiedemann scalar work"
                ),
                "normal_operator_products_log2_proxy":
                    log2_normal_operator_products,
                "wiedemann_scalar_overhead_log2_proxy":
                    log2_wiedemann_scalar_overhead,
                "operation_log2": log2_la_sparse,
                "scope": "Field operations conditional on full column rank; excludes block factors, constants, bit costs, and matrix construction.",
            },
            "random_support_isolation_diagnostic": {
                "expected_isolated_factor_base_columns": expected_isolated,
                "modeled_probability_of_no_isolated_columns":
                    no_isolated_probability,
                "approximation": "B*exp(-8R/B) isolated columns, with R the factor-base-only row count",
                "scope": "Random signed-support model only; no isolates does not imply full rank.",
            },
            "preprocessing": prep,
            "max_one_target_all_roots_solver_cost_log2_under_85": {
                "quasilinear_preprocessing_model": log2_solver_cap_fast,
                "explicit_radix_quadratic_gcd_model":
                    log2_solver_cap_explicit,
            },
            "output_only_total_work_floor_log2": {
                "quasilinear_preprocessing_model": log2_sum(
                    log2_non_solver_fast, log2_total_roots
                ),
                "explicit_radix_quadratic_gcd_model": log2_sum(
                    log2_non_solver_explicit, log2_total_roots
                ),
            },
            "materialized_support_storage_bytes_log2":
                log2_total_roots + math.log2(SUMMANDS * 32),
            "packed_sparse_matrix_storage_estimate": {
                "ordinary_row_bytes": SUMMANDS * (
                    math.ceil(log2_base) + 1
                ) / 8,
                "all_rows_bytes_log2": log2_sum(
                    log2_factor_base_roots + math.log2(
                        SUMMANDS * (math.ceil(log2_base) + 1) / 8
                    ),
                    log2_anchor_roots + math.log2(
                        (SUMMANDS - 1) * (math.ceil(log2_base) + 1) / 8
                    ),
                ),
                "note": "Bit-packed x-orbit indices and signs only; excludes row offsets and runtime metadata. The matrix must support repeated A/A^T products.",
            },
            "solver_cap_interpretation": (
                "One target solver call must return ordinary factor-base roots and "
                "the rare known-P anchor roots; its actual cost is unknown and "
                "the output must be streamed or sparsely stored."
            ),
        },
    }
    return result


def build_report():
    orders = enumerate_orders()
    if not orders:
        raise ArithmeticError("no candidate met the target row threshold")
    eligible = []
    for row in orders:
        order, factors, log2_base, log2_roots, log2_ratio = row
        isolated = math.exp(
            math.log(2.0) * log2_base - SUMMANDS * 2.0 ** log2_ratio
        )
        if math.exp(-isolated) >= MIN_NO_ISOLATED_COLUMN_PROBABILITY:
            eligible.append(row)
    if not eligible:
        raise ArithmeticError("no candidate met the no-isolated-column model threshold")
    selected = eligible[0]
    selected_report = candidate_report(*selected, include_density_sample=True)

    # Show nearby stronger-margin choices and the previously used m=8 order.
    comparisons = []
    for min_rows in (2, 4, 4.25, 4.5, 8, 16):
        threshold = math.log2(min_rows)
        candidate = next(
            (row for row in orders if row[4] >= threshold), None
        )
        if candidate is not None:
            comparisons.append({
                "minimum_expected_rows_per_column": min_rows,
                "smallest_order": candidate[0],
                "log2_order": math.log2(candidate[0]),
                "factorization": {
                    str(q): candidate[1].count(q)
                    for q in sorted(set(candidate[1]))
                },
                "expected_rows_per_column": 2.0 ** candidate[4],
            })

    return {
        "status": "conditional_m8_sub85_frontier_solver_and_rank_open",
        "curve": "NIST P-256 / secp256r1",
        "search_scope": {
            "known_small_prime_factors_used": list(P_MINUS_1_SMALL_PRIME_FACTORS),
            "candidate_orders": "products of the listed factors, with their listed multiplicities",
            "strict_upper_bound_log2_order": MAX_LOG2_ORDER,
            "candidate_count_meeting_two_rows_per_column_mean": len(orders),
            "candidate_count_meeting_no_isolate_probability_threshold":
                len(eligible),
            "no_isolated_column_probability_threshold":
                MIN_NO_ISOLATED_COLUMN_PROBABILITY,
            "selection_rule": (
                "smallest candidate order whose random-support model gives at least "
                "99.9% probability of no isolated factor-base columns"
            ),
            "scope_caveat": (
                "This enumerates the documented small-factor products below the "
                "bound; it does not claim an exhaustive divisor search beyond "
                "that factor list."
            ),
        },
        "frontier_by_minimum_expected_rows_per_column": comparisons,
        "selected_candidate": selected_report,
        "riemann_roch_parameterization": {
            "divisor_class": "D ~ 7*O + Q; the eight zeros sum to Q",
            "basis": [
                "1", "x", "y", "x^2", "x*y", "x^3", "x^2*y",
                "h_Q=(y+s)/(x-r)",
            ],
            "normalized_section": "phi=A(x)+C(x)*y+h*h_Q, deg(A)<=3, C=c0+c1*x+x^2",
            "affine_unknowns": ["a0", "a1", "a2", "a3", "c0", "c1", "h"],
            "cleared_norm": "N=U^2-(X^3-3X+b)V^2; u=-N/(X-r) is monic degree 8",
            "membership_condition": (
                "u divides (X^d-1)*(X-x_P); this adds the known-log generator "
                "orbit as one exceptional support root, and the selector is squarefree"
            ),
            "system": (
                "The eight coefficients of (X^d-1)*(X-x_P) mod u vanish; "
                "these give eight equations in seven affine section coefficients."
            ),
        },
        "toy_spot_check": toy_spot_check(),
        "claim_limit": (
            "The selected subgroup is the smallest documented small-factor "
            "candidate meeting the modeled 99.9% no-isolated-column threshold. "
            "The random-sum model and anchor count are heuristic. The all-roots "
            "solver and full matrix rank are unmeasured; this is a conditional "
            "gate, not a demonstrated P-256 attack or a sub-85-bit key-recovery "
            "method."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_rr_m8_subgroup_frontier.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    selected = report["selected_candidate"]
    print(json.dumps({
        "output": str(output),
        "candidate_count": report["search_scope"][
            "candidate_count_meeting_no_isolate_probability_threshold"
        ],
        "selected_order": selected["order"],
        "factor_base_log2": selected["factor_base_model"]["factor_base_log2"],
        "decompositions_per_target_log2": selected["relation_model"][
            "expected_total_decompositions_per_target_log2"
        ],
        "expected_rows_per_column": selected["relation_model"][
            "expected_rows_per_column_from_one_target"
        ],
        "expected_isolated_columns": selected["work_gate"][
            "random_support_isolation_diagnostic"][
                "expected_isolated_factor_base_columns"
            ],
        "sparse_linear_algebra_log2": selected["work_gate"][
            "sparse_wiedemann_proxy"
        ]["operation_log2"],
        "all_roots_solver_cap_log2": selected["work_gate"][
            "max_one_target_all_roots_solver_cost_log2_under_85"
        ],
        "solver_status": report["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
