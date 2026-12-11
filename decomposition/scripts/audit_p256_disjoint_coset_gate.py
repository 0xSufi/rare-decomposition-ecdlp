#!/usr/bin/env python3
"""Audit a homogeneous eight-point zero-sum diagnostic for P-256.

Eight disjoint multiplicative cosets give one point from each coset in a
homogeneous eight-point zero sum. This diagnostic is not the target-tagged
relation model used to recover a DLP; its row-count result must not be used as
a key-recovery gate. No P-256 relation solver is implemented.
"""

import argparse
import json
import math
from pathlib import Path


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
CURVE_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
TARGET_WORK_BITS = 85.0
SUMMANDS = 7
BLOCK_COUNT = SUMMANDS + 1
SUBGROUP_ORDER = 160_337_259_330
SUBGROUP_PRIME_FACTORIZATION = {
    2: 1, 3: 1, 5: 1, 17: 1, 641: 1, 490_463: 1,
}
COSSET_REPRESENTATIVES = tuple(range(1, BLOCK_COUNT + 1))
CURVE_X_DENSITY = 0.5
FITTED_T7_LOG2 = 48.82283693721072
FULL_COORDINATE_BASIS_T7_LOG2 = 52.203945481834296


def is_prime_by_trial_division(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


def log2_sum(a, b):
    high, low = max(a, b), min(a, b)
    return high + math.log2(1 + 2 ** (low - high))


def log2_subtract(a, b):
    if not a > b:
        raise ValueError("log2_subtract requires a > b")
    return a + math.log2(1 - 2 ** (b - a))


def exact_order_generator():
    if (P - 1) % SUBGROUP_ORDER:
        raise ArithmeticError("subgroup order does not divide p-1")
    cofactor = (P - 1) // SUBGROUP_ORDER
    for base in range(2, 1000):
        candidate = pow(base, cofactor, P)
        if (pow(candidate, SUBGROUP_ORDER, P) == 1 and
                all(pow(candidate, SUBGROUP_ORDER // q, P) != 1
                    for q in SUBGROUP_PRIME_FACTORIZATION)):
            return base, candidate
    raise ArithmeticError("failed to construct exact-order generator")


def build_report():
    product = math.prod(
        q ** exponent
        for q, exponent in SUBGROUP_PRIME_FACTORIZATION.items()
    )
    if product != SUBGROUP_ORDER:
        raise ArithmeticError("incorrect subgroup factorization")
    if not all(is_prime_by_trial_division(q)
               for q in SUBGROUP_PRIME_FACTORIZATION):
        raise ArithmeticError("subgroup factor is not prime")

    generator_base, generator = exact_order_generator()
    constants = [pow(rep, SUBGROUP_ORDER, P)
                 for rep in COSSET_REPRESENTATIVES]
    if len(set(constants)) != BLOCK_COUNT:
        raise ArithmeticError("representatives do not give distinct cosets")

    log2_order = math.log2(SUBGROUP_ORDER)
    log2_density = math.log2(CURVE_X_DENSITY)
    log2_block_size = log2_order + log2_density
    log2_total_base = math.log2(BLOCK_COUNT) + log2_block_size
    log2_signed_block_support = log2_block_size + 1

    # The row support has one coordinate from each of k disjoint blocks.
    # Its 2^(k-1) sign patterns are unique up to global negation; no k! factor.
    log2_rows_per_variable = (
        SUMMANDS * log2_signed_block_support
        - math.log2(BLOCK_COUNT)
        - math.log2(R)
    )
    log2_total_unique_rows = log2_total_base + log2_rows_per_variable
    log2_fixed_target_decompositions = (
        SUMMANDS * log2_signed_block_support - math.log2(R)
    )
    log2_linear_algebra = 2 * log2_total_base
    log2_oracle_cap = (
        log2_subtract(TARGET_WORK_BITS, log2_linear_algebra)
        - log2_total_base
    )

    def total_for_oracle(log2_oracle):
        collection = log2_total_base + log2_oracle
        return collection, log2_sum(collection, log2_linear_algebra)

    fitted_collection, fitted_total = total_for_oracle(FITTED_T7_LOG2)
    basis_collection, basis_total = total_for_oracle(
        FULL_COORDINATE_BASIS_T7_LOG2
    )

    return {
        "status": "homogeneous_zero_sum_diagnostic_not_a_dlp_gate",
        "curve": "NIST P-256 / secp256r1",
        "summands": SUMMANDS,
        "relation_blocks": BLOCK_COUNT,
        "subgroup": {
            "order": SUBGROUP_ORDER,
            "order_hex": hex(SUBGROUP_ORDER),
            "prime_factorization": {
                str(q): exponent
                for q, exponent in SUBGROUP_PRIME_FACTORIZATION.items()
            },
            "factorization_primes_trial_division_verified": True,
            "p_minus_1_divisible_by_order": True,
            "generator_witness_base": generator_base,
            "exact_order_generator_hex": hex(generator),
            "exact_order_verified": True,
        },
        "disjoint_cosets": {
            "membership_selector_for_coset_c":
                f"X^{SUBGROUP_ORDER}-c",
            "selector_monomial_count": 2,
            "representatives": list(COSSET_REPRESENTATIVES),
            "selector_constants_hex": [hex(value) for value in constants],
            "cosets_provably_disjoint": True,
            "curve_x_density_assumption_per_coset": CURVE_X_DENSITY,
            "exact_valid_x_counts_computed": False,
        },
        "rank_model": {
            "relation_type": (
                "homogeneous sum of eight factor-base points equals zero; "
                "not R=uP+vQ decomposed into seven factor-base points"
            ),
            "distinct_relation_formula":
                "2^m * product(B_i) / n; one x-coordinate from each block",
            "per_block_factor_base_log2": log2_block_size,
            "total_factor_base_log2": log2_total_base,
            "expected_fixed_target_decompositions_log2":
                log2_fixed_target_decompositions,
            "expected_unique_rows_per_unknown_log2":
                log2_rows_per_variable,
            "expected_unique_rows_per_unknown":
                2 ** log2_rows_per_variable,
            "expected_total_unique_rows_log2": log2_total_unique_rows,
            "interpretation": (
                "Random-sum heuristic. The blocks prevent summand-permutation "
                "duplicates, but actual relation rank remains unmeasured."
            ),
        },
        "work_gate": {
            "formula": "T = N*t_7 + N^2; N is the sum of all block sizes",
            "linear_algebra_log2": log2_linear_algebra,
            "oracle_log2_cap_for_total_below_85": log2_oracle_cap,
            "public_fitted_t7_log2": FITTED_T7_LOG2,
            "public_fitted_relation_collection_log2": fitted_collection,
            "public_fitted_total_log2": fitted_total,
            "full_coordinate_basis_t7_proxy_log2":
                FULL_COORDINATE_BASIS_T7_LOG2,
            "full_coordinate_basis_total_log2": basis_total,
            "interpretation": (
                "Removing the permutation loss yields enough rows with this "
                "block size, but the total unknown count rises to about 2^39.22. "
                "Reusing the public fitted t7 gives 2^88.05 total. A solver "
                "for the distinct-coset restrictions would need a separate "
                "measurement below the stated oracle cap."
            ),
        },
        "claim_limit": (
            "Subgroup and coset selectors are exact. Coset point densities, "
            "restricted-input S_8 solving, homogeneous relation rank, and "
            "DLP recovery have not been measured. The homogeneous row count "
            "does not model target-tagged DLP recovery."
        ),
    }


def add_sampled_density_scenario(report, sample_path):
    if sample_path is None or not sample_path.exists():
        return
    sample = json.loads(sample_path.read_text())
    if len(sample["blocks"]) != BLOCK_COUNT:
        raise ValueError("density sample must cover all eight cosets")
    if [block["representative"] for block in sample["blocks"]] != list(
            COSSET_REPRESENTATIVES):
        raise ValueError("density sample cosets do not match this gate")

    sizes = [SUBGROUP_ORDER * block["estimated_density"]
             for block in sample["blocks"]]
    lower_sizes = [
        SUBGROUP_ORDER * block["wilson_95_familywise_bonferroni"][0]
        for block in sample["blocks"]
    ]

    def row_ratio_log2(block_sizes):
        return (
            SUMMANDS
            + sum(math.log2(size) for size in block_sizes)
            - math.log2(sum(block_sizes))
            - math.log2(R)
        )

    def work_metrics(total_base_log2):
        la_log2 = 2 * total_base_log2
        cap = log2_subtract(TARGET_WORK_BITS, la_log2) - total_base_log2
        fitted_collection = total_base_log2 + FITTED_T7_LOG2
        fitted_total = log2_sum(fitted_collection, la_log2)
        basis_collection = total_base_log2 + FULL_COORDINATE_BASIS_T7_LOG2
        basis_total = log2_sum(basis_collection, la_log2)
        return {
            "total_factor_base_log2": total_base_log2,
            "linear_algebra_log2": la_log2,
            "oracle_log2_cap_for_total_below_85": cap,
            "public_fitted_relation_collection_log2": fitted_collection,
            "public_fitted_total_log2": fitted_total,
            "full_coordinate_basis_total_log2": basis_total,
        }

    estimate_total_log2 = math.log2(sum(sizes))
    lower_total_log2 = math.log2(sum(lower_sizes))
    report["empirical_density_scenario"] = {
        "status": "sampled_estimate_not_exact_count",
        "sample_file": str(sample_path),
        "samples_per_coset": sample["samples_per_coset"],
        "per_coset_estimated_densities": [
            block["estimated_density"] for block in sample["blocks"]
        ],
        "work_gate_at_density_estimates": work_metrics(estimate_total_log2),
        "work_gate_at_familywise_95_percent_density_lower_bounds":
            work_metrics(lower_total_log2),
        "estimated_rows_per_unknown": 2 ** row_ratio_log2(sizes),
        "rows_per_unknown_at_familywise_95_percent_density_lower_bounds":
            2 ** row_ratio_log2(lower_sizes),
        "confidence_note": (
            "The lower-density scenario combines per-block Wilson bounds with "
            "Bonferroni correction, giving at least 95% simultaneous coverage "
            "for eight independently sampled blocks."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/p256_disjoint_coset_gate.json"))
    parser.add_argument(
        "--density-sample", type=Path,
        default=Path("data/p256_disjoint_coset_density_sample.json"),
        help="optional sampled per-coset valid-x densities",
    )
    args = parser.parse_args()
    report = build_report()
    add_sampled_density_scenario(report, args.density_sample)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "subgroup_order": report["subgroup"]["order"],
        "per_block_base_log2": report["rank_model"][
            "per_block_factor_base_log2"
        ],
        "total_base_log2": report["rank_model"]["total_factor_base_log2"],
        "rows_per_unknown": report["rank_model"][
            "expected_unique_rows_per_unknown"
        ],
        "oracle_cap_log2": report["work_gate"][
            "oracle_log2_cap_for_total_below_85"
        ],
        "fitted_total_log2": report["work_gate"][
            "public_fitted_total_log2"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
