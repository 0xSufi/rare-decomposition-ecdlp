#!/usr/bin/env python3
"""Finite-size bookkeeping for late-2026 classical ECDLP claims.

This is not a solver benchmark. It translates the public asymptotic/rough
cost statements into the P-256 bit budget and records what finite overhead
would be required to cross 85 bits. In particular, big-O exponents are not
treated as measured costs or as lower bounds.
"""

import json
import math
from pathlib import Path


P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_R = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
TARGET_BITS = 85.0


def kaarelson_sweep(b, maximum_m=16):
    rows = []
    for m in range(2, maximum_m + 1):
        base_exponent = 2.0 * b / m
        margin_bits = TARGET_BITS - base_exponent
        rows.append({
            "m": m,
            "base_exponent_bits_from_p_2_over_m": base_exponent,
            "maximum_unspecified_o_1_exponent_for_below_85": (
                margin_bits / b if margin_bits > 0 else None
            ),
            "remaining_bits_for_unspecified_factor": (
                margin_bits if margin_bits > 0 else None
            ),
            "base_term_alone_exceeds_85": margin_bits <= 0,
        })
    return rows


def mahalanobis_zero_minor_gate(group_order):
    # The paper uses p for the prime group order. Its explicit search chooses
    # ell=3*n' with n' about log2(p), then ell'=ell/2. Rounding n' upward
    # gives a conservative ell' ceiling for a 256-bit group.
    group_bits = group_order.bit_length()
    ell_prime_max = (3 * group_bits + 1) // 2
    # A collision needs two distinct (d-1)-subsets, so search d >= 2.
    # The paper's q is a lower-bound probability estimate for a completion;
    # all costs below are audits of its q-based model, not certified bounds
    # on the implementation's true success probability or runtime.
    def log2_binomial(n, k):
        return (
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        ) / math.log(2)

    def log2_poisson_success(log2_lambda_value):
        if log2_lambda_value < -20:
            return log2_lambda_value
        if log2_lambda_value > 40:
            return 0.0
        lam = 2.0**log2_lambda_value
        return math.log2(-math.expm1(-lam))

    ln2 = math.log(2)
    best_expected = None
    best_expected_stopping = None
    best_90_percent = None
    for ell_prime in range(2, ell_prime_max + 1):
        for defect in range(2, ell_prime + 1):
            # q=(r-2d+1)/(r*(r-d+1)); evaluate its near-1 corrections
            # with log1p so the finite-size probability remains stable.
            log2_q = (
                -math.log2(group_order)
                + math.log1p(-(2 * defect - 1) / group_order) / ln2
                - math.log1p(-(defect - 1) / group_order) / ln2
            )
            log2_a = log2_binomial(ell_prime + defect, defect)
            log2_b = log2_binomial(ell_prime, defect)
            log2_lambda_per_b = log2_q + log2_a
            log2_lambda = log2_lambda_per_b + log2_b

            log2_success = log2_poisson_success(log2_lambda)
            log2_success_per_b = log2_poisson_success(log2_lambda_per_b)

            log2_kernel_computations_per_b = log2_binomial(
                ell_prime + defect, defect - 1
            )
            log2_w = log2_kernel_computations_per_b + log2_b
            expected_log2 = log2_w - log2_success
            row = {
                "ell_prime": ell_prime,
                "defect_d": defect,
                "log2_kernel_computations_per_sweep": log2_w,
                "log2_expected_kernel_computations_to_success": expected_log2,
                "log2_lambda_q_times_N": log2_lambda,
                "estimated_sweep_success_probability": 2.0**log2_success,
            }
            if best_expected is None or expected_log2 < best_expected[
                "log2_expected_kernel_computations_to_success"
            ]:
                best_expected = row
            expected_stopping_log2 = (
                log2_kernel_computations_per_b - log2_success_per_b
            )
            stopping_row = {
                "ell_prime": ell_prime,
                "defect_d": defect,
                "log2_kernel_computations_per_b": log2_kernel_computations_per_b,
                "log2_expected_kernel_computations_to_success": expected_stopping_log2,
                "estimated_success_probability_per_b": 2.0**log2_success_per_b,
            }
            if best_expected_stopping is None or expected_stopping_log2 < (
                best_expected_stopping[
                    "log2_expected_kernel_computations_to_success"
                ]
            ):
                best_expected_stopping = stopping_row
            if row["estimated_sweep_success_probability"] >= 0.9 and (
                best_90_percent is None
                or log2_w < best_90_percent["log2_kernel_computations_per_sweep"]
            ):
                best_90_percent = row

    # In the q-based model, q < 1/r and
    # C(ell'+d,d-1)/C(ell'+d,d)=d/(ell'+1). For d>=2 this gives a
    # model-work floor of 2r/(ell'+1), whether charging full sweeps or
    # stopping at the first successful b.
    model_work_floor_log2 = (
        math.log2(group_order) + 1.0 - math.log2(ell_prime_max + 1)
    )

    # A direct global search samples penultimate intersections in the
    # reduced matrix K' (ell' rows, 2*ell' columns). A sampled (ell'-1)-set
    # has ell'+1 possible one-column extensions. A zero minor contributes
    # ell' penultimate subsets with the same line, so we can also estimate
    # the collision density for a birthday table over all such subsets.
    ell_prime = ell_prime_max
    width = 2 * ell_prime
    extension_count = width - (ell_prime - 1)
    log2_q_extension = (
        -math.log2(group_order)
        + math.log1p(-(2 * ell_prime - 1) / group_order) / ln2
        - math.log1p(-(ell_prime - 1) / group_order) / ln2
    )
    log2_good_subset_probability = log2_poisson_success(
        log2_q_extension + math.log2(extension_count)
    )
    log2_expected_direct_subset_trials = -log2_good_subset_probability
    log2_zero_minor_count_estimate = (
        log2_binomial(width, ell_prime) + log2_q_extension
    )
    log2_penultimate_subset_count = log2_binomial(width, ell_prime - 1)
    log2_pairs_per_zero_minor = log2_binomial(ell_prime, 2)
    log2_pair_collision_probability = (
        log2_zero_minor_count_estimate
        + log2_pairs_per_zero_minor
        - 2 * log2_penultimate_subset_count
    )
    log2_birthday_samples = 0.5 * (
        1.0 - log2_pair_collision_probability
    )
    global_collision_model = {
        "reduced_matrix_shape": [ell_prime, width],
        "penultimate_subset_size": ell_prime - 1,
        "penultimate_subset_count_log2": log2_penultimate_subset_count,
        "one_column_extensions_per_subset": extension_count,
        "direct_extension_check": {
            "estimated_success_probability_per_random_subset":
                2.0**log2_good_subset_probability,
            "expected_random_subsets_to_find_zero_minor_log2":
                log2_expected_direct_subset_trials,
            "scope": (
                "Uses the paper's q-based model and assumes each extension "
                "has an independent chance q of being a zero minor."
            ),
        },
        "global_penultimate_intersection_birthday": {
            "estimated_zero_minor_count_log2": log2_zero_minor_count_estimate,
            "matching_pairs_per_zero_minor": "binom(ell_prime,2)",
            "same_line_probability_for_random_subset_pair_log2":
                log2_pair_collision_probability,
            "random_penultimate_subsets_for_one_birthday_collision_log2":
                log2_birthday_samples,
            "scope": (
                "Assumes zero minors follow the paper's q-based random model, "
                "distinct zero minors usually give distinct lines, and each "
                "zero minor contributes its ell' penultimate subsets. This "
                "is a model of naive global hashing, not a lower bound on "
                "better collision algorithms."
            ),
        },
    }
    return {
        "source": "Mahalanobis, A Guess and Determine Attack on the ECDLP, arXiv:2607.09814v2",
        "source_url": "https://arxiv.org/pdf/2607.09814",
        "group_order_bits": group_bits,
        "ell_prime_upper_bound": ell_prime_max,
        "defect_domain": "2 <= d <= ell'; d>=2 because a collision needs distinct (d-1)-subsets",
        "per_candidate_completion_probability": "q=(r-2d+1)/(r*(r-d+1)) < 1/r",
        "candidate_completions_per_guess": (
            "N=binom(ell'+d,d)*binom(ell',d)"
        ),
        "kernel_computations_per_guess": (
            "W=binom(ell'+d,d-1)*binom(ell',d)"
        ),
        "exact_work_success_ratio": "N/W=(ell'+1)/d",
        "success_model": "P=1-(1-q)^N, approximated by 1-exp(-q*N); q is the paper's lower-bound estimate",
        "grid_search": {
            "ell_prime": f"2..{ell_prime_max}",
            "defect_d": "2..ell_prime",
            "best_expected_full_sweep_equivalent_work": best_expected,
            "best_expected_work_with_stopping_after_successful_b": best_expected_stopping,
            "cheapest_single_sweep_at_least_90_percent_success": best_90_percent,
        },
        "paper_model_analytic_expected_work_floor_log2": model_work_floor_log2,
        "margin_over_85_bits_in_paper_model": model_work_floor_log2 - TARGET_BITS,
        "naive_global_collision_model": global_collision_model,
        "scope_and_limitation": (
            "This is a finite-size audit of the paper's q-based probability "
            "model and explicit nested enumeration. Since q is described as "
            "a lower-bound probability estimate, the resulting work is not a "
            "certified lower bound on true implementation runtime. It also "
            "does not cover a different global collision algorithm."
        ),
        "interpretation": (
            "The finite parameter search in the paper's own probability "
            "model places its specified nested enumeration far above 2^85 "
            "at P-256 sizes. Counts are small-kernel computations, not field "
            "operations, and are not a certified lower bound on true runtime."
        ),
    }


def build_report():
    b = P256_P.bit_length()
    rho_bits = 0.5 * math.log2(P256_R)
    kaarelson = kaarelson_sweep(b)
    m7 = next(row for row in kaarelson if row["m"] == 7)
    paper_relation_proxy = b / 7 + 10**7 * b / math.sqrt(math.log2(b))

    return {
        "status": "finite_size_claim_audit_no_sub85_classical_p256_attack",
        "curve": "NIST P-256 / secp256r1",
        "field_prime": hex(P256_P),
        "subgroup_order": hex(P256_R),
        "field_bits": b,
        "rho_reference_log2_group_operations": rho_bits,
        "target_log2_work": TARGET_BITS,
        "kaarelson_2026": {
            "source_statement": "expected p^(2/m+o(1)) for every fixed m",
            "source_url": "https://github.com/kaarelkaarelson/fast-ecdlp/blob/main/v2/paper.pdf",
            "finite_parameter_sweep": kaarelson,
            "m7": m7,
            "published_v2_rho_crossover_log2_log2_p": 6.292e7,
            "p256_log2_log2_p": math.log2(math.log2(P256_P)),
            "scope": (
                "The theorem and its decomposition counting are asymptotic; "
                "the o(1) term has no useful finite P-256 bound. At m=7, "
                "the p^(2/m) term leaves only the recorded bit margin for "
                "all counting, coverage, and implementation overhead."
            ),
        },
        "akshima_et_al_2026": {
            "source_statement": "expected 2^O(b/(log b)^(1/4)); paper gives a rough m=7 crossover estimate",
            "source_url": "https://github.com/bochum-crypto/subexponential-ecdl/blob/main/subexponential-ecdl.pdf",
            "paper_rough_m7_relation_collection_exponent_bits": paper_relation_proxy,
            "m7_linear_algebra_exponent_bits": 3.0 * b / 7.0,
            "paper_rough_crossover_log2_b": 1e15,
            "paper_reported_practical_conclusion": "no improvement over rho at P-256 sizes",
            "scope": (
                "The theorem is a big-O bound and does not supply a finite "
                "P-256 operation count. For the paper's m=7 implementation, "
                "the stated linear-algebra exponent alone is above 85 bits, "
                "and the paper's rough relation-collection estimate is far "
                "larger still."
            ),
        },
        "liu_zhang_ren_2026_followup": {
            "source_statement": "as specified, direct certification summation costs at least 2^16*|G|^4 for P-256-scale inputs",
            "p256_log2_lower_bound_bits": 16.0 + 4.0 * math.log2(P256_R),
            "improved_epsilon_recursion_start_log2_log2_b": 504.0,
            "p256_log2_log2_b": math.log2(math.log2(b)),
            "source": "Saroha, IACR ePrint 2026/3145, Theorem 4.2 and Theorem 5.3",
            "source_url": "https://opencryptology.org/2026/3145",
            "scope": (
                "The direct-summation lower bound is for LZR's specified "
                "implementation. Saroha's parameter adjustment improves "
                "the asymptotic threshold but still places P-256 below the "
                "recursion start."
            ),
        },
        "sulmone_jarvis_2026": {
            "source_statement": "short-interval sumset coverage and factorial asymptotics on a density-one set of reduction primes",
            "source_url": "https://hexagonmath.org/pdf/2612.00647v1",
            "p256_specific_guarantee": False,
            "decomposition_algorithm_or_runtime": False,
            "scope": (
                "The theorem is a coverage result over a density-one set of "
                "primes and does not certify a single prescribed P-256 prime "
                "or an algorithm for finding a decomposition."
            ),
        },
        "mahalanobis_2026_guess_determine": mahalanobis_zero_minor_gate(P256_R),
        "overall": (
            "These late-2026 results sharpen asymptotic coverage and runtime "
            "claims, but none provides a finite classical P-256 ECDLP work "
            "factor below 2^85. The current local lead is the m=16 "
            "Riemann-Roch relation gate (explicit-model floor 2^47.626), "
            "whose all-roots and shifted-target witness solvers and full "
            "matrix rank remain unmeasured; "
            "see data/p256_rr_m8_to16_frontier.json."
        ),
    }


def main():
    report = build_report()
    output = Path("data/late_2026_ecdl_claims_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "m7_kaarelson_base_bits": report["kaarelson_2026"]["m7"][
            "base_exponent_bits_from_p_2_over_m"
        ],
        "m7_kaarelson_overhead_margin_bits": report["kaarelson_2026"]["m7"][
            "remaining_bits_for_unspecified_factor"
        ],
        "akshima_paper_rough_m7_bits": report["akshima_et_al_2026"][
            "paper_rough_m7_relation_collection_exponent_bits"
        ],
        "akshima_m7_linear_algebra_bits": report["akshima_et_al_2026"][
            "m7_linear_algebra_exponent_bits"
        ],
        "lzr_p256_specified_cost_lower_bound_bits": report[
            "liu_zhang_ren_2026_followup"
        ]["p256_log2_lower_bound_bits"],
        "mahalanobis_expected_kernel_units_log2": report[
            "mahalanobis_2026_guess_determine"
        ]["grid_search"]["best_expected_full_sweep_equivalent_work"][
            "log2_expected_kernel_computations_to_success"
        ],
        "mahalanobis_expected_stopping_kernel_units_log2": report[
            "mahalanobis_2026_guess_determine"
        ]["grid_search"]["best_expected_work_with_stopping_after_successful_b"][
            "log2_expected_kernel_computations_to_success"
        ],
        "mahalanobis_90_percent_sweep_kernel_units_log2": report[
            "mahalanobis_2026_guess_determine"
        ]["grid_search"]["cheapest_single_sweep_at_least_90_percent_success"][
            "log2_kernel_computations_per_sweep"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
