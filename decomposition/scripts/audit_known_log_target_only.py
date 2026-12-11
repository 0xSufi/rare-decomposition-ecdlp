#!/usr/bin/env python3
"""Audit the known-log factor-base, target-only ECDLP reduction.

If A_i=[a_i]P have known logs and uP-Q is a signed m-sum of the A_i,
then log_P(Q)=u-sum(epsilon_i*a_i). This avoids index-calculus linear
algebra, but its P-256 cost is conditional on a target solver that has not
been measured. The toy case checks the recovery identity and target coverage
by exact enumeration on the p=509, order-541 curve.
"""

from itertools import combinations, product
import json
import math
import random
from pathlib import Path

if __package__:
    from .relation_oracle import Arithmetic, CURVES
else:
    from relation_oracle import Arithmetic, CURVES


GROUP_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
ORACLE_MODELS = (
    (6, 42.6, "public_fitted_t6"),
    (7, 48.82283693721072, "public_fitted_t7"),
    (7, 52.203945481834296, "full_degree_basis_t7_proxy"),
)
TOY_BASE_SIZE = 7
TOY_SUMMANDS = 6
TOY_SEED = 0x4B_10_256


def p256_model(summands, oracle_log2, model_name):
    log2_n = math.log2(GROUP_ORDER)
    log2_base = 256.0 / summands
    log2_lambda = (
        summands + summands * log2_base
        - math.lgamma(summands + 1) / math.log(2)
        - log2_n
    )
    lam = 2.0 ** log2_lambda
    success = -math.expm1(-lam)
    expected_queries = 1.0 / success
    log2_solver_work = oracle_log2 - math.log2(success)

    # A worst-case elementary accounting for 256-bit scalar multiplication:
    # at most 256 doublings plus 256 additions per point.
    log2_base_setup = log2_base + math.log2(512)
    log2_total_work = max(log2_solver_work, log2_base_setup) + math.log2(
        1 + 2.0 ** (-abs(log2_solver_work - log2_base_setup))
    )

    # Raw storage for one 32-byte x-coordinate and one 32-byte known log.
    log2_raw_storage_bytes = log2_base + math.log2(64)
    log2_oracle_cap = (
        math.log2(success) + 85.0
        + math.log2(1.0 - 2.0 ** (log2_base_setup - 85.0))
    )
    return {
        "status": "conditional_target_only_work_model_no_p256_solver",
        "curve": "NIST P-256 / secp256r1",
        "group_order": GROUP_ORDER,
        "summands": summands,
        "oracle_model": model_name,
        "base_size": {
            "log2_x_orbits": log2_base,
            "approximate_x_orbits": 2.0 ** log2_base,
            "raw_storage_bytes_if_x_and_log_are_materialized": 2.0 ** log2_raw_storage_bytes,
            "raw_storage_tib_if_x_and_log_are_materialized": 2.0 ** (log2_raw_storage_bytes - 40),
            "log2_raw_storage_bytes": log2_raw_storage_bytes,
        },
        "target_coverage": {
            "formula": "lambda ~= 2^m * binom(d,m) / n ~= 2^m*d^m/(m!*n)",
            "log2_mean_decompositions": log2_lambda,
            "mean_decompositions": lam,
            "poisson_success_probability": success,
            "expected_independent_target_queries": expected_queries,
        },
        "conditional_work": {
            "assumed_log2_cost_per_target_solve_including_misses": oracle_log2,
            "log2_expected_target_solver_work": log2_solver_work,
            "log2_naive_base_generation_group_addition_upper_bound": log2_base_setup,
            "log2_sum_of_solver_and_setup_work": log2_total_work,
            "max_log2_per_query_cost_for_total_below_85": log2_oracle_cap,
            "margin_below_85_bits": 85.0 - log2_total_work,
        },
        "critical_assumptions": [
            "The stated fitted/proxy t_m cost applies at this base size and encoding.",
            "A target solve costs about the same whether it finds a root or proves none exists.",
            "The random-sum Poisson estimate applies to the selected x-orbits.",
            "The solver returns a verifiable six-term witness, including signs.",
            "The estimate omits solver workspace and treats abstract operations uniformly.",
        ],
        "standard_groebner_warning": {
            "conditional_bound": "m*d^(m-1) field operations under the cited semi-normality/S-polynomial assumptions",
            "log2_at_this_m_and_base": math.log2(summands) + (summands - 1) * log2_base,
            "scope": "This is a warning for the analyzed naive Gröbner framework, not a universal lower bound for every solver.",
        },
    }


def toy_exact_audit():
    curve = CURVES[0]
    arithmetic = Arithmetic(curve)
    rng = random.Random(TOY_SEED)
    generator = curve.generator
    base, known_logs, seen_x = [], [], set()
    while len(base) < TOY_BASE_SIZE:
        scalar = rng.randrange(1, curve.order)
        point = arithmetic.mul(scalar, generator)
        if point[0] in seen_x:
            continue
        seen_x.add(point[0])
        base.append(point)
        known_logs.append(scalar)

    negated = [arithmetic.neg(point) for point in base]
    roots_by_target = {}
    for support in combinations(range(TOY_BASE_SIZE), TOY_SUMMANDS):
        for signs in product((-1, 1), repeat=TOY_SUMMANDS):
            target_log = sum(
                sign * known_logs[index]
                for index, sign in zip(support, signs)
            ) % curve.order
            point_sum = None
            for index, sign in zip(support, signs):
                point_sum = arithmetic.add(
                    point_sum, base[index] if sign == 1 else negated[index]
                )
            if arithmetic.mul(target_log, generator) != point_sum:
                raise AssertionError("enumerated signed sum has incorrect known log")
            roots_by_target.setdefault(target_log, (support, signs))

    # Pick a covered target T=(u-log(Q))P. Q itself remains represented only
    # by its simulated public point during the witness check below.
    q_log = rng.randrange(1, curve.order)
    q_point = arithmetic.mul(q_log, generator)
    target_log = rng.choice(tuple(roots_by_target))
    u = (target_log + q_log) % curve.order
    target_point = arithmetic.add(arithmetic.mul(u, generator), arithmetic.neg(q_point))
    support, signs = roots_by_target[target_log]
    signed_known_log = sum(
        sign * known_logs[index]
        for index, sign in zip(support, signs)
    ) % curve.order
    recovered_log = (u - signed_known_log) % curve.order
    witness_point = None
    for index, sign in zip(support, signs):
        witness_point = arithmetic.add(
            witness_point, base[index] if sign == 1 else negated[index]
        )
    if witness_point != target_point or recovered_log != q_log:
        raise AssertionError("known-log target-only recovery failed")

    total_signed_supports = math.comb(TOY_BASE_SIZE, TOY_SUMMANDS) * 2**TOY_SUMMANDS
    lam = total_signed_supports / curve.order
    return {
        "curve": {"p": curve.p, "a": curve.a, "b": curve.b, "group_order": curve.order},
        "factor_base_x_orbits": TOY_BASE_SIZE,
        "summands": TOY_SUMMANDS,
        "enumerated_signed_supports": total_signed_supports,
        "covered_targets": len(roots_by_target),
        "exact_target_coverage": len(roots_by_target) / curve.order,
        "poisson_mean_decompositions": lam,
        "poisson_target_coverage_estimate": -math.expm1(-lam),
        "one_relation_recovered_log": recovered_log,
        "recovery_verified": recovered_log == q_log and witness_point == target_point,
        "scope_limit": "Exact finite-curve identity and coverage check only; no P-256 solver or runtime is measured.",
    }


def main():
    p256_models = [p256_model(*model) for model in ORACLE_MODELS]
    report = {
        "p256_models": p256_models,
        "toy_exact_audit": toy_exact_audit(),
        "reduction": "For known A_i=[a_i]P, a verified relation uP-Q=sum(epsilon_i A_i) yields log_P(Q)=u-sum(epsilon_i*a_i) mod n; no linear algebra is needed.",
    }
    output = Path("data/known_log_target_only_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "p256_models": [{
            "m": model["summands"],
            "oracle_model": model["oracle_model"],
            "conditional_work": model["conditional_work"],
            "target_coverage": model["target_coverage"],
            "storage_tib": model["base_size"]["raw_storage_tib_if_x_and_log_are_materialized"],
        } for model in p256_models],
        "toy": report["toy_exact_audit"],
    }, indent=2))


if __name__ == "__main__":
    main()
