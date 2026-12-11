#!/usr/bin/env python3
"""Toy cyclic-group audit of rank when a target oracle returns all roots.

This checks only relation-count and informative-rank behavior. It does not
model an elliptic curve, an Semaev solver, or the cost of enumerating roots.
"""

import itertools
import json
import math
import random
import statistics
from pathlib import Path


ORDER = 65521
SUMMANDS = 7
BASE_SIZE = 13
BASES = 10
TRIALS_PER_BASE = 20
SEED = 0xEC_D1_256


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True


def target_rows(base):
    """Enumerate distinct signed supports for every target in Z/ORDER."""
    rows = [[] for _ in range(ORDER)]
    for support in itertools.combinations(range(BASE_SIZE), SUMMANDS):
        values = [base[i] for i in support]
        for signs in itertools.product((-1, 1), repeat=SUMMANDS):
            target = sum(a * b for a, b in zip(values, signs)) % ORDER
            rows[target].append((support, signs))
    return rows


def matrix_rank(matrix, columns):
    work = [[x % ORDER for x in row] for row in matrix]
    rank = 0
    for column in range(columns):
        pivot = next(
            (i for i in range(rank, len(work)) if work[i][column]), None
        )
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        inverse = pow(work[rank][column], -1, ORDER)
        work[rank] = [x * inverse % ORDER for x in work[rank]]
        for i in range(len(work)):
            if i != rank and work[i][column]:
                multiplier = work[i][column]
                work[i] = [
                    (x - multiplier * y) % ORDER
                    for x, y in zip(work[i], work[rank])
                ]
        rank += 1
        if rank == len(work):
            break
    return rank


def solve_mod(matrix, rhs, variables):
    """Return one solution to A*x=rhs over F_ORDER, or None."""
    work = [
        [x % ORDER for x in row] + [b % ORDER]
        for row, b in zip(matrix, rhs)
    ]
    rank = 0
    pivots = []
    for column in range(variables):
        pivot = next(
            (i for i in range(rank, len(work)) if work[i][column]), None
        )
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        inverse = pow(work[rank][column], -1, ORDER)
        work[rank] = [x * inverse % ORDER for x in work[rank]]
        for i in range(len(work)):
            if i != rank and work[i][column]:
                multiplier = work[i][column]
                work[i] = [
                    (x - multiplier * y) % ORDER
                    for x, y in zip(work[i], work[rank])
                ]
        pivots.append(column)
        rank += 1
        if rank == len(work):
            break
    for row in work[rank:]:
        if not any(row[:variables]) and row[variables]:
            return None
    solution = [0] * variables
    for i, pivot in enumerate(pivots):
        solution[pivot] = work[i][variables]
    return solution


def relation_row(support, signs):
    row = [0] * BASE_SIZE
    for index, sign in zip(support, signs):
        row[index] = sign % ORDER
    return row


def collect(rows_by_target, rng, d, return_all):
    matrix = []
    us = []
    vs = []
    queries = 0
    roots_seen = 0
    max_queries = 4 * BASE_SIZE + 20
    while queries < max_queries:
        queries += 1
        u = rng.randrange(ORDER)
        v = rng.randrange(ORDER)
        target = (u + v * d) % ORDER
        if target == 0:
            continue
        roots = rows_by_target[target]
        if not return_all and roots:
            roots = [rng.choice(roots)]
        for support, signs in roots:
            matrix.append(relation_row(support, signs))
            us.append(u)
            vs.append(v)
        roots_seen += len(roots)

        rank_m = matrix_rank(matrix, BASE_SIZE)
        augmented = [row + [v_i] for row, v_i in zip(matrix, vs)]
        rank_aug = matrix_rank(augmented, BASE_SIZE + 1)
        if rank_aug > rank_m:
            # Find lambda with lambda^T M=0 and lambda^T v=1, then
            # recover d=-lambda^T u. This certifies the informative rank.
            left_system = [
                [matrix[i][j] for i in range(len(matrix))]
                for j in range(BASE_SIZE)
            ] + [vs]
            multiplier = solve_mod(
                left_system, [0] * BASE_SIZE + [1], len(matrix)
            )
            if multiplier is None:
                raise ArithmeticError("rank increase lacked a left-kernel witness")
            recovered = -sum(a * b for a, b in zip(multiplier, us)) % ORDER
            return {
                "queries": queries,
                "rows": len(matrix),
                "roots_returned": roots_seen,
                "rank_m": rank_m,
                "rank_augmented": rank_aug,
                "recovery_verified": recovered == d,
            }
    return {
        "queries": queries,
        "rows": len(matrix),
        "roots_returned": roots_seen,
        "rank_m": matrix_rank(matrix, BASE_SIZE),
        "rank_augmented": matrix_rank(
            [row + [v] for row, v in zip(matrix, vs)], BASE_SIZE + 1
        ),
        "recovery_verified": False,
    }


def summarize(records):
    return {
        "trials": len(records),
        "all_recoveries_verified": all(r["recovery_verified"] for r in records),
        "median_target_solves": statistics.median(r["queries"] for r in records),
        "mean_target_solves": statistics.mean(r["queries"] for r in records),
        "median_rows_at_informative_rank": statistics.median(
            r["rows"] for r in records
        ),
        "mean_rows_at_informative_rank": statistics.mean(
            r["rows"] for r in records
        ),
        "median_roots_returned": statistics.median(
            r["roots_returned"] for r in records
        ),
    }


def build_report():
    if not is_prime(ORDER):
        raise ArithmeticError("toy group order must be prime")
    rng = random.Random(SEED)
    base_summaries = []
    all_root_records = []
    one_root_records = []
    total_roots = total_nonempty = 0
    for base_index in range(BASES):
        # One representative from each sign orbit of Z/ORDER.
        base = rng.sample(range(1, (ORDER + 1) // 2), BASE_SIZE)
        roots_by_target = target_rows(base)
        base_roots = sum(map(len, roots_by_target))
        base_nonempty = sum(bool(x) for x in roots_by_target)
        total_roots += base_roots
        total_nonempty += base_nonempty
        before = len(all_root_records)
        for trial in range(TRIALS_PER_BASE):
            d = rng.randrange(ORDER)
            all_root_records.append(
                collect(roots_by_target, rng, d, return_all=True)
            )
            one_root_records.append(
                collect(roots_by_target, rng, d, return_all=False)
            )
        base_summaries.append({
            "base_index": base_index,
            "sampled_orbit_representatives": base,
            "mean_roots_per_target": base_roots / ORDER,
            "nonempty_target_fraction": base_nonempty / ORDER,
            "all_roots": summarize(all_root_records[before:]),
            "one_root": summarize(one_root_records[before:]),
        })

    expected_roots = 2 ** SUMMANDS * math.comb(BASE_SIZE, SUMMANDS)
    return {
        "status": "toy_rank_diagnostic_not_an_elliptic_curve_attack",
        "group": f"Z/{ORDER}Z",
        "group_order_is_prime": True,
        "summands": SUMMANDS,
        "factor_base_x_orbits": BASE_SIZE,
        "independent_bases": BASES,
        "trials_per_base": TRIALS_PER_BASE,
        "seed": SEED,
        "expected_mean_roots_per_target": expected_roots / ORDER,
        "observed_mean_roots_per_target": total_roots / (BASES * ORDER),
        "observed_nonempty_target_fraction": total_nonempty / (BASES * ORDER),
        "all_roots_per_target_solver": summarize(all_root_records),
        "one_root_per_target_solver": summarize(one_root_records),
        "base_summaries": base_summaries,
        "scope_limit": (
            "This exact cyclic-group simulation validates only that clustered "
            "all-root rows can attain informative rank and recover the toy "
            "scalar. It says nothing about P-256 Semaev solve cost, output "
            "overhead, or asymptotic rank."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_all_roots_toy_rank.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "all_roots": report["all_roots_per_target_solver"],
        "one_root": report["one_root_per_target_solver"],
        "expected_mean_roots_per_target": report[
            "expected_mean_roots_per_target"
        ],
        "observed_mean_roots_per_target": report[
            "observed_mean_roots_per_target"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
