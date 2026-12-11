#!/usr/bin/env python3
"""Toy rank check for all-root relations with doubled seed logs.

The cyclic group is small enough to enumerate every seven-term relation.
Rows are compressed to +/-2^j coefficients on seed logs, then collected under
random target tags. This checks algebra and rank behavior only; it includes no
Semaev solver and no P-256 cost model.
"""

import itertools
import json
import math
import random
import statistics
from pathlib import Path


ORDER = 541
SEED_COLUMNS = 7
CHAIN_LENGTH = 2
SUMMANDS = 7
TRIALS = 100
SEED = 0xD0B1E_0256


def is_prime(n):
    if n < 2:
        return False
    return all(n % d for d in range(2, math.isqrt(n) + 1))


def orbit(value):
    value %= ORDER
    return min(value, (-value) % ORDER)


def sample_seed_logs(rng):
    while True:
        logs = [rng.randrange(1, ORDER) for _ in range(SEED_COLUMNS)]
        images = [orbit((1 << level) * value)
                  for value in logs for level in range(CHAIN_LENGTH)]
        if 0 not in images and len(set(images)) == len(images):
            return logs


def enumerate_target_rows(seed_logs):
    rows = [[] for _ in range(ORDER)]
    for levels in itertools.product(range(CHAIN_LENGTH), repeat=SUMMANDS):
        unsigned = [pow(2, level, ORDER) for level in levels]
        for signs in itertools.product((-1, 1), repeat=SUMMANDS):
            coefficients = tuple(
                sign * value % ORDER for sign, value in zip(signs, unsigned)
            )
            target = sum(c * x for c, x in zip(coefficients, seed_logs)) % ORDER
            rows[target].append(coefficients)
    return rows


def matrix_rank(matrix, columns):
    work = [[x % ORDER for x in row] for row in matrix]
    rank = 0
    for column in range(columns):
        pivot = next((i for i in range(rank, len(work)) if work[i][column]), None)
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
    work = [[x % ORDER for x in row] + [b % ORDER]
            for row, b in zip(matrix, rhs)]
    rank, pivots = 0, []
    for column in range(variables):
        pivot = next((i for i in range(rank, len(work)) if work[i][column]), None)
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
    for row in work[rank:]:
        if not any(row[:variables]) and row[variables]:
            return None
    solution = [0] * variables
    for i, pivot in enumerate(pivots):
        solution[pivot] = work[i][variables]
    return solution


def collect(rows_by_target, rng, d, return_all):
    matrix, us, vs = [], [], []
    roots_seen = queries = 0
    max_queries = 4 * SEED_COLUMNS + 20
    while queries < max_queries:
        queries += 1
        u, v = rng.randrange(ORDER), rng.randrange(ORDER)
        target = (u + v * d) % ORDER
        if target == 0:
            continue
        roots = rows_by_target[target]
        if not return_all and roots:
            roots = [rng.choice(roots)]
        for row in roots:
            matrix.append(list(row))
            us.append(u)
            vs.append(v)
        roots_seen += len(roots)

        rank_a = matrix_rank(matrix, SEED_COLUMNS)
        augmented = [row + [v_i] for row, v_i in zip(matrix, vs)]
        rank_aug = matrix_rank(augmented, SEED_COLUMNS + 1)
        if rank_aug > rank_a:
            # Find lambda with lambda^T A=0 and lambda^T v=1.
            left_system = [
                [matrix[i][j] for i in range(len(matrix))]
                for j in range(SEED_COLUMNS)
            ] + [vs]
            multiplier = solve_mod(
                left_system, [0] * SEED_COLUMNS + [1], len(matrix)
            )
            if multiplier is None:
                raise ArithmeticError("informative rank lacked a left-kernel witness")
            recovered = -sum(a * b for a, b in zip(multiplier, us)) % ORDER
            return {
                "queries": queries,
                "rows": len(matrix),
                "roots_returned": roots_seen,
                "matrix_rank": rank_a,
                "augmented_rank": rank_aug,
                "recovery_verified": recovered == d,
            }
    return {
        "queries": queries,
        "rows": len(matrix),
        "roots_returned": roots_seen,
        "matrix_rank": matrix_rank(matrix, SEED_COLUMNS),
        "augmented_rank": matrix_rank(
            [row + [v] for row, v in zip(matrix, vs)], SEED_COLUMNS + 1
        ),
        "recovery_verified": False,
    }


def summarize(records):
    return {
        "trials": len(records),
        "all_recoveries_verified": all(r["recovery_verified"] for r in records),
        "median_target_solves": statistics.median(r["queries"] for r in records),
        "mean_target_solves": statistics.mean(r["queries"] for r in records),
        "median_rows_at_recovery": statistics.median(r["rows"] for r in records),
        "mean_rows_at_recovery": statistics.mean(r["rows"] for r in records),
        "median_roots_returned": statistics.median(
            r["roots_returned"] for r in records
        ),
    }


def main():
    if not is_prime(ORDER):
        raise ArithmeticError("toy group order must be prime")
    rng = random.Random(SEED)
    all_root_records, one_root_records, base_records = [], [], []
    root_total = 0
    for _trial in range(TRIALS):
        logs = sample_seed_logs(rng)
        rows_by_target = enumerate_target_rows(logs)
        root_total += sum(map(len, rows_by_target))
        d = logs[0]
        all_root_records.append(collect(rows_by_target, rng, d, True))
        one_root_records.append(collect(rows_by_target, rng, d, False))
        base_records.append({
            "seed_logs": logs,
            "all_roots": all_root_records[-1],
            "one_root": one_root_records[-1],
        })

    mean_roots = root_total / (TRIALS * ORDER)
    report = {
        "status": "toy_doubled_chain_rank_diagnostic_no_s8_oracle",
        "group": f"Z/{ORDER}Z",
        "group_order_is_prime": True,
        "seed_log_columns": SEED_COLUMNS,
        "doubling_chain_length": CHAIN_LENGTH,
        "effective_x_orbits": SEED_COLUMNS * CHAIN_LENGTH,
        "summands": SUMMANDS,
        "trials": TRIALS,
        "seed": SEED,
        "all_chain_orbits_distinct": True,
        "mean_all_roots_per_target": mean_roots,
        "all_roots_per_target": summarize(all_root_records),
        "one_root_per_target": summarize(one_root_records),
        "trial_records": base_records,
        "scope_limit": (
            "The cyclic group is enumerated exactly and rows are compressed to "
            "signed powers of two on seed logs. This verifies toy recovery "
            "when all roots for each target are returned; it performs no S8 "
            "solve and gives no P-256 cost, coverage, or rank proof."
        ),
    }
    output = Path("data/doubling_chain_all_roots_rank_toy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "mean_all_roots_per_target": mean_roots,
        "all_roots_per_target": report["all_roots_per_target"],
        "one_root_per_target": report["one_root_per_target"],
    }, indent=2))


if __name__ == "__main__":
    main()
