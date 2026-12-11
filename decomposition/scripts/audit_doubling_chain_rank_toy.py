#!/usr/bin/env python3
"""Toy audit of log compression and relation-matrix rank under doubling.

Rows are sampled as if a target decomposition oracle had returned them. The
simulation checks the coefficient map and linear recovery, not decomposition
search, Semaev solving, or P-256 complexity.
"""

import json
import math
import random
import statistics
from pathlib import Path


ORDER = 1_000_003
SEED_COLUMNS = 64
CHAIN_LENGTH = 8
SUMMANDS = 7
ROW_FACTOR = 2
TRIALS = 100
SEED = 0xD0B1E


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True


def orbit(value):
    value %= ORDER
    return min(value, (-value) % ORDER)


def sample_seeds(rng):
    """Sample logs whose k doubling x-orbits are all distinct."""
    while True:
        logs = [rng.randrange(1, ORDER) for _ in range(SEED_COLUMNS)]
        points = set()
        valid = True
        for value in logs:
            for level in range(CHAIN_LENGTH):
                item = orbit((1 << level) * value)
                if item == 0 or item in points:
                    valid = False
                    break
                points.add(item)
            if not valid:
                break
        if valid:
            return logs


def rref_solve(rows, rhs, columns):
    matrix = [
        [x % ORDER for x in row] + [b % ORDER]
        for row, b in zip(rows, rhs)
    ]
    pivot_columns = []
    rank = 0
    for column in range(columns):
        pivot = next(
            (i for i in range(rank, len(matrix)) if matrix[i][column]), None
        )
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        inverse = pow(matrix[rank][column], -1, ORDER)
        matrix[rank] = [x * inverse % ORDER for x in matrix[rank]]
        for i in range(len(matrix)):
            if i != rank and matrix[i][column]:
                multiplier = matrix[i][column]
                matrix[i] = [
                    (x - multiplier * y) % ORDER
                    for x, y in zip(matrix[i], matrix[rank])
                ]
        pivot_columns.append(column)
        rank += 1
        if rank == len(matrix):
            break
    consistent = all(
        any(row[:columns]) or row[columns] == 0 for row in matrix[rank:]
    )
    if rank < columns or not consistent:
        return rank, None
    solution = [0] * columns
    for row_index, column in enumerate(pivot_columns):
        solution[column] = matrix[row_index][columns]
    return rank, solution


def one_trial(rng):
    logs = sample_seeds(rng)
    rows, rhs, targets = [], [], set()
    for _ in range(ROW_FACTOR * SEED_COLUMNS):
        support = rng.sample(range(SEED_COLUMNS), SUMMANDS)
        row = [0] * SEED_COLUMNS
        target_log = 0
        for seed_index in support:
            level = rng.randrange(CHAIN_LENGTH)
            sign = rng.choice((-1, 1))
            coefficient = sign * (1 << level) % ORDER
            row[seed_index] = coefficient
            target_log = (target_log + coefficient * logs[seed_index]) % ORDER
        rows.append(row)
        rhs.append(target_log)
        targets.add(target_log)

    rank, solution = rref_solve(rows, rhs, SEED_COLUMNS)
    return {
        "rank": rank,
        "full_rank": rank == SEED_COLUMNS,
        "recovered_seed_logs": solution == logs if solution is not None else False,
        "recovered_q_log": solution[0] == logs[0] if solution is not None else False,
        "distinct_target_tags": len(targets),
        "rows": len(rows),
    }


def build_report():
    if not is_prime(ORDER):
        raise ArithmeticError("toy group order must be prime")
    rng = random.Random(SEED)
    records = [one_trial(rng) for _ in range(TRIALS)]
    return {
        "status": "toy_rank_diagnostic_no_decomposition_oracle",
        "group": f"Z/{ORDER}Z",
        "group_order_is_prime": True,
        "seed_log_columns": SEED_COLUMNS,
        "doubling_chain_length": CHAIN_LENGTH,
        "summands_per_decomposition": SUMMANDS,
        "rows_per_seed_column": ROW_FACTOR,
        "expected_isolated_seed_columns_random_support": (
            SEED_COLUMNS * math.exp(-SUMMANDS * ROW_FACTOR)
        ),
        "trials": TRIALS,
        "seed": SEED,
        "all_chain_orbits_distinct_by_rejection": True,
        "full_rank_trials": sum(row["full_rank"] for row in records),
        "verified_full_log_recoveries": sum(
            row["recovered_seed_logs"] for row in records
        ),
        "verified_q_log_recoveries": sum(
            row["recovered_q_log"] for row in records
        ),
        "median_distinct_target_tags": statistics.median(
            row["distinct_target_tags"] for row in records
        ),
        "records": records,
        "scope_limit": (
            "Every row is generated from a sampled 7-point signed decomposition, "
            "not discovered by a solver. The experiment verifies that the "
            "compressed coefficients +/-2^j yield a full-rank system in the "
            "toy group. At 64 columns, the random-support model predicts only "
            "5.3e-5 isolated columns; at the P-256 k=256 seed size it predicts "
            "about 660 isolated columns with this two-row reserve. This does "
            "not rule out target-log recovery from the nonisolated component, "
            "but target-specific identifiability is untested. The experiment "
            "gives no P-256 relation-search cost or rank proof."
        ),
    }


def main():
    report = build_report()
    output = Path("data/doubling_chain_rank_toy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "full_rank_trials": report["full_rank_trials"],
        "verified_full_log_recoveries": report["verified_full_log_recoveries"],
        "verified_q_log_recoveries": report["verified_q_log_recoveries"],
        "median_distinct_target_tags": report["median_distinct_target_tags"],
    }, indent=2))


if __name__ == "__main__":
    main()
