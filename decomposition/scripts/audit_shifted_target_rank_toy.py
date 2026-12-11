#!/usr/bin/env python3
"""Check rank from one-root decompositions of shifted targets on a toy group.

The rows encode decompositions of Q+jG, with j known. This tests whether
target shifts can replace the known-log anchor in the relation system. It is
only a cyclic-group rank diagnostic; it says nothing about P-256 solver cost.
"""

import json
import random
import statistics
from pathlib import Path

from audit_batched_root_rank_toy import (
    BASES,
    BASE_SIZE,
    ORDER,
    SEED,
    SUMMANDS,
    is_prime,
    matrix_rank,
    relation_row,
    solve_mod,
    target_rows,
)


TRIALS_PER_BASE = 20
MAX_QUERIES = 4 * BASE_SIZE + 20


def run_trial(rows_by_target, target_log, rng):
    matrix = []
    rhs = []
    queries = misses = 0
    offsets = rng.sample(range(1, ORDER), MAX_QUERIES)
    for offset in offsets:
        queries += 1
        target = (target_log + offset) % ORDER
        roots = rows_by_target[target]
        if not roots:
            misses += 1
            continue
        support, signs = rng.choice(roots)
        matrix.append(relation_row(support, signs) + [ORDER - 1])
        rhs.append(offset)
        rank = matrix_rank(matrix, BASE_SIZE + 1)
        if rank == BASE_SIZE + 1:
            solution = solve_mod(matrix, rhs, BASE_SIZE + 1)
            if solution is None or solution[-1] != target_log:
                raise ArithmeticError("full-rank shifted rows did not recover Q")
            if any(
                sum(a * b for a, b in zip(row, solution)) % ORDER != value
                for row, value in zip(matrix, rhs)
            ):
                raise ArithmeticError("recovered solution fails a relation row")
            return {
                "queries": queries,
                "misses": misses,
                "rows": len(matrix),
                "rank": rank,
                "recovery_verified": True,
            }
    return {
        "queries": queries,
        "misses": misses,
        "rows": len(matrix),
        "rank": matrix_rank(matrix, BASE_SIZE + 1),
        "recovery_verified": False,
    }


def summarize(records):
    return {
        "trials": len(records),
        "all_recoveries_verified": all(row["recovery_verified"] for row in records),
        "mean_queries_to_full_rank": statistics.mean(
            row["queries"] for row in records
        ),
        "median_queries_to_full_rank": statistics.median(
            row["queries"] for row in records
        ),
        "mean_rows_at_full_rank": statistics.mean(
            row["rows"] for row in records
        ),
        "mean_misses_before_full_rank": statistics.mean(
            row["misses"] for row in records
        ),
        "max_queries": max(row["queries"] for row in records),
    }


def build_report():
    if not is_prime(ORDER):
        raise ArithmeticError("toy group order must be prime")
    rng = random.Random(SEED ^ 0x51F7)
    records = []
    base_summaries = []
    for base_index in range(BASES):
        base = rng.sample(range(1, (ORDER + 1) // 2), BASE_SIZE)
        rows_by_target = target_rows(base)
        nonempty = sum(bool(rows) for rows in rows_by_target)
        before = len(records)
        for _ in range(TRIALS_PER_BASE):
            records.append(run_trial(
                rows_by_target,
                rng.randrange(ORDER),
                rng,
            ))
        base_summaries.append({
            "base_index": base_index,
            "nonempty_target_fraction": nonempty / ORDER,
            "trials": summarize(records[before:]),
        })
    return {
        "status": "toy_shifted_target_rank_diagnostic_not_an_ecdlp_attack",
        "group": f"Z/{ORDER}Z",
        "group_order_is_prime": True,
        "summands": SUMMANDS,
        "unknown_factor_base_logs": BASE_SIZE,
        "unknown_target_log": True,
        "base_count": BASES,
        "trials_per_base": TRIALS_PER_BASE,
        "seed": SEED ^ 0x51F7,
        "relation_model": (
            "For each known offset j, query one signed m-sum of Q+jG and use "
            "sum(sign_i*log(P_i))-log(Q)=j over F_ORDER. No known-log anchor "
            "decomposition is added."
        ),
        "one_root_per_shifted_target": summarize(records),
        "base_summaries": base_summaries,
        "scope_limit": (
            "This validates rank and scalar recovery only for random bases in "
            "a small abstract cyclic group with exhaustive support tables. It "
            "does not model elliptic-curve coordinate structure, target "
            "coverage at P-256, or the cost of finding a witness."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_shifted_target_rank_toy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "one_root_per_shifted_target": report[
            "one_root_per_shifted_target"
        ],
        "mean_nonempty_target_fraction": statistics.mean(
            row["nonempty_target_fraction"]
            for row in report["base_summaries"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
