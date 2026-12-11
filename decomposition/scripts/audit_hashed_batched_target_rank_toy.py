#!/usr/bin/env python3
"""Toy rank check for one hash-filtered batch of shifted-target relations.

The batch collects every m-sum for Q+jG over a short tag interval, keeps a
random fifth-power fraction using an affine hash, and solves for all base logs
and log(Q) at once. This is a cyclic-group diagnostic, not an ECC solver test.
"""

import json
import random
import statistics
from pathlib import Path

from audit_batched_root_rank_toy import (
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


BASES = 10
TRIALS_PER_BASE = 20
HASH_INDEX = 5
HASH_TESTS = 1
TAG_COUNT = 8 * BASE_SIZE


def collect_batch(rows_by_target, target_log, rng):
    pool = []
    for offset in range(TAG_COUNT):
        target = (target_log + offset) % ORDER
        for support, signs in rows_by_target[target]:
            row = relation_row(support, signs)
            pool.append((row, offset))

    if len(pool) != len(set((tuple(row), offset) for row, offset in pool)):
        raise ArithmeticError("batch relation keys are not distinct")

    # A random affine form on the relation vector and public tag is pairwise
    # independent on distinct keys. Keep its fifth-power subgroup.
    affine = [rng.randrange(ORDER) for _ in range(BASE_SIZE + 2)]
    exponent = (ORDER - 1) // HASH_INDEX
    matrix = []
    rhs = []
    accepted_tags = set()
    for row, offset in pool:
        value = (
            affine[-1]
            + sum(a * b for a, b in zip(affine[:BASE_SIZE], row))
            + affine[BASE_SIZE] * offset
        ) % ORDER
        if pow(value, exponent, ORDER) != 1:
            continue
        matrix.append(row + [ORDER - 1])
        rhs.append(offset)
        accepted_tags.add(offset)

    rank = matrix_rank(matrix, BASE_SIZE + 1)
    recovered = False
    if rank == BASE_SIZE + 1:
        solution = solve_mod(matrix, rhs, BASE_SIZE + 1)
        recovered = solution is not None and solution[-1] == target_log
        if recovered and any(
            sum(a * b for a, b in zip(row, solution)) % ORDER != value
            for row, value in zip(matrix, rhs)
        ):
            raise ArithmeticError("recovered solution fails a filtered relation")
    return {
        "raw_roots": len(pool),
        "accepted_rows": len(matrix),
        "accepted_target_tags": len(accepted_tags),
        "rank": rank,
        "recovery_verified": recovered,
    }


def summarize(records):
    return {
        "trials": len(records),
        "all_recoveries_verified": all(row["recovery_verified"] for row in records),
        "mean_raw_roots": statistics.mean(row["raw_roots"] for row in records),
        "mean_accepted_rows": statistics.mean(
            row["accepted_rows"] for row in records
        ),
        "median_accepted_rows": statistics.median(
            row["accepted_rows"] for row in records
        ),
        "mean_accepted_target_tags": statistics.mean(
            row["accepted_target_tags"] for row in records
        ),
        "mean_rank": statistics.mean(row["rank"] for row in records),
    }


def build_report():
    if not is_prime(ORDER) or (ORDER - 1) % HASH_INDEX:
        raise ArithmeticError("toy field/order assumptions failed")
    rng = random.Random(SEED ^ 0x5B_A7_C4)
    records = []
    base_summaries = []
    for base_index in range(BASES):
        base = rng.sample(range(1, (ORDER + 1) // 2), BASE_SIZE)
        rows_by_target = target_rows(base)
        before = len(records)
        for _ in range(TRIALS_PER_BASE):
            records.append(collect_batch(
                rows_by_target,
                rng.randrange(ORDER),
                rng,
            ))
        base_summaries.append({
            "base_index": base_index,
            "trials": summarize(records[before:]),
        })
    return {
        "status": "toy_hashed_batch_rank_diagnostic_not_an_ecdlp_attack",
        "group": f"Z/{ORDER}Z",
        "group_order_is_prime": True,
        "summands": SUMMANDS,
        "unknown_factor_base_logs": BASE_SIZE,
        "unknown_target_log": True,
        "tag_count": TAG_COUNT,
        "hash": {
            "index": HASH_INDEX,
            "tests": HASH_TESTS,
            "criterion": "random affine form lies in the fifth-power subgroup",
            "toy_hash_key": (
                "signed factor-base relation-row coordinates plus the public "
                "shift tag; this stands in for the distinct RR-section/target "
                "keys of the P-256 formulation"
            ),
            "acceptance_probability": ((ORDER - 1) // HASH_INDEX) / ORDER,
        },
        "relation_model": (
            "Each retained decomposition of Q+jG contributes "
            "sum(sign_i*log(P_i))-log(Q)=j over F_ORDER."
        ),
        "batch_results": summarize(records),
        "base_summaries": base_summaries,
        "scope_limit": (
            "The toy enumerates all decompositions and filters an already-built "
            "list. It validates only rank behavior after batch thinning; it "
            "does not construct or solve the P-256 RR batch system, prove its "
            "root counts, or measure solver cost."
        ),
    }


def main():
    report = build_report()
    output = Path("data/p256_hashed_batched_target_rank_toy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "batch_results": report["batch_results"],
    }, indent=2))


if __name__ == "__main__":
    main()
