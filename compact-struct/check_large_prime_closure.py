#!/usr/bin/env python3
"""Check bounded one/two-large-prime graph closure and scheduler intake."""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from binary_format import RELATION_DTYPE_WIDE
from cuda_harness import filter_singleton_cofactors
from large_prime import (LargePrimeClosure, PromotingLargePrimeClosure,
                         classify_residual, decode_record, verify_closed_row)


P = 2311
G = 3
H = pow(G, 796, P)
FACTOR_BASE = [2, 3, 5, 7, 11, 13]
LOGARITHMS = {pow(G, exponent, P): exponent for exponent in range(P - 1)}


def batch(specifications):
    relations = []
    for coefficients, residual, b in specifications:
        value = residual
        cols = []
        exps = []
        for column, exponent in sorted(coefficients.items()):
            value *= FACTOR_BASE[column] ** exponent
            cols.append(column)
            exps.append(exponent)
        if value >= P:
            raise ValueError("synthetic value exceeds the test field")
        a = LOGARITHMS[value * pow(H, -b, P) % P]
        if pow(G, a, P) * pow(H, b, P) % P != value:
            raise AssertionError("synthetic input does not satisfy its group equation")
        relation = np.zeros(1, dtype=RELATION_DTYPE_WIDE)
        relation[0] = (value, residual, a, b, len(cols),
                       cols + [0] * (64 - len(cols)),
                       exps + [0] * (64 - len(exps)))
        relations.append(relation)
    return {
        "factor_base": FACTOR_BASE,
        "relations": (np.concatenate(relations) if relations
                      else np.zeros(0, dtype=RELATION_DTYPE_WIDE)),
    }


def close(specifications, **budgets):
    closure = LargePrimeClosure(FACTOR_BASE, 1000, **budgets)
    closure.add_batch(batch(specifications))
    for row in closure.rows:
        if not verify_closed_row(row, P, G, H, FACTOR_BASE):
            raise AssertionError(f"closed row failed exact field verification: {row}")
    return closure


def synthetic_checks():
    repeated = [
        ({0: 1}, 17, 1),
        ({1: 1}, 17, 2),
        ({1: 1}, 17, 2),
        ({2: 1}, 1, 3),
        ({2: 1}, 1, 3),
    ]
    closure = close(repeated)
    if (len(closure.rows) != 2 or closure.stats["cycle_relations"] != 1 or
            closure.stats["duplicate_partials"] != 1 or
            closure.stats["duplicate_full_relations"] != 1):
        raise SystemExit(f"single-large-prime elimination/deduplication failed: {closure.stats}")
    columns, rows, stats = filter_singleton_cofactors(
        FACTOR_BASE, closure.rows, len(FACTOR_BASE))
    if columns != FACTOR_BASE or rows != closure.rows or stats["removed_rows"]:
        raise SystemExit(f"closed rows did not survive iterative singleton filtering: {stats}")
    print("repeated single-large-prime relations close exactly and survive singleton filtering")

    closure = close([
        ({0: 1}, 17, 0),
        ({1: 1}, 19, 1),
        ({2: 1}, 17 * 19, 2),
    ])
    if len(closure.rows) != 1 or closure.stats["cycle_relations"] != 1:
        raise SystemExit("mixed root/double-large-prime cycle did not close")
    print("a root-containing triangle emits one exactly verified core relation")

    closure = close([
        ({}, 17 * 19, 0),
        ({}, 19 * 23, 1),
        ({}, 23 * 29, 2),
        ({}, 29 * 17, 3),
    ])
    if len(closure.rows) != 1 or closure.stats["cycle_relations"] != 1:
        raise SystemExit("even double-large-prime cycle did not close")
    print("a four-edge double-large-prime cycle cancels every large prime exactly")

    closure = close([
        ({0: 1}, 17 * 19, 0),
        ({1: 1}, 19 * 23, 1),
        ({2: 1}, 23 * 17, 2),
    ])
    if closure.rows or closure.stats["odd_cycles"] != 1:
        raise SystemExit("a non-cancelling odd double-large-prime cycle was not rejected")
    print("an odd pure double-large-prime cycle is rejected instead of fabricating a row")

    closure = close([
        ({0: 1}, 17 * 17, 0),
        ({1: 1}, 17, 1),
        ({2: 1}, 17 * 17, 2),
    ])
    if (len(closure.rows) != 1 or closure.stats["repeated_large_primes"] != 2 or
            closure.stats["single_large_prime"] != 3 or
            closure.stats["uncancelled_cycles"] != 1 or
            closure.stats["cycle_relations"] != 1):
        raise SystemExit(f"repeated-prime root closure failed: {closure.stats}")
    print("repeated-prime root edges cancel exactly and reject mixed non-cancelling cycles")
    malformed = batch([({0: 1}, 17, 0)])
    malformed["relations"][0]["cofactor"] = 19
    closure = LargePrimeClosure(FACTOR_BASE, 1000)
    closure.add_batch(malformed)
    if closure.stats["invalid_records"] != 1 or closure.rows:
        raise SystemExit("integer residual corruption was not rejected")
    factors, reason, _ = classify_residual(101 * 103, 1000, 13, 1)
    if factors is not None or reason != "factor_work_exhausted":
        raise SystemExit("bounded residual factoring ignored its work cap")
    print("malformed and over-work residual records are rejected")

    closure = close([({0: 1}, 17, 0), ({1: 1}, 19, 1)], max_edges=1)
    if len(closure.edges) != 1 or closure.stats["discarded_edges"] != 1:
        raise SystemExit("partial-edge capacity was not enforced")
    closure = close([({0: 1}, 17 * 19, 0)], max_vertices=2)
    if closure.edges or closure.stats["discarded_vertices"] != 1 or len(closure.vertices) != 1:
        raise SystemExit("vertex capacity was not enforced atomically")
    closure = close([({0: 1}, 1, 0), ({1: 1}, 1, 1)], max_relations=1)
    if len(closure.rows) != 1 or closure.stats["discarded_relations"] != 1:
        raise SystemExit("closed-relation capacity was not enforced")
    closure = close([({0: 1}, 17, 0), ({1: 1}, 17, 1)], max_cycle_length=1)
    if closure.rows or closure.stats["long_cycles"] != 1 or len(closure.edges) != 2:
        raise SystemExit("cycle-length bound was not enforced")
    print("edge, vertex, relation, cycle-length, and factor-work bounds are enforced")


def promotion_checks():
    p, g = 10007, 5
    factor_base = FACTOR_BASE
    h = pow(g, 796, p)
    logarithms = {pow(g, exponent, p): exponent for exponent in range(p - 1)}
    specifications = [({0: 1}, 17, 0), ({1: 1}, 17 * 19 * 23, 1),
                      ({2: 1}, 19 * 23, 2)]
    relations = []
    for coefficients, residual, b in specifications:
        value = residual
        cols, exps = [], []
        for column, exponent in sorted(coefficients.items()):
            value *= factor_base[column] ** exponent
            cols.append(column)
            exps.append(exponent)
        a = logarithms[value * pow(h, -b, p) % p]
        relation = np.zeros(1, dtype=RELATION_DTYPE_WIDE)
        relation[0] = (value, residual, a, b, len(cols),
                       cols + [0] * (64 - len(cols)),
                       exps + [0] * (64 - len(exps)))
        relations.append(relation)
    closure = PromotingLargePrimeClosure(factor_base, 1000, max_promotions=1)
    closure.add_batch({"factor_base": factor_base,
                       "relations": np.concatenate(relations)})
    if closure.rows:
        raise SystemExit("triple residual was accepted before promotion")
    closure.promote()
    if (closure.promotions != 1 or closure.promotion_passes != 1 or
            closure.stats["cycle_relations"] != 1 or len(closure.rows) != 2 or
            17 not in closure.factor_base):
        raise SystemExit(f"bounded factor-base promotion failed: {closure.stats}")
    for row in closure.rows:
        if not verify_closed_row(row, p, g, h, closure.factor_base):
            raise SystemExit(f"promoted relation failed exact verification: {row}")
    graph = closure.graph_snapshot()
    if graph["factor_base"][-1] != "17" or not graph["latest_cycle"]["closed"]:
        raise SystemExit("promoted graph telemetry is inconsistent")
    print("bounded promotion rebuilt and verified one cycle from a deferred triple residual")


def scheduler_check():
    output = os.path.join(tempfile.mkdtemp(), "large_prime_scheduler.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cpu",
        "--p", str(P), "--g", str(G), "--h", str(H), "--secret", "796",
        "--group-order", "2310", "--order-factors", "2,3,5,7,11",
        "--bound", "13", "--large-prime-bound", "100",
        "--large-prime-max-factor-steps", "1000", "--filter-singleton-cofactors",
        "--candidates", "4096", "--batch-size", "256", "--max-pending", "1",
        "--max-columns", "256", "--output", output,
    ], check=True, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        report = json.load(handle)
    graph = report["large_prime"]
    if (report["status"] != "complete" or report["scalar"] != 796 or
            not report["match"] or report["false_relations"] or
            graph["cycle_relations"] < 1 or
            report["singleton_filter"]["output_rows"] != report["verified_relations"]):
        raise SystemExit(f"scheduler graph-closure control failed: {report}")
    print(f"scheduler recovered scalar 796 from {report['verified_relations']} closed rows "
          f"({graph['cycle_relations']} graph cycles), with zero false relations")
    promoted_output = os.path.join(tempfile.mkdtemp(), "large_prime_promoted_scheduler.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cpu",
        "--p", str(P), "--g", str(G), "--h", str(H), "--secret", "796",
        "--group-order", "2310", "--order-factors", "2,3,5,7,11",
        "--bound", "13", "--large-prime-bound", "100", "--large-prime-promote",
        "--large-prime-max-factor-steps", "1000", "--filter-singleton-cofactors",
        "--candidates", "4096", "--batch-size", "256", "--max-pending", "1",
        "--max-columns", "256", "--output", promoted_output,
    ], check=True, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(promoted_output) as handle:
        promoted = json.load(handle)
    if (promoted["scalar"] != 796 or not promoted["match"] or
            promoted["false_relations"] or promoted["large_prime"]["promotions"] < 1):
        raise SystemExit(f"scheduler factor-base promotion failed: {promoted}")
    print(f"promotion scheduler recovered scalar 796 with "
          f"{promoted['large_prime']['promotions']} promoted columns")


def main():
    synthetic_checks()
    promotion_checks()
    scheduler_check()
    print("large-prime graph closure checks passed")


if __name__ == "__main__":
    main()
