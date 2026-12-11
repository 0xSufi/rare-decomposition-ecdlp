#!/usr/bin/env python3
"""Compare bounded succinct searches with known positive and absent targets.

Reference enumeration establishes ground truth outside the SMT engine; it
is separately timed and never supplies points or witnesses to that engine.
Rows marked unknown are unresolved, not absent and not successful solves.
"""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import z3

from coordinate_oracle import CoordinateOracle, PROFILES, random_bases
from relation_oracle import Arithmetic, Curve, CURVES, FourSumOracle
from toy_experiment import add, mul


def write_summary(records, path):
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$p$ & $r$ & Decisive / queries & Unresolved & AST nodes \\", r"\midrule"]
    for p in sorted({int(row["p"]) for row in records}):
        selected = [row for row in records if int(row["p"]) == p]
        decided = sum(row["status"] != "unknown" for row in selected)
        sizes = [int(row["ast_nodes"]) for row in selected]
        lines.append(f"{p:,} & {int(selected[0]['order']):,} & {decided}/{len(selected)} & "
                     f"{len(selected)-decided} & {min(sizes)}--{max(sizes)}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--max-bits", type=int, default=13)
    parser.add_argument("--output", type=Path, default=Path("data/coordinate_benchmark.csv"))
    parser.add_argument("--details", type=Path, default=Path("data/coordinate_benchmark.json"))
    parser.add_argument("--latex-table", type=Path, default=Path("data/coordinate_benchmark_table.tex"))
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error("--query-ms must be positive")
    curves = (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))) + CURVES[:3]
    records = []
    fields = ["p", "order", "field_bits", "expected_size", "base_sizes", "seed", "profile",
              "target_kind", "truth", "status", "verified", "query_ms_budget", "build_seconds",
              "query_seconds", "reference_setup_seconds", "reference_query_seconds", "ast_nodes",
              "field_products", "sat_conflicts_delta", "sat_decisions_delta", "reason", "z3_version"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for curve in curves:
            if curve.p.bit_length() > args.max_bits:
                continue
            size = max(1, int(curve.order**0.2))
            rng = random.Random(args.seed)
            reference_start = time.perf_counter()
            seed_attempts = 0
            while True:
                bases = random_bases(curve, size, rng)
                expanded = [base.enumerate(curve) for base in bases]
                seed_attempts += 1
                if all(expanded):
                    break
            baseline = FourSumOracle(Arithmetic(curve), expanded, "table")
            reference_setup = time.perf_counter()-reference_start
            positive = None
            for base in expanded:
                positive = add(positive, base[0], curve.p, curve.a)
            negative = next((mul(i, curve.generator, curve.p, curve.a) for i in range(curve.order)
                             if mul(i, curve.generator, curve.p, curve.a) not in baseline.table), "full")
            targets = [("positive", positive)]
            if negative != "full":
                targets.append(("absent", negative))
            for profile in args.profiles:
                oracle = CoordinateOracle(curve, bases, timeout_ms=args.query_ms,
                                          random_seed=args.seed, **PROFILES[profile])
                previous, previous_generation = {}, 0
                for kind, target in targets:
                    reference_start = time.perf_counter()
                    truth = "sat" if baseline.decompose(target) is not None else "unsat"
                    reference_query = time.perf_counter()-reference_start
                    result = oracle.decompose(target)
                    if result["status"] != "unknown" and result["status"] != truth:
                        raise AssertionError("constraint result contradicts exhaustive ground truth")
                    stats = result["statistics"]
                    if result["solver_generation"] != previous_generation:
                        previous = {}
                    row = dict(p=curve.p, order=curve.order, field_bits=curve.p.bit_length(), expected_size=size,
                               base_sizes="/".join(str(len(base)) for base in expanded), seed=args.seed,
                               profile=profile, target_kind=kind, truth=truth, status=result["status"],
                               verified=int(result["status"] == truth), query_ms_budget=args.query_ms,
                               build_seconds=oracle.build_seconds, query_seconds=result["seconds"],
                               reference_setup_seconds=reference_setup, reference_query_seconds=reference_query,
                               ast_nodes=oracle.ast_nodes, field_products=oracle.field.products,
                               sat_conflicts_delta=stats.get("sat conflicts", 0)-previous.get("sat conflicts", 0),
                               sat_decisions_delta=stats.get("sat decisions", 0)-previous.get("sat decisions", 0),
                               reason=result["reason"], z3_version=z3.get_version_string())
                    previous = stats
                    previous_generation = result["solver_generation"]
                    writer.writerow(row)
                    handle.flush()
                    records.append(dict(row, curve=asdict(curve), target=target, result=result,
                                        hashes=[asdict(base) for base in bases], seed_attempts=seed_attempts))
                    print(f"p={curve.p:4d} {profile:10s} {kind:8s}: {result['status']:7s} "
                          f"{result['seconds']:.3f}s, {oracle.ast_nodes} AST nodes", flush=True)
    args.details.parent.mkdir(parents=True, exist_ok=True)
    args.details.write_text(json.dumps(dict(complete=True, records=records), indent=2)+"\n")
    write_summary(records, args.latex_table)
    print(f"verified decisive results: {sum(r['verified'] for r in records)}/{len(records)}; "
          f"unresolved: {sum(r['status'] == 'unknown' for r in records)}")


if __name__ == "__main__":
    main()
