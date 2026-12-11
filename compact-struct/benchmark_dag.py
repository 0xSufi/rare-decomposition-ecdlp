#!/usr/bin/env python3
"""Benchmark hash-consed DAG evaluation against inline modular arithmetic."""

import argparse
import json
import statistics
import time

from cpu_engine import MASK, splitmix64
from dag import ADD, MUL, POW_VAR, REDUCE, HashConsedDag


def build_candidate_dag(p, g, h):
    dag = HashConsedDag(p)
    base_g = dag.constant(g)
    base_h = dag.constant(h)
    exponent_a = dag.variable("a")
    exponent_b = dag.variable("b")
    left = dag.add(POW_VAR, (base_g, exponent_a))
    right = dag.add(POW_VAR, (base_h, exponent_b))
    return dag, dag.add(REDUCE, (dag.add(MUL, (left, right)),))


def collect(mode, p, g, h, candidates, seed):
    order = p - 1
    started = time.perf_counter()
    if mode == "inline":
        values = [None] * candidates
        for index in range(candidates):
            state = splitmix64((seed + index * 0x9e3779b97f4a7c15) & MASK)
            a = state % order
            state = splitmix64((state + 1) & MASK)
            b = state % order
            values[index] = pow(g, a, p) * pow(h, b, p) % p
        return values, time.perf_counter() - started
    dag, expression = build_candidate_dag(p, g, h)
    candidate = dag.compile_callable(expression)
    values = [None] * candidates
    for index in range(candidates):
        state = splitmix64((seed + index * 0x9e3779b97f4a7c15) & MASK)
        a = state % order
        state = splitmix64((state + 1) & MASK)
        b = state % order
        values[index] = candidate(a, b)
    return values, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=2311)
    parser.add_argument("--g", type=int, default=3)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--candidates", type=int, default=4096)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", default="benchmark_dag.json")
    args = parser.parse_args()
    if min(args.candidates, args.trials) < 1:
        parser.error("candidates and trials must be positive")

    records = []
    for trial in range(args.trials):
        seed = args.seed + trial
        inline, inline_seconds = collect("inline", args.p, args.g, args.h,
                                         args.candidates, seed)
        dag_values, dag_seconds = collect("dag", args.p, args.g, args.h,
                                          args.candidates, seed)
        mismatch = sum(a != b for a, b in zip(inline, dag_values))
        records.append({
            "trial": trial, "seed": seed, "candidates": args.candidates,
            "inline_seconds": inline_seconds, "dag_seconds": dag_seconds,
            "speedup_inline_over_dag": inline_seconds / max(dag_seconds, 1e-12),
            "mismatch": mismatch, "false": int(mismatch != 0),
        })
        print(f"trial {trial}: inline={inline_seconds:.3f}s "
              f"DAG={dag_seconds:.3f}s mismatch={mismatch}", flush=True)

    summary = {
        "device": "dag-vs-inline",
        "trials": args.trials,
        "median_inline_seconds": statistics.median(r["inline_seconds"] for r in records),
        "median_dag_seconds": statistics.median(r["dag_seconds"] for r in records),
        "median_speedup_inline_over_dag": statistics.median(
            r["speedup_inline_over_dag"] for r in records),
        "false": sum(r["false"] for r in records),
    }
    report = {"status": "complete", "summary": summary, "records": records}
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
