#!/usr/bin/env python3
"""Paired ECDLP benchmark: BRDG collection versus Pollard collision and BSGS."""

import argparse
import json
import math
import statistics
import time

from collision_oracle import solve_collision
from ecdlp_engine import collect_relations, solve_collection
from relation_oracle import Arithmetic, bsgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--a", type=int, required=True)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--gx", type=int, required=True)
    parser.add_argument("--gy", type=int, required=True)
    parser.add_argument("--secret", type=int, required=True,
                        help="instance generator only; not given to oracle")
    parser.add_argument("--expected-size", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument("--max-unknowns", type=int, default=4)
    parser.add_argument("--query-ms", type=int, default=10000)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", default="benchmark_ecdlp.json")
    args = parser.parse_args()
    if min(args.order, args.trials, args.max_attempts, args.max_unknowns,
          args.expected_size, args.query_ms) < 1:
        parser.error("all sizes and budgets must be positive")
    from relation_oracle import Curve
    curve = Curve(args.p, args.a, args.b, args.order, (args.gx, args.gy))
    arithmetic = Arithmetic(curve)
    target = arithmetic.mul(args.secret % args.order, curve.generator)
    records = []
    for trial in range(args.trials):
        seed = args.seed + trial
        collection = collect_relations(
            curve, target, args.expected_size, args.max_attempts, seed,
            max_unknowns=args.max_unknowns, timeout_ms=args.query_ms)
        solve_started = time.perf_counter()
        result = solve_collection(curve, target, collection)
        solve_seconds = time.perf_counter() - solve_started
        records.append({
            "device": "brdg", "trial": trial, "seed": seed,
            "seconds": collection["seconds"] + solve_seconds,
            "collection_seconds": collection["seconds"],
            "solve_seconds": solve_seconds,
            "verified_relations": len(collection["rows"]),
            "false_relations": collection["stats"]["verification_failures"],
            "scalar": result["scalar"],
            "status": "complete" if result["scalar"] == args.secret else "incomplete",
        })

        collision = solve_collision(curve, target, seed=seed,
                                    max_steps=int(math.isqrt(args.order)*8)+1000,
                                    max_restarts=32, timeout_seconds=30)
        records.append({
            "device": "rho", "trial": trial, "seed": seed,
            "seconds": collision["seconds"],
            "collection_seconds": collision["seconds"],
            "solve_seconds": 0.0,
            "verified_relations": 1 if collision["status"] == "recovered" else 0,
            "false_relations": 0 if collision["status"] == "recovered" else 1,
            "scalar": collision["certificate"]["scalar"] if collision["status"] == "recovered" else None,
            "status": collision["status"],
        })

        baby_started = time.perf_counter()
        baby = bsgs(curve, target)
        records.append({
            "device": "bsgs", "trial": trial, "seed": seed,
            "seconds": time.perf_counter() - baby_started,
            "collection_seconds": baby.get("counts", {}).get("preprocessing_group_additions", 0),
            "solve_seconds": 0.0,
            "verified_relations": 1 if baby["scalar"] == args.secret else 0,
            "false_relations": 0 if baby["scalar"] == args.secret else 1,
            "scalar": baby["scalar"],
            "status": "complete" if baby["scalar"] == args.secret else "incomplete",
        })

    summary = []
    for device in ("brdg", "rho", "bsgs"):
        selected = [r for r in records if r["device"] == device]
        summary.append({
            "device": device,
            "trials": len(selected),
            "median_seconds": statistics.median(r["seconds"] for r in selected),
            "median_verified_relations": statistics.median(r["verified_relations"] for r in selected),
            "false_relations": sum(r["false_relations"] for r in selected),
            "solved": sum(r["scalar"] == args.secret for r in selected),
        })
    report = {"status": "complete", "summary": summary, "records": records}
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
