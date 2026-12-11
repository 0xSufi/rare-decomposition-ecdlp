#!/usr/bin/env python3
"""Rare-decomposition ECDLP collection using the bounded residual graph."""

import argparse
import json
import random
import time

from hashed_s3_oracle import random_disjoint_bases
from relation_oracle import Arithmetic, Curve, read_instance
from rdg import BoundedResidualDecompositionGraph
from sparse import solve_target_projection


def collect_relations(curve, target, expected_size, max_attempts, seed,
                      cache_bytes=65536, quotient_bits=0, lane=(0, 0),
                      lane_end="lsb", pair_setup=True, max_unknowns=1,
                      timeout_ms=2000):
    order = curve.order
    arithmetic = Arithmetic(curve)
    rng = random.Random(seed)
    bases, seed_attempts = random_disjoint_bases(curve, expected_size, rng)
    columns = []
    x_to_index = {}
    for base in bases:
        representatives = base.representatives(curve)
        for point in representatives:
            x_to_index[point[0]] = len(columns)
            columns.append(point)
    oracle = BoundedResidualDecompositionGraph(
        curve, bases, timeout_ms=timeout_ms, seed=seed,
        residual_cache_bytes=cache_bytes, middle_cache_bytes=cache_bytes,
        pair_setup=pair_setup)
    if pair_setup:
        oracle.warm_pairs(16)

    rows = []
    stats = {
        "attempts": 0, "hits": 0, "unsat": 0, "unknown": 0,
        "identity": 0, "verification_failures": 0,
        "seed_attempts": seed_attempts, "reason": "",
    }
    started = time.perf_counter()
    while stats["attempts"] < max_attempts:
        stats["attempts"] += 1
        u = rng.randrange(order)
        v = rng.randrange(order)
        shifted = arithmetic.add(arithmetic.mul(u, curve.generator),
                                 arithmetic.mul(v, target))
        if shifted is None:
            stats["identity"] += 1
            coefficients = {}
        else:
            result = oracle.decompose(shifted, quotient_bits, lane, lane_end)
            if result["status"] == "sat":
                stats["hits"] += 1
                coefficients = {}
                total = None
                for x, sign in zip(result["abscissae"], result["signs"]):
                    index = x_to_index[x]
                    point = columns[index]
                    signed = point if sign == 1 else (point[0], -point[1] % curve.p)
                    total = arithmetic.add(total, signed)
                    value = sign % order
                    if value:
                        coefficients[index] = coefficients.get(index, 0) + value
                if total != shifted:
                    stats["verification_failures"] += 1
                    continue
            elif result["status"] == "unsat":
                stats["unsat"] += 1
                continue
            else:
                stats["unknown"] += 1
                if stats["unknown"] >= max_unknowns:
                    stats["reason"] = "unknown_query_limit"
                    break
                continue

        target_coefficient = (-v) % order
        if target_coefficient:
            coefficients[len(columns)] = coefficients.get(len(columns), 0) + target_coefficient
        expected = arithmetic.mul(u, curve.generator)
        total = None
        for index, coefficient in coefficients.items():
            base = columns[index] if index < len(columns) else target
            total = arithmetic.add(total, arithmetic.mul(coefficient, base))
        if total != expected:
            stats["verification_failures"] += 1
            continue
        rows.append((coefficients, u % order))
        if len(rows) >= len(columns) + 1:
            break

    if not stats["reason"]:
        if len(rows) >= len(columns) + 1:
            stats["reason"] = "complete"
        elif stats["attempts"] >= max_attempts:
            stats["reason"] = "attempt_limit"
        else:
            stats["reason"] = "unknown_query_limit"

    return {
        "columns": columns,
        "rows": rows,
        "stats": stats,
        "seconds": time.perf_counter() - started,
        "state": oracle.state_metadata(),
    }


def solve_collection(curve, target, collection):
    columns = collection["columns"]
    rows = collection["rows"]
    unknowns = len(columns) + 1
    if len(rows) < unknowns:
        return {
            "candidates": 0,
            "verified": 0,
            "scalar": None,
            "reason": "insufficient_relations",
        }
    candidates = solve_target_projection(rows, unknowns, curve.order, len(columns))
    verified = [d for d in candidates if curve.generator is not None and
                Arithmetic(curve).mul(d % curve.order, curve.generator) == target]
    return {
        "candidates": len(candidates),
        "verified": len(verified),
        "scalar": verified[0] if verified else None,
        "reason": "" if verified else "no_verified_projection",
    }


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
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--quotient-bits", type=int, default=0)
    parser.add_argument("--lane", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--lane-end", choices=("lsb", "msb"), default="lsb")
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    curve = Curve(args.p, args.a, args.b, args.order, (args.gx, args.gy))
    arithmetic = Arithmetic(curve)
    target = arithmetic.mul(args.secret % args.order, curve.generator)
    collection = collect_relations(
        curve, target, args.expected_size, args.max_attempts, args.seed,
        quotient_bits=args.quotient_bits, lane=tuple(args.lane),
        lane_end=args.lane_end)
    result = solve_collection(curve, target, collection)
    report = {
        "status": "complete",
        "curve": {"p": curve.p, "a": curve.a, "b": curve.b, "order": curve.order},
        "secret": args.secret,
        "collection": {
            "seconds": collection["seconds"],
            "columns": len(collection["columns"]),
            "rows": len(collection["rows"]),
            "stats": collection["stats"],
        },
        "result": result,
        "match": result["scalar"] == args.secret,
    }
    payload = json.dumps(report, indent=2)
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as handle:
            handle.write(payload + "\n")


if __name__ == "__main__":
    main()
