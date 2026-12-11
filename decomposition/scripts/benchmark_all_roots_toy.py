#!/usr/bin/env python3
"""Measure all-root target solves on a small prime-field elliptic curve.

The exact reference enumerates signed four-summand decompositions, then msolve
solves the corresponding fixed-base S_5 system and returns its full rational
solution set. This calibrates output scaling only on a toy instance; it is not
a P-256 cost model.
"""

import argparse
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elimination_oracle import EliminationOracle, VARIABLES, rational_models, run_msolve
from relation_oracle import Arithmetic, CURVES
from s3_common import lift_s3, random_intervals


CURVE = CURVES[0]  # p=509, prime group order 541
WIDTH = 8
BASE_SEED = 73
TARGET_ROOT_COUNTS = (5, 8, 11, 14, 17, 20, 26)


def exact_target_roots(curve, bases):
    arithmetic = Arithmetic(curve)
    signed_bases = []
    for base in bases:
        points = base.representatives(curve)
        signed_bases.append([
            (point if sign == 1 else arithmetic.neg(point), point[0], sign)
            for point in points
            for sign in (1, -1)
        ])

    roots = {}
    for summands in itertools.product(*signed_bases):
        points = [point for point, _x, _sign in summands]
        left = arithmetic.add(points[0], points[1])
        right = arithmetic.add(points[2], points[3])
        target = arithmetic.add(left, right)
        if target is None or left is None or right is None:
            continue
        # msolve's six-variable system distinguishes different middle
        # abscissae even when the four leaf x-coordinates agree.
        model = tuple(x for _point, x, _sign in summands) + (left[0], right[0])
        roots.setdefault(target, set()).add(model)
    return roots


def choose_targets(root_sets):
    by_count = {}
    for target, roots in root_sets.items():
        by_count.setdefault(len(roots), []).append(target)
    available = sorted(by_count)
    chosen = []
    for requested in TARGET_ROOT_COUNTS:
        actual = min(available, key=lambda count: (abs(count-requested), count))
        target = min(by_count[actual])
        if target not in {row["target"] for row in chosen}:
            chosen.append({
                "requested_root_count": requested,
                "expected_root_count": actual,
                "target": target,
            })
    return chosen


def linear_fit_slope(points):
    if len(points) < 2:
        return None
    xs = [math.log2(x) for x, _y in points]
    ys = [math.log2(y) for _x, y in points]
    xbar, ybar = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((x-xbar)**2 for x in xs)
    return sum((x-xbar)*(y-ybar) for x, y in zip(xs, ys)) / denominator


def benchmark(binary=None, timeout_ms=20000):
    curve = CURVE
    rng = __import__("random").Random(BASE_SEED)
    for _ in range(128):
        bases = random_intervals(curve, WIDTH, rng)
        if all(base.representatives(curve) for base in bases):
            break
    else:
        raise RuntimeError("no nonempty disjoint interval bases found")

    root_sets = exact_target_roots(curve, bases)
    selected = choose_targets(root_sets)
    oracle = EliminationOracle(curve, bases, timeout_ms, BASE_SEED, binary)
    records = []
    for selection in selected:
        target = selection["target"]
        # The target equation depends on the public target; factor-base and
        # lower S_3 equations are identical across this fixed-base sweep.
        source = oracle.formula(target)
        solved = run_msolve(
            oracle.binary, source, curve.p, VARIABLES, timeout_ms/1000, BASE_SEED
        )
        parameterization = solved["parametrization"]
        start = time.perf_counter()
        models = rational_models(parameterization, curve.p)
        factor_seconds = time.perf_counter() - start
        start = time.perf_counter()
        verified = []
        for model in models:
            witness = lift_s3(
                curve, bases, [model[f"x{i}"] for i in range(4)],
                [model["t0"], model["t1"]], target
            )
            verified.append(witness is not None)
        lift_seconds = time.perf_counter() - start
        expected = len(root_sets[target])
        records.append({
            **selection,
            "status": solved["status"],
            "algebraic_degree": parameterization["degree"] if parameterization else 0,
            "rational_roots_returned": len(models),
            "all_roots_verified": all(verified),
            "root_count_matches_exhaustive_reference": len(models) == expected,
            "msolve_seconds": solved["seconds"],
            "factor_roots_seconds": factor_seconds,
            "verify_roots_seconds": lift_seconds,
            "solver_statistics": solved["statistics"],
        })
        print(json.dumps(records[-1], sort_keys=True), flush=True)

    fit_points = [
        (record["rational_roots_returned"], record["msolve_seconds"])
        for record in records
        if record["status"] == "solved" and record["rational_roots_returned"] > 0
    ]
    return {
        "status": "toy_solver_scaling_diagnostic_not_a_p256_attack",
        "curve": {
            "p": curve.p,
            "a": curve.a,
            "b": curve.b,
            "group_order": curve.order,
        },
        "interval_width": WIDTH,
        "intervals": [{"lower": b.lower, "upper": b.upper} for b in bases],
        "factor_base_x_orbit_sizes": [
            len(base.representatives(curve)) for base in bases
        ],
        "records": records,
        "log2_solver_time_vs_log2_root_count_slope": linear_fit_slope(fit_points),
        "scope_limit": (
            "The measured exponent is for msolve/F4 on this p=509, four-leaf "
            "S_5 toy system. It does not transfer to a seven-leaf P-256 S_8 "
            "solver; solver complexity, field size, factor-base encoding, and "
            "target-row rank remain different."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msolve")
    parser.add_argument("--timeout-ms", type=int, default=20000)
    parser.add_argument("--output", type=Path,
                        default=Path("data/all_roots_toy_solver_benchmark.json"))
    args = parser.parse_args()
    report = benchmark(args.msolve, args.timeout_ms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    successful = [r for r in report["records"] if r["status"] == "solved"]
    print(json.dumps({
        "output": str(args.output),
        "solved_queries": len(successful),
        "queries": len(report["records"]),
        "all_root_counts_match": all(
            r["root_count_matches_exhaustive_reference"] for r in successful
        ),
        "log2_time_vs_root_count_slope":
            report["log2_solver_time_vs_log2_root_count_slope"],
    }, indent=2))


if __name__ == "__main__":
    main()
