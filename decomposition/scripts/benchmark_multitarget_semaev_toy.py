#!/usr/bin/env python3
"""Benchmark target batching by adding a target-coordinate vanishing polynomial.

On a small prime-field curve, replace the fixed target x-coordinate in an
S_5 system by a variable constrained to a chosen set of M target x-values.
The exact signed-sum reference verifies every returned model. This measures
only toy F4 scaling and does not imply a P-256 batch cost.
"""

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elimination_oracle import (
    VARIABLES, find_msolve, format_polynomial, interval_polynomial,
    rational_models, run_msolve, s3_terms,
)
from relation_oracle import Arithmetic, CURVES
from s3_common import lift_s3, random_intervals


CURVE = CURVES[0]  # p=509, prime group order 541
WIDTH = 8
BASE_SEED = 73
BATCH_SIZES = (1, 2, 4, 8)
BATCH_VARIABLES = VARIABLES + ("xR",)


def exact_models_by_target_x(curve, bases):
    arithmetic = Arithmetic(curve)
    signed_bases = []
    for base in bases:
        signed_bases.append([
            (point if sign == 1 else arithmetic.neg(point), point[0])
            for point in base.representatives(curve)
            for sign in (1, -1)
        ])

    models = {}
    target_points = {}
    for summands in itertools.product(*signed_bases):
        points = [point for point, _x in summands]
        left = arithmetic.add(points[0], points[1])
        right = arithmetic.add(points[2], points[3])
        target = arithmetic.add(left, right)
        if target is None or left is None or right is None:
            continue
        target_x = target[0]
        key = tuple(x for _point, x in summands) + (left[0], right[0])
        models.setdefault(target_x, set()).add(key)
        target_points.setdefault(
            target_x, (target_x, min(target[1], -target[1] % curve.p))
        )
    return models, target_points


def select_target_x_values(models, maximum):
    counts = [(len(roots), x) for x, roots in models.items()]
    mean = sum(count for count, _x in counts) / len(counts)
    ranked = sorted(counts, key=lambda pair: (abs(pair[0]-mean), pair[1]))
    return [x for _count, x in ranked[:maximum]]


def vanishing_polynomial(roots, index, variables, p):
    coefficients = [1]
    for root in roots:
        product = [0] * (len(coefficients) + 1)
        for degree, coefficient in enumerate(coefficients):
            product[degree] = (product[degree] - root*coefficient) % p
            product[degree+1] = (product[degree+1] + coefficient) % p
        coefficients = product
    terms = {}
    for degree, coefficient in enumerate(coefficients):
        powers = [0] * len(variables)
        powers[index] = degree
        terms[tuple(powers)] = coefficient
    return format_polynomial(terms, p, variables)


def formula(curve, bases, target_x_values):
    variables = BATCH_VARIABLES
    equations = [
        interval_polynomial(base, i, curve.p, variables)
        for i, base in enumerate(bases)
    ]
    equations.extend(
        format_polynomial(s3_terms(curve, arguments, variables), curve.p, variables)
        for arguments in (("x0", "x1", "t0"), ("x2", "x3", "t1"),
                          ("t0", "t1", "xR"))
    )
    equations.append(vanishing_polynomial(
        target_x_values, variables.index("xR"), variables, curve.p
    ))
    return ",".join(variables)+"\n"+str(curve.p)+"\n"+",\n".join(equations)+"\n"


def benchmark(binary=None, timeout_ms=20000):
    curve = CURVE
    rng = random.Random(BASE_SEED)
    for _ in range(128):
        bases = random_intervals(curve, WIDTH, rng)
        if all(base.representatives(curve) for base in bases):
            break
    else:
        raise RuntimeError("no nonempty disjoint interval bases found")

    exact, target_points = exact_models_by_target_x(curve, bases)
    target_values = select_target_x_values(exact, max(BATCH_SIZES))
    executable = find_msolve(binary)
    records = []
    for size in BATCH_SIZES:
        target_set = target_values[:size]
        expected = sum(len(exact[x]) for x in target_set)
        source = formula(curve, bases, target_set)
        solved = run_msolve(
            executable, source, curve.p, BATCH_VARIABLES,
            timeout_ms/1000, BASE_SEED
        )
        parameterization = solved["parametrization"]
        start = time.perf_counter()
        models = rational_models(parameterization, curve.p)
        factor_seconds = time.perf_counter() - start
        returned_keys = []
        verified = []
        for model in models:
            key = tuple(model[f"x{i}"] for i in range(4)) + (
                model["t0"], model["t1"]
            )
            target_x = model["xR"]
            returned_keys.append((target_x, key))
            if target_x not in target_set:
                verified.append(False)
                continue
            try:
                lift_s3(
                    curve, bases, [model[f"x{i}"] for i in range(4)],
                    [model["t0"], model["t1"]], target_points[target_x]
                )
                verified.append(True)
            except AssertionError:
                verified.append(False)

        actual = {
            (x, key) for x, key in returned_keys
        }
        reference = {
            (x, key) for x in target_set for key in exact[x]
        }
        records.append({
            "batch_size": size,
            "target_x_values": target_set,
            "expected_relation_models": expected,
            "status": solved["status"],
            "algebraic_degree": parameterization["degree"] if parameterization else 0,
            "rational_roots_returned": len(models),
            "all_models_lift_verified": all(verified),
            "root_set_matches_exact_reference": actual == reference,
            "msolve_seconds": solved["seconds"],
            "factor_roots_seconds": factor_seconds,
            "solver_statistics": solved["statistics"],
        })
        print(json.dumps(records[-1], sort_keys=True), flush=True)

    valid = [r for r in records if r["status"] == "solved" and r["rational_roots_returned"]]
    fit_points = [(r["batch_size"], r["msolve_seconds"]) for r in valid]
    mean_roots = sum(len(exact[x]) for x in target_values) / len(target_values)
    return {
        "status": "toy_multitarget_solver_benchmark_not_a_p256_attack",
        "curve": {"p": curve.p, "a": curve.a, "b": curve.b,
                  "group_order": curve.order},
        "interval_width": WIDTH,
        "intervals": [{"lower": b.lower, "upper": b.upper} for b in bases],
        "factor_base_x_orbit_sizes": [
            len(base.representatives(curve)) for base in bases
        ],
        "mean_exact_models_per_selected_target": mean_roots,
        "records": records,
        "log2_solver_time_vs_log2_batch_size_slope": linear_slope(fit_points),
        "scope_limit": (
            "This is msolve/F4 on a p=509, four-leaf S_5 system. It does not "
            "transfer to P-256 or predict S_8 cost; it only checks whether "
            "adding an M-root target-coordinate polynomial batches outputs "
            "sublinearly in this toy setting."
        ),
    }


def linear_slope(points):
    if len(points) < 2:
        return None
    xs = [math.log2(x) for x, _y in points]
    ys = [math.log2(y) for _x, y in points]
    xbar, ybar = sum(xs)/len(xs), sum(ys)/len(ys)
    denominator = sum((x-xbar)**2 for x in xs)
    return sum((x-xbar)*(y-ybar) for x, y in zip(xs, ys)) / denominator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msolve")
    parser.add_argument("--timeout-ms", type=int, default=20000)
    parser.add_argument("--output", type=Path,
                        default=Path("data/multitarget_semaev_toy_benchmark.json"))
    args = parser.parse_args()
    report = benchmark(args.msolve, args.timeout_ms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "batch_sizes": [r["batch_size"] for r in report["records"]],
        "all_solved": all(r["status"] == "solved" for r in report["records"]),
        "all_root_sets_exact": all(
            r["root_set_matches_exact_reference"] for r in report["records"]
            if r["status"] == "solved"
        ),
        "log2_time_vs_batch_slope":
            report["log2_solver_time_vs_log2_batch_size_slope"],
    }, indent=2))


if __name__ == "__main__":
    main()
