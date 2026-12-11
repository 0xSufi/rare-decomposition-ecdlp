#!/usr/bin/env python3
"""Try a witness-producing eight-leaf Semaev solve on a tiny curve.

The system uses a binary tree of seven S3 equations and eight tiny interval
factor bases. It checks exact model completeness on the toy curve only; it is
not a P-256 S8 cost estimate.
"""

import itertools
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elimination_oracle import (
    find_msolve,
    format_polynomial,
    interval_polynomial,
    parse_parametrization,
    rational_models,
    run_msolve,
    s3_terms,
)
from relation_oracle import Arithmetic, CURVES
from s3_common import IntervalBase


CURVE = CURVES[0]  # p=509, prime group order 541
VARIABLES = tuple([f"x{i}" for i in range(8)] + [f"t{i}" for i in range(6)])
SEED = 0x58E8
WIDTH = 2
TIMEOUT_SECONDS = 30


def make_bases():
    rng = random.Random(SEED)
    if WIDTH == 1:
        valid_x = [x for x in range(CURVE.p)
                   if IntervalBase(x, x+1).representatives(CURVE)]
        return tuple(IntervalBase(x, x+1) for x in rng.sample(valid_x, 8))
    for _ in range(10000):
        blocks = rng.sample(range(CURVE.p // WIDTH), 8)
        bases = tuple(IntervalBase(i*WIDTH, (i+1)*WIDTH) for i in blocks)
        if all(base.representatives(CURVE) for base in bases):
            return bases
    raise RuntimeError("could not find eight nonempty disjoint intervals")


def tree_models(bases):
    """Enumerate distinct affine tree models indexed by target x-coordinate."""
    arithmetic = Arithmetic(CURVE)
    signed = []
    for base in bases:
        values = []
        for x, y in base.representatives(CURVE):
            point = (x, y)
            values.append(point)
            values.append(arithmetic.neg(point))
        signed.append(values)

    models = {}
    for points in itertools.product(*signed):
        pairs = [
            arithmetic.add(points[0], points[1]),
            arithmetic.add(points[2], points[3]),
            arithmetic.add(points[4], points[5]),
            arithmetic.add(points[6], points[7]),
        ]
        if any(point is None for point in pairs):
            continue
        halves = [arithmetic.add(pairs[0], pairs[1]),
                  arithmetic.add(pairs[2], pairs[3])]
        if any(point is None for point in halves):
            continue
        target = arithmetic.add(halves[0], halves[1])
        if target is None:
            continue
        leaf_x = tuple(point[0] for point in points)
        middle_x = tuple(point[0] for point in pairs + halves)
        models.setdefault(target[0], set()).add(leaf_x + middle_x)
    return models


def build_system(bases, target_x):
    equations = [
        interval_polynomial(base, i, CURVE.p, VARIABLES)
        for i, base in enumerate(bases)
    ]
    for args in (
        ("x0", "x1", "t0"), ("x2", "x3", "t1"),
        ("x4", "x5", "t2"), ("x6", "x7", "t3"),
        ("t0", "t1", "t4"), ("t2", "t3", "t5"),
        ("t4", "t5", target_x),
    ):
        equations.append(format_polynomial(
            s3_terms(CURVE, args, VARIABLES), CURVE.p, VARIABLES
        ))
    return ",".join(VARIABLES)+"\n"+str(CURVE.p)+"\n"+",\n".join(equations)+"\n"


def main():
    global WIDTH, TIMEOUT_SECONDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--timeout-seconds", type=int, default=TIMEOUT_SECONDS)
    parser.add_argument("--target-selection", choices=("min", "median", "max"),
                        default="max")
    args = parser.parse_args()
    if args.width < 1 or args.timeout_seconds < 1:
        parser.error("width and timeout must be positive")
    WIDTH, TIMEOUT_SECONDS = args.width, args.timeout_seconds
    bases = make_bases()
    exact = tree_models(bases)
    nonempty = [(target_x, roots) for target_x, roots in exact.items() if roots]
    if not nonempty:
        raise RuntimeError("no affine eight-leaf target models in selected bases")
    if args.target_selection == "min":
        target_x, expected = min(nonempty, key=lambda item: (len(item[1]), item[0]))
    elif args.target_selection == "max":
        target_x, expected = max(nonempty, key=lambda item: (len(item[1]), -item[0]))
    else:
        ordered_counts = sorted(len(roots) for _target, roots in nonempty)
        median_count = ordered_counts[len(ordered_counts)//2]
        target_x, expected = min(
            nonempty, key=lambda item: (abs(len(item[1])-median_count), item[0])
        )
    binary = find_msolve()
    source = build_system(bases, target_x)
    solved = run_msolve(
        binary, source, CURVE.p, VARIABLES, TIMEOUT_SECONDS, SEED
    )
    record = {
        "status": solved["status"],
        "target_x": target_x,
        "expected_tree_models": len(expected),
        "algebraic_degree": 0,
        "rational_roots_returned": 0,
        "all_roots_match_exact_reference": None,
        "all_roots_verified": None,
        "solver_reason": solved.get("reason", ""),
        "msolve_seconds": solved.get("seconds"),
        "formula_bytes": solved.get("formula_bytes"),
        "solver_statistics": solved.get("statistics", {}),
    }
    if solved["status"] == "solved":
        parametrization = solved["parametrization"]
        roots = rational_models(parametrization, CURVE.p) if parametrization else []
        returned = {
            tuple(root[name] for name in VARIABLES)
            for root in roots
        }
        record.update(
            algebraic_degree=parametrization["degree"] if parametrization else 0,
            rational_roots_returned=len(roots),
            all_roots_match_exact_reference=(returned == expected),
            all_roots_verified=(returned <= expected),
        )
    report = {
        "status": "toy_s8_binary_tree_solver_diagnostic_not_p256",
        "curve": {
            "p": CURVE.p,
            "a": CURVE.a,
            "b": CURVE.b,
            "group_order": CURVE.order,
        },
        "leaf_count": 8,
        "interval_width": WIDTH,
        "intervals": [[base.lower, base.upper] for base in bases],
        "system_variables": len(VARIABLES),
        "s3_equations": 7,
        "target_models_found": len(nonempty),
        "target_selection": args.target_selection,
        "record": record,
        "scope_limit": (
            "The equations form a binary-tree S8 predicate only on a tiny "
            "p=509 curve and eight tiny intervals. One run does not measure "
            "the P-256 S8 oracle, doubled-base membership cost, target coverage, "
            "or relation-matrix rank."
        ),
    }
    output = Path("data/s8_tree_toy_benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
