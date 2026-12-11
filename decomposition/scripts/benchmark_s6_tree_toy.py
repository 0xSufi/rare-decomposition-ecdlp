#!/usr/bin/env python3
"""Benchmark a six-summand target solver on the p=509 toy curve.

The system uses a binary tree of S3 equations for six factor-base leaves,
then pins the final sum's x-coordinate to the target. Exhaustive signed-point
enumeration checks the rational affine models exactly. This is a toy solver
diagnostic, not a P-256 runtime estimate.
"""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elimination_oracle import (
    find_msolve,
    format_polynomial,
    interval_polynomial,
    rational_models,
    run_msolve,
    s3_terms,
)
from relation_oracle import Arithmetic, CURVES
from s3_common import IntervalBase


CURVE = CURVES[0]
LEAVES = 6
VARIABLES = tuple([f"x{i}" for i in range(LEAVES)] + [f"t{i}" for i in range(5)])
SEED = 0x563
DEFAULT_WIDTH = 2
DEFAULT_TIMEOUT_SECONDS = 30


def make_bases(width, seed=SEED):
    rng = random.Random(seed)
    if width == 1:
        valid_x = [x for x in range(CURVE.p)
                   if IntervalBase(x, x+1).representatives(CURVE)]
        return tuple(IntervalBase(x, x+1) for x in rng.sample(valid_x, LEAVES))
    for _ in range(10000):
        blocks = rng.sample(range(CURVE.p // width), LEAVES)
        bases = tuple(IntervalBase(i*width, (i+1)*width) for i in blocks)
        if all(base.representatives(CURVE) for base in bases):
            return bases
    raise RuntimeError("could not find six nonempty disjoint intervals")


def enumerate_models(bases):
    arithmetic = Arithmetic(CURVE)
    signed = []
    for base in bases:
        choices = []
        for point in base.representatives(CURVE):
            choices.extend((point, arithmetic.neg(point)))
        signed.append(choices)

    models = {}
    witness_by_model = {}
    for points in itertools.product(*signed):
        pairs = [
            arithmetic.add(points[0], points[1]),
            arithmetic.add(points[2], points[3]),
            arithmetic.add(points[4], points[5]),
        ]
        if any(point is None for point in pairs):
            continue
        first_half = arithmetic.add(pairs[0], pairs[1])
        if first_half is None:
            continue
        target = arithmetic.add(first_half, pairs[2])
        if target is None:
            continue
        leaf_x = tuple(point[0] for point in points)
        tree_x = tuple(point[0] for point in pairs + [first_half, target])
        model = leaf_x + tree_x
        models.setdefault(target[0], set()).add(model)
        witness_by_model.setdefault(model, tuple(points))
    return models, witness_by_model


def build_system(bases, target_x):
    equations = [
        interval_polynomial(base, i, CURVE.p, VARIABLES)
        for i, base in enumerate(bases)
    ]
    for args in (
        ("x0", "x1", "t0"),
        ("x2", "x3", "t1"),
        ("x4", "x5", "t2"),
        ("t0", "t1", "t3"),
        ("t3", "t2", "t4"),
    ):
        equations.append(format_polynomial(
            s3_terms(CURVE, args, VARIABLES), CURVE.p, VARIABLES
        ))
    # Pin x(t4) to the target. This accepts either sign of the target point,
    # which is exactly the sign freedom in the decomposition relation.
    equations.append(f"t4-{target_x}")
    return ",".join(VARIABLES)+"\n"+str(CURVE.p)+"\n"+",\n".join(equations)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--target-selection", choices=("all", "min", "median", "max"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.width < 1 or args.timeout_seconds < 1:
        parser.error("width and timeout must be positive")

    bases = make_bases(args.width)
    exact, witness_by_model = enumerate_models(bases)
    nonempty = [(target_x, roots) for target_x, roots in exact.items() if roots]
    if not nonempty:
        raise RuntimeError("no six-term target models in selected bases")
    ordered = sorted(nonempty, key=lambda row: (len(row[1]), row[0]))
    binary = find_msolve()
    selected = {
        "min": [ordered[0]],
        "median": [ordered[len(ordered)//2]],
        "max": [ordered[-1]],
    }
    if args.target_selection == "all":
        targets = [("min", ordered[0]), ("median", ordered[len(ordered)//2]),
                   ("max", ordered[-1])]
    else:
        targets = [(args.target_selection, selected[args.target_selection][0])]

    records = []
    for selection, (target_x, expected) in targets:
        source = build_system(bases, target_x)
        solved = run_msolve(
            binary, source, CURVE.p, VARIABLES, args.timeout_seconds, SEED
        )
        record = {
            "target_selection": selection,
            "status": solved["status"],
            "target_x": target_x,
            "expected_tree_models": len(expected),
            "algebraic_degree": 0,
            "rational_roots_returned": 0,
            "all_roots_match_exact_reference": None,
            "all_roots_are_valid": None,
            "target_only_log_recovery_verified": None,
            "solver_reason": solved.get("reason", ""),
            "msolve_seconds": solved.get("seconds"),
            "formula_bytes": solved.get("formula_bytes"),
            "solver_statistics": solved.get("statistics", {}),
        }
        if solved["status"] == "solved":
            parameterization = solved["parametrization"]
            roots = rational_models(parameterization, CURVE.p) if parameterization else []
            returned = {tuple(root[name] for name in VARIABLES) for root in roots}
            recovery_verified = None
            if returned and all(model in witness_by_model for model in returned):
                selected_model = next(iter(returned))
                signed_witness = witness_by_model[selected_model]
                arithmetic = Arithmetic(CURVE)
                log_by_point = {
                    arithmetic.mul(scalar, CURVE.generator): scalar
                    for scalar in range(CURVE.order)
                }
                witness_log = sum(log_by_point[point] for point in signed_witness) % CURVE.order
                witness_point = None
                for point in signed_witness:
                    witness_point = arithmetic.add(witness_point, point)
                q_log = random.Random(SEED + target_x).randrange(1, CURVE.order)
                q_point = arithmetic.mul(q_log, CURVE.generator)
                u = (witness_log + q_log) % CURVE.order
                randomized_target = arithmetic.add(
                    arithmetic.mul(u, CURVE.generator), arithmetic.neg(q_point)
                )
                recovered_log = (u - witness_log) % CURVE.order
                recovery_verified = (
                    randomized_target == witness_point and recovered_log == q_log
                )
            record.update(
                algebraic_degree=parameterization["degree"] if parameterization else 0,
                rational_roots_returned=len(roots),
                all_roots_match_exact_reference=(returned == expected),
                all_roots_are_valid=(returned <= expected),
                target_only_log_recovery_verified=recovery_verified,
            )
        records.append(record)

    report = {
        "status": "toy_s6_binary_tree_solver_diagnostic_not_p256",
        "curve": {"p": CURVE.p, "a": CURVE.a, "b": CURVE.b, "group_order": CURVE.order},
        "leaf_count": LEAVES,
        "interval_width": args.width,
        "intervals": [[base.lower, base.upper] for base in bases],
        "system_variables": len(VARIABLES),
        "s3_equations": 5,
        "target_models_found": len(nonempty),
        "target_selections": args.target_selection,
        "records": records,
        "scope_limit": (
            "This tests a witness-producing six-summand Semaev tree only on a "
            "tiny p=509 curve. It does not measure P-256 cost, high-degree "
            "factor-base membership, or target coverage at cryptographic size."
        ),
    }
    output = args.output or Path(f"data/s6_tree_toy_benchmark_width{args.width}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "status": report["status"],
        "target_models_found": len(nonempty),
        "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
