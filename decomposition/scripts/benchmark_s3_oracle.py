#!/usr/bin/env python3
"""Measure target-pinned S3 search, with exact signed-sum ground truth."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from s3_oracle import S3Oracle, random_intervals, solve_s3
from relation_oracle import Arithmetic, Curve, CURVES, FourSumOracle
from toy_experiment import mul


def write_table(rows, path):
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$p$ & Interval width & Coverage & Decisive / queries & Unresolved \\", r"\midrule"]
    for p, width in sorted({(r["p"], r["width"]) for r in rows}):
        selected = [r for r in rows if r["p"] == p and r["width"] == width]
        decisive = sum(r["status"] != "unknown" for r in selected)
        coverage = 100*selected[0]["exact_coverage"]
        lines.append(f"{p:,} & {width} & {coverage:.2f}\\% & {decisive}/{len(selected)} & "
                     f"{len(selected)-decisive}"+r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--encodings", choices=("fold", "quotient", "remainder"), nargs="+", default=["fold", "quotient"])
    parser.add_argument("--width-sweep", action="store_true", help="also measure rarer width choices at fixed fields")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error("--query-ms must be positive")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    curves = (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2)))+CURVES[:3]
    rows, details = [], []
    for curve in curves:
        default_width = max(1, int(curve.order**0.2))
        widths = sorted({1, max(1, default_width//2), default_width}) if args.width_sweep else [default_width]
        for width in widths:
            rng = random.Random(args.seed)
            reference_start = time.perf_counter()
            for seed_attempt in range(1, 129):
                bases = random_intervals(curve, width, rng)
                expanded = [base.representatives(curve) for base in bases]
                if all(expanded):
                    break
            else:
                raise RuntimeError("could not select nonempty disjoint bases")
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            baseline = FourSumOracle(Arithmetic(curve), signed, "table")
            setup = time.perf_counter()-reference_start
            positive = next(P for P in baseline.table if P is not None)
            negative = next((mul(i, curve.generator, curve.p, curve.a) for i in range(1, curve.order)
                             if mul(i, curve.generator, curve.p, curve.a) not in baseline.table), None)
            targets = [("positive", positive)]+([] if negative is None else [("absent", negative)])
            for encoding in args.encodings:
                oracle = S3Oracle(curve, bases, encoding, args.query_ms, args.seed)
                for kind, target in targets:
                    start = time.perf_counter()
                    truth = "sat" if baseline.decompose(target) is not None else "unsat"
                    reference_seconds = time.perf_counter()-start
                    result = oracle.decompose(target)
                    if result["status"] != "unknown" and result["status"] != truth:
                        raise AssertionError("S3 answer contradicts signed-sum ground truth")
                    row = dict(p=curve.p, order=curve.order, width=width, seed=args.seed,
                               encoding=encoding, target_kind=kind, truth=truth, status=result["status"],
                               verified=int(result["status"]==truth), query_ms_budget=args.query_ms,
                               query_seconds=result["seconds"], build_seconds=oracle.build_seconds,
                               ast_nodes=oracle.ast_nodes, field_products=oracle.field_products,
                               base_columns="/".join(str(len(b)) for b in expanded), seed_attempts=seed_attempt,
                               exact_coverage=len(baseline.table)/curve.order,
                               reference_setup_seconds=setup, reference_query_seconds=reference_seconds)
                    rows.append(row)
                    details.append(dict(row, curve=asdict(curve), target=target,
                                        intervals=[asdict(b) for b in bases], result=result))
                    with (out/"s3_benchmark.csv").open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerows(rows)
                    print(f"p={curve.p} width={width} {encoding} {kind}: {result['status']}, "
                          f"{result['seconds']:.3f}s", flush=True)
    (out/"s3_benchmark.json").write_text(json.dumps(dict(complete=True, records=details), indent=2)+"\n")
    write_table(rows, out/"s3_benchmark_table.tex")
    curve = curves[0]
    target = mul(7, curve.generator, curve.p, curve.a)
    report = solve_s3(curve, target, width=1, seed=args.seed, timeout_ms=args.query_ms)
    if report["status"] != "recovered" or report["certificate"]["scalar"] != 7:
        raise AssertionError("public-input S3 example did not recover the test scalar")
    if report["recovery_source"] != "s3_dependency":
        raise AssertionError("example recovered from an identity collision, not the S3 engine")
    report.update(curve=asdict(curve), target=target)
    (out/"s3_certificate.json").write_text(json.dumps(report, indent=2)+"\n")
    (out/"s3_instance.json").write_text(json.dumps(dict(curve=asdict(curve), target=target), indent=2)+"\n")
    print(f"decisive: {sum(r['verified'] for r in rows)}/{len(rows)}; verified S3-derived k=7")


if __name__ == "__main__":
    main()
