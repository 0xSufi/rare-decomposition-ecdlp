#!/usr/bin/env python3
"""Measure known-log recovery and the coordinate engine's interval-search cost."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import time

from known_log_oracle import BoundedCoordinate, RadixBasis, solve_known_logs
from relation_oracle import Arithmetic, Curve, CURVES, bsgs
from toy_experiment import mul


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--with-smt", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.trials < 1 or args.query_ms < 1:
        parser.error("trial count and query timeout must be positive")
    rows, example = [], None
    for curve in CURVES:
        rare_radix = max(2, int(curve.order**0.2))
        full_radix = 2
        while full_radix**4 < curve.order:
            full_radix += 1
        for trial in range(args.trials):
            seed = args.seed+curve.order*1000+trial
            secret = random.Random(seed).randrange(curve.order)
            target = mul(secret, curve.generator, curve.p, curve.a)
            for mode, radix in (("radix-rare", rare_radix), ("radix-full", full_radix), ("bsgs", 0)):
                start = time.perf_counter()
                result = bsgs(curve, target) if mode == "bsgs" else solve_known_logs(curve, target, radix)
                elapsed = time.perf_counter()-start
                scalar = result["scalar"] if mode == "bsgs" else result["certificate"]["scalar"]
                if scalar != secret:
                    raise AssertionError("incorrect scalar recovery")
                row = dict(order=curve.order, trial=trial, seed=seed, method=mode, radix=radix,
                           limit=result.get("limit", curve.order), verified=1, seconds=elapsed,
                           group_additions=result["group_additions"], queries=len(result.get("queries", [])),
                           records=result.get("baby_records", result.get("oracle_peak_point_records", 0)),
                           elimination_operations=0)
                row.update(result["counts"])
                rows.append(row)
                if example is None and mode == "radix-rare":
                    example = dict(result, curve=asdict(curve), target=target)
        selected = [r for r in rows if r["order"] == curve.order]
        print(f"r={curve.order}: "+", ".join(f"{mode} {statistics.median(r['group_additions'] for r in selected if r['method']==mode):g} calls"
                                             for mode in ("radix-rare", "radix-full", "bsgs")), flush=True)
    out = args.output_dir
    write_csv(out/"known_log_benchmark.csv", rows)
    (out/"known_log_certificate.json").write_text(json.dumps(example, indent=2)+"\n")
    (out/"known_log_instance.json").write_text(json.dumps({k: example[k] for k in ("curve", "target")}, indent=2)+"\n")
    table = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$r$ & Rare $B$ & Known logs, rare & Known logs, full & BSGS \\", r"\midrule"]
    for curve in CURVES:
        selected = [r for r in rows if r["order"] == curve.order]
        medians = [statistics.median(r["group_additions"] for r in selected if r["method"] == mode)
                   for mode in ("radix-rare", "radix-full", "bsgs")]
        table.append(f"{curve.order:,} & {selected[0]['radix']} & "+" & ".join(f"{x:,.0f}" for x in medians)+r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (out/"known_log_benchmark_table.tex").write_text("\n".join(table)+"\n")
    if args.with_smt:
        smt_rows, details = [], []
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2)))+CURVES[:3]:
            radix = max(2, int(curve.order**0.2))
            limit = RadixBasis(curve.order, radix).limit
            for encoding in ("fold", "quotient"):
                arithmetic = Arithmetic(curve)
                oracle = BoundedCoordinate(arithmetic, limit, encoding, args.query_ms)
                for kind, scalar in (("positive", min(37, limit-1)), ("absent", limit)):
                    if scalar >= curve.order:
                        continue
                    target = mul(scalar, curve.generator, curve.p, curve.a)
                    result = oracle.decompose(target)
                    truth = "sat" if scalar < limit else "unsat"
                    if result["status"] != "unknown" and result["status"] != truth:
                        raise AssertionError("bounded circuit contradicts exact interval membership")
                    row = dict(p=curve.p, order=curve.order, radix=radix, limit=limit, encoding=encoding,
                               target_kind=kind, truth=truth, status=result["status"], verified=int(result["status"]==truth),
                               query_ms_budget=args.query_ms, build_seconds=oracle.build_seconds,
                               query_seconds=result["seconds"], ast_nodes=oracle.ast_nodes,
                               field_products=oracle.field_products, public_power_records=len(oracle.powers))
                    smt_rows.append(row)
                    details.append(dict(row, curve=asdict(curve), target=target, result=result))
                    write_csv(out/"known_log_coordinate_benchmark.csv", smt_rows)
                    print(f"p={curve.p} L={limit} {encoding} {kind}: {result['status']}, {result['seconds']:.3f}s", flush=True)
        (out/"known_log_coordinate_benchmark.json").write_text(json.dumps(dict(complete=True, records=details), indent=2)+"\n")


if __name__ == "__main__":
    main()
