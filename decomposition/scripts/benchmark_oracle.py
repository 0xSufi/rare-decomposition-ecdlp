#!/usr/bin/env python3
"""Paired end-to-end measurements; never give the hidden scalar to a solver."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import time

from relation_oracle import CURVES, bsgs, solve
from toy_experiment import mul


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--methods", nargs="+", choices=("brute", "mitm", "table", "bsgs"),
                        default=["mitm", "table", "bsgs"])
    parser.add_argument("--max-bits", type=int, default=18)
    parser.add_argument("--output", type=Path, default=Path("data/oracle_benchmark.csv"))
    parser.add_argument("--certificate", type=Path, default=Path("data/oracle_certificate.json"))
    parser.add_argument("--instance", type=Path, default=Path("data/oracle_instance.json"))
    parser.add_argument("--latex-table", type=Path)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    results, example = [], None
    for curve in CURVES:
        if curve.order.bit_length() > args.max_bits:
            continue
        size = max(2, int(curve.order**0.2))
        for trial in range(args.trials):
            seed = args.seed + curve.order*1000 + trial
            # Instance generation is separate from solving. The secret is used
            # only here and to check the returned scalar, never passed to solve.
            secret = random.Random(seed).randrange(curve.order)
            target = mul(secret, curve.generator, curve.p, curve.a)
            certificates = []
            for method in args.methods:
                start = time.perf_counter()
                result = (bsgs(curve, target) if method == "bsgs" else
                          solve(curve, target, size, seed ^ 0xECD1, method))
                elapsed = time.perf_counter() - start
                certificate = result.get("certificate")
                scalar = certificate["scalar"] if certificate else result["scalar"]
                if scalar != secret:
                    raise AssertionError("solver returned the wrong logarithm")
                if certificate:
                    certificates.append(certificate)
                    if example is None:
                        example = dict(result, curve=asdict(curve), target=target)
                row = {"order": curve.order, "bits": curve.order.bit_length(), "size": size,
                       "trial": trial, "seed": seed, "method": method, "verified": 1,
                       "seconds": elapsed, "group_additions": result["group_additions"],
                       "attempts": result.get("attempts", 0),
                       "relations": result.get("relations", 0), "rank": result.get("rank", 0),
                       "information_rank_gain": result.get("information_rank_gain", 0),
                       "zero_denominators": result.get("zero_denominators", 0),
                       "oracle_peak_point_records": result["oracle_peak_point_records"]}
                row.update(result["counts"])
                results.append(row)
            # The oracle implementations preserve first-witness ordering, so
            # same seeds should generate identical certificates, not just k.
            if certificates and any(c != certificates[0] for c in certificates[1:]):
                raise AssertionError("paired oracle witnesses differ")
        for method in args.methods:
            selected = [r for r in results if r["order"] == curve.order and r["method"] == method]
            work = statistics.median(r["group_additions"] for r in selected)
            seconds = statistics.median(r["seconds"] for r in selected)
            print(f"r={curve.order:6d} B={size:2d} {method:5s}: "
                  f"{len(selected)}/{args.trials} verified, median {work:g} group calls, {seconds:.4f}s",
                  flush=True)
    if not results:
        parser.error("no curves selected")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in results for key in row))
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, 0) for key in fields} for row in results)
    if example:
        args.certificate.parent.mkdir(parents=True, exist_ok=True)
        args.certificate.write_text(json.dumps(example, indent=2) + "\n")
        args.instance.parent.mkdir(parents=True, exist_ok=True)
        args.instance.write_text(json.dumps({key: example[key] for key in ("curve", "target")}, indent=2) + "\n")
    if args.latex_table:
        labels = {"brute": "Brute force", "mitm": "Meet in the middle",
                  "table": "Full table", "bsgs": "Baby-step giant-step"}
        lines = [r"\begin{tabular}{rr" + "r"*len(args.methods) + "}", r"\toprule",
                 "$r$ & $B$ & " + " & ".join(labels[m] for m in args.methods) + r" \\", r"\midrule"]
        for order in sorted({r["order"] for r in results}):
            selected = [r for r in results if r["order"] == order]
            values = [statistics.median(r["group_additions"] for r in selected if r["method"] == m)
                      for m in args.methods]
            lines.append(f"{order:,} & {selected[0]['size']} & "
                         + " & ".join(f"{v:,.0f}" for v in values) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        args.latex_table.parent.mkdir(parents=True, exist_ok=True)
        args.latex_table.write_text("\n".join(lines) + "\n")
    print(f"output: {args.output}")


if __name__ == "__main__":
    main()
