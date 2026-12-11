#!/usr/bin/env python3
"""40-60-bit scaling ladder: fixed vs bounded-reuse cofactor cache, C vs CUDA.

Answers whether the bounded-reuse cache's relation-coverage advantage survives
scaling to primes where index calculus actually pays. Python is excluded as a
collection device at these sizes (its collection cost dominates everything);
the compiled-C engine is the CPU baseline.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from binary_format import RELATION_DTYPE, read_relation_binary
from cuda_harness import build_columns, parse_binary
from cuda_library import CudaRelationCollector

LADDER = {
    40: {"p": 1099511627791, "g": 3, "bound": 10000, "candidates": 131072},
    48: {"p": 281474976710677, "g": 6, "bound": 100000, "candidates": 131072},
    56: {"p": 72057594037928017, "g": 10, "bound": 100000, "candidates": 131072},
}

H_VALUE = 796


def mapping_retained_bytes(columns, rows):
    columns_bytes = sys.getsizeof(columns) + sum(
        sys.getsizeof(value) for value in columns)
    rows_bytes = sys.getsizeof(rows) + sum(
        sys.getsizeof(row) + sys.getsizeof(row[0]) + sys.getsizeof(row[1]) +
        sys.getsizeof(row[2]) +
        sum(sys.getsizeof(key) + sys.getsizeof(value)
            for key, value in row[2].items())
        for row in rows)
    return columns_bytes + rows_bytes


def run_subprocess(engine, p, g, h, bound, candidates, seed, output_path):
    command = [engine, "--p", str(p), "--g", str(g), "--h", str(h),
              "--bound", str(bound), "--candidates", str(candidates),
              "--seed", str(seed), "--output-format", "bin",
              "--output", output_path]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    wall_seconds = time.perf_counter() - started
    data = parse_binary(output_path)
    data["collection_seconds"] = wall_seconds
    return data


def evaluate(device, data, p, max_columns, collection_seconds):
    started = time.perf_counter()
    columns, _, rows, stats = build_columns(data, p, max_columns)
    mapping_seconds = time.perf_counter() - started
    total_seconds = collection_seconds + mapping_seconds
    return {
        "device": device,
        "candidates": int(data.get("candidates", 0)),
        "emitted": int(data.get("emitted", 0)),
        "kernel_smooth": int(data.get("smooth", 0)),
        "collection_seconds": collection_seconds,
        "mapping_seconds": mapping_seconds,
        "total_seconds": total_seconds,
        "verified_relations": stats["retained"],
        "false_relations": stats["false"],
        "seconds_per_verified_relation":
            total_seconds / stats["retained"] if stats["retained"] else None,
        "cache_probes": stats["probes"],
        "cache_hits": stats["hits"],
        "cache_new": stats["new"],
        "cache_discarded": stats["discarded"],
        "cache_hit_rate": stats["hits"] / stats["probes"] if stats["probes"] else None,
        "columns": len(columns),
        "mapping_retained_bytes": mapping_retained_bytes(columns, rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="40,48,56")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--extra-columns", type=int, default=4096,
                        help="bounded-reuse cofactor column budget")
    parser.add_argument("--c-bin", default="build/dlp_engine")
    parser.add_argument("--cuda-bin", default="build/dlp_collect")
    parser.add_argument("--cuda-library", default="build/libdlp_collect.so")
    parser.add_argument("--output", default="benchmark_ladder.json")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    sizes = [int(s) for s in args.sizes.split(",")]
    records = []
    collector = None
    if args.cuda_library and os.path.exists(args.cuda_library):
        max_candidates = max(LADDER[s]["candidates"] for s in sizes)
        collector = CudaRelationCollector(args.cuda_library, max_candidates)

    scratch = tempfile.mkdtemp()
    for bits in sizes:
        spec = LADDER[bits]
        p, g, bound, candidates = spec["p"], spec["g"], spec["bound"], spec["candidates"]
        for trial in range(args.trials):
            seed = args.seed + trial
            device_rows = []
            c_data = run_subprocess(args.c_bin, p, g, H_VALUE, bound,
                                    candidates, seed,
                                    os.path.join(scratch, f"c_{bits}_{trial}.bin"))
            device_rows.append(("c", c_data))
            if collector is not None:
                started = time.perf_counter()
                lib_data = collector.collect(p, g, H_VALUE, bound, candidates, seed)
                lib_data["collection_seconds"] = time.perf_counter() - started
                device_rows.append(("cuda-library", lib_data))
            gpu_path = os.path.join(scratch, f"cuda_{bits}_{trial}.bin")
            gpu_data = run_subprocess(args.cuda_bin, p, g, H_VALUE, bound,
                                      candidates, seed, gpu_path)
            device_rows.append(("cuda", gpu_data))

            for device, data in device_rows:
                collection_seconds = float(data.get("collection_seconds", 0.0))
                base_count = len(data["factor_base"])
                modes = {
                    "fixed": base_count,
                    "bounded-reuse": base_count + args.extra_columns,
                }
                for mode, max_columns in modes.items():
                    row = evaluate(device, data, p, max_columns, collection_seconds)
                    row.update({"trial": trial, "bits": bits, "mode": mode,
                                "bound": bound, "p": p})
                    records.append(row)
                    print(f"bits={bits} trial={trial} {device} {mode}: "
                          f"verified={row['verified_relations']} "
                          f"false={row['false_relations']} "
                          f"hit_rate={row['cache_hit_rate']} "
                          f"seconds={row['total_seconds']:.3f}", flush=True)
    if collector is not None:
        collector.close()

    summary = []
    for bits in sizes:
        for device in ("c", "cuda-library", "cuda"):
            fixed_rows = [r for r in records if r["bits"] == bits and
                          r["device"] == device and r["mode"] == "fixed"]
            bounded_rows = [r for r in records if r["bits"] == bits and
                            r["device"] == device and r["mode"] == "bounded-reuse"]
            if not fixed_rows or not bounded_rows:
                continue
            median_fixed = statistics.median(r["verified_relations"] for r in fixed_rows)
            median_bounded = statistics.median(r["verified_relations"] for r in bounded_rows)
            summary.append({
                "bits": bits,
                "device": device,
                "trials": len(fixed_rows),
                "median_verified_fixed": median_fixed,
                "median_verified_bounded": median_bounded,
                "relation_multiplier": median_bounded / median_fixed if median_fixed else None,
                "median_cache_hit_rate_bounded": statistics.median(
                    r["cache_hit_rate"] or 0 for r in bounded_rows),
                "median_seconds_per_relation_fixed": statistics.median(
                    r["seconds_per_verified_relation"] for r in fixed_rows),
                "median_seconds_per_relation_bounded": statistics.median(
                    r["seconds_per_verified_relation"] for r in bounded_rows),
                "false_relations": sum(r["false_relations"] for r in fixed_rows + bounded_rows),
                "median_retained_bytes_bounded": statistics.median(
                    r["mapping_retained_bytes"] for r in bounded_rows),
            })
    report = {
        "status": "complete",
        "seed": args.seed,
        "extra_columns": args.extra_columns,
        "h": H_VALUE,
        "timing": "collection (subprocess wall incl startup/DMA) + Python cofactor mapping; "
                  "all charged to seconds per verified relation",
        "summary": summary,
        "records": records,
    }
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
