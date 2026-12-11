#!/usr/bin/env python3
"""Compare fixed factor-base relations against bounded dynamic cofactor reuse."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time

from cuda_harness import build_columns, parse_binary
from cpu_engine import collect_cpu


def run_cuda(binary, p, g, h, bound, candidates, seed, scratch):
    path = os.path.join(scratch, f"cuda_{seed}.bin")
    command = [binary, "--p", str(p), "--g", str(g), "--h", str(h),
              "--bound", str(bound), "--candidates", str(candidates),
              "--seed", str(seed), "--output-format", "bin", "--output", path]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    data = parse_binary(path)
    data["collection_seconds"] = time.perf_counter() - started
    return data


def evaluate(device, data, p, max_columns, collection_seconds):
    started = time.perf_counter()
    columns, _, rows, stats = build_columns(data, p, max_columns)
    mapping_seconds = time.perf_counter() - started
    total_seconds = collection_seconds + mapping_seconds
    return {
        "device": device,
        "max_columns": max_columns,
        "candidates": data.get("candidates"),
        "emitted": data.get("emitted"),
        "kernel_smooth": data.get("smooth"),
        "verified_relations": stats["retained"],
        "false_relations": stats["false"],
        "columns": len(columns),
        "cache_probes": stats["probes"],
        "cache_hits": stats["hits"],
        "cache_new": stats["new"],
        "cache_discarded": stats["discarded"],
        "cache_hit_rate": stats["hits"] / stats["probes"] if stats["probes"] else None,
        "collection_seconds": collection_seconds,
        "mapping_seconds": mapping_seconds,
        "total_seconds": total_seconds,
        "relations_per_second": stats["retained"] / total_seconds if total_seconds else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=2311)
    parser.add_argument("--g", type=int, default=3)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--secret", type=int, help="validation only")
    parser.add_argument("--bound", type=int, default=13)
    parser.add_argument("--candidates", type=int, default=32768)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--cuda-bin", default="./dlp_collect")
    parser.add_argument("--output", default="benchmark_cache.json")
    args = parser.parse_args()
    if min(args.candidates, args.trials) < 1:
        parser.error("candidates and trials must be positive")

    records = []
    with tempfile.TemporaryDirectory() as scratch:
        for trial in range(args.trials):
            seed = args.seed + trial
            cpu_data = collect_cpu(args.p, args.g, args.h, args.bound,
                                   args.candidates, seed)
            cuda_data = run_cuda(args.cuda_bin, args.p, args.g, args.h, args.bound,
                                 args.candidates, seed, scratch)
            base_count = len(cuda_data["factor_base"])
            for device, data in (("cpu", cpu_data), ("cuda", cuda_data)):
                collection_seconds = float(data.get("collection_seconds", 0.0))
                for max_columns in (base_count, base_count + 250):
                    row = evaluate(device, data, args.p, max_columns, collection_seconds)
                    row["trial"] = trial
                    records.append(row)
                print(f"trial {trial} {device}: fixed={records[-2]['verified_relations']} "
                      f"reused={records[-1]['verified_relations']} "
                      f"hits={records[-1]['cache_hits']}", flush=True)

    summary = []
    for device in ("cpu", "cuda"):
        for mode in ("fixed", "bounded-reuse"):
            max_columns = 6 if mode == "fixed" else 256
            selected = [r for r in records if r["device"] == device and
                        r["max_columns"] == max_columns]
            summary.append({
                "device": device,
                "mode": mode,
                "trials": len(selected),
                "median_verified_relations": statistics.median(
                    r["verified_relations"] for r in selected),
                "median_cache_hit_rate": statistics.median(
                    r["cache_hit_rate"] or 0 for r in selected),
                "median_total_seconds": statistics.median(r["total_seconds"] for r in selected),
                "false_relations": sum(r["false_relations"] for r in selected),
            })
    report = {"status": "complete", "summary": summary, "records": records}
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
