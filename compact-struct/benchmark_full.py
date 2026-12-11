#!/usr/bin/env python3
"""Paired full-pipeline benchmark: CPU, CUDA, Pollard rho, and BSGS."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time

from baselines import bsgs, pollard_rho
from cpu_engine import collect_cpu
from cuda_harness import build_columns, parse_binary
from finder import Relation, RelationStore
from sparse import solve_target_projection


def run_cuda(binary, p, g, h, bound, candidates, seed, scratch):
    path = os.path.join(scratch, f"cuda_{seed}.bin")
    command = [binary, "--p", str(p), "--g", str(g), "--h", str(h),
               "--bound", str(bound), "--candidates", str(candidates),
               "--seed", str(seed), "--output-format", "bin", "--output", path]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    data = parse_binary(path)
    os.unlink(path)
    data["collection_seconds"] = time.perf_counter() - started
    return data


def solve_collection(data, p, g, h, max_columns):
    started = time.perf_counter()
    columns, _, rows, stats = build_columns(data, p, max_columns)
    store = RelationStore(p - 1, tuple(columns))
    for a, b, coefficients in rows:
        store.append(Relation(coefficients, a, a, b, 1), p, g, h)
    candidates = solve_target_projection(store.rows, len(columns) + 1, p - 1, len(columns))
    verified = [d for d in candidates if pow(g, d % (p - 1), p) == h]
    seconds = time.perf_counter() - started
    return {
        "mapping_seconds": seconds,
        "verified_relations": stats["retained"],
        "false_relations": stats["false"],
        "columns": len(columns),
        "cache_hits": stats["hits"],
        "cache_probes": stats["probes"],
        "scalar": verified[0] if verified else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=2311)
    parser.add_argument("--g", type=int, default=3)
    parser.add_argument("--secret", type=int, default=796)
    parser.add_argument("--bound", type=int, default=13)
    parser.add_argument("--candidates", type=int, default=32768)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-columns", type=int, default=7)
    parser.add_argument("--cuda-bin", default="./dlp_collect")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", default="benchmark_full.json")
    args = parser.parse_args()
    h = pow(args.g, args.secret, args.p)
    records = []
    with tempfile.TemporaryDirectory() as scratch:
        for trial in range(args.trials):
            seed = args.seed + trial
            cpu_started = time.perf_counter()
            cpu_data = collect_cpu(args.p, args.g, h, args.bound, args.candidates, seed)
            cpu_collection = time.perf_counter() - cpu_started
            cpu_solved = solve_collection(cpu_data, args.p, args.g, h, args.max_columns)
            cpu_data["collection_seconds"] = cpu_collection
            cuda_data = run_cuda(args.cuda_bin, args.p, args.g, h, args.bound,
                                 args.candidates, seed, scratch)
            cuda_solved = solve_collection(cuda_data, args.p, args.g, h, args.max_columns)
            rho = pollard_rho(args.p, args.g, h, seed=seed)
            baby = bsgs(args.p, args.g, h)
            for device in ("cpu", "cuda", "rho", "bsgs"):
                if device == "cpu":
                    row = dict(cpu_solved, device="cpu", collection_seconds=cpu_collection,
                               total_seconds=cpu_collection + cpu_solved["mapping_seconds"])
                elif device == "cuda":
                    row = dict(cuda_solved, device="cuda",
                               collection_seconds=cuda_data["collection_seconds"],
                               total_seconds=cuda_data["collection_seconds"] + cuda_solved["mapping_seconds"])
                elif device == "rho":
                    row = {"device": "rho", "scalar": rho["scalar"], "steps": rho["steps"],
                           "collection_seconds": rho["seconds"], "mapping_seconds": 0.0,
                           "total_seconds": rho["seconds"], "verified_relations": 0,
                           "false_relations": 0 if rho["verified"] else 1, "columns": 0,
                           "cache_hits": 0, "cache_probes": 0}
                else:
                    row = {"device": "bsgs", "scalar": baby["scalar"], "steps": baby["steps"],
                           "collection_seconds": baby["seconds"], "mapping_seconds": 0.0,
                           "total_seconds": baby["seconds"], "verified_relations": 0,
                           "false_relations": 0 if baby["verified"] else 1, "columns": 0,
                           "cache_hits": 0, "cache_probes": 0}
                row["trial"] = trial
                row["seconds_per_verified_relation"] = (
                    row["total_seconds"] / row["verified_relations"]
                    if row["verified_relations"] else None)
                records.append(row)
            print(f"trial {trial}: CPU={records[-4]['total_seconds']:.3f}s "
                  f"CUDA={records[-3]['total_seconds']:.3f}s "
                  f"rho={records[-2]['total_seconds']:.3f}s "
                  f"bsgs={records[-1]['total_seconds']:.3f}s", flush=True)

    summary = []
    for device in ("cpu", "cuda", "rho", "bsgs"):
        selected = [r for r in records if r["device"] == device]
        summary.append({
            "device": device,
            "median_total_seconds": statistics.median(r["total_seconds"] for r in selected),
            "median_verified_relations": statistics.median(r["verified_relations"] for r in selected),
            "false_relations": sum(r["false_relations"] for r in selected),
            "solved": sum(r["scalar"] == args.secret for r in selected),
            "trials": len(selected),
        })
    report = {"status": "complete", "summary": summary, "records": records}
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
