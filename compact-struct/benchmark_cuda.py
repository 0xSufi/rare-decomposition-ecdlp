#!/usr/bin/env python3
"""Paired CPU/CUDA relation-collection benchmark with charged preprocessing."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from cpu_engine import collect_cpu
from cuda_harness import build_columns, parse_binary, write_binary
from cuda_library import CudaRelationCollector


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


def evaluate_library(data, p, max_columns, collection_seconds):
    mapping_started = time.perf_counter()
    columns, _, rows, stats = build_columns(data, p, max_columns)
    mapping_seconds = time.perf_counter() - mapping_started
    total_seconds = collection_seconds + mapping_seconds
    relation_time = total_seconds / stats["retained"] if stats["retained"] else None
    return {
        "device": "cuda-library",
        "candidates": data.get("candidates"),
        "emitted": data.get("emitted"),
        "kernel_smooth": data.get("smooth"),
        "kernel_cofactor": data.get("cofactor"),
        "collection_seconds": collection_seconds,
        "serialize_seconds": 0.0,
        "parse_seconds": 0.0,
        "mapping_seconds": mapping_seconds,
        "total_seconds": total_seconds,
        "verified_relations": stats["retained"],
        "false_relations": stats["false"],
        "seconds_per_verified_relation": relation_time,
        "cache_probes": stats["probes"],
        "cache_hits": stats["hits"],
        "cache_new": stats["new"],
        "cache_discarded": stats["discarded"],
        "cache_hit_rate": stats["hits"] / stats["probes"] if stats["probes"] else None,
        "columns": len(columns),
        "mapping_retained_bytes": mapping_retained_bytes(columns, rows),
        "relation_record_bytes": int(data.get("emitted", 0)) * np.dtype(
            [('value','<u4'),('cofactor','<u4'),('a','<u4'),('b','<u4'),('count','<u4'),
             ('cols','<u2',(64,)),('exps','<i4',(64,))]).itemsize,
    }


def run_cuda(binary, p, g, h, bound, candidates, seed, output_path):
    command = [binary, "--p", str(p), "--g", str(g), "--h", str(h),
              "--bound", str(bound), "--candidates", str(candidates),
              "--seed", str(seed), "--output-format", "bin",
              "--output", output_path]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    wall_seconds = time.perf_counter() - started
    data = parse_binary(output_path)
    data["collection_seconds"] = wall_seconds
    return data


def run_c(engine, p, g, h, bound, candidates, seed, output_path):
    command = [engine, "--p", str(p), "--g", str(g), "--h", str(h),
              "--bound", str(bound), "--candidates", str(candidates),
              "--seed", str(seed), "--output-format", "bin",
              "--output", output_path]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    wall_seconds = time.perf_counter() - started
    data = parse_binary(output_path)
    data["collection_seconds"] = wall_seconds
    data["device"] = "c"
    return data


def evaluate(name, data, p, max_columns, collection_seconds):
    serialize_path = f"/tmp/{name}_{os.getpid()}.bin"
    serialize_started = time.perf_counter()
    write_binary(serialize_path, data)
    serialize_seconds = time.perf_counter() - serialize_started
    parse_started = time.perf_counter()
    parsed = parse_binary(serialize_path)
    parse_seconds = time.perf_counter() - parse_started
    os.unlink(serialize_path)
    mapping_started = time.perf_counter()
    columns, _, rows, stats = build_columns(parsed, p, max_columns)
    mapping_seconds = time.perf_counter() - mapping_started
    total_seconds = collection_seconds + serialize_seconds + parse_seconds + mapping_seconds
    relation_time = total_seconds / stats["retained"] if stats["retained"] else None
    return {
        "device": name,
        "candidates": parsed.get("candidates"),
        "emitted": parsed.get("emitted"),
        "kernel_smooth": parsed.get("smooth"),
        "kernel_cofactor": parsed.get("cofactor"),
        "collection_seconds": collection_seconds,
        "serialize_seconds": serialize_seconds,
        "parse_seconds": parse_seconds,
        "mapping_seconds": mapping_seconds,
        "total_seconds": total_seconds,
        "verified_relations": stats["retained"],
        "false_relations": stats["false"],
        "seconds_per_verified_relation": relation_time,
        "cache_probes": stats["probes"],
        "cache_hits": stats["hits"],
        "cache_new": stats["new"],
        "cache_discarded": stats["discarded"],
        "cache_hit_rate": stats["hits"] / stats["probes"] if stats["probes"] else None,
        "columns": len(columns),
        "mapping_retained_bytes": mapping_retained_bytes(columns, rows),
        "relation_record_bytes": int(parsed.get("emitted", 0)) * np.dtype(
            [('value','<u4'),('cofactor','<u4'),('a','<u4'),('b','<u4'),('count','<u4'),
             ('cols','<u2',(64,)),('exps','<i4',(64,))]).itemsize,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=2311)
    parser.add_argument("--g", type=int, default=3)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--secret", type=int, help="validation only")
    parser.add_argument("--bound", type=int, default=13)
    parser.add_argument("--candidates", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-columns", type=int, default=256)
    parser.add_argument("--cuda-bin", default="./dlp_collect")
    parser.add_argument("--c-bin", help="compiled-C engine binary")
    parser.add_argument("--cuda-library", help="persistent pinned CUDA shared library")
    parser.add_argument("--output", default="benchmark_cuda.json")
    args = parser.parse_args()
    if min(args.candidates, args.trials, args.max_columns) < 1:
        parser.error("candidates, trials, and max-columns must be positive")

    records = []
    collector = None
    if args.cuda_library:
        collector = CudaRelationCollector(args.cuda_library, args.candidates)
    with tempfile.TemporaryDirectory() as scratch:
        for trial in range(args.trials):
            seed = args.seed + trial
            cpu_started = time.perf_counter()
            cpu_data = collect_cpu(args.p, args.g, args.h, args.bound,
                                   args.candidates, seed)
            cpu_seconds = time.perf_counter() - cpu_started
            cpu = evaluate("cpu", cpu_data, args.p, args.max_columns, cpu_seconds)
            cpu["trial"] = trial
            trial_records = [cpu]
            if args.c_bin:
                c_output = os.path.join(scratch, f"c_{trial}.bin")
                c_data = run_c(args.c_bin, args.p, args.g, args.h, args.bound,
                               args.candidates, seed, c_output)
                c_seconds = float(c_data.get("collection_seconds"))
                c_row = evaluate("c", c_data, args.p, args.max_columns, c_seconds)
                c_row["trial"] = trial
                trial_records.append(c_row)
            if collector is not None:
                library_started = time.perf_counter()
                library_data = collector.collect(args.p, args.g, args.h, args.bound,
                                                 args.candidates, seed)
                library_seconds = time.perf_counter() - library_started
                library = evaluate_library(library_data, args.p, args.max_columns,
                                           library_seconds)
                library["trial"] = trial
                library["kernel_seconds"] = library_data.get("kernel_seconds")
                library["transfer_seconds"] = library_data.get("transfer_seconds")
                trial_records.append(library)
            cuda_output = os.path.join(scratch, f"cuda_{trial}.bin")
            cuda_data = run_cuda(args.cuda_bin, args.p, args.g, args.h, args.bound,
                                 args.candidates, seed, cuda_output)
            cuda_seconds = float(cuda_data.get("collection_seconds"))
            cuda = evaluate("cuda", cuda_data, args.p, args.max_columns, cuda_seconds)
            cuda["trial"] = trial
            cuda["warmup_seconds"] = cuda_data.get("warmup_seconds")
            cuda["kernel_seconds"] = cuda_data.get("kernel_seconds")
            trial_records.append(cuda)
            records.extend(trial_records)
            library_row = next((r for r in trial_records if r["device"] == "cuda-library"), None)
            c_row = next((r for r in trial_records if r["device"] == "c"), None)
            print(f"trial {trial}: CPU={cpu['total_seconds']:.3f}s "
                  + (f"C={c_row['total_seconds']:.3f}s " if c_row else "")
                  + f"CUDA={cuda['total_seconds']:.3f}s "
                  + (f"LIB={library_row['total_seconds']:.3f}s " if library_row else "")
                  + f"false={cuda['false_relations']}", flush=True)
    if collector is not None:
        collector.close()

    summary = []
    devices = list(dict.fromkeys(r["device"] for r in records))
    for device in devices:
        selected = [r for r in records if r["device"] == device]
        summary.append({
            "device": device,
            "trials": len(selected),
            "median_total_seconds": statistics.median(r["total_seconds"] for r in selected),
            "median_verified_relations": statistics.median(r["verified_relations"] for r in selected),
            "median_seconds_per_relation": statistics.median(
                r["seconds_per_verified_relation"] for r in selected),
            "false_relations": sum(r["false_relations"] for r in selected),
            "cache_hits": sum(r["cache_hits"] for r in selected),
            "cache_probes": sum(r["cache_probes"] for r in selected),
            "median_mapping_retained_bytes": statistics.median(
                r.get("mapping_retained_bytes", 0) for r in selected),
            "median_relation_record_bytes": statistics.median(
                r.get("relation_record_bytes", 0) for r in selected),
        })
    report = {
        "status": "complete",
        "seed": args.seed,
        "candidates": args.candidates,
        "trials": args.trials,
        "max_columns": args.max_columns,
        "timing": "Total = device collection + binary serialization + binary parse + bounded cofactor mapping. CUDA collection includes process startup, warmup, kernel, and serialization.",
        "summary": summary,
        "records": records,
    }
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
