#!/usr/bin/env python3
"""Device scheduler with bounded in-flight batches and verified relation intake."""

import argparse
import json
import os
import queue
import shutil
import sys
import subprocess
import tempfile
import threading
import time

from cuda_harness import build_columns, parse_binary, write_binary
from cuda_library import CudaRelationCollector
from cpu_engine import collect_cpu
from ecdlp_engine import collect_relations as collect_ecdlp, solve_collection as solve_ecdlp
from relation_oracle import Arithmetic, Curve
from sparse import CsrRelationArena, solve_target_projection


CUDA_LOCK = threading.Lock()


def cuda_available(binary):
    return bool(shutil.which(binary) or os.path.isabs(binary)) and os.path.exists(binary)


def fpga_available(xclbin):
    return bool(xclbin) and os.path.exists(xclbin) and os.path.exists("/dev/xclmgmt8448")


class RelationIntake:
    def __init__(self, p, max_columns):
        self.p = p
        self.max_columns = max_columns
        self.lock = threading.Lock()
        self.columns = []
        self.cofactor_map = {}
        self.rows = []
        self.stats = {
            "probes": 0, "hits": 0, "new": 0, "discarded": 0,
            "false": 0, "retained": 0, "smooth": 0,
        }

    def retained_bytes(self):
        rows_bytes = sys.getsizeof(self.rows) + sum(
            sys.getsizeof(row) + sys.getsizeof(row[0]) + sys.getsizeof(row[1]) +
            sys.getsizeof(row[2]) +
            sum(sys.getsizeof(key) + sys.getsizeof(value)
                for key, value in row[2].items())
            for row in self.rows)
        columns_bytes = sys.getsizeof(self.columns) + sum(
            sys.getsizeof(value) for value in self.columns)
        map_bytes = sys.getsizeof(self.cofactor_map) + sum(
            sys.getsizeof(key) + sys.getsizeof(value)
            for key, value in self.cofactor_map.items())
        return rows_bytes + columns_bytes + map_bytes

    def initialize(self, factor_base):
        with self.lock:
            if self.columns:
                return
            self.columns = [int(x) for x in factor_base]
            self.cofactor_map = {value: index for index, value in enumerate(self.columns)}

    def add_batch(self, data):
        self.initialize(data["factor_base"])
        columns, _, rows, stats = build_columns(data, self.p, self.max_columns)
        with self.lock:
            old_len = len(self.columns)
            if columns[:old_len] != self.columns:
                raise RuntimeError("factor base changed between batches")
            self.columns = columns
            self.cofactor_map.update({value: index for value, index in
                                      zip(columns[old_len:],
                                          range(old_len, len(columns)))})
            self.rows.extend(rows)
            for key, value in stats.items():
                self.stats[key] += value


def run_batch(device, args, seed, scratch, cuda_collector=None):
    started = time.perf_counter()
    if device == "cpu":
        data = collect_cpu(args.p, args.g, args.h, args.bound, args.candidates, seed,
                           use_dag=args.use_dag)
        return data, time.perf_counter() - started
    if device == "cuda" and cuda_collector is not None:
        with CUDA_LOCK:
            data = cuda_collector.collect(args.p, args.g, args.h, args.bound,
                                          args.candidates, seed)
        return data, time.perf_counter() - started
    if device == "cuda":
        path = os.path.join(scratch, f"cuda_{seed}.bin")
        command = [args.cuda_bin, "--p", str(args.p), "--g", str(args.g),
                   "--h", str(args.h), "--bound", str(args.bound),
                   "--candidates", str(args.candidates), "--seed", str(seed),
                   "--output-format", "bin", "--output", path]
        subprocess.run(command, check=True, capture_output=True, text=True)
        data = parse_binary(path)
        os.unlink(path)
        return data, time.perf_counter() - started
    if device == "fpga":
        path = os.path.join(scratch, f"fpga_{seed}.bin")
        command = [args.fpga_runner, "--xclbin", args.xclbin, "--p", str(args.p),
                   "--g", str(args.g), "--h", str(args.h), "--bound", str(args.bound),
                   "--candidates", str(args.candidates), "--seed", str(seed),
                   "--output", path]
        subprocess.run(command, check=True, capture_output=True, text=True)
        data = parse_binary(path)
        os.unlink(path)
        return data, time.perf_counter() - started
    raise ValueError(f"unknown device {device}")


def collect(args):
    devices = []
    cuda_collector = None
    if args.device in ("cpu", "all"):
        devices.append("cpu")
    if args.device in ("cuda", "all"):
        if args.cuda_library:
            cuda_collector = CudaRelationCollector(args.cuda_library, args.candidates)
            devices.append("cuda")
        elif cuda_available(args.cuda_bin):
            devices.append("cuda")
    if args.device in ("fpga", "all") and fpga_available(args.xclbin):
        devices.append("fpga")
    if not devices:
        raise RuntimeError("no available decomposition device")

    intake = RelationIntake(args.p, args.max_columns)
    total = args.candidates
    batch = args.batch_size
    pending = set()
    submitted = 0
    collection_seconds = 0.0
    scratch = tempfile.mkdtemp(prefix="compact-scheduler-")
    executor = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
        max_workers=max(1, args.max_pending))
    while (submitted < total and len(intake.rows) < args.max_relations) or pending:
        while submitted < total and len(pending) < args.max_pending and len(intake.rows) < args.max_relations:
            seed = args.seed + submitted
            device = devices[submitted % len(devices)]
            future = executor.submit(run_batch, device, args, seed, scratch,
                                     cuda_collector)
            pending.add(future)
            submitted += batch
        if not pending:
            break
        done, pending = __import__("concurrent.futures", fromlist=["wait"]).wait(
            pending, timeout=args.batch_timeout, return_when="FIRST_COMPLETED")
        if not done:
            raise TimeoutError("no scheduler batch completed")
        for future in done:
            data, seconds = future.result()
            collection_seconds += seconds
            intake.add_batch(data)
            if len(intake.rows) >= args.max_relations or len(intake.rows) >= args.max_relations:
                break

    executor.shutdown(wait=True)
    if cuda_collector is not None:
        cuda_collector.close()
    unknowns = len(intake.columns) + 1
    solve_started = time.perf_counter()
    order = args.p - 1
    target_column = len(intake.columns)
    arena = CsrRelationArena(order, tuple(intake.columns), args.p, args.g, args.h)
    for a, b, coefficients in intake.rows:
        row = dict(coefficients)
        target_coefficient = (-b) % order
        if target_coefficient:
            row[target_column] = row.get(target_column, 0) + target_coefficient
        arena.append(row, a)
    candidates = solve_target_projection(
        arena.rows(), unknowns, order, target_column)
    verified = [d for d in candidates if pow(args.g, d % order, args.p) == args.h]
    solve_seconds = time.perf_counter() - solve_started
    return {
        "status": "complete",
        "devices": devices,
        "batches_submitted": submitted // batch,
        "collection_seconds": collection_seconds,
        "solve_seconds": solve_seconds,
        "total_seconds": collection_seconds + solve_seconds,
        "verified_relations": len(arena.rows()),
        "false_relations": intake.stats["false"] + arena.verification_failures,
        "columns": len(intake.columns),
        "cache_stats": intake.stats,
        "retained_bytes": {
            "intake": intake.retained_bytes(),
            "relation_arena": arena.stats()["retained_bytes"],
            "total": intake.retained_bytes() + arena.stats()["retained_bytes"],
        },
        "cache_hit_rate": intake.stats["hits"] / intake.stats["probes"] if intake.stats["probes"] else None,
        "candidates": len(candidates),
        "verified": len(verified),
        "scalar": verified[0] if verified else None,
    }


def collect_ecdlp_mode(args):
    if args.secret is None:
        raise ValueError("--secret is required for an ECDLP instance")
    curve = Curve(args.p, args.a, args.b, args.order, (args.gx, args.gy))
    arithmetic = Arithmetic(curve)
    target = arithmetic.mul(args.secret % args.order, curve.generator)
    collection = collect_ecdlp(
        curve, target, args.expected_size, args.candidates, args.seed,
        cache_bytes=args.cache_bytes, quotient_bits=args.quotient_bits,
        lane=tuple(args.lane), lane_end=args.lane_end,
        pair_setup=not args.no_pair_setup, max_unknowns=args.max_unknowns,
        timeout_ms=args.query_ms)
    arena = CsrRelationArena(curve.order, tuple(collection["columns"]))
    for coefficients, rhs in collection["rows"]:
        arena.append(coefficients, rhs)
    collection["rows"] = arena.rows()
    solve_started = time.perf_counter()
    result = solve_ecdlp(curve, target, collection)
    solve_seconds = time.perf_counter() - solve_started
    return {
        "mode": "ecdlp",
        "status": "complete" if collection["stats"]["reason"] == "complete" else "incomplete",
        "collection_seconds": collection["seconds"],
        "solve_seconds": solve_seconds,
        "total_seconds": collection["seconds"] + solve_seconds,
        "collection_stats": collection["stats"],
        "columns": len(collection["columns"]),
        "verified_relations": len(collection["rows"]),
        "false_relations": collection["stats"]["verification_failures"],
        "retained_bytes": {
            "relation_arena": arena.stats()["retained_bytes"],
            "nnz": arena.stats()["nnz"],
        },
        "result": result,
        "scalar": result["scalar"],
        "secret": args.secret,
        "match": result["scalar"] == args.secret,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ff-dlp", "ecdlp"), default="ff-dlp")
    parser.add_argument("--device", choices=("cpu", "cuda", "fpga", "all"), default="cuda")
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--g", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--secret", type=int, help="validation only")
    parser.add_argument("--a", type=int, default=0)
    parser.add_argument("--b", type=int, default=0)
    parser.add_argument("--order", type=int, default=0)
    parser.add_argument("--gx", type=int, default=0)
    parser.add_argument("--gy", type=int, default=0)
    parser.add_argument("--expected-size", type=int, default=2)
    parser.add_argument("--cache-bytes", type=int, default=65536)
    parser.add_argument("--quotient-bits", type=int, default=0)
    parser.add_argument("--max-unknowns", type=int, default=1)
    parser.add_argument("--query-ms", type=int, default=2000)
    parser.add_argument("--lane", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--lane-end", choices=("lsb", "msb"), default="lsb")
    parser.add_argument("--no-pair-setup", action="store_true")
    parser.add_argument("--use-dag", action="store_true",
                        help="evaluate finite-field candidates through the compiled hash-consed DAG")
    parser.add_argument("--bound", type=int, default=13)
    parser.add_argument("--candidates", type=int, default=262144)
    parser.add_argument("--batch-size", type=int, default=262144)
    parser.add_argument("--max-pending", type=int, default=2)
    parser.add_argument("--max-columns", type=int, default=256)
    parser.add_argument("--max-relations", type=int, default=256000)
    parser.add_argument("--batch-timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--cuda-bin", default="./dlp_collect")
    parser.add_argument("--cuda-library", help="persistent pinned CUDA shared library")
    parser.add_argument("--fpga-runner", default="./fpga_runner")
    parser.add_argument("--xclbin")
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    if min(args.candidates, args.batch_size, args.max_pending, args.max_columns,
          args.max_relations, args.query_ms) < 1:
        parser.error("all budgets must be positive")
    report = collect(args) if args.mode == "ff-dlp" else collect_ecdlp_mode(args)
    if args.secret is not None:
        report["secret"] = args.secret
        report["match"] = report["scalar"] == args.secret
    payload = json.dumps(report, indent=2)
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as handle:
            handle.write(payload + "\n")


if __name__ == "__main__":
    main()
