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

from binary_format import relation_int
from cuda_harness import (build_columns, close_cofactor_gcds,
                          filter_singleton_cofactors, parse_binary, write_binary)
from cuda_library import (CudaMp16RelationCollector, CudaMp32RelationCollector,
                          CudaMp64RelationCollector, CudaMp128RelationCollector,
                          CudaMp256RelationCollector, CudaMp8RelationCollector,
                          CudaMpRelationCollector,
                          CudaRelationCollector)
from cpu_engine import collect_cpu
from ecdlp_engine import collect_relations as collect_ecdlp, solve_collection as solve_ecdlp
from large_prime import LargePrimeClosure, PromotingLargePrimeClosure
from native_arena import NativeCofactorArena
from relation_oracle import Arithmetic, Curve
from sparse import (CsrRelationArena, UnderdeterminedProjection,
                    analyze_projection, csr_analyze_projection,
                    csr_solve_target_projection, csr_take, solve_target_projection)
from viz_events import EventWriter


CUDA_LOCK = threading.Lock()


class NativeSolverState:
    def __init__(self, arrays, factor_base, verification_failures):
        self.arrays = arrays
        self.factor_base = tuple(factor_base)
        self.verification_failures = verification_failures
        self.row_count = len(arrays["row_ptr"]) - 1

    def stats(self):
        retained = 0
        for array in self.arrays.values():
            if hasattr(array, "nbytes"):
                retained += int(array.nbytes)
            else:
                retained += sys.getsizeof(array) + sum(sys.getsizeof(value) for value in array)
        return {"retained_bytes": retained}


def cuda_available(binary):
    return bool(shutil.which(binary) or os.path.isabs(binary)) and os.path.exists(binary)


def fpga_available(xclbin):
    return bool(xclbin) and os.path.exists(xclbin) and os.path.exists("/dev/xclmgmt8448")


class RelationIntake:
    def __init__(self, p, max_columns, close_cofactor_pairs=False,
                 filter_singletons=False, close_gcds=False, native_version=None,
                 materialize_rows=True, large_prime_bound=0, large_prime_budgets=None,
                 large_prime_promote=False):
        self.p = p
        self.max_columns = max_columns
        self.close_cofactor_pairs = close_cofactor_pairs
        self.filter_singletons = filter_singletons
        self.close_gcds = close_gcds
        self.large_prime_bound = int(large_prime_bound)
        self.large_prime_budgets = large_prime_budgets or {}
        self.large_prime_promote = large_prime_promote
        self.large_prime = None
        self.native_arena = (NativeCofactorArena(native_version, max_columns)
                             if native_version is not None else None)
        self.materialize_rows = materialize_rows
        self.filter_stats = None
        self.factor_base_count = 0
        self.lock = threading.Lock()
        self.columns = []
        self.cofactor_map = {}
        self.rows = []
        self.stats = {
            "probes": 0, "hits": 0, "new": 0, "discarded": 0,
            "false": 0, "retained": 0, "smooth": 0, "pair_closures": 0,
            "gcd_relations": 0, "gcd_splits": 0, "gcd_terms": 0, "duplicates": 0,
        }

    def retained_bytes(self):
        columns_bytes = sys.getsizeof(self.columns) + sum(
            sys.getsizeof(value) for value in self.columns)
        map_bytes = sys.getsizeof(self.cofactor_map) + sum(
            sys.getsizeof(key) + sys.getsizeof(value)
            for key, value in self.cofactor_map.items())
        if self.large_prime is not None:
            return self.large_prime.retained_bytes() + columns_bytes + map_bytes
        rows_bytes = sys.getsizeof(self.rows) + sum(
            sys.getsizeof(row) + sys.getsizeof(row[0]) + sys.getsizeof(row[1]) +
            sys.getsizeof(row[2]) +
            sum(sys.getsizeof(key) + sys.getsizeof(value)
                for key, value in row[2].items())
            for row in self.rows)
        return rows_bytes + columns_bytes + map_bytes

    def relation_count(self):
        if not self.columns:
            return 0
        if self.native_arena is not None:
            return self.native_arena.view()[0].row_count
        return len(self.rows)

    def initialize(self, factor_base):
        with self.lock:
            if self.columns:
                return
            self.columns = [int(x) for x in factor_base]
            self.factor_base_count = len(self.columns)
            self.cofactor_map = {value: index for index, value in enumerate(self.columns)}
            if self.large_prime_bound:
                closure_type = PromotingLargePrimeClosure if self.large_prime_promote else LargePrimeClosure
                self.large_prime = closure_type(
                    self.columns, self.large_prime_bound, **self.large_prime_budgets)

    def large_prime_stats(self):
        return dict(self.large_prime.stats) if self.large_prime is not None else None

    def large_prime_graph(self):
        return self.large_prime.graph_snapshot() if self.large_prime is not None else None

    def solver_view(self):
        if self.large_prime_promote and self.large_prime is not None:
            self.large_prime.promote()
            self.columns = list(self.large_prime.factor_base)
        columns, rows = self.columns, self.rows
        if self.close_gcds:
            columns, rows, gcd_stats = close_cofactor_gcds(
                columns, rows, self.factor_base_count)
            self.stats.update(gcd_stats)
        if not self.filter_singletons:
            self.filter_stats = None
            return columns, rows
        columns, rows, self.filter_stats = filter_singleton_cofactors(
            columns, rows, self.factor_base_count)
        return columns, rows

    def add_batch(self, data):
        self.initialize(data["factor_base"])
        if self.large_prime is not None:
            invalid_before = self.large_prime.stats["invalid_records"]
            rows, stats = self.large_prime.add_batch(data)
            with self.lock:
                self.rows = rows
                self.stats["probes"] += len(data["relations"])
                self.stats["hits"] = stats["cycle_relations"]
                self.stats["retained"] = len(rows)
                self.stats["smooth"] = stats["smooth"]
                self.stats["duplicates"] = stats["duplicates"]
                self.stats["false"] += stats["invalid_records"] - invalid_before
                self.stats["discarded"] = (stats["discarded_edges"] +
                                           stats["discarded_vertices"] +
                                           stats["discarded_relations"])
            return
        if self.native_arena is not None:
            self.native_arena.add_batch(data)
            if self.materialize_rows:
                columns = self.native_arena.columns()
                rows = self.native_arena.rows()
            else:
                columns = self.columns
                rows = ()
            stats = self.native_arena.stats()
        else:
            columns, _, rows, stats = build_columns(
                data, self.p, self.max_columns, initial_columns=self.columns,
                close_cofactor_pairs=self.close_cofactor_pairs)
        with self.lock:
            old_len = len(self.columns)
            if columns[:old_len] != self.columns:
                raise RuntimeError("factor base changed between batches")
            self.columns = columns
            self.cofactor_map.update({value: index for value, index in
                                      zip(columns[old_len:],
                                          range(old_len, len(columns)))})
            self.rows.extend(rows)
            if self.native_arena is not None:
                self.stats.update(stats)
            else:
                for key, value in stats.items():
                    self.stats[key] += value

    def close(self):
        if self.native_arena is not None:
            self.native_arena.close()


def run_batch(device, args, seed, scratch, cuda_collector=None, candidates=None):
    if candidates is None:
        candidates = args.candidates
    started = time.perf_counter()
    if device == "cpu":
        data = collect_cpu(args.p, args.g, args.h, args.bound, candidates, seed,
                           use_dag=args.use_dag)
        return data, time.perf_counter() - started
    if device == "cuda" and cuda_collector is not None:
        with CUDA_LOCK:
            if args.native_csr:
                data = cuda_collector.collect_view(args.p, args.g, args.h, args.bound,
                                                   candidates, seed)
            else:
                data = cuda_collector.collect(args.p, args.g, args.h, args.bound,
                                              candidates, seed)
        return data, time.perf_counter() - started
    if device == "cuda":
        path = os.path.join(scratch, f"cuda_{seed}.bin")
        command = [args.cuda_bin, "--p", str(args.p), "--g", str(args.g),
                   "--h", str(args.h), "--bound", str(args.bound),
                   "--candidates", str(candidates), "--seed", str(seed),
                   "--output-format", "bin", "--output", path]
        subprocess.run(command, check=True, capture_output=True, text=True)
        data = parse_binary(path)
        os.unlink(path)
        return data, time.perf_counter() - started
    if device == "fpga":
        path = os.path.join(scratch, f"fpga_{seed}.bin")
        command = [args.fpga_runner, "--xclbin", args.xclbin, "--p", str(args.p),
                   "--g", str(args.g), "--h", str(args.h), "--bound", str(args.bound),
                   "--candidates", str(candidates), "--seed", str(seed),
                   "--output", path]
        subprocess.run(command, check=True, capture_output=True, text=True)
        data = parse_binary(path)
        os.unlink(path)
        return data, time.perf_counter() - started
    raise ValueError(f"unknown device {device}")


def collect(args, event_writer=None):
    collect_started = time.perf_counter()
    if event_writer is None:
        event_writer = EventWriter(None, args)
    devices = []
    cuda_collector = None
    if args.device in ("cpu", "all"):
        devices.append("cpu")
    if args.device in ("cuda", "all"):
        batch_capacity = min(args.candidates, args.batch_size)
        if args.cuda_mp256_library:
            cuda_collector = CudaMp256RelationCollector(
                args.cuda_mp256_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp128_library:
            cuda_collector = CudaMp128RelationCollector(
                args.cuda_mp128_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp64_library:
            cuda_collector = CudaMp64RelationCollector(
                args.cuda_mp64_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp32_library:
            cuda_collector = CudaMp32RelationCollector(
                args.cuda_mp32_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp16_library:
            cuda_collector = CudaMp16RelationCollector(
                args.cuda_mp16_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp8_library:
            cuda_collector = CudaMp8RelationCollector(
                args.cuda_mp8_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_mp_library:
            cuda_collector = CudaMpRelationCollector(
                args.cuda_mp_library, batch_capacity)
            devices.append("cuda")
        elif args.cuda_library:
            cuda_collector = CudaRelationCollector(
                args.cuda_library, batch_capacity)
            devices.append("cuda")
        elif cuda_available(args.cuda_bin):
            devices.append("cuda")
    if args.device in ("fpga", "all") and fpga_available(args.xclbin):
        devices.append("fpga")
    if not devices:
        raise RuntimeError("no available decomposition device")

    native_version = (getattr(cuda_collector, "version", 2)
                      if args.native_csr and not args.large_prime_bound else None)
    direct_native = (args.native_csr and not args.large_prime_bound and
                     args.linear_solver in ("wiedemann", "block-wiedemann", "matrix-wiedemann") and
                     not (args.cofactor_pair_closure or args.filter_singleton_cofactors or
                          args.cofactor_gcd_closure))
    large_prime_budgets = {
        "max_edges": args.large_prime_max_edges,
        "max_vertices": args.large_prime_max_vertices,
        "max_relations": args.max_relations,
        "max_cycle_length": args.large_prime_max_cycle_length,
        "max_factor_steps": args.large_prime_max_factor_steps,
    }
    intake = RelationIntake(
        args.p, args.max_columns, close_cofactor_pairs=args.cofactor_pair_closure,
        filter_singletons=args.filter_singleton_cofactors,
        close_gcds=args.cofactor_gcd_closure, native_version=native_version,
        materialize_rows=not direct_native, large_prime_bound=args.large_prime_bound,
        large_prime_budgets=large_prime_budgets,
        large_prime_promote=args.large_prime_promote)
    order = args.group_order or args.p - 1
    order_factors = (tuple(int(value) for value in args.order_factors.split(","))
                     if args.order_factors else None)

    def analyze_current():
        if direct_native:
            columns = intake.native_arena.columns()
            _, arrays = intake.native_arena.view()
            valid_indices = []
            verification_failures = 0
            verification_order = args.p - 1
            for index in range(len(arrays["row_ptr"]) - 1):
                left = 1
                start, end = arrays["row_ptr"][index:index + 2]
                for position in range(int(start), int(end)):
                    base = columns[int(arrays["col_idx"][position])]
                    exponent = int(arrays["values"][position]) % verification_order
                    left = left * pow(base, exponent, args.p) % args.p
                b = relation_int(arrays["rhs_b"][index])
                if b:
                    left = left * pow(args.h, (-b) % verification_order, args.p) % args.p
                a = relation_int(arrays["rhs_a"][index])
                if left != pow(args.g, a % verification_order, args.p):
                    verification_failures += 1
                else:
                    valid_indices.append(index)
            if verification_failures:
                flat = csr_take(arrays["row_ptr"], arrays["col_idx"], arrays["values"],
                                arrays["rhs_a"], arrays["rhs_b"], valid_indices)
                arrays = dict(zip(
                    ("row_ptr", "col_idx", "values", "rhs_a", "rhs_b"), flat))
            unknowns = len(columns) + 1
            projection = None
            if order_factors is not None and len(order_factors) == 1:
                projection = csr_analyze_projection(
                    arrays["row_ptr"], arrays["col_idx"], arrays["values"],
                    arrays["rhs_a"], arrays["rhs_b"], unknowns,
                    len(columns), order)
            arena = NativeSolverState(arrays, columns, verification_failures)
            return None, projection, arena
        columns, rows = intake.solver_view()
        unknowns = len(columns) + 1
        target_column = len(columns)
        arena = CsrRelationArena(
            order, tuple(columns), args.p, args.g, args.h, verification_modulus=args.p - 1)
        for a, b, coefficients in rows:
            row = dict(coefficients)
            target_coefficient = -b
            if target_coefficient:
                row[target_column] = row.get(target_column, 0) + target_coefficient
            arena.append(row, a)
        reduction = None
        projection = None
        if order_factors is not None and len(order_factors) == 1:
            reduction, projection = analyze_projection(
                arena.rows(), order, unknowns, target_column)
        return reduction, projection, arena

    total = args.candidates
    batch = args.batch_size
    batch_count = 0
    target_identified = False
    reduction = projection = arena = None
    pending = set()
    submitted = 0
    collection_seconds = 0.0
    scratch = tempfile.mkdtemp(prefix="compact-scheduler-")

    def emit(stage, **payload):
        event_writer.emit(
            stage, wall_seconds=time.perf_counter() - collect_started,
            candidates_total=total, candidates_submitted=submitted,
            batches_submitted=batch_count, relation_count=intake.relation_count(),
            **payload)

    emit("initializing", devices=devices, solver=args.linear_solver,
         block_width=args.block_width, native_csr=args.native_csr,
         large_prime_bound=args.large_prime_bound)
    executor = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
        max_workers=max(1, args.max_pending))
    while ((submitted < total and intake.relation_count() < args.max_relations and
            not target_identified) or pending):
        while (submitted < total and len(pending) < args.max_pending and
               intake.relation_count() < args.max_relations and not target_identified):
            batch_candidates = min(batch, total - submitted)
            seed = args.seed + submitted
            device = devices[batch_count % len(devices)]
            future = executor.submit(run_batch, device, args, seed, scratch,
                                     cuda_collector, batch_candidates)
            pending.add(future)
            submitted += batch_candidates
            batch_count += 1
            emit("batch-submitted", device=device, seed=seed,
                 batch_candidates=batch_candidates, pending_batches=len(pending))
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
            emit("batch-intake", batch_seconds=seconds,
                 collection_seconds=collection_seconds,
                 cache_stats=dict(intake.stats), large_prime=intake.large_prime_stats(),
                 graph=intake.large_prime_graph(),
                 materialized_relation_rows=len(intake.rows))
            if args.until_identifiable and order_factors is not None and len(order_factors) == 1:
                reduction, projection, arena = analyze_current()
                emit("projection", projection=projection,
                     graph=intake.large_prime_graph())
                target_identified = projection["target_identifiable"]
                if target_identified:
                    break
            if intake.relation_count() >= args.max_relations:
                break

    executor.shutdown(wait=True)
    if cuda_collector is not None:
        cuda_collector.close()
    if arena is None:
        emit("analyzing")
        reduction, projection, arena = analyze_current()
    unknowns = len(arena.factor_base) + 1
    target_column = len(arena.factor_base)
    verified_relation_count = (arena.row_count if direct_native else len(arena.rows()))
    emit("projection", projection=projection, unknowns=unknowns,
         verified_relations=verified_relation_count,
         false_relations=intake.stats["false"] + arena.verification_failures,
         large_prime=intake.large_prime_stats(), graph=intake.large_prime_graph())
    if args.collect_only:
        intake.close()
        wall_seconds = time.perf_counter() - collect_started
        return {
            "status": "collection-only",
            "solver": "not-run",
            "projection": projection,
            "devices": devices,
            "batches_submitted": batch_count,
            "collection_seconds": collection_seconds,
            "solve_seconds": 0.0,
            "total_seconds": collection_seconds,
            "wall_seconds": wall_seconds,
            "effective_full_rank_relations_per_second": (
                projection["matrix_rank"] / wall_seconds
                if projection is not None and wall_seconds > 0 else None),
            "verified_relations": verified_relation_count,
            "materialized_relation_rows": len(intake.rows),
            "false_relations": intake.stats["false"] + arena.verification_failures,
            "columns": len(arena.factor_base),
            "cache_stats": intake.stats,
            "large_prime": intake.large_prime_stats(),
            "singleton_filter": intake.filter_stats,
            "retained_bytes": {
                "intake": intake.retained_bytes(),
                "relation_arena": arena.stats()["retained_bytes"],
                "total": intake.retained_bytes() + arena.stats()["retained_bytes"],
            },
            "cache_hit_rate": intake.stats["hits"] / intake.stats["probes"] if intake.stats["probes"] else None,
            "candidates": 0,
            "verified": 0,
            "scalar": None,
        }
    emit("solving", solver=args.linear_solver, block_width=args.block_width,
         unknowns=unknowns, projection=projection)
    solve_started = time.perf_counter()
    try:
        if direct_native:
            arrays = arena.arrays
            candidates = csr_solve_target_projection(
                arrays["row_ptr"], arrays["col_idx"], arrays["values"],
                arrays["rhs_a"], arrays["rhs_b"], unknowns, target_column, order,
                factors=order_factors, solver=args.linear_solver,
                block_width=args.block_width, matrix_max_degree=args.matrix_max_degree)
        else:
            candidates = solve_target_projection(
                arena.rows(), unknowns, order, target_column,
                factors=order_factors, reduction=reduction, solver=args.linear_solver,
                block_width=args.block_width)
    except UnderdeterminedProjection:
        candidates = None
    verified = [] if candidates is None else [
        d for d in candidates if pow(args.g, d % order, args.p) == args.h]
    intake.close()
    solve_seconds = time.perf_counter() - solve_started
    wall_seconds = time.perf_counter() - collect_started
    return {
        "status": "underdetermined" if candidates is None else "complete",
        "solver": "insufficient-rank" if candidates is None else "target-projection",
        "projection": projection,
        "devices": devices,
        "batches_submitted": batch_count,
        "collection_seconds": collection_seconds,
        "solve_seconds": solve_seconds,
        "total_seconds": collection_seconds + solve_seconds,
        "wall_seconds": wall_seconds,
        "effective_full_rank_relations_per_second": (
            projection["matrix_rank"] / wall_seconds
            if projection is not None and wall_seconds > 0 else None),
        "verified_relations": verified_relation_count,
        "materialized_relation_rows": len(intake.rows),
        "false_relations": intake.stats["false"] + arena.verification_failures,
        "columns": len(arena.factor_base),
        "cache_stats": intake.stats,
        "large_prime": intake.large_prime_stats(),
        "singleton_filter": intake.filter_stats,
        "retained_bytes": {
            "intake": intake.retained_bytes(),
            "relation_arena": arena.stats()["retained_bytes"],
            "total": intake.retained_bytes() + arena.stats()["retained_bytes"],
        },
        "cache_hit_rate": intake.stats["hits"] / intake.stats["probes"] if intake.stats["probes"] else None,
        "candidates": len(candidates or []),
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
    parser.add_argument("--group-order", type=int, default=0,
                        help="finite-field relation modulus; defaults to p-1")
    parser.add_argument("--order-factors",
                        help="comma-separated pairwise-coprime prime-power factors")
    parser.add_argument("--linear-solver",
                        choices=("gaussian", "wiedemann", "block-wiedemann", "matrix-wiedemann"),
                        default="gaussian", help="prime-field relation solver")
    parser.add_argument("--block-width", type=int, default=4,
                        help="right-hand-side/projection channels for block Wiedemann")
    parser.add_argument("--matrix-max-degree", type=int, default=4,
                        help="maximum matrix-valued block recurrence degree")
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
    library_group = parser.add_mutually_exclusive_group()
    library_group.add_argument(
        "--cuda-library", help="legacy persistent pinned CUDA shared library")
    library_group.add_argument(
        "--cuda-mp-library", help="persistent multi-precision CUDA shared library")
    library_group.add_argument(
        "--cuda-mp8-library", help="persistent eight-limb CUDA shared library")
    library_group.add_argument(
        "--cuda-mp16-library", help="persistent sixteen-limb CUDA shared library")
    library_group.add_argument(
        "--cuda-mp32-library", help="persistent thirty-two-limb CUDA shared library")
    library_group.add_argument(
        "--cuda-mp64-library", help="persistent sixty-four-limb CUDA shared library")
    library_group.add_argument(
        "--cuda-mp128-library", help="persistent 128-limb CUDA shared library")
    library_group.add_argument(
        "--cuda-mp256-library", help="persistent 256-limb CUDA shared library")
    parser.add_argument("--collect-only", action="store_true",
                        help="verify collected relations but do not run target projection")
    parser.add_argument("--native-csr", action="store_true",
                        help="use pinned CUDA views and native cofactor/CSR assembly")
    parser.add_argument("--until-identifiable", action="store_true",
                        help="continue batches until the target is identifiable or the cap is reached")
    parser.add_argument("--cofactor-pair-closure", action="store_true",
                        help="reuse pairs of known cofactors before adding new columns")
    parser.add_argument("--cofactor-gcd-closure", action="store_true",
                        help="split large cofactors into shared gcd factors across relations")
    parser.add_argument("--filter-singleton-cofactors", action="store_true",
                        help="discard relations that cannot form large-prime collisions")
    parser.add_argument("--large-prime-bound", type=int, default=0,
                        help="enable bounded one/two-large-prime Python graph closure")
    parser.add_argument("--large-prime-promote", action="store_true",
                        help="retry deferred residuals with bounded factor-base promotion")
    parser.add_argument("--large-prime-max-edges", type=int, default=65536,
                        help="maximum stored partial-relation graph edges")
    parser.add_argument("--large-prime-max-vertices", type=int, default=65537,
                        help="maximum graph vertices, including the root")
    parser.add_argument("--large-prime-max-cycle-length", type=int, default=4096,
                        help="longest fundamental cycle assembled into a relation")
    parser.add_argument("--large-prime-max-factor-steps", type=int, default=100000,
                        help="per-record residual prefilter/Pollard-rho work cap")
    parser.add_argument("--fpga-runner", default="./fpga_runner")
    parser.add_argument("--xclbin")
    parser.add_argument("--output", default="-")
    parser.add_argument("--event-output", help="write atomic live visualization events to this JSON file")
    args = parser.parse_args()
    if min(args.candidates, args.batch_size, args.max_pending, args.max_columns,
          args.max_relations, args.query_ms, args.block_width,
          args.large_prime_max_edges, args.large_prime_max_vertices,
          args.large_prime_max_cycle_length, args.large_prime_max_factor_steps) < 1:
        parser.error("all budgets must be positive")
    if args.large_prime_bound and (args.cofactor_pair_closure or args.cofactor_gcd_closure):
        parser.error("large-prime graph closure replaces legacy pair/GCD closure")
    if args.large_prime_promote and not args.large_prime_bound:
        parser.error("--large-prime-promote requires --large-prime-bound")
    event_writer = EventWriter(args.event_output, args)
    try:
        report = collect(args, event_writer) if args.mode == "ff-dlp" else collect_ecdlp_mode(args)
    except Exception as error:
        event_writer.emit("failed", error=str(error))
        raise
    if args.secret is not None:
        report["secret"] = args.secret
        report["match"] = report["scalar"] == args.secret
    event_writer.emit("finished", report=report)
    payload = json.dumps(report, indent=2)
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as handle:
            handle.write(payload + "\n")


if __name__ == "__main__":
    main()
