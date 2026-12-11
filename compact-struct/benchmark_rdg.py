#!/usr/bin/env python3
"""Exhaustive correctness checks and paired BRDG performance measurements."""

import argparse
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
import resource
import statistics
import time

import z3

from hashed_s3_oracle import HashedS3Oracle, exhaustive_coverage, random_disjoint_bases
from rdg import BoundedResidualDecompositionGraph, ByteLRU
from relation_oracle import CURVES, Curve
from toy_experiment import add, curve_points, mul


def negate(curve, point):
    return None if point is None else (point[0], -point[1] % curve.p)


def verify_sum(curve, target, result):
    assert result["status"] == "sat", result
    total = None
    for point in result["points"]:
        total = add(total, point, curve.p, curve.a)
    assert total == target, (target, result)


def coverage_distinct(curve, bases):
    expanded = []
    for base in bases:
        representatives = base.representatives(curve)
        expanded.append(tuple(point for rep in representatives
                              for point in (rep, (rep[0], -rep[1] % curve.p))))
    covered = set()
    for tuple_points in product(*expanded):
        if tuple_points[0][0] == tuple_points[1][0]:
            continue
        if tuple_points[2][0] == tuple_points[3][0]:
            continue
        total = None
        for point in tuple_points:
            total = add(total, point, curve.p, curve.a)
        covered.add(total)
    return covered


def self_check():
    started = time.perf_counter()
    checked_targets = 0
    pair_checked_targets = 0
    checked_lanes = 0
    symmetry_checked_targets = 0
    middle_hits = 0
    variants = ((False, "lsb"), (True, "lsb"), (False, "msb"))
    for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
        rng = random.Random(7300 + curve.order)
        bases, _ = random_disjoint_bases(curve, 2, rng)
        coverage = exhaustive_coverage(curve, bases)
        points = [point for point in curve_points(curve.p, curve.a, curve.b)
                  if point is not None]
        for use_assumptions, lane_end in variants:
            oracle = BoundedResidualDecompositionGraph(
                curve, bases, timeout_ms=2000, use_assumptions=use_assumptions)
            for target in points:
                result = oracle.decompose(target, lane_end=lane_end)
                assert result["status"] != "unknown", (curve, target, result)
                assert (result["status"] == "sat") == (target in coverage), (target, result)
                if result["status"] == "sat":
                    verify_sum(curve, target, result)
                checked_targets += 1
            positive = next(point for point in points if point in coverage)
            opposite = negate(curve, positive)
            oracle.residuals.clear()
            cached = oracle.decompose(opposite, lane_end=lane_end)
            assert cached["source"] in ("middle_cache", "residual_cache"), cached
            if cached["source"] == "middle_cache":
                middle_hits += 1
                before = oracle.counts["solver_checks"]
                verify_sum(curve, opposite, cached)
                assert oracle.counts["solver_checks"] == before
            repeated = oracle.decompose(opposite, lane_end=lane_end)
            assert repeated["source"] == "residual_cache"
            verify_sum(curve, opposite, repeated)

            absent = next((point for point in points if point not in coverage), None)
            for target in (positive, absent):
                if target is None:
                    continue
                outcomes = []
                for lane in product(range(2), repeat=2):
                    result = oracle.decompose(target, 1, lane, lane_end)
                    assert result["status"] != "unknown", (target, lane, result)
                    if result["status"] == "sat":
                        verify_sum(curve, target, result)
                    outcomes.append(result["status"])
                    checked_lanes += 1
                assert (any(status == "sat" for status in outcomes)) == (target in coverage)
                assert "unsat" not in outcomes

        pair_oracle = BoundedResidualDecompositionGraph(
            curve, bases, timeout_ms=2000, pair_setup=True)
        pair_report = pair_oracle.warm_pairs(16)
        assert pair_report["complete"], pair_report
        for target in points:
            result = pair_oracle.decompose(target)
            assert (result["status"] == "sat") == (target in coverage), (target, result)
            assert result["source"] != "solver", (target, result)
            if result["status"] == "sat":
                verify_sum(curve, target, result)
            pair_checked_targets += 1
        assert pair_oracle.counts["solver_checks"] == 0
    assert middle_hits >= 1

    symmetric_curve = Curve(31, 0, 3, 43, (1, 2))
    rng = random.Random(9713)
    disjoint_bases, _ = random_disjoint_bases(symmetric_curve, 6, rng)
    symmetric_bases = (disjoint_bases[0], disjoint_bases[0],
                       disjoint_bases[1], disjoint_bases[1])
    symmetric_coverage = coverage_distinct(symmetric_curve, symmetric_bases)
    points = [point for point in curve_points(symmetric_curve.p, symmetric_curve.a,
                                              symmetric_curve.b) if point is not None]
    plain_oracle = BoundedResidualDecompositionGraph(symmetric_curve, symmetric_bases,
                                                     timeout_ms=2000)
    sym_oracle = BoundedResidualDecompositionGraph(symmetric_curve, symmetric_bases,
                                                   timeout_ms=2000, symmetry_breaking=True)
    for target in points:
        plain = plain_oracle.decompose(target)
        symmetric = sym_oracle.decompose(target)
        assert plain["status"] != "unknown" and symmetric["status"] != "unknown"
        assert (plain["status"] == "sat") == (target in symmetric_coverage), (target, plain)
        assert plain["status"] == symmetric["status"], (target, plain, symmetric)
        if symmetric["status"] == "sat":
            verify_sum(symmetric_curve, target, symmetric)
        symmetry_checked_targets += 1
    assert symmetry_checked_targets > 0

    curve = Curve(13, 0, 2, 19, (1, 4))
    rng = random.Random(73)
    bases, _ = random_disjoint_bases(curve, 2, rng)
    target = next(point for point in exhaustive_coverage(curve, bases) if point is not None)
    oracle = BoundedResidualDecompositionGraph(
        curve, bases, timeout_ms=2000, max_generation_queries=1,
        residual_cache_bytes=65536, middle_cache_bytes=1)
    first = oracle.decompose(target)
    assert first["status"] == "sat"
    second_target = next(point for point in curve_points(curve.p, curve.a, curve.b)
                         if point is not None and point[0] != target[0])
    oracle.decompose(second_target)
    assert oracle.generation == 1
    checks = oracle.counts["solver_checks"]
    retained = oracle.decompose(target)
    assert retained["source"] == "residual_cache"
    assert oracle.counts["solver_checks"] == checks
    assert oracle.residuals.invalidations == 0

    oracle = BoundedResidualDecompositionGraph(curve, bases, timeout_ms=2000)
    oracle.solver.check = lambda: z3.unknown
    unresolved = oracle.decompose(target)
    assert unresolved["status"] == "unknown" and unresolved["reset_after_unknown"]
    assert oracle.generation == 1

    cache = ByteLRU(120)
    cache.put("a", "x" * 50)
    cache.put("b", "y" * 50)
    cache.get("a")
    cache.put("c", "z" * 50)
    assert cache.bytes <= cache.capacity_bytes and cache.evictions >= 1
    assert cache.get("a") is not None and cache.get("b") is None

    oracle = BoundedResidualDecompositionGraph(curve, bases)
    for invalid in (None, (0, 0)):
        try:
            oracle.decompose(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid target was accepted")
    try:
        oracle.decompose(target, quotient_bits=2, lane=(0, 4))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid quotient lane was accepted")
    return {
        "status": "passed",
        "curves": [19, 43],
        "checked_targets": checked_targets,
        "pair_checked_targets": pair_checked_targets,
        "checked_lanes": checked_lanes,
        "symmetry_checked_targets": symmetry_checked_targets,
        "variants": ["push-lsb", "assumptions-lsb", "push-msb"],
        "middle_cache_cross_target_hits": middle_hits,
        "seconds": time.perf_counter() - started,
    }


def canonical_result(result):
    return {key: value for key, value in result.items()
            if key not in ("statistics", "witness", "points", "representatives")}


def run_brgd_lanes(oracle, target, quotient_bits, max_lanes, lane_end="lsb"):
    started = time.perf_counter()
    lanes = product(range(1 << quotient_bits), repeat=2)
    total_lanes = 1 << (2 * quotient_bits)
    attempts = []
    for index, lane in enumerate(lanes):
        if index >= max_lanes:
            break
        result = oracle.decompose(target, quotient_bits, lane, lane_end)
        attempts.append(result)
        if result["status"] in ("sat", "unknown"):
            break
    statuses = [result["status"] for result in attempts]
    if "sat" in statuses:
        status = "sat"
    elif "unknown" in statuses:
        status = "unknown"
    elif len(attempts) == total_lanes:
        status = "unsat"
    else:
        status = "not_found"
    selected = next((result for result in attempts if result["status"] == "sat"), attempts[-1])
    return {
        "status": status,
        "seconds": time.perf_counter() - started,
        "lane_attempts": len(attempts),
        "total_lanes": total_lanes,
        "result": selected,
        "points": selected.get("points"),
        "sources": [result["source"] for result in attempts],
        "resets": sum(result["reset_after_unknown"] or result["reset_before_check"]
                      for result in attempts),
    }


def benchmark(args):
    curves = (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2)))
    curves += tuple(curve for curve in CURVES if curve.order <= args.max_order)
    methods = ("fresh", "shared", "brdg-q0", "brdg-q1", "brdg-q2",
               "brdg-q1-msb", "brdg-q2-msb", "brdg-assume-q0", "brdg-assume-q1",
               "brdg-pair", "brdg-pair-sym")
    method_specs = {
        "brdg-q0": (0, "lsb", False, False, False),
        "brdg-q1": (1, "lsb", False, False, False),
        "brdg-q2": (2, "lsb", False, False, False),
        "brdg-q1-msb": (1, "msb", False, False, False),
        "brdg-q2-msb": (2, "msb", False, False, False),
        "brdg-assume-q0": (0, "lsb", True, False, False),
        "brdg-assume-q1": (1, "lsb", True, False, False),
        "brdg-pair": (0, "lsb", False, True, False),
        "brdg-pair-sym": (0, "lsb", False, True, True),
    }
    rows = []
    raw = []
    batches = []
    for curve in curves:
        for trial in range(args.trials):
            seed = args.seed + 1000 * curve.order + trial
            rng = random.Random(seed)
            bases, _ = random_disjoint_bases(curve, args.expected_size, rng)
            coverage = exhaustive_coverage(curve, bases)
            positive = next(point for point in coverage if point is not None)
            targets = [positive]
            while len(targets) < args.targets:
                candidate = mul(rng.randrange(curve.order), curve.generator,
                                curve.p, curve.a)
                if candidate is not None and candidate not in targets:
                    targets.append(candidate)
            method_order = list(methods)
            random.Random(seed ^ 0xB7D6).shuffle(method_order)
            for method in method_order:
                batch_started = time.perf_counter()
                oracle = None
                if method in ("fresh", "shared"):
                    if method == "shared":
                        oracle = HashedS3Oracle(curve, bases, timeout_ms=args.timeout_ms,
                                                seed=args.seed)
                    setup_seconds = 0.0 if method == "fresh" else oracle.metadata["build_seconds"]
                else:
                    quotient_bits, lane_end, use_assumptions, pair_setup, \
                        symmetry_breaking = method_specs[method]
                    oracle = BoundedResidualDecompositionGraph(
                        curve, bases, timeout_ms=args.timeout_ms, seed=args.seed,
                        max_generation_queries=args.generation_queries,
                        residual_cache_bytes=args.cache_bytes,
                        middle_cache_bytes=args.cache_bytes,
                        pair_setup=pair_setup, use_assumptions=use_assumptions,
                        symmetry_breaking=symmetry_breaking)
                    setup_seconds = oracle.metadata["build_seconds"]
                    if pair_setup:
                        pair_report = oracle.warm_pairs(args.pair_models)
                        setup_seconds += pair_report["seconds"]
                batch_records = []
                for target_index, target in enumerate(targets):
                    if method == "fresh":
                        query_started = time.perf_counter()
                        oracle = HashedS3Oracle(curve, bases, timeout_ms=args.timeout_ms,
                                                seed=args.seed)
                        setup_seconds = oracle.metadata["build_seconds"]
                        result = oracle.decompose(target)
                        seconds = time.perf_counter() - query_started
                        lane_attempts = 1
                        total_lanes = 1
                        sources = ["solver"]
                        resets = int(result["reset_after_unknown"])
                    elif method in ("shared", "brdg-pair"):
                        result = oracle.decompose(target)
                        seconds = result["seconds"]
                        lane_attempts = 1
                        total_lanes = 1
                        sources = [result.get("source", "solver")]
                        resets = (int(result["reset_after_unknown"]) +
                                  int(result.get("reset_before_check", False)))
                    else:
                        aggregate = run_brgd_lanes(oracle, target, quotient_bits,
                                                   args.max_lanes, lane_end)
                        result = aggregate["result"]
                        result = dict(result, status=aggregate["status"])
                        seconds = aggregate["seconds"]
                        lane_attempts = aggregate["lane_attempts"]
                        total_lanes = aggregate["total_lanes"]
                        sources = aggregate["sources"]
                        resets = aggregate["resets"]
                    if result["status"] == "sat":
                        verify_sum(curve, target, result)
                    setup_share = 0.0 if method == "fresh" else setup_seconds / len(targets)
                    row = {
                        "order": curve.order,
                        "p": curve.p,
                        "trial": trial,
                        "target_index": target_index,
                        "method": method,
                        "status": result["status"],
                        "verified": int(result["status"] == "sat"),
                        "decisive": int(result["status"] in ("sat", "unsat")),
                        "known_covered": int(target in coverage),
                        "seconds": seconds + setup_share,
                        "online_seconds": seconds,
                        "setup_share_seconds": setup_share,
                        "lane_attempts": lane_attempts,
                        "total_lanes": total_lanes,
                        "lane_end": result.get("lane_end"),
                        "use_assumptions": int(method_specs.get(
                            method, (0, "lsb", False, False, False))[2]),
                        "pair_setup": int(bool(method_specs.get(
                            method, (0, "lsb", False, False, False))[3])),
                        "symmetry_breaking": int(bool(method_specs.get(
                            method, (0, "lsb", False, False, False))[4])),
                        "resets": resets,
                        "middle_cache_hits": sources.count("middle_cache"),
                        "residual_cache_hits": sources.count("residual_cache"),
                        "complete_pair_hits": sources.count("complete_pair_sets"),
                        "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                    rows.append(row)
                    batch_records.append(dict(row=row, curve=asdict(curve), target=target,
                                              bases=[asdict(base) for base in bases],
                                              result=canonical_result(result)))
                batch_seconds = time.perf_counter() - batch_started
                state = oracle.state_metadata() if method.startswith("brdg") else None
                batches.append({"order": curve.order, "trial": trial, "method": method,
                                "seconds": batch_seconds, "state": state})
                raw.extend(batch_records)
                print(f"r={curve.order} trial={trial} {method}: "
                      f"{sum(row['verified'] for row in rows[-len(targets):])}/{len(targets)} sat, "
                      f"{batch_seconds:.4f}s", flush=True)
    summary = []
    for order in sorted({row["order"] for row in rows}):
        for method in methods:
            selected = [row for row in rows if row["order"] == order and row["method"] == method]
            batch = [row for row in batches if row["order"] == order and row["method"] == method]
            summary.append({
                "order": order,
                "method": method,
                "queries": len(selected),
                "verified": sum(row["verified"] for row in selected),
                "decisive": sum(row["decisive"] for row in selected),
                "unknown": sum(row["status"] == "unknown" for row in selected),
                "median_charged_seconds": statistics.median(row["seconds"] for row in selected),
                "total_charged_seconds": sum(row["seconds"] for row in selected),
                "batch_seconds": sum(row["seconds"] for row in batch),
                "lane_attempts": sum(row["lane_attempts"] for row in selected),
            })
    gates = []
    for order in sorted({row["order"] for row in rows}):
        shared = next(row for row in summary if row["order"] == order and row["method"] == "shared")
        for method in tuple(m for m in methods if m.startswith("brdg")):
            candidate = next(row for row in summary if row["order"] == order and row["method"] == method)
            comparable = (candidate["decisive"] >= shared["decisive"] and
                          candidate["verified"] >= shared["verified"] and
                          candidate["unknown"] <= shared["unknown"])
            measurable = candidate["decisive"] > 0
            genuine = (measurable and comparable and
                       candidate["median_charged_seconds"] < shared["median_charged_seconds"]
                       and candidate["batch_seconds"] < shared["batch_seconds"])
            gates.append(dict(order=order, method=method, measurable=measurable,
                              comparable_coverage=comparable,
                              faster_median=(candidate["median_charged_seconds"] <
                                             shared["median_charged_seconds"]),
                              faster_batch=candidate["batch_seconds"] < shared["batch_seconds"],
                              genuine_acceleration=genuine))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (args.output_dir / "rdg_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "status": "complete",
        "seed": args.seed,
        "timeout_ms": args.timeout_ms,
        "targets_per_trial": args.targets,
        "trials": args.trials,
        "max_lanes": args.max_lanes,
        "generation_queries": args.generation_queries,
        "cache_bytes_per_structure": args.cache_bytes,
        "pair_models_per_side": args.pair_models,
        "timing": "Fresh charges every build. Shared and BRDG charge one build divided across each batch. "
                  "All query attempts, lane retries, resets, lifting, and verification are included.",
        "acceleration_gate": "Comparable verified/decisive/unknown coverage and both lower median "
                             "charged per-target time and lower total batch time than shared.",
        "summary": summary,
        "gates": gates,
        "batches": batches,
        "records": raw,
    }
    (args.output_dir / "rdg_benchmark.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--timeout-ms", type=int, default=250)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--targets", type=int, default=4)
    parser.add_argument("--expected-size", type=int, default=2)
    parser.add_argument("--max-order", type=int, default=2113)
    parser.add_argument("--max-lanes", type=int, default=16)
    parser.add_argument("--generation-queries", type=int, default=64)
    parser.add_argument("--cache-bytes", type=int, default=65536)
    parser.add_argument("--pair-models", type=int, default=16)
    args = parser.parse_args()
    if min(args.timeout_ms, args.trials, args.targets, args.expected_size,
           args.max_lanes, args.generation_queries, args.cache_bytes, args.pair_models) < 1:
        parser.error("all counts, budgets, and sizes must be positive")
    if not args.self_check and not args.benchmark:
        args.self_check = True
    if args.self_check:
        print(json.dumps(self_check(), indent=2))
    if args.benchmark:
        manifest = benchmark(args)
        print(json.dumps({"summary": manifest["summary"], "gates": manifest["gates"]}, indent=2))


if __name__ == "__main__":
    main()
