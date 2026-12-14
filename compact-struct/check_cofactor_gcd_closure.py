#!/usr/bin/env python3
"""Check large-prime GCD closure and its measured rank effect."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, SEED
from cuda_harness import close_cofactor_gcds, filter_singleton_cofactors
from mp_engine import MP_PRIMES


def synthetic_check():
    columns, rows, stats = close_cofactor_gcds(
        [2, 3, 35, 55, 77],
        [(17, 0, {2: 1}), (19, 0, {3: 1}), (23, 0, {4: 1})], 2)
    if columns != [2, 3, 5, 7, 11]:
        raise SystemExit(f"GCD closure produced wrong columns: {columns}")
    expected = [{2: 1, 3: 1}, {2: 1, 4: 1}, {3: 1, 4: 1}]
    if [row[2] for row in rows] != expected:
        raise SystemExit(f"GCD closure produced wrong rows: {rows}")
    if stats != {"gcd_relations": 2, "gcd_splits": 1, "gcd_terms": 3}:
        raise SystemExit(f"GCD closure produced wrong statistics: {stats}")
    _, filtered, filter_stats = filter_singleton_cofactors(columns, rows, 2)
    if len(filtered) != 3 or filter_stats["removed_rows"] != 0:
        raise SystemExit(f"GCD cycle was incorrectly filtered: {filter_stats}")
    print("synthetic residuals 35, 55, 77 form a filterable 5/7/11 cycle")


def run_scheduler(library, bits, candidates, filter_singletons=False):
    p, full_generator = MP_PRIMES[bits]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    output = os.path.join(tempfile.mkdtemp(), "gcd_closure.json")
    command = [
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp-library", library, "--cofactor-gcd-closure",
        "--p", str(p), "--g", str(generator), "--h", str(target),
        "--secret", "796", "--group-order", str(q), "--order-factors", str(q),
        "--bound", "97", "--candidates", str(candidates),
        "--batch-size", str(candidates), "--max-pending", "1",
        "--max-columns", str(25 + candidates), "--seed", str(SEED),
        "--output", output,
    ]
    if filter_singletons:
        command.insert(6, "--filter-singleton-cofactors")
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=300,
                   env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        return json.load(handle)


def main():
    synthetic_check()
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    candidates = int(sys.argv[2]) if len(sys.argv) > 2 else CANDIDATES
    for bits in (128, 256):
        report = run_scheduler(library, bits, candidates)
        stats = report["cache_stats"]
        projection = report["projection"]
        if report["false_relations"] or report["verified_relations"] != candidates:
            raise SystemExit(f"p{bits} relation verification failed: {report}")
        if (projection["matrix_rank"] != candidates or
                projection["nonpivot_columns"] != 26 + stats["gcd_splits"]):
            raise SystemExit(f"p{bits} inconsistent split/rank accounting: {report}")
        print(f"p{bits}: gcd_relations={stats['gcd_relations']}, "
              f"gcd_splits={stats['gcd_splits']}, "
              f"rank={projection['matrix_rank']}/{projection['unknowns']}, "
              f"nonpivot={projection['nonpivot_columns']}")
        filtered = run_scheduler(library, bits, candidates, True)
        filter_stats = filtered["singleton_filter"]
        if filtered["false_relations"] or filter_stats["output_rows"] != 0:
            raise SystemExit(f"p{bits} unexpectedly retained a cycle: {filtered}")
        print(f"p{bits}: singleton filtering retained 0/{candidates} rows; no cycles found")


if __name__ == "__main__":
    main()
