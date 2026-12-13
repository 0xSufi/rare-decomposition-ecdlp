#!/usr/bin/env python3
"""Check singleton-cofactor filtering and its high-field rank effect."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, SEED
from check_scheduler_mp_solve import run_scheduler as run_solver
from cuda_harness import filter_singleton_cofactors
from mp_engine import MP_PRIMES


def synthetic_check():
    columns = [2, 3, 5, 7, 11]
    rows = [
        (10, 0, {2: 1}),
        (11, 0, {2: 1}),
        (12, 0, {3: 1}),
        (13, 0, {4: 1}),
        (14, 0, {0: 1}),
    ]
    filtered_columns, filtered_rows, stats = filter_singleton_cofactors(columns, rows, 2)
    if filtered_columns != [2, 3, 5] or len(filtered_rows) != 3:
        raise SystemExit(f"ordinary collision filter failed: {filtered_columns}, {filtered_rows}")
    if stats["removed_rows"] != 2 or stats["removed_columns"] != 2 or stats["passes"] != 2:
        raise SystemExit(f"ordinary collision statistics failed: {stats}")

    cascading = [
        (20, 0, {2: 1, 3: 1}),
        (21, 0, {2: 1}),
        (22, 0, {4: 1}),
        (23, 0, {4: 1}),
    ]
    filtered_columns, filtered_rows, stats = filter_singleton_cofactors(
        columns, cascading, 2)
    if filtered_columns != [2, 3, 11] or len(filtered_rows) != 2:
        raise SystemExit(f"cascading collision filter failed: {filtered_columns}, {filtered_rows}")
    if any(row[2] != {2: 1} for row in filtered_rows):
        raise SystemExit(f"collision columns were not renumbered correctly: {filtered_rows}")
    if stats["removed_rows"] != 2 or stats["removed_columns"] != 2 or stats["passes"] != 3:
        raise SystemExit(f"cascading collision statistics failed: {stats}")
    print("synthetic repeated, singleton, smooth, and cascading relations filtered correctly")


def run_scheduler(library, bits, library_option="--cuda-mp32-library",
                  candidates=CANDIDATES):
    p, full_generator = MP_PRIMES[bits]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    output = os.path.join(tempfile.mkdtemp(), "singleton_filter.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        library_option, library, "--filter-singleton-cofactors",
        "--p", str(p), "--g", str(generator), "--h", str(target),
        "--secret", "796", "--group-order", str(q), "--order-factors", str(q),
        "--bound", "97", "--candidates", str(candidates),
        "--batch-size", str(candidates), "--max-pending", "1",
        "--max-columns", str(25 + candidates), "--seed", str(SEED),
        "--output", output,
    ], check=True, capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        return json.load(handle)


def main():
    synthetic_check()
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp32.so"
    library_option = sys.argv[2] if len(sys.argv) > 2 else "--cuda-mp32-library"
    field_sizes = (tuple(int(bits) for bits in sys.argv[3].split(","))
                   if len(sys.argv) > 3 else (1536, 2048))
    candidates = int(sys.argv[4]) if len(sys.argv) > 4 else CANDIDATES
    small = run_solver(library, 2311, 3, 1142, 796, 2310,
                       (2, 3, 5, 7, 11), 4096, 256, library_option,
                       ("--filter-singleton-cofactors",))
    if small["status"] != "complete" or small["scalar"] != 796 or not small["match"]:
        raise SystemExit(f"singleton filter broke the small solve: {small}")
    stats = small["singleton_filter"]
    if stats["input_rows"] != 3727 or stats["output_rows"] != 3703:
        raise SystemExit(f"unexpected small-control collision statistics: {stats}")
    print("small control recovered scalar 796 after filtering 3727 -> 3703 rows")
    for bits in field_sizes:
        report = run_scheduler(library, bits, library_option, candidates)
        stats = report["singleton_filter"]
        projection = report["projection"]
        if report["cache_stats"]["retained"] != candidates or report["false_relations"]:
            raise SystemExit(f"p{bits} raw relation verification failed: {report}")
        if (stats["input_rows"] != candidates or stats["output_rows"] != 0 or
                stats["removed_rows"] != candidates or stats["removed_columns"] != candidates):
            raise SystemExit(f"p{bits} unexpected collision statistics: {stats}")
        if (report["verified_relations"] != 0 or report["columns"] != 25 or
                projection["matrix_rank"] != 0 or projection["unknowns"] != 26 or
                projection["nonpivot_columns"] != 26 or projection["target_identifiable"]):
            raise SystemExit(f"p{bits} unexpected filtered projection: {report}")
        if report["status"] != "underdetermined" or report["scalar"] is not None:
            raise SystemExit(f"p{bits} fabricated a filtered scalar: {report}")
        print(f"p{bits}: {candidates} raw relations -> 0 collision relations; "
              "rank=0/26, target not identifiable")
    print("singleton-cofactor filter checks passed")


if __name__ == "__main__":
    main()
