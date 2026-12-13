#!/usr/bin/env python3
"""Check exact large-prime pair closure and its measured rank effect."""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from binary_format import RELATION_DTYPE_WIDE
from check_mp_engine import CANDIDATES, H_VALUE, SEED
from cuda_harness import build_columns
from mp_engine import MP_PRIMES


def relation(value, cofactor):
    row = np.zeros(1, dtype=RELATION_DTYPE_WIDE)
    row[0] = (value, cofactor, 0, 0, 0,
              [0] * 64, [0] * 64)
    return row


def synthetic_check():
    data = {
        "factor_base": [2, 3],
        "relations": np.concatenate([
            relation(5, 5), relation(7, 7), relation(35, 35),
        ]),
    }
    columns, _, rows, stats = build_columns(
        data, 101, 10, close_cofactor_pairs=True)
    if columns != [2, 3, 5, 7] or len(rows) != 3:
        raise SystemExit(f"pair closure produced wrong columns/rows: {columns}, {len(rows)}")
    if stats["pair_closures"] != 1 or stats["new"] != 2 or stats["false"] != 0:
        raise SystemExit(f"pair closure produced wrong statistics: {stats}")
    coefficients = rows[2][2]
    if coefficients.get(2) != 1 or coefficients.get(3) != 1 or len(coefficients) != 2:
        raise SystemExit(f"closed relation has wrong coefficients: {coefficients}")
    print("synthetic residuals 5, 7, 35 closed without a third cofactor column")


def run_scheduler(library, bits):
    p, full_generator = MP_PRIMES[bits]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    output = os.path.join(tempfile.mkdtemp(), "pair_closure.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp-library", library, "--cofactor-pair-closure",
        "--p", str(p), "--g", str(generator), "--h", str(target),
        "--secret", "796", "--group-order", str(q), "--order-factors", str(q),
        "--bound", "97", "--candidates", str(CANDIDATES),
        "--batch-size", str(CANDIDATES), "--max-pending", "1",
        "--max-columns", str(25 + CANDIDATES), "--seed", str(SEED),
        "--output", output,
    ], check=True, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        return json.load(handle)


def main():
    synthetic_check()
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    for bits in (128, 256):
        report = run_scheduler(library, bits)
        stats = report["cache_stats"]
        projection = report["projection"]
        if report["false_relations"] or report["verified_relations"] != CANDIDATES:
            raise SystemExit(f"p{bits} relation verification failed: {report}")
        if projection["target_identifiable"]:
            if report["scalar"] != 796 or not report["match"]:
                raise SystemExit(f"p{bits} closure returned the wrong scalar: {report}")
        else:
            if report["status"] != "underdetermined" or projection["nonpivot_columns"] > 26:
                raise SystemExit(f"p{bits} closure worsened the rank gate: {report}")
        print(f"p{bits}: pair_closures={stats['pair_closures']}, "
              f"rank={projection['matrix_rank']}/{projection['unknowns']}, "
              f"nonpivot={projection['nonpivot_columns']}, "
              f"identifiable={projection['target_identifiable']}")


if __name__ == "__main__":
    main()
