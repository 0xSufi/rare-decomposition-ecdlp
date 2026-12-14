#!/usr/bin/env python3
"""Check explicit solver factors and high-field rank-insufficiency reporting."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, H_VALUE, SEED
from mp_engine import MP_PRIMES


def run_scheduler(library, p, g, h, secret, order, factors, candidates, max_columns,
                  library_option="--cuda-mp-library", extra_args=()):
    output = os.path.join(tempfile.mkdtemp(), "scheduler_solve.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        library_option, library, "--p", str(p), "--g", str(g), "--h", str(h),
        "--secret", str(secret), "--group-order", str(order),
        "--order-factors", ",".join(str(factor) for factor in factors),
        "--bound", "97" if p.bit_length() > 64 else "13",
        "--candidates", str(candidates), "--batch-size", str(candidates),
        "--max-pending", "1", "--max-columns", str(max_columns),
        *extra_args, "--output", output,
    ], check=True, capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        return json.load(handle)


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    library_option = sys.argv[2] if len(sys.argv) > 2 else "--cuda-mp-library"
    field_sizes = (tuple(int(bits) for bits in sys.argv[3].split(","))
                   if len(sys.argv) > 3 else (128, 256))
    candidates = int(sys.argv[4]) if len(sys.argv) > 4 else CANDIDATES
    small = run_scheduler(library, 2311, 3, 1142, 796, 2310,
                          (2, 3, 5, 7, 11), 4096, 256, library_option)
    if (small["status"] != "complete" or small["scalar"] != 796 or
            not small["match"] or small["false_relations"]):
        raise SystemExit(f"explicit-factor small solve failed: {small}")
    if small["projection"] is not None:
        raise SystemExit("composite-order control incorrectly reused one prime-field reduction")
    print("explicit-factor small solve recovered scalar 796")

    for bits in field_sizes:
        p, full_generator = MP_PRIMES[bits]
        q = (p - 1) // 2
        generator = pow(full_generator, 2, p)
        target = pow(generator, 796, p)
        report = run_scheduler(library, p, generator, target, 796, q, (q,),
                               candidates, 25 + candidates, library_option)
        if report["status"] != "underdetermined" or report["solver"] != "insufficient-rank":
            raise SystemExit(f"p{bits} did not report rank insufficiency: {report}")
        if report["verified_relations"] != candidates or report["false_relations"] != 0:
            raise SystemExit(f"p{bits} relation verification failed: {report}")
        if report["candidates"] != 0 or report["verified"] != 0 or report["scalar"] is not None:
            raise SystemExit(f"p{bits} fabricated a scalar result: {report}")
        projection = report["projection"]
        expected = {
            "rows": candidates, "matrix_rank": candidates,
            "unknowns": 26 + candidates, "nonpivot_columns": 26,
            "target_pivot": False, "target_identifiable": False,
            "inconsistent": False,
        }
        if projection != expected:
            raise SystemExit(f"p{bits} unexpected projection diagnostics: {projection}")
        print(f"p{bits}: rank={projection['matrix_rank']}/"
              f"{projection['unknowns']}; target not identifiable")


if __name__ == "__main__":
    main()
