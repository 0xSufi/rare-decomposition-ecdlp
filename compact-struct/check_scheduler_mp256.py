#!/usr/bin/env python3
"""Exercise v9 scheduler collection and explicit-prime-factor rank reporting."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import H_VALUE, SEED, V9_CANDIDATES
from mp_engine import MP_PRIMES


def run_case(library, bits):
    p, generator = MP_PRIMES[bits]
    target = pow(generator, H_VALUE, p)
    output = os.path.join(tempfile.mkdtemp(), "scheduler_mp256.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp256-library", library, "--collect-only",
        "--p", str(p), "--g", str(generator), "--h", str(target),
        "--group-order", "2", "--order-factors", "2",
        "--bound", "97", "--candidates", str(V9_CANDIDATES),
        "--batch-size", str(V9_CANDIDATES), "--max-pending", "1",
        "--max-columns", str(25 + V9_CANDIDATES), "--seed", str(SEED),
        "--output", output,
    ], check=True, capture_output=True, text=True, timeout=1800,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        report = json.load(handle)
    if report["status"] != "collection-only" or report["solver"] != "not-run":
        raise SystemExit(f"p{bits} did not stop after collection")
    if report["verified_relations"] != V9_CANDIDATES or report["false_relations"] != 0:
        raise SystemExit(f"p{bits} relation verification failed: {report}")
    if report["candidates"] != 0 or report["verified"] != 0 or report["scalar"] is not None:
        raise SystemExit(f"p{bits} unexpectedly ran a scalar solve")
    projection = report["projection"]
    expected = {
        "rows": V9_CANDIDATES,
        "matrix_rank": V9_CANDIDATES,
        "unknowns": 26 + V9_CANDIDATES,
        "nonpivot_columns": 26,
        "target_pivot": False,
        "target_identifiable": False,
        "inconsistent": False,
    }
    if projection != expected:
        raise SystemExit(f"p{bits} unexpected projection: {projection}")
    print(f"p{bits}: {V9_CANDIDATES} scheduler v9 relations verified; "
          f"mod-2 rank={projection['matrix_rank']}/{projection['unknowns']}")


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp256.so"
    run_case(library, 11213)
    run_case(library, 13217)
    print("scheduler 256-limb collection-only checks passed")


if __name__ == "__main__":
    main()
