#!/usr/bin/env python3
"""Exercise high-field scheduler collection without invoking target projection."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, H_VALUE, SEED
from mp_engine import MP_PRIMES


def run_case(library, bits):
    p, g = MP_PRIMES[bits]
    output = os.path.join(tempfile.mkdtemp(), "scheduler_mp.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp-library", library, "--collect-only",
        "--p", str(p), "--g", str(g), "--h", str(H_VALUE),
        "--bound", "97", "--candidates", str(CANDIDATES),
        "--batch-size", str(CANDIDATES), "--max-pending", "1",
        "--max-columns", str(25 + CANDIDATES),
        "--max-relations", str(CANDIDATES), "--seed", str(SEED),
        "--output", output,
    ], check=True, capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        report = json.load(handle)
    if report["status"] != "collection-only" or report["solver"] != "not-run":
        raise SystemExit(f"p{bits} did not stop after collection")
    if report["verified_relations"] != CANDIDATES or report["false_relations"] != 0:
        raise SystemExit(f"p{bits} relation verification failed: {report}")
    if report["candidates"] != 0 or report["verified"] != 0 or report["scalar"] is not None:
        raise SystemExit(f"p{bits} unexpectedly ran a scalar solve")
    if report["batches_submitted"] != 1 or report["solve_seconds"] != 0:
        raise SystemExit(f"p{bits} incorrect collection accounting")
    print(f"p{bits}: {CANDIDATES} scheduler relations verified; solver not run")


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    run_case(library, 128)
    run_case(library, 256)
    print("scheduler multi-precision collection-only checks passed")


if __name__ == "__main__":
    main()
