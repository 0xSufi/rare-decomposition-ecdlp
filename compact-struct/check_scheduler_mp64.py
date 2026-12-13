#!/usr/bin/env python3
"""Exercise v7 scheduler collection without invoking target projection."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, H_VALUE, SEED
from mp_engine import MP_PRIMES


def run_case(library, bits):
    p, full_generator = MP_PRIMES[bits]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    output = os.path.join(tempfile.mkdtemp(), "scheduler_mp64.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp64-library", library, "--collect-only",
        "--p", str(p), "--g", str(generator), "--h", str(target),
        "--group-order", str(q), "--order-factors", str(q),
        "--bound", "97", "--candidates", str(CANDIDATES),
        "--batch-size", str(CANDIDATES), "--max-pending", "1",
        "--max-columns", str(25 + CANDIDATES), "--seed", str(SEED),
        "--output", output,
    ], check=True, capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        report = json.load(handle)
    if report["status"] != "collection-only" or report["solver"] != "not-run":
        raise SystemExit(f"p{bits} did not stop after collection")
    if report["verified_relations"] != CANDIDATES or report["false_relations"] != 0:
        raise SystemExit(f"p{bits} relation verification failed: {report}")
    if report["candidates"] != 0 or report["verified"] != 0 or report["scalar"] is not None:
        raise SystemExit(f"p{bits} unexpectedly ran a scalar solve")
    projection = report["projection"]
    if (projection["matrix_rank"] != CANDIDATES or
            projection["unknowns"] != 26 + CANDIDATES or
            projection["nonpivot_columns"] != 26 or
            projection["target_identifiable"]):
        raise SystemExit(f"p{bits} unexpected projection: {projection}")
    print(f"p{bits}: {CANDIDATES} scheduler v7 relations verified; "
          f"rank={projection['matrix_rank']}/{projection['unknowns']}")


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp64.so"
    run_case(library, 3072)
    run_case(library, 4096)
    print("scheduler sixty-four-limb collection-only checks passed")


if __name__ == "__main__":
    main()
