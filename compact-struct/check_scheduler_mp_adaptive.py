#!/usr/bin/env python3
"""Check adaptive target-identifiable collection and total batch accounting."""

import json
import os
import subprocess
import sys
import tempfile

from check_mp_engine import CANDIDATES, H_VALUE, SEED
from mp_engine import MP_PRIMES


def run_scheduler(library, p, g, h, secret, order, bound, batch_size, max_columns,
                  library_option="--cuda-mp-library"):
    output = os.path.join(tempfile.mkdtemp(), "scheduler_adaptive.json")
    subprocess.run([
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        library_option, library, "--until-identifiable",
        "--p", str(p), "--g", str(g), "--h", str(h), "--secret", str(secret),
        "--group-order", str(order), "--order-factors", str(order),
        "--bound", str(bound), "--candidates", str(CANDIDATES),
        "--batch-size", str(batch_size), "--max-pending", "1",
        "--max-columns", str(max_columns), "--seed", str(SEED), "--output", output,
    ], check=True, capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
    with open(output) as handle:
        return json.load(handle)


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so"
    library_option = sys.argv[2] if len(sys.argv) > 2 else "--cuda-mp-library"
    field_sizes = (tuple(int(bits) for bits in sys.argv[3].split(","))
                   if len(sys.argv) > 3 else (128, 256))
    small = run_scheduler(library, 23, 2, 13, 7, 11, 13, 64, 256, library_option)
    if (small["status"] != "complete" or small["scalar"] != 7 or not small["match"] or
            small["batches_submitted"] != 1 or not small["projection"]["target_identifiable"]):
        raise SystemExit(f"adaptive small solve failed: {small}")
    print("adaptive order-11 solve stopped after one batch and recovered scalar 7")

    for bits in field_sizes:
        p, full_generator = MP_PRIMES[bits]
        q = (p - 1) // 2
        generator = pow(full_generator, 2, p)
        target = pow(generator, 796, p)
        report = run_scheduler(library, p, generator, target, 796, q, 97, 128,
                               25 + CANDIDATES, library_option)
        if report["status"] != "underdetermined" or report["batches_submitted"] != 4:
            raise SystemExit(f"p{bits} did not exhaust four bounded batches: {report}")
        projection = report["projection"]
        if (projection["matrix_rank"] != CANDIDATES or
                projection["unknowns"] != 26 + CANDIDATES or
                projection["nonpivot_columns"] != 26 or
                projection["target_identifiable"]):
            raise SystemExit(f"p{bits} unexpected adaptive projection: {projection}")
        if report["scalar"] is not None or report["false_relations"] != 0:
            raise SystemExit(f"p{bits} fabricated a scalar or relation: {report}")
        print(f"p{bits}: four batches exhausted; rank={projection['matrix_rank']}/"
              f"{projection['unknowns']}, target not identifiable")


if __name__ == "__main__":
    main()
