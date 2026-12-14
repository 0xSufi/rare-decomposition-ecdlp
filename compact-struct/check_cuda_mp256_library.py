#!/usr/bin/env python3
"""Check persistent 256-limb CUDA output and context reuse."""

import sys

import numpy as np

from binary_format import relation_int
from check_mp_engine import H_VALUE, SEED, V9_CANDIDATES, verify_row
from cuda_harness import build_columns
from cuda_library import CudaMp256RelationCollector
from mp_engine import MP_PRIMES, collect_mp


def check_case(collector, p, g, bound):
    candidates = V9_CANDIDATES
    reference = collect_mp(p, g, H_VALUE, bound, candidates, SEED)
    first = collector.collect(p, g, H_VALUE, bound, candidates, SEED)
    second = collector.collect(p, g, H_VALUE, bound, candidates, SEED)
    for call, data in enumerate((first, second), start=1):
        if data["emitted"] != candidates or data["overflow"] != 0:
            raise SystemExit(f"p{p.bit_length()} call {call} bad emission statistics")
        if data["factor_base"] != reference["factor_base"]:
            raise SystemExit(f"p{p.bit_length()} call {call} factor base mismatch")
        if not np.array_equal(data["relations"], reference["relations"]):
            raise SystemExit(f"p{p.bit_length()} call {call} differs from Python")
        for row in data["relations"]:
            ok, message = verify_row(row, p, g, data["factor_base"])
            if not ok:
                raise SystemExit(f"p{p.bit_length()} call {call}: {message}")
        _, _, rows, stats = build_columns(
            data, p, len(data["factor_base"]) + candidates)
        if stats["false"] or stats["retained"] != candidates or len(rows) != candidates:
            raise SystemExit(f"p{p.bit_length()} call {call} rejected a valid relation")
    if not np.array_equal(first["relations"], second["relations"]):
        raise SystemExit(f"p{p.bit_length()} persistent calls differ")
    if max(relation_int(row["a"]) for row in first["relations"]) < 1 << 64:
        raise SystemExit(f"p{p.bit_length()} did not exercise wide exponents")
    if second["warmup_seconds"] != 0.0:
        raise SystemExit(f"p{p.bit_length()} rebuilt tables on a cached call")
    print(f"p{p.bit_length()}: two persistent v9 calls match Python exactly; "
          f"second kernel={second['kernel_seconds']:.6f}s "
          f"transfer={second['transfer_seconds']:.6f}s")


def main():
    library = sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp256.so"
    with CudaMp256RelationCollector(library, V9_CANDIDATES) as collector:
        for bits in (11213, 13217):
            p, g = MP_PRIMES[bits]
            check_case(collector, p, g, 97)
    print("cuda-mp256-library repeated-context checks passed")


if __name__ == "__main__":
    main()
