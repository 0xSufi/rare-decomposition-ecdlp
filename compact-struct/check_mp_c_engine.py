#!/usr/bin/env python3
"""Prove the 256-bit C engine matches the arbitrary-precision v3 reference."""

import os
import subprocess
import sys
import tempfile

import numpy as np

from binary_format import RELATION_DTYPE_MP, VERSION_MP, relation_int, read_relation_binary
from check_mp_engine import CANDIDATES, H_VALUE, SEED, verify_row
from cuda_harness import build_columns
from mp_engine import MP_PRIMES, collect_mp


def run_c(engine, p, g, bound, candidates):
    path = os.path.join(tempfile.mkdtemp(), "c_mp.bin")
    subprocess.run([
        engine, "--p", str(p), "--g", str(g), "--h", str(H_VALUE),
        "--bound", str(bound), "--candidates", str(candidates),
        "--seed", str(SEED), "--output-format", "bin", "--output", path,
    ], check=True, capture_output=True)
    return read_relation_binary(path)


def check_case(engine, p, g, bound, device="C"):
    reference = collect_mp(p, g, H_VALUE, bound, CANDIDATES, SEED)
    record, factor_base, relations = run_c(engine, p, g, bound, CANDIDATES)
    if int(record["version"]) != VERSION_MP or relations.dtype != RELATION_DTYPE_MP:
        raise SystemExit(f"{device} engine did not emit version-3 multi-limb records")
    if factor_base != reference["factor_base"]:
        raise SystemExit(f"p{p.bit_length()} factor base mismatch")
    if not np.array_equal(relations, reference["relations"]):
        for index, (actual, expected) in enumerate(zip(relations, reference["relations"])):
            if actual != expected:
                raise SystemExit(
                    f"p{p.bit_length()} first mismatch at row {index}: "
                    f"{device}={[relation_int(actual[key]) for key in ('value', 'cofactor', 'a', 'b')]} "
                    f"Python={[relation_int(expected[key]) for key in ('value', 'cofactor', 'a', 'b')]}"
                )
        raise SystemExit(f"p{p.bit_length()} record count mismatch")
    if int(record["overflow"]) != 0:
        raise SystemExit(f"p{p.bit_length()} reported relation overflow")
    for row in relations:
        ok, message = verify_row(row, p, g, factor_base)
        if not ok:
            raise SystemExit(f"p{p.bit_length()}: {message}")
    data = {"factor_base": factor_base, "relations": relations}
    _, _, rows, stats = build_columns(data, p, len(factor_base) + CANDIDATES)
    if stats["false"] or stats["retained"] != CANDIDATES or len(rows) != CANDIDATES:
        raise SystemExit(f"p{p.bit_length()} cofactor mapping rejected a {device} relation")
    if p.bit_length() > 64:
        if max(relation_int(row["a"]) for row in relations) < 1 << 64:
            raise SystemExit(f"p{p.bit_length()} {device} run did not exercise wide exponents")
        if max(relation_int(row["value"]) for row in relations) < 1 << 64:
            raise SystemExit(f"p{p.bit_length()} {device} run did not exercise wide values")
    print(f"p{p.bit_length()}: {CANDIDATES} {device} records match Python exactly")


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_engine_mp"
    check_case(engine, 2311, 3, 13)
    for bits in (128, 192, 256):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97)
    print("mp-c-engine identity and 128/192/256-bit checks passed")


if __name__ == "__main__":
    main()
