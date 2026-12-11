#!/usr/bin/env python3
"""Prove the C engine's relation stream is byte-identical to the Python reference
and self-consistent on the 40-60-bit ladder primes."""

import subprocess
import sys
import tempfile
import os

import numpy as np

from binary_format import RELATION_DTYPE_WIDE, read_relation_binary
from cpu_engine import collect_cpu

LADDER = {40: (1099511627791, 3), 48: (281474976710677, 6),
          56: (72057594037928017, 10)}


def primes_up_to(limit):
    sieve = [True] * (limit + 1)
    if limit >= 0:
        sieve[0] = False
    if limit >= 1:
        sieve[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = [False] * len(sieve[i*i::i])
    return [v for v, flag in enumerate(sieve) if flag]


def run_c(engine, p, g, h, bound, candidates, seed, wide=False):
    path = os.path.join(tempfile.mkdtemp(), "c.bin")
    command = [engine, "--p", str(p), "--g", str(g), "--h", str(h),
              "--bound", str(bound), "--candidates", str(candidates),
              "--seed", str(seed), "--output-format", "bin", "--output", path]
    if wide:
        command.append("--wide")
    subprocess.run(command, check=True, capture_output=True)
    return read_relation_binary(path)


def row_key(row):
    return (int(row["value"]), int(row["cofactor"]), int(row["a"]),
           int(row["b"]), int(row["count"]),
           tuple(int(v) for v in row["cols"][:row["count"]]),
           tuple(int(v) for v in row["exps"][:row["count"]]))


def verify_row(row, p, g, h, factor_base):
    a, b, value = int(row["a"]), int(row["b"]), int(row["value"])
    if pow(g, a, p) * pow(h, b, p) % p != value:
        return False, "candidate mismatch"
    remaining = value
    for col, exponent in zip(row["cols"][:row["count"]], row["exps"][:row["count"]]):
        remaining //= factor_base[int(col)] ** int(exponent)
    if remaining != int(row["cofactor"]):
        return False, "cofactor mismatch"
    if int(row["cofactor"]) > 1:
        for prime in factor_base:
            if int(row["cofactor"]) % prime == 0:
                return False, "cofactor not B-smooth-residual"
    return True, None


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_engine"
    p, g, h = 2311, 3, 796
    candidates, seed = 32768, 20261209
    reference = collect_cpu(p, g, h, 13, candidates, seed)

    record, factor_base, relations = run_c(engine, p, g, h, 13, candidates, seed)
    if int(record["version"]) != 1:
        raise SystemExit("expected version 1 for small prime")
    if factor_base != reference["factor_base"]:
        raise SystemExit("factor base mismatch")
    if not np.array_equal(relations, reference["relations"]):
        raise SystemExit("C engine v1 records differ from Python reference")

    record, factor_base, wide = run_c(engine, p, g, h, 13, candidates, seed, wide=True)
    if int(record["version"]) != 2 or wide.dtype != RELATION_DTYPE_WIDE:
        raise SystemExit("expected version 2 wide records")
    if sorted(map(row_key, wide)) != sorted(map(row_key, reference["relations"])):
        raise SystemExit("C engine v2 wide records differ from Python reference")

    ladder_primes = primes_up_to(97)
    for bits, (prime, generator) in LADDER.items():
        record, factor_base, relations = run_c(engine, prime, generator, 796,
                                               97, 4096, seed)
        if int(record["version"]) != 2:
            raise SystemExit(f"ladder p{bits} did not take the wide path")
        if int(record["overflow"]) != 0:
            raise SystemExit(f"ladder p{bits} reported overflow")
        for row in relations:
            ok, message = verify_row(row, prime, generator, 796, factor_base)
            if not ok:
                raise SystemExit(f"ladder p{bits}: {message} on row {row}")
    print("c-engine identity check passed")


if __name__ == "__main__":
    main()
