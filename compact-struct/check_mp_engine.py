#!/usr/bin/env python3
"""Check multi-limb identity, high-field relations, and packed round trips."""

import os
import tempfile

import numpy as np

from binary_format import relation_dtype, relation_int, read_relation_binary
from cpu_engine import collect_cpu
from cuda_harness import build_columns, write_binary
from mp_engine import MP_PRIMES, collect_mp

CANDIDATES = 512
V8_CANDIDATES = 64
V9_CANDIDATES = 16
V10_CANDIDATES = 4
SEED = 20261209
H_VALUE = 796
SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(value):
    if value < 2:
        return False
    for prime in SMALL_PRIMES:
        if value % prime == 0:
            return value == prime
    odd = value - 1
    shifts = 0
    while odd % 2 == 0:
        shifts += 1
        odd //= 2
    for base in SMALL_PRIMES:
        residue = pow(base, odd, value)
        if residue in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            residue = residue * residue % value
            if residue == value - 1:
                break
        else:
            return False
    return True


def row_key(row):
    count = int(row["count"])
    return (
        relation_int(row["value"]), relation_int(row["cofactor"]),
        relation_int(row["a"]), relation_int(row["b"]), count,
        tuple(int(value) for value in row["cols"][:count]),
        tuple(int(value) for value in row["exps"][:count]),
    )


def verify_row(row, p, g, factor_base):
    a = relation_int(row["a"])
    b = relation_int(row["b"])
    value = relation_int(row["value"])
    if not 0 <= a < p - 1 or not 0 <= b < p - 1:
        return False, "exponent outside the full group order"
    if pow(g, a, p) * pow(H_VALUE, b, p) % p != value:
        return False, "candidate mismatch"
    remaining = value
    for column, exponent in zip(row["cols"][:row["count"]],
                                row["exps"][:row["count"]]):
        divisor = factor_base[int(column)] ** int(exponent)
        if remaining % divisor:
            return False, "factor-base exponent mismatch"
        remaining //= divisor
    if remaining != relation_int(row["cofactor"]):
        return False, "cofactor mismatch"
    return True, None


def packed_round_trip(data):
    path = os.path.join(tempfile.mkdtemp(), "mp.bin")
    write_binary(path, data)
    record, factor_base, relations = read_relation_binary(path)
    version = int(data["version"])
    if int(record["version"]) != version:
        raise AssertionError("packed relation version changed")
    if relations.dtype != relation_dtype(version):
        raise AssertionError("collector emitted the wrong limb layout")
    if factor_base != data["factor_base"]:
        raise AssertionError("packed factor base changed")
    if not np.array_equal(relations, data["relations"]):
        raise AssertionError("packed relation round trip changed records")
    return factor_base, relations


def main():
    small = collect_mp(2311, 3, H_VALUE, 13, CANDIDATES, SEED)
    _, small_relations = packed_round_trip(small)
    reference = collect_cpu(2311, 3, H_VALUE, 13, CANDIDATES, SEED)
    if sorted(map(row_key, small_relations)) != sorted(
            map(row_key, reference["relations"])):
        raise SystemExit("version-3 records differ from the legacy Python stream")

    for bits, (p, g) in MP_PRIMES.items():
        if p.bit_length() != bits or not is_probable_prime(p):
            raise SystemExit(f"p{bits} failed the prime-form check")
        if bits in (11213, 13217, 19937, 23209):
            if g != 3 or (bits != 13217 and p != (1 << bits) - 1):
                raise SystemExit(f"p{bits} is not a registered non-safe-prime fixture")
        else:
            q = (p - 1) // 2
            if not is_probable_prime(q):
                raise SystemExit(f"p{bits} failed the safe-prime-form check")
            if pow(g, 2, p) == 1 or pow(g, q, p) != p - 1:
                raise SystemExit(f"p{bits} generator check failed")
        candidates = (V10_CANDIDATES if bits > 16384 else
                      V9_CANDIDATES if bits > 8192 else
                      V8_CANDIDATES if bits >= 6144 else CANDIDATES)
        data = collect_mp(p, g, H_VALUE, 97, candidates, SEED)
        factor_base, relations = packed_round_trip(data)
        if int(data["overflow"]) != 0:
            raise SystemExit(f"p{bits} reported relation overflow")
        for row in relations:
            ok, message = verify_row(row, p, g, factor_base)
            if not ok:
                raise SystemExit(f"p{bits}: {message}")
        if max(relation_int(row["a"]) for row in relations) < 1 << 64:
            raise SystemExit(f"p{bits} did not exercise exponents above 64 bits")
        if max(relation_int(row["value"]) for row in relations) < 1 << 64:
            raise SystemExit(f"p{bits} did not exercise values above 64 bits")
        _, _, rows, stats = build_columns(
            data, p, len(factor_base) + candidates)
        if stats["false"] or stats["retained"] != candidates or len(rows) != candidates:
            raise SystemExit(f"p{bits} cofactor mapping rejected a valid relation")
        print(f"p{bits}: {candidates} full-width relations verified")

    sizes = "/".join(str(bits) for bits in MP_PRIMES)
    print(f"mp-engine identity and {sizes}-bit checks passed")


if __name__ == "__main__":
    main()
