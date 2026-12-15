#!/usr/bin/env python3
"""Validate native cofactor mapping and flat CSR assembly."""

import time

import numpy as np

from binary_format import int_to_limbs, relation_dtype, relation_int
from check_factor_base_boundary import BOUND, G, H, P, SEED as WIDE_SEED
from check_mp_engine import CANDIDATES, H_VALUE, SEED
from cuda_harness import build_columns
from mp_engine import MP_PRIMES, collect_mp
from native_arena import NativeCofactorArena, assemble


def record(version, value, cofactor, a, b, terms=()):
    dtype = relation_dtype(version)
    row = np.zeros(1, dtype=dtype)
    if version <= 2:
        cols = [column for column, _ in terms] + [0] * (64 - len(terms))
        exps = [exponent for _, exponent in terms] + [0] * (64 - len(terms))
        row[0] = (value, cofactor, a, b, len(terms), cols, exps)
        return row
    limbs = dtype.fields["value"][0].shape[0]
    cols = [column for column, _ in terms] + [0] * (64 - len(terms))
    exps = [exponent for _, exponent in terms] + [0] * (64 - len(terms))
    row[0] = (int_to_limbs(value, limbs), int_to_limbs(cofactor, limbs),
              int_to_limbs(a, limbs), int_to_limbs(b, limbs), len(terms), cols, exps)
    return row


def synthetic_versions():
    for version in range(1, 11):
        relations = np.concatenate([
            record(version, 35, 35, 1, 2),
            record(version, 35, 35, 1, 2),
            record(version, 55, 55, 2, 3),
            record(version, 6, 1, 3, 4, ((0, 1), (1, 1))),
            record(version, 77, 76, 4, 5),
            record(version, 65, 65, 5, 6),
        ])
        data = {"factor_base": [2, 3, 5], "relations": relations}
        columns, rows, stats = assemble(data, version, 5)
        if columns != [2, 3, 5, 35, 55]:
            raise SystemExit(f"v{version}: wrong native columns: {columns}")
        if len(rows) != 3 or stats != {
                "probes": 3, "hits": 0, "new": 2, "discarded": 1,
                "false": 1, "retained": 3, "smooth": 1,
                "pair_closures": 0, "duplicates": 1}:
            raise SystemExit(f"v{version}: wrong native statistics: {stats}")
        if [row[:2] for row in rows] != [(1, 2), (2, 3), (3, 4)]:
            raise SystemExit(f"v{version}: wrong RHS limbs: {rows}")
        if rows[0][2] != {3: 1} or rows[1][2] != {4: 1} or rows[2][2] != {0: 1, 1: 1}:
            raise SystemExit(f"v{version}: wrong CSR coefficients: {rows}")
    print("all v1-v10 layouts preserve CSR indices, exponents, and RHS limbs")


def real_cases():
    for bits in (128, 256):
        p, g = MP_PRIMES[bits]
        data = collect_mp(p, g, H_VALUE, 97, CANDIDATES, SEED)
        expected_columns, _, expected_rows, expected_stats = build_columns(
            data, p, 25 + CANDIDATES)
        columns, rows, stats = assemble(data, 3, 25 + CANDIDATES)
        if columns != expected_columns or rows != expected_rows:
            raise SystemExit(f"p{bits}: native/Python relation mismatch")
        for key in ("probes", "hits", "new", "discarded", "false", "retained", "smooth"):
            if stats[key] != expected_stats[key]:
                raise SystemExit(f"p{bits}: native statistic {key} differs")
        print(f"p{bits}: native matches Python on {CANDIDATES} records")


def wide_case():
    data = collect_mp(P, G, H, BOUND, 1, WIDE_SEED)
    columns, rows, stats = assemble(data, 3, len(data["factor_base"]) + 1)
    if (len(columns) != 78498 or len(rows) != 1 or
            rows[0][2].get(65536) != 1 or stats["false"]):
        raise SystemExit("native wide-column CSR assembly failed")
    print("native CSR preserves column 65536 and 78,498 factor-base entries")


def benchmark():
    p, g = MP_PRIMES[256]
    data = collect_mp(p, g, H_VALUE, 97, 4096, SEED)
    native_start = time.perf_counter()
    columns, rows, stats = assemble(data, 3, 4121)
    native_seconds = time.perf_counter() - native_start
    python_start = time.perf_counter()
    expected_columns, _, expected_rows, _ = build_columns(data, p, 4121)
    python_seconds = time.perf_counter() - python_start
    if columns != expected_columns or rows != expected_rows or stats["false"]:
        raise SystemExit("benchmark native/Python mismatch")
    ratio = python_seconds / native_seconds if native_seconds else float("inf")
    print(f"assembly 4096 rows: native={native_seconds:.6f}s "
          f"Python={python_seconds:.6f}s ratio={ratio:.2f}x")


def main():
    synthetic_versions()
    real_cases()
    wide_case()
    benchmark()
    print("native cofactor arena checks passed")


if __name__ == "__main__":
    main()
