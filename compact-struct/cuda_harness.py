#!/usr/bin/env python3
"""Integrate CUDA relation output with bounded cofactor reuse and solving."""

import argparse
import json
import sys
import time

import numpy as np

from binary_format import (HEADER_DTYPE, RELATION_DTYPE, RELATION_DTYPE_MP,
                           RELATION_DTYPE_WIDE, VERSION, VERSION_MP, VERSION_WIDE,
                           read_relation_binary, relation_dtype, relation_int,
                           record_size, write_relation_binary)
from finder import Relation, RelationStore, solve_relations


def write_binary(path, data):
    primes = np.asarray(data["factor_base"], dtype="<u4")
    relations = np.asarray(data["relations"])
    if relations.dtype == RELATION_DTYPE_MP:
        version = np.uint32(VERSION_MP)
    elif relations.dtype == RELATION_DTYPE_WIDE:
        version = np.uint32(VERSION_WIDE)
    else:
        relations = relations.astype(RELATION_DTYPE)
        version = np.uint32(VERSION)
    emitted = len(relations)
    header = np.array((
        np.uint32(0x444c5031), version,
        np.uint32(data.get("candidates", emitted)), np.uint32(emitted),
        np.uint32(data.get("smooth", 0)), np.uint32(data.get("cofactor", 0)),
        np.uint32(data.get("overflow", 0)), np.uint32(len(primes)),
        np.uint32(64), np.uint32(relations.dtype.fields["cols"][0].itemsize),
        np.uint32(relations.dtype.fields["exps"][0].itemsize),
        float(data.get("warmup_seconds", 0.0)),
        float(data.get("kernel_seconds", 0.0)),
        float(data.get("process_seconds", 0.0)),
    ), dtype=HEADER_DTYPE)
    write_relation_binary(path, header, primes, relations)


def parse_binary(path):
    record, factor_base, relations = read_relation_binary(path)
    return {
        "device": "binary",
        "candidates": int(record["candidates"]),
        "emitted": int(record["emitted"]),
        "smooth": int(record["smooth"]),
        "cofactor": int(record["cofactor"]),
        "overflow": int(record["overflow"]),
        "warmup_seconds": float(record["warmup_seconds"]),
        "kernel_seconds": float(record["kernel_seconds"]),
        "process_seconds": float(record["process_seconds"]),
        "factor_base": [int(x) for x in factor_base],
        "relations": relations,
    }


def build_columns(data, p, max_columns):
    columns = [int(x) for x in data.get("factor_base", [])]
    if not columns:
        columns = sorted({2, 3, 5, 7, 11, 13})
    cofactor_map = {}
    for value in columns:
        if value not in cofactor_map:
            cofactor_map[value] = columns.index(value)
    stats = {
        "probes": 0,
        "hits": 0,
        "new": 0,
        "discarded": 0,
        "false": 0,
        "retained": 0,
        "smooth": 0,
    }
    rows = []
    for relation in data["relations"]:
        a = relation_int(relation["a"])
        b = relation_int(relation["b"])
        x = relation_int(relation["value"])
        cofactor = relation_int(relation["cofactor"])
        count = int(relation["count"])
        coefficients = {}
        product = 1
        for column, exponent in zip(relation["cols"][:count], relation["exps"][:count]):
            column = int(column)
            exponent = int(exponent)
            coefficients[column] = coefficients.get(column, 0) + exponent
            product = product * pow(columns[column], exponent, p) % p
        if cofactor == 1:
            stats["smooth"] += 1
        else:
            stats["probes"] += 1
            if cofactor in cofactor_map:
                index = cofactor_map[cofactor]
                stats["hits"] += 1
            elif len(columns) < max_columns:
                index = len(columns)
                columns.append(cofactor)
                cofactor_map[cofactor] = index
                stats["new"] += 1
            else:
                stats["discarded"] += 1
                continue
            product = product * cofactor % p
            coefficients[index] = coefficients.get(index, 0) + 1
        if product != x:
            stats["false"] += 1
            continue
        stats["retained"] += 1
        rows.append((a, b, coefficients))
    return columns, cofactor_map, rows, stats


def solve_rows(p, g, h, columns, rows, target_index):
    store = RelationStore(p - 1, tuple(columns))
    for a, b, coefficients in rows:
        store.append(Relation(coefficients, a, a, b, 1), p, g, h)
    candidates = solve_relations(store.rows, len(columns) + 1, p - 1, target_index)
    verified = [d for d in candidates if pow(g, d, p) == h]
    return {
        "store": store.stats(),
        "candidates": len(candidates),
        "verified": len(verified),
        "scalar": verified[0] if verified else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--binary")
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--g", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--max-columns", type=int, default=256)
    parser.add_argument("--secret", type=int, help="validation only; not given to solver")
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    if args.max_columns < 1:
        parser.error("--max-columns must be positive")
    if bool(args.input) == bool(args.binary):
        parser.error("provide exactly one of --input JSON or --binary packed relations")
    started = time.perf_counter()
    if args.binary:
        data = parse_binary(args.binary)
    else:
        with open(args.input) as handle:
            data = json.load(handle)
    columns, cofactor_map, rows, stats = build_columns(data, args.p, args.max_columns)
    result = solve_rows(args.p, args.g, args.h, columns, rows, len(columns))
    report = {
        "device": data.get("device"),
        "candidates": data.get("candidates"),
        "emitted": data.get("emitted"),
        "kernel_smooth": data.get("smooth"),
        "kernel_cofactor": data.get("cofactor"),
        "cofactor_cache": stats,
        "columns": len(columns),
        "result": result,
        "seconds": time.perf_counter() - started,
    }
    if args.secret is not None:
        report["secret"] = args.secret
        report["match"] = result.get("scalar") == args.secret
    payload = json.dumps(report, indent=2)
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as handle:
            handle.write(payload + "\n")


if __name__ == "__main__":
    main()
