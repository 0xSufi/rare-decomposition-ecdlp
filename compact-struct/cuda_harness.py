#!/usr/bin/env python3
"""Integrate CUDA relation output with bounded cofactor reuse and solving."""

import argparse
import json
import math
import sys
import time

import numpy as np

from binary_format import (HEADER_DTYPE, RELATION_DTYPE, RELATION_DTYPE_MP,
                           RELATION_DTYPE_MP8, RELATION_DTYPE_MP16,
                           RELATION_DTYPE_MP32, RELATION_DTYPE_MP64,
                           RELATION_DTYPE_MP128, RELATION_DTYPE_MP256,
                           RELATION_DTYPE_MP512, RELATION_DTYPE_WIDE, VERSION,
                           VERSION_MP, VERSION_MP8, VERSION_MP16, VERSION_MP32,
                           VERSION_MP64, VERSION_MP128, VERSION_MP256, VERSION_MP512,
                           VERSION_WIDE,
                           read_relation_binary, relation_dtype, relation_int,
                           record_size, write_relation_binary)
from finder import Relation, RelationStore, solve_relations


def write_binary(path, data):
    primes = np.asarray(data["factor_base"], dtype="<u4")
    relations = np.asarray(data["relations"])
    if relations.dtype == RELATION_DTYPE_MP512:
        version = np.uint32(VERSION_MP512)
    elif relations.dtype == RELATION_DTYPE_MP256:
        version = np.uint32(VERSION_MP256)
    elif relations.dtype == RELATION_DTYPE_MP128:
        version = np.uint32(VERSION_MP128)
    elif relations.dtype == RELATION_DTYPE_MP64:
        version = np.uint32(VERSION_MP64)
    elif relations.dtype == RELATION_DTYPE_MP32:
        version = np.uint32(VERSION_MP32)
    elif relations.dtype == RELATION_DTYPE_MP16:
        version = np.uint32(VERSION_MP16)
    elif relations.dtype == RELATION_DTYPE_MP8:
        version = np.uint32(VERSION_MP8)
    elif relations.dtype == RELATION_DTYPE_MP:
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


def find_cofactor_pair(cofactor, columns, cofactor_map, first_cofactor):
    for index in range(first_cofactor, len(columns)):
        value = columns[index]
        if value > 1 and cofactor % value == 0:
            other = cofactor // value
            if other in cofactor_map:
                return index, cofactor_map[other]
    return None


def build_columns(data, p, max_columns, initial_columns=None,
                  close_cofactor_pairs=False):
    if initial_columns is not None:
        columns = [int(x) for x in initial_columns]
    else:
        columns = [int(x) for x in data.get("factor_base", [])]
    factor_base_count = len(columns)
    if not columns:
        columns = sorted({2, 3, 5, 7, 11, 13})
        factor_base_count = len(columns)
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
        "pair_closures": 0,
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
            pair = None
            if close_cofactor_pairs and cofactor not in cofactor_map:
                pair = find_cofactor_pair(
                    cofactor, columns, cofactor_map, factor_base_count)
            if pair is not None:
                first, second = pair
                stats["hits"] += 2
                stats["pair_closures"] += 1
                product = product * columns[first] % p
                product = product * columns[second] % p
                coefficients[first] = coefficients.get(first, 0) + 1
                coefficients[second] = coefficients.get(second, 0) + 1
            else:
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


def close_cofactor_gcds(columns, rows, factor_base_count):
    closed = list(columns[:factor_base_count])
    closed_rows = []
    stats = {"gcd_relations": 0, "gcd_splits": 0, "gcd_terms": 0}
    for a, b, coefficients in rows:
        pending = [(columns[column], exponent)
                   for column, exponent in coefficients.items()
                   if column >= factor_base_count]
        current = {column: exponent for column, exponent in coefficients.items()
                   if column < factor_base_count}
        relation_shared = False
        for residual, pending_exponent in pending:
            for column in range(factor_base_count, len(closed)):
                if residual == 1:
                    break
                factor = closed[column]
                common = math.gcd(residual, factor)
                if common == 1:
                    continue
                relation_shared = True
                if common < factor:
                    quotient = factor // common
                    closed[column] = common
                    quotient_column = len(closed)
                    closed.append(quotient)
                    for _, _, previous in closed_rows:
                        if column in previous:
                            previous[quotient_column] = (
                                previous.get(quotient_column, 0) + previous[column])
                    if column in current:
                        current[quotient_column] = (
                            current.get(quotient_column, 0) + current[column])
                    stats["gcd_splits"] += 1
                exponent = 0
                while residual % common == 0:
                    residual //= common
                    exponent += 1
                current[column] = (
                    current.get(column, 0) + exponent * pending_exponent)
                stats["gcd_terms"] += 1
            if residual > 1:
                current[len(closed)] = pending_exponent
                closed.append(residual)
        if relation_shared:
            stats["gcd_relations"] += 1
        closed_rows.append((a, b, current))
    return closed, closed_rows, stats


def filter_singleton_cofactors(columns, rows, factor_base_count):
    current = list(rows)
    passes = 0
    while True:
        counts = {}
        for _, _, coefficients in current:
            for column in coefficients:
                if column >= factor_base_count:
                    counts[column] = counts.get(column, 0) + 1
        filtered = [
            row for row in current
            if all(column < factor_base_count or counts.get(column, 0) >= 2
                   for column in row[2])
        ]
        passes += 1
        if len(filtered) == len(current):
            break
        current = filtered
    used = {
        column for _, _, coefficients in current for column in coefficients
        if column >= factor_base_count
    }
    dynamic = [column for column in range(factor_base_count, len(columns))
               if column in used]
    remapping = {old: factor_base_count + new for new, old in enumerate(dynamic)}
    filtered_rows = []
    for a, b, coefficients in current:
        filtered_rows.append((a, b, {
            column if column < factor_base_count else remapping[column]: value
            for column, value in coefficients.items()
        }))
    filtered_columns = (list(columns[:factor_base_count]) +
                        [columns[column] for column in dynamic])
    stats = {
        "input_rows": len(rows),
        "output_rows": len(filtered_rows),
        "removed_rows": len(rows) - len(filtered_rows),
        "removed_columns": len(columns) - len(filtered_columns),
        "passes": passes,
    }
    return filtered_columns, filtered_rows, stats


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
