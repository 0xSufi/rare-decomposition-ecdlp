#!/usr/bin/env python3
"""Verify relation collection past the former 65,536-prime boundary."""

import argparse
import os
import tempfile

import numpy as np

from binary_format import relation_int, read_relation_binary
from check_mp_engine import packed_round_trip
from cuda_harness import build_columns
from cuda_library import (CudaMpRelationCollector, CudaMp8RelationCollector,
                          CudaMp16RelationCollector, CudaMp32RelationCollector,
                          CudaMp64RelationCollector, CudaMp128RelationCollector,
                          CudaMp256RelationCollector)
from mp_engine import collect_mp

P = 1000003
G = 446713
H = 1
BOUND = 1000000
SEED = 20261211


def as_data(record, factor_base, relations):
    return {
        "emitted": int(record["emitted"]),
        "smooth": int(record["smooth"]),
        "cofactor": int(record["cofactor"]),
        "overflow": int(record["overflow"]),
        "factor_base": factor_base,
        "relations": relations,
    }


def check_boundary_data(data, label):
    if data["emitted"] != 1 or data["smooth"] != 1 or data["overflow"] != 0:
        raise SystemExit(f"{label}: bad emission statistics: {data}")
    factor_base = data["factor_base"]
    if (len(factor_base) != 78498 or factor_base[65535] != 821641 or
            factor_base[65536] != 821647 or factor_base[-1] != 999983):
        raise SystemExit(f"{label}: wrong wide factor base")
    row = data["relations"][0]
    if (relation_int(row["value"]) != 821647 or relation_int(row["cofactor"]) != 1 or
            int(row["count"]) != 1 or int(row["cols"][0]) != 65536 or
            int(row["exps"][0]) != 1):
        raise SystemExit(f"{label}: wrong boundary relation")
    candidate = (pow(G, relation_int(row["a"]), P) *
                 pow(H, relation_int(row["b"]), P)) % P
    if candidate != relation_int(row["value"]):
        raise SystemExit(f"{label}: candidate equation failed")
    _, _, rows, stats = build_columns(data, P, len(factor_base) + 1)
    if stats["false"] or stats["retained"] != 1 or len(rows) != 1:
        raise SystemExit(f"{label}: cofactor mapping failed: {stats}")
    print(f"{label}: column 65536 round-trips with 78,498 primes and zero false relations")


def run_engine(engine):
    path = os.path.join(tempfile.mkdtemp(), "wide_factor_base.bin")
    import subprocess
    subprocess.run([
        engine, "--p", str(P), "--g", str(G), "--h", str(H),
        "--bound", str(BOUND), "--candidates", "1", "--seed", str(SEED),
        "--output-format", "bin", "--output", path,
    ], check=True, capture_output=True)
    return as_data(*read_relation_binary(path))


def collector_class(library):
    stem = os.path.basename(library).split("libdlp_collect_")[-1].split(".so")[0]
    return {
        "mp": CudaMpRelationCollector,
        "mp8": CudaMp8RelationCollector,
        "mp16": CudaMp16RelationCollector,
        "mp32": CudaMp32RelationCollector,
        "mp64": CudaMp64RelationCollector,
        "mp128": CudaMp128RelationCollector,
        "mp256": CudaMp256RelationCollector,
    }[stem]


def run_persistent(library):
    cls = collector_class(library)
    with cls(library, 1) as collector:
        collector.collect(P, G, H, 97, 1, SEED)
        first = collector.collect(P, G, H, BOUND, 1, SEED)
        second = collector.collect(P, G, H, BOUND, 1, SEED)
    check_boundary_data(first, library)
    check_boundary_data(second, f"{library} cached")
    if not np.array_equal(first["relations"], second["relations"]):
        raise SystemExit(f"{library}: repeated wide calls differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-engine", action="append", default=[])
    parser.add_argument("--cuda-engine", action="append", default=[])
    parser.add_argument("--cuda-library", action="append", default=[])
    args = parser.parse_args()
    reference = collect_mp(P, G, H, BOUND, 1, SEED)
    factor_base, relations = packed_round_trip(reference)
    check_boundary_data(as_data(
        {"emitted": 1, "smooth": 1, "cofactor": 0, "overflow": 0},
        factor_base, relations), "python-v3-packed")
    for engine in args.c_engine + args.cuda_engine:
        check_boundary_data(run_engine(engine), engine)
    for library in args.cuda_library:
        run_persistent(library)


if __name__ == "__main__":
    main()
