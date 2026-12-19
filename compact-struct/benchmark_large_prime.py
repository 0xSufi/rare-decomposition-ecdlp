#!/usr/bin/env python3
"""Measure real one/two-large-prime closure yield, rank, and scalar gates."""

import argparse
import json
import os
import subprocess
import sys
import tempfile

from mp_engine import MP_PRIMES


FIELDS = {
    80: (1076639122687368446432459, 2),
    128: MP_PRIMES[128],
}


def integers(text):
    return tuple(int(value, 0) for value in text.split(","))


def run_case(args, bits, bound, large_prime_bound, candidates):
    p, full_generator = FIELDS[bits]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, args.secret, p)
    handle, output = tempfile.mkstemp(prefix=f"large-prime-{bits}-", suffix=".json")
    os.close(handle)
    command = [
        sys.executable, "scheduler.py", "--mode", "ff-dlp", "--device", "cuda",
        "--cuda-mp-library", args.library, "--p", str(p), "--g", str(generator),
        "--h", str(target), "--secret", str(args.secret), "--group-order", str(q),
        "--order-factors", str(q), "--bound", str(bound),
        "--large-prime-bound", str(large_prime_bound),
        "--large-prime-max-edges", str(args.max_edges),
        "--large-prime-max-vertices", str(args.max_vertices),
        "--large-prime-max-cycle-length", str(args.max_cycle_length),
        "--large-prime-max-factor-steps", str(args.max_factor_steps),
        "--filter-singleton-cofactors", "--candidates", str(candidates),
        "--batch-size", str(min(args.batch_size, candidates)), "--max-pending", "1",
        "--max-columns", "65536", "--max-relations", str(candidates),
        "--seed", str(args.seed), "--output", output,
    ]
    if args.promote:
        command.append("--large-prime-promote")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True,
                       timeout=args.timeout,
                       env={**os.environ, "PYTHONPATH": "../decomposition/scripts:."})
        with open(output) as stream:
            report = json.load(stream)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"scheduler failed: {' '.join(command)}\n{error.stderr}") from error
    finally:
        os.unlink(output)
    graph = report["large_prime"]
    projection = report["projection"]
    result = {
        "bits": bits, "bound": bound, "large_prime_bound": large_prime_bound,
        "candidates": candidates, "report": report,
        "gates": {
            "nonzero_after_singleton_filter": (
                report["singleton_filter"]["output_rows"] > 0),
            "rank_deficit": projection["nonpivot_columns"],
            "target_identifiable": projection["target_identifiable"],
            "scalar_match": bool(report.get("match")),
        },
    }
    print(f"p{bits} B={bound} LP={large_prime_bound} N={candidates}: "
          f"partial={graph['partial_edges']} cycles={graph['cycle_relations']} "
          f"filtered={report['verified_relations']} "
          f"rank={projection['matrix_rank']}/{projection['unknowns']} "
          f"deficit={projection['nonpivot_columns']} "
          f"identifiable={projection['target_identifiable']} "
          f"rank/s={report['effective_full_rank_relations_per_second']:.3f}",
          file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", nargs="?", default="build/libdlp_collect_mp.so")
    parser.add_argument("--fields", type=integers, default=(80, 128))
    parser.add_argument("--bounds", type=integers, default=(97, 251))
    parser.add_argument("--large-prime-bounds", type=integers,
                        default=(65536, 1048576))
    parser.add_argument("--candidates", type=integers, default=(4096,))
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--max-edges", type=int, default=262144)
    parser.add_argument("--max-vertices", type=int, default=262145)
    parser.add_argument("--max-cycle-length", type=int, default=4096)
    parser.add_argument("--max-factor-steps", type=int, default=100000)
    parser.add_argument("--secret", type=int, default=796)
    parser.add_argument("--promote", action="store_true",
                        help="retry deferred residuals with factor-base promotion")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    if any(bits not in FIELDS for bits in args.fields):
        parser.error("real benchmark fixtures are available only at 80 and 128 bits")
    results = [
        run_case(args, bits, bound, large_prime_bound, candidates)
        for bits in args.fields for bound in args.bounds
        for large_prime_bound in args.large_prime_bounds
        for candidates in args.candidates
    ]
    best = {}
    for bits in args.fields:
        eligible = [result for result in results if result["bits"] == bits]
        best[str(bits)] = max(
            eligible, key=lambda result: (
                result["report"]["effective_full_rank_relations_per_second"], -result["gates"]["rank_deficit"]))
    payload = json.dumps({"results": results, "best_effective_rank_throughput": best}, indent=2)
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as stream:
            stream.write(payload + "\n")


if __name__ == "__main__":
    main()
