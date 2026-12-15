#!/usr/bin/env python3
"""Check scalar Wiedemann reconstruction, CRT solving, and rank rejection."""

from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES
from sparse import UnderdeterminedProjection, wiedemann_solve


def synthetic_checks():
    for modulus in (101, (MP_PRIMES[256][0] - 1) // 2):
        matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
        expected = [7, 11, 13]
        rows = [(row, sum(coefficient * expected[column]
                          for column, coefficient in row.items()) % modulus)
                for row in matrix]
        actual = wiedemann_solve(rows, 3, modulus)
        if actual != expected:
            raise SystemExit(f"Wiedemann returned {actual}, expected {expected}")
        print(f"full-rank sparse solution verified at modulus {modulus}")
    try:
        wiedemann_solve([({0: 1, 1: 1}, 3), ({0: 2, 1: 2}, 6)], 2, 101)
    except UnderdeterminedProjection:
        print("consistent singular system rejected as non-unique")
    else:
        raise SystemExit("singular system was not rejected")


def scheduler_checks(library):
    report = run_scheduler(
        library, 2311, 3, 1142, 796, 2310, (2, 3, 5, 7, 11), 4096, 256,
        extra_args=("--linear-solver", "wiedemann"))
    if (report["status"] != "complete" or report["scalar"] != 796 or
            not report["match"] or report["false_relations"]):
        raise SystemExit(f"Wiedemann CRT solve failed: {report}")
    print("Wiedemann factors plus CRT recovered and verified scalar 796")
    report = run_scheduler(
        library, 23, 2, 13, 7, 11, (11,), 64, 256,
        extra_args=("--linear-solver", "wiedemann"))
    if (report["status"] != "complete" or report["scalar"] != 7 or
            not report["match"] or report["false_relations"]):
        raise SystemExit(f"Wiedemann order-11 solve failed: {report}")
    print("Wiedemann order-11 solve recovered and verified scalar 7")


def main():
    import sys
    synthetic_checks()
    scheduler_checks(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("Wiedemann checks passed")


if __name__ == "__main__":
    main()
