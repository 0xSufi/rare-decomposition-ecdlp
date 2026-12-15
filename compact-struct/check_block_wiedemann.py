#!/usr/bin/env python3
"""Check block Krylov recurrence, multi-RHS recovery, and CRT solving."""

from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES
from sparse import UnderdeterminedProjection, block_wiedemann_solve


def synthetic_checks():
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    expected = [[7, 11, 13], [1, 2, 3], [5, 0, 17], [9, 4, 2],
                [3, 8, 1], [6, 5, 4], [2, 12, 7], [8, 1, 6]]
    for modulus in (101, (MP_PRIMES[256][0] - 1) // 2):
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        rows = [(row, right_sides[0][index]) for index, row in enumerate(matrix)]
        actual = block_wiedemann_solve(
            rows, 3, modulus, width=len(expected), rhs_blocks=right_sides)
        if actual != expected:
            raise SystemExit(f"block solution differs at modulus {modulus}: {actual}")
        print(f"eight-channel block solution verified at modulus {modulus}")
    try:
        block_wiedemann_solve([({0: 1, 1: 1}, 3), ({0: 2, 1: 2}, 6)], 2, 101)
    except UnderdeterminedProjection:
        print("singular block system rejected")
    else:
        raise SystemExit("singular block system was not rejected")


def wide_channel_checks():
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    for modulus in (101, (MP_PRIMES[256][0] - 1) // 2):
        expected = [[(29 * channel + 11 * column + 7) % modulus
                     for column in range(3)] for channel in range(64)]
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        rows = [(row, right_sides[0][index]) for index, row in enumerate(matrix)]
        actual = block_wiedemann_solve(
            rows, 3, modulus, width=64, rhs_blocks=right_sides)
        if actual != expected:
            raise SystemExit(f"64-channel block solution differs at modulus {modulus}")
        print(f"64-channel block solution verified at modulus {modulus}")


def field_check(library):
    p = 1151
    report = run_scheduler(
        library, p, 17, pow(17, 796, p), 796, p - 1, (2, 25, 23), 4096, 256,
        extra_args=("--linear-solver", "block-wiedemann", "--block-width", "64"))
    if (report["status"] != "complete" or report["scalar"] != 796 or
            not report["match"] or report["false_relations"]):
        raise SystemExit(f"block Wiedemann CRT solve failed: {report}")
    print("block Wiedemann plus prime-power CRT recovered and verified scalar 796")


def main():
    import sys
    synthetic_checks()
    wide_channel_checks()
    field_check(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("block Wiedemann checks passed")


if __name__ == "__main__":
    main()
