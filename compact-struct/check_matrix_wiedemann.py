#!/usr/bin/env python3
"""Check matrix-valued block recurrence and scheduler prime-power recovery."""

import sparse
from check_csr_krylov import csr_data
from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES
from sparse import (UnderdeterminedProjection, matrix_wiedemann_solve,
                    matrix_wiedemann_solve_csr)


def synthetic_checks():
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    expected = [[7, 11, 13], [1, 2, 3], [5, 0, 17], [9, 4, 2]]
    for modulus in (101, (MP_PRIMES[256][0] - 1) // 2):
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        rows = [(row, right_sides[0][index]) for index, row in enumerate(matrix)]
        actual = matrix_wiedemann_solve(
            rows, 3, modulus, width=4, rhs_blocks=right_sides)
        if actual != expected:
            raise SystemExit(f"matrix block solution differs at {modulus}: {actual}")
        data = csr_data(matrix, right_sides[0], [0, 0, 0])
        block_calls = []
        original_block = sparse.csr_block_step

        def counted_block(*args):
            block_calls.append(len(args[5]))
            return original_block(*args)

        sparse.csr_block_step = counted_block
        try:
            direct = matrix_wiedemann_solve_csr(
                *data, 3, modulus, width=4, rhs_blocks=right_sides)
        finally:
            sparse.csr_block_step = original_block
        if direct != expected:
            raise SystemExit(f"matrix CSR block solution differs at {modulus}: {direct}")
        if len(block_calls) < 8 or any(channels != 4 for channels in block_calls):
            raise SystemExit("matrix CSR solver bypassed block products")
        print(f"matrix-valued four-channel solution verified at modulus {modulus}")
    rows = [({0: 1, 1: 1}, 3), ({0: 2, 1: 2}, 6)]
    try:
        matrix_wiedemann_solve(rows, 2, 101)
    except UnderdeterminedProjection:
        print("singular matrix block system rejected")
    else:
        raise SystemExit("singular matrix block system was not rejected")


def degree_five_checks():
    n = 20
    matrix = [{} for _ in range(n)]
    for start in (0, 5, 10, 15):
        matrix[start][start + 4] = 1
        for index in range(start + 1, start + 5):
            matrix[index][index - 1] = 1
    for modulus in (101, (MP_PRIMES[256][0] - 1) // 2):
        expected = [[(29 * channel + 11 * column + 7) % modulus
                     for column in range(n)] for channel in range(4)]
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        rows = [(row, right_sides[0][index]) for index, row in enumerate(matrix)]
        actual = matrix_wiedemann_solve(
            rows, n, modulus, width=4, rhs_blocks=right_sides, max_degree=5)
        if actual != expected:
            raise SystemExit(f"degree-five dictionary solution differs at {modulus}")
        data = csr_data(matrix, right_sides[0], [0] * n)
        direct = matrix_wiedemann_solve_csr(
            *data, n, modulus, width=4, rhs_blocks=right_sides, max_degree=5)
        if direct != expected:
            raise SystemExit(f"degree-five CSR solution differs at {modulus}")
        print(f"degree-five matrix solution verified at {modulus.bit_length()} bits")


def field_checks(library):
    for native in (False, True):
        extra = ("--linear-solver", "matrix-wiedemann")
        if native:
            extra += ("--native-csr", "--matrix-max-degree", "5")
        report = run_scheduler(
            library, 1151, 17, pow(17, 796, 1151), 796, 1150, (2, 25, 23), 4096, 256,
            extra_args=extra)
        if (report["status"] != "complete" or report["scalar"] != 796 or
                not report["match"] or report["false_relations"]):
            raise SystemExit(f"matrix scheduler solve failed ({native=}): {report}")
        print(f"matrix scheduler recovered scalar 796 with native={native}")


def main():
    import sys
    synthetic_checks()
    degree_five_checks()
    field_checks(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("matrix Wiedemann checks passed")


if __name__ == "__main__":
    main()
