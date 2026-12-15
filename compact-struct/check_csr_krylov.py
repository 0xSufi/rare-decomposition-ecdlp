#!/usr/bin/env python3
"""Check direct CSR Krylov, prime-power CRT, and rank handling."""

from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES
from sparse import (block_wiedemann_solve_csr, csr_solve_target_projection,
                    prime_power_parts, wiedemann_solve_csr)


def csr_data(matrix, right_side, rhs_b):
    row_ptr = [0]
    col_idx = []
    values = []
    for row in matrix:
        for column, coefficient in sorted(row.items()):
            col_idx.append(column)
            values.append(coefficient)
        row_ptr.append(len(col_idx))
    return row_ptr, col_idx, values, right_side, rhs_b


def synthetic_checks():
    q = (MP_PRIMES[256][0] - 1) // 2
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    expected = [7, 11, 13]
    for factors in ((27,), (49,), (27, 49), (q * q,)):
        modulus = 1
        for factor in factors:
            modulus *= factor
        right_side = [sum(coefficient * expected[column]
                          for column, coefficient in row.items()) % modulus
                      for row in matrix]
        row_ptr, col_idx, values, rhs_a, rhs_b = csr_data(
            matrix, right_side, [0, 0, 0])
        prime = prime_power_parts(factors[0])[0]
        solution = wiedemann_solve_csr(
            row_ptr, col_idx, values, rhs_a, rhs_b, 3, prime)
        if solution != [value % prime for value in expected]:
            raise SystemExit(f"direct CSR Krylov solve failed at {factors}: {solution}")
        result = csr_solve_target_projection(
            row_ptr, col_idx, values, rhs_a, rhs_b, 3, 2, modulus, factors,
            solver="wiedemann")
        if result != [13]:
            raise SystemExit(f"CSR Wiedemann failed at {factors}: {result}")
    singular = [{0: 1, 1: 1}, {0: 2, 1: 2}]
    row_ptr, col_idx, values, rhs_a, rhs_b = csr_data(singular, [3, 6], [0, 0])
    if len(csr_solve_target_projection(
            row_ptr, col_idx, values, rhs_a, rhs_b, 2, 1, 27, (27,),
            solver="wiedemann")) != 27:
        raise SystemExit("singular CSR system was not underdetermined")
    print("direct CSR Wiedemann and prime-power CRT checks passed")


def block_synthetic_checks():
    q = (MP_PRIMES[256][0] - 1) // 2
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    expected = [[7, 11, 13], [1, 2, 3], [5, 0, 17], [9, 4, 2],
                [3, 8, 1], [6, 5, 4], [2, 12, 7], [8, 1, 6]]
    for modulus in (101, q):
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        data = csr_data(matrix, right_sides[0], [0, 0, 0])
        actual = block_wiedemann_solve_csr(
            *data, 3, modulus, width=len(expected), rhs_blocks=right_sides)
        if actual != expected:
            raise SystemExit(f"CSR block solution differs at modulus {modulus}: {actual}")
        print(f"direct CSR eight-channel block solution verified at modulus {modulus}")
    for modulus in (101, q):
        wide_expected = [[(29 * channel + 11 * column + 7) % modulus
                          for column in range(3)] for channel in range(64)]
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in wide_expected]
        data = csr_data(matrix, right_sides[0], [0, 0, 0])
        actual = block_wiedemann_solve_csr(
            *data, 3, modulus, width=64, rhs_blocks=right_sides)
        if actual != wide_expected:
            raise SystemExit(f"64-channel CSR block solution differs at modulus {modulus}")
        print(f"64-channel direct CSR block solution verified at modulus {modulus}")
    for factors in ((27, 49), (q * q,)):
        modulus = factors[0] * factors[1] if len(factors) == 2 else factors[0]
        right_sides = [[sum(coefficient * solution[column]
                            for column, coefficient in row.items()) % modulus
                        for row in matrix] for solution in expected]
        data = csr_data(matrix, right_sides[0], [0, 0, 0])
        result = csr_solve_target_projection(
            *data, 3, 2, modulus, factors, solver="block-wiedemann", block_width=64)
        if result != [13]:
            raise SystemExit(f"CSR block CRT failed at {factors}: {result}")
    singular = [{0: 1, 1: 1}, {0: 2, 1: 2}]
    data = csr_data(singular, [3, 6], [0, 0])
    if len(csr_solve_target_projection(
            *data, 2, 1, 27, (27,), solver="block-wiedemann")) != 27:
        raise SystemExit("singular CSR block system was not underdetermined")
    print("direct CSR block Krylov, prime-power CRT, and singular checks passed")


def field_checks(library):
    p, full_generator = MP_PRIMES[128]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    target = pow(generator, 796, p)
    for solver in ("wiedemann", "block-wiedemann"):
        report = run_scheduler(
            library, 1151, 17, pow(17, 796, 1151), 796, 1150, (2, 25, 23), 4096, 256,
            extra_args=("--native-csr", "--linear-solver", solver) +
                (("--block-width", "64") if solver == "block-wiedemann" else ()))
        if (report["status"] != "complete" or report["scalar"] != 796 or
                not report["match"] or report["false_relations"] or
                report["materialized_relation_rows"] != 0):
            raise SystemExit(f"CSR {solver} field solve failed: {report}")
        print(f"direct CSR {solver} recovered and verified scalar 796 modulo 1150")
        report = run_scheduler(
            library, p, generator, target, 796, q, (q,), 512, 537,
            extra_args=("--native-csr", "--linear-solver", solver) +
                (("--block-width", "64") if solver == "block-wiedemann" else ()))
        expected_projection = {
            "rows": 512, "matrix_rank": 512, "unknowns": 538,
            "nonpivot_columns": 26, "target_pivot": False,
            "target_identifiable": False, "inconsistent": False,
        }
        if (report["status"] != "underdetermined" or report["scalar"] is not None or
                report["projection"] != expected_projection or
                report["materialized_relation_rows"] != 0):
            raise SystemExit(f"CSR {solver} fabricated a high-field scalar: {report}")
        print(f"direct CSR {solver} preserves high-field underdetermination")
        adaptive = run_scheduler(
            library, 23, 2, 13, 7, 11, (11,), 64, 256,
            extra_args=("--native-csr", "--linear-solver", solver,
                        "--until-identifiable"))
        if (adaptive["status"] != "complete" or adaptive["scalar"] != 7 or
                adaptive["batches_submitted"] != 1 or
                not adaptive["projection"]["target_identifiable"] or
                adaptive["materialized_relation_rows"] != 0):
            raise SystemExit(f"adaptive CSR {solver} solve failed: {adaptive}")
        print(f"adaptive direct CSR {solver} recovered scalar 7 with zero Python rows")
    multi = run_scheduler(
        library, p, generator, target, 796, q, (q,), 512, 537,
        extra_args=("--native-csr", "--linear-solver", "block-wiedemann",
                    "--until-identifiable", "--batch-size", "128"))
    if (multi["batches_submitted"] != 4 or multi["projection"] != expected_projection or
            multi["cache_stats"]["probes"] != 512 or
            multi["materialized_relation_rows"] != 0):
        raise SystemExit(f"multi-batch native CSR diagnostics failed: {multi}")
    print("four-batch native CSR stats and rank diagnostics passed with zero Python rows")


def main():
    import sys
    synthetic_checks()
    block_synthetic_checks()
    field_checks(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("CSR Krylov checks passed")


if __name__ == "__main__":
    main()
