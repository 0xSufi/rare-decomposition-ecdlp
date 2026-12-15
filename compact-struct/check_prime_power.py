#!/usr/bin/env python3
"""Check Hensel lifting, prime-power CRT, and repeated-factor field solving."""

from check_scheduler_mp_solve import run_scheduler
from mp_engine import MP_PRIMES
from sparse import prime_power_factorization, solve_target_projection


def synthetic_checks():
    q = (MP_PRIMES[256][0] - 1) // 2
    matrix = [{0: 4, 1: 1}, {1: 3, 2: 2}, {0: 1, 2: 5}]
    expected = [7, 11, 13]
    for solver in ("gaussian", "wiedemann"):
        for factors in ((27,), (49,), (27, 49), (q * q,)):
            modulus = 1
            for factor in factors:
                modulus *= factor
            rows = [(row, sum(coefficient * expected[column]
                              for column, coefficient in row.items()) % modulus)
                    for row in matrix]
            result = solve_target_projection(
                rows, 3, modulus, 2, factors, solver=solver)
            if result != [13]:
                raise SystemExit(f"{solver} prime-power solve failed: {factors}: {result}")
        singular = [({0: 1, 1: 1}, 3), ({0: 2, 1: 2}, 6)]
        residues = solve_target_projection(
            singular, 2, 27, 1, (27,), solver=solver)
        if len(residues) != 27:
            raise SystemExit(f"{solver} singular prime-power projection was not underdetermined")
    if prime_power_factorization(540) != [4, 27, 5]:
        raise SystemExit("prime-power factorization failed for 540")
    if prime_power_factorization(1150) != [2, 25, 23]:
        raise SystemExit("prime-power factorization failed for 1150")
    print("prime-power lifting, wide-prime lifting, CRT, and singular checks passed")


def field_checks(library):
    p = 1151
    order = p - 1
    generator = 17
    if any(pow(generator, order // prime, p) == 1 for prime in (2, 5, 23)):
        raise SystemExit("generator 17 is not primitive modulo 1151")
    target = pow(generator, 796, p)
    for solver in ("gaussian", "wiedemann"):
        report = run_scheduler(
            library, p, generator, target, 796, order, (2, 25, 23), 4096, 256,
            extra_args=("--linear-solver", solver))
        if (report["status"] != "complete" or report["scalar"] != 796 or
                not report["match"] or report["false_relations"]):
            raise SystemExit(f"{solver} prime-power field solve failed: {report}")
        print(f"{solver}: recovered and verified scalar 796 modulo 1150")


def main():
    import sys
    synthetic_checks()
    field_checks(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("prime-power checks passed")


if __name__ == "__main__":
    main()
