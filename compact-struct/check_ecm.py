#!/usr/bin/env python3
"""Check stage-1 Montgomery ECM arithmetic and factor fallback."""

import factorint
from check_scheduler_mp_solve import run_scheduler


def arithmetic_check():
    modulus = 101
    a = 3
    a24 = (a + 2) * pow(4, -1, modulus) % modulus
    point = (2, 1)
    two = factorint.montgomery_multiply(point, 2, a24, modulus)
    three = factorint.montgomery_multiply(point, 3, a24, modulus)
    five = factorint.montgomery_multiply(point, 5, a24, modulus)
    six = factorint.montgomery_multiply(point, 6, a24, modulus)
    if factorint.montgomery_add(two, three, point, modulus) != five:
        raise SystemExit("Montgomery differential addition failed")
    if factorint.montgomery_multiply(three, 2, a24, modulus) != six:
        raise SystemExit("Montgomery scalar multiplication failed")
    print("Montgomery arithmetic identities passed")


def factor_checks():
    for value, expected in ((1000003 * 1000033, 1000003),
                            (1000000007 * 1000000009, 1000000007),
                            (101 * 1000003, 101),
                            (103 * 1000033, 103)):
        factor = factorint.ecm_factor(value, bound=1000)
        if factor != expected or value % factor:
            raise SystemExit(f"ECM returned wrong factor for {value}: {factor}")
        print(f"{value}: ECM factor {factor}")
    original = factorint.pollard_rho
    try:
        def fail(_):
            raise ValueError("forced Pollard failure")
        factorint.pollard_rho = fail
        value = 1000003 * 1000033
        factors = factorint.factor_dict(value)
        if factors != {1000003: 1, 1000033: 1}:
            raise SystemExit(f"ECM recursive fallback failed: {factors}")
    finally:
        factorint.pollard_rho = original
    print("ECM recursive fallback returned the correct prime factors")


def field_check(library):
    p = 1151
    report = run_scheduler(
        library, p, 17, pow(17, 796, p), 796, p - 1, (), 4096, 256)
    if report["status"] != "complete" or report["scalar"] != 796 or not report["match"]:
        raise SystemExit(f"implicit factorization regressed: {report}")
    print("implicit factor discovery still recovers and verifies scalar 796")


def main():
    import sys
    arithmetic_check()
    factor_checks()
    field_check(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("ECM checks passed")


if __name__ == "__main__":
    main()
