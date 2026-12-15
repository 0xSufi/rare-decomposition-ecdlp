#!/usr/bin/env python3
"""Check Pollard-rho factor discovery and implicit-factor CRT solving."""

import math

from check_scheduler_mp_solve import run_scheduler
from factorint import factor_dict, is_probable_prime, prime_power_factors


def factor_checks():
    cases = {
        540: {2: 2, 3: 3, 5: 1},
        1150: {2: 1, 5: 2, 23: 1},
        10403: {101: 1, 103: 1},
        250000: {2: 4, 5: 6},
        1000003 * 1000033: {1000003: 1, 1000033: 1},
        1000000007 * 1000000009: {1000000007: 1, 1000000009: 1},
    }
    for value, expected in cases.items():
        factors = factor_dict(value)
        if factors != expected:
            raise SystemExit(f"wrong factors for {value}: {factors}")
        if math.prod(prime ** exponent for prime, exponent in factors.items()) != value:
            raise SystemExit(f"factor product failed for {value}")
        if not all(is_probable_prime(prime) for prime in factors):
            raise SystemExit(f"composite factor reported for {value}")
        print(f"{value}: {factors}")
    if not is_probable_prime(1000000007) or is_probable_prime(1000000007 * 1000000009):
        raise SystemExit("probable-prime check failed")
    if prime_power_factors(1150) != [2, 25, 23]:
        raise SystemExit("prime-power conversion failed")


def field_checks(library):
    p = 1151
    generator = 17
    target = pow(generator, 796, p)
    for solver in ("gaussian", "wiedemann"):
        report = run_scheduler(
            library, p, generator, target, 796, p - 1, (), 4096, 256,
            extra_args=("--linear-solver", solver))
        if (report["status"] != "complete" or report["scalar"] != 796 or
                not report["match"] or report["false_relations"]):
            raise SystemExit(f"{solver} implicit factorization failed: {report}")
        print(f"{solver}: implicit factor discovery recovered and verified scalar 796")


def main():
    import sys
    factor_checks()
    field_checks(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("factorization checks passed")


if __name__ == "__main__":
    main()
