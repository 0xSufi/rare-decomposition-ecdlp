#!/usr/bin/env python3
"""Run the shared v8 identity gate against the standalone CUDA collector."""

import sys

from check_mp128_c_engine import check_case
from check_mp_engine import V8_CANDIDATES
from mp_engine import MP_PRIMES


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_collect_mp128"
    for bits in (6144, 8192):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97, device="CUDA", candidates=V8_CANDIDATES)
    print("cuda-mp128 identity and 6144/8192-bit checks passed")


if __name__ == "__main__":
    main()
