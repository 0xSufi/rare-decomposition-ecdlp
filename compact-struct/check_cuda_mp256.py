#!/usr/bin/env python3
"""Run the shared v9 identity gate against the standalone CUDA collector."""

import sys

from check_mp256_c_engine import check_case
from check_mp_engine import V9_CANDIDATES
from mp_engine import MP_PRIMES


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_collect_mp256"
    for bits in (11213, 13217):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97, device="CUDA", candidates=V9_CANDIDATES)
    print("cuda-mp256 identity and 11213/13217-bit checks passed")


if __name__ == "__main__":
    main()
