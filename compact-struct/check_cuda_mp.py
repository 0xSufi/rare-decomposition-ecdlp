#!/usr/bin/env python3
"""Run the shared v3 identity gate against the standalone CUDA collector."""

import sys

from check_mp_c_engine import check_case
from mp_engine import MP_PRIMES


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_collect_mp"
    check_case(engine, 2311, 3, 13, device="CUDA")
    for bits in (128, 192, 256):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97, device="CUDA")
    print("cuda-mp identity and 128/192/256-bit checks passed")


if __name__ == "__main__":
    main()
