#!/usr/bin/env python3
"""Run the shared v6 identity gate against the standalone CUDA collector."""

import sys

from check_mp32_c_engine import check_case
from mp_engine import MP_PRIMES


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_collect_mp32"
    for bits in (1536, 2048):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97, device="CUDA")
    print("cuda-mp32 identity and 1536/2048-bit checks passed")


if __name__ == "__main__":
    main()
