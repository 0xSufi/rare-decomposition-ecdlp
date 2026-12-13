#!/usr/bin/env python3
"""Run the shared v5 identity gate against the standalone CUDA collector."""

import sys

from check_mp16_c_engine import check_case
from mp_engine import MP_PRIMES


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/dlp_collect_mp16"
    for bits in (768, 1024):
        p, g = MP_PRIMES[bits]
        check_case(engine, p, g, 97, device="CUDA")
    print("cuda-mp16 identity and 768/1024-bit checks passed")


if __name__ == "__main__":
    main()
