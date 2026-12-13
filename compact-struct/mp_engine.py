#!/usr/bin/env python3
"""Arbitrary-precision reference collector for version-3 relation records.

The C and CUDA engines currently stop at 64-bit values and exponents. This
reference path supports fields through 256 bits and defines the multi-limb
candidate stream that accelerated backends must reproduce. It is a correctness
and serialization gate, not a higher-field performance claim.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from binary_format import (FB_MAX, MP_LIMBS, RELATION_DTYPE_MP, VERSION_MP,
                           int_to_limbs)
from cpu_engine import MASK, primes_up_to, splitmix64
from cuda_harness import write_binary

MP_PRIMES = {
    128: (170141183460469231731687303715884114527, 5),
    192: (3138550867693340381917894711603833208051177722232017261179, 2),
    256: (57896044618658097711785492504343953926634992332820282019728792003956565016447, 5),
}


def candidate_exponents(order, seed, index):
    """Sample full-width exponents using chained little-endian splitmix64 words."""
    limbs = max(1, (int(order).bit_length() + 63) // 64)
    if limbs > MP_LIMBS:
        raise ValueError("group order exceeds the version-3 limb capacity")
    state = splitmix64((seed + index * 0x9e3779b97f4a7c15) & MASK)
    exponents = []
    for _ in range(2):
        value = 0
        for limb in range(limbs):
            value |= state << (64 * limb)
            state = splitmix64((state + 1) & MASK)
        exponents.append(value % order)
    return exponents


def collect_mp(p, g, h, bound, candidates, seed):
    started = time.perf_counter()
    p, g, h = int(p), int(g), int(h)
    if p < 3 or p.bit_length() > 64 * MP_LIMBS:
        raise ValueError("p must be in the version-3 range")
    if not 0 < g < p or not 0 <= h < p:
        raise ValueError("g and h must be canonical field representatives")
    if bound < 2 or candidates < 1:
        raise ValueError("bound and candidates must be positive")
    primes = [value for value in primes_up_to(bound) if value != p]
    order = p - 1
    relations = np.zeros(candidates, dtype=RELATION_DTYPE_MP)
    smooth = 0
    cofactor_count = 0
    overflow = 0
    for index in range(candidates):
        a, b = candidate_exponents(order, seed, index)
        x = pow(g, a, p) * pow(h, b, p) % p
        residual = x
        cols = []
        exps = []
        overflowed = False
        for factor_index, prime in enumerate(primes):
            while residual % prime == 0:
                residual //= prime
                if not cols or cols[-1] != factor_index:
                    if len(cols) == FB_MAX:
                        overflow += 1
                        overflowed = True
                        break
                    cols.append(factor_index)
                    exps.append(1)
                else:
                    exps[-1] += 1
                if residual == 1:
                    break
            if overflowed or residual == 1:
                break
        if residual == 1:
            smooth += 1
        else:
            cofactor_count += 1
        count = len(cols)
        relations[index] = (
            int_to_limbs(x), int_to_limbs(residual),
            int_to_limbs(a), int_to_limbs(b), count,
            cols + [0] * (FB_MAX - count),
            exps + [0] * (FB_MAX - count),
        )
    process_seconds = time.perf_counter() - started
    return {
        "device": "python-mp",
        "version": VERSION_MP,
        "candidates": candidates,
        "emitted": candidates,
        "smooth": smooth,
        "cofactor": cofactor_count,
        "overflow": overflow,
        "warmup_seconds": 0.0,
        "kernel_seconds": 0.0,
        "process_seconds": process_seconds,
        "factor_base": primes,
        "relations": relations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prime-bits", type=int, choices=sorted(MP_PRIMES))
    parser.add_argument("--p", type=int)
    parser.add_argument("--g", type=int)
    parser.add_argument("--h", type=int, default=796)
    parser.add_argument("--bound", type=int, default=97)
    parser.add_argument("--candidates", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", default="data/local/mp_relations.bin")
    args = parser.parse_args()
    if args.p is None:
        if args.prime_bits is None:
            parser.error("provide --prime-bits or both --p and --g")
        p, g = MP_PRIMES[args.prime_bits]
    else:
        if args.g is None:
            parser.error("--g is required with --p")
        p, g = args.p, args.g
    data = collect_mp(p, g, args.h, args.bound, args.candidates, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_binary(output, data)
    print(json.dumps({
        "device": data["device"],
        "version": data["version"],
        "binary_output": str(output),
        "prime_bits": p.bit_length(),
        "candidates": data["candidates"],
        "emitted": data["emitted"],
        "smooth": data["smooth"],
        "cofactor": data["cofactor"],
        "overflow": data["overflow"],
        "process_seconds": data["process_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
