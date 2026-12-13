#!/usr/bin/env python3
"""Arbitrary-precision reference collector for multi-limb relation records.

The reference path supports fields through 2048 bits and defines the candidate
stream that accelerated backends must reproduce. It is a correctness and
serialization gate, not a higher-field performance claim.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from binary_format import (FB_MAX, MP32_LIMBS, RELATION_DTYPE_MP,
                           RELATION_DTYPE_MP8, RELATION_DTYPE_MP16,
                           RELATION_DTYPE_MP32, VERSION_MP, VERSION_MP8,
                           VERSION_MP16, VERSION_MP32, int_to_limbs)
from cpu_engine import MASK, primes_up_to, splitmix64
from cuda_harness import write_binary

MP_PRIMES = {
    128: (170141183460469231731687303715884114527, 5),
    192: (3138550867693340381917894711603833208051177722232017261179, 2),
    256: (57896044618658097711785492504343953926634992332820282019728792003956565016447, 5),
    384: (19701003098197239606139520050071806902539869635232723333974146702122860885748605305707133127442457820403313995170427, 2),
    512: (6703903964971298549787012499102923063739682910296196688861780721860882015036773488400937149083451713845015929093243025426876941405973284973216824503043347, 2),
    768: (776259046150354467574489744231251277628443008558348305569526019013025476343188443165439204414323238975243865348565536603085790022057407195722143637520590569602227488010424952775132642815799222412631499596858234375446423426909593503, 5),
    1024: (89884656743115795386465259539451236680898848947115328636715040578866337902750481566354238661203768010560056939935696678829394884407208311246423715319737062188883946712432742638151109800623047059726541476042502884419075341171231440736956555270413618581675255342293149119973622969239858152417678164812113740223, 5),
    1536: (2410312426921032588552076022197566074856950548502459942654116941958108831682612228890093858261341614673227141477904012196503648957050582631942730706805009223062734745341073406696246014589361659774041027169249453200378729434170325843778659198143763193776859869524088940195577346119843545301547043747207749969763750084308926339295559968882457872412993810129130294592999947926365264059284647209730384947211681434464714438488520940127459844288859336526896320919633919, 31),
    2048: (32317006071311007300338913926423828248817941241140239112842009751400741706634354222619689417363569347117901737909704191754605873209195028853758986185622153212175412514901774520270235796078236248884246189477587641105928646099411723245426622522193230540919037680524235519125679715870117001058055877651038861847280257976054903569732561526167081339361799541336476559160368317896729073178384589680639671900977202194168647225871031411336429319536193471636533209717077448227988588565369208645296636077250268955505928362751121174096972998068410554359584866583291642136218231078990999448652468262416972035911852507045361090559, 11),
}


def candidate_exponents(order, seed, index):
    """Sample full-width exponents using chained little-endian splitmix64 words."""
    limbs = max(1, (int(order).bit_length() + 63) // 64)
    if limbs > MP32_LIMBS:
        raise ValueError("group order exceeds the version-6 limb capacity")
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
    if p < 3 or p.bit_length() > 64 * MP32_LIMBS:
        raise ValueError("p must be in the version-6 range")
    if not 0 < g < p or not 0 <= h < p:
        raise ValueError("g and h must be canonical field representatives")
    if bound < 2 or candidates < 1:
        raise ValueError("bound and candidates must be positive")
    version = (VERSION_MP if p.bit_length() <= 256 else
               VERSION_MP8 if p.bit_length() <= 512 else
               VERSION_MP16 if p.bit_length() <= 1024 else VERSION_MP32)
    relation_dtype = {
        VERSION_MP: RELATION_DTYPE_MP,
        VERSION_MP8: RELATION_DTYPE_MP8,
        VERSION_MP16: RELATION_DTYPE_MP16,
        VERSION_MP32: RELATION_DTYPE_MP32,
    }[version]
    primes = [value for value in primes_up_to(bound) if value != p]
    order = p - 1
    relations = np.zeros(candidates, dtype=relation_dtype)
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
        limbs = relation_dtype.fields["value"][0].shape[0]
        relations[index] = (
            int_to_limbs(x, limbs), int_to_limbs(residual, limbs),
            int_to_limbs(a, limbs), int_to_limbs(b, limbs), count,
            cols + [0] * (FB_MAX - count),
            exps + [0] * (FB_MAX - count),
        )
    process_seconds = time.perf_counter() - started
    return {
        "device": "python-mp",
        "version": version,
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
