#!/usr/bin/env python3
"""CPU batch relation generator matching the CUDA deterministic candidate stream."""

import json
import time

import numpy as np

from binary_format import FB_MAX, RELATION_DTYPE

MASK = (1 << 64) - 1


def splitmix64(value):
    value = (value + 0x9e3779b97f4a7c15) & MASK
    result = value
    result = ((result ^ (result >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    result = ((result ^ (result >> 27)) * 0x94d049bb133111eb) & MASK
    return (result ^ (result >> 31)) & MASK


def primes_up_to(limit):
    if limit < 2:
        return []
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = [False] * len(sieve[i*i::i])
    return [value for value, flag in enumerate(sieve) if flag]


def collect_cpu(p, g, h, bound, candidates, seed, use_dag=False):
    started = time.perf_counter()
    primes = [value for value in primes_up_to(bound) if value != p]
    order = p - 1
    candidate_expression = None
    if use_dag:
        from benchmark_dag import build_candidate_dag
        dag, expression = build_candidate_dag(p, g, h)
        candidate_expression = dag.compile_callable(expression)
    relations = np.zeros(candidates, dtype=RELATION_DTYPE)
    smooth = 0
    cofactor_count = 0
    for index in range(candidates):
        state = splitmix64((seed + index * 0x9e3779b97f4a7c15) & MASK)
        a = state % order
        state = splitmix64((state + 1) & MASK)
        b = state % order
        x = (candidate_expression(a, b) if candidate_expression is not None
             else pow(g, a, p) * pow(h, b, p) % p)
        residual = x
        cols = []
        exps = []
        for factor_index, prime in enumerate(primes):
            while residual % prime == 0:
                residual //= prime
                if not cols or cols[-1] != factor_index:
                    cols.append(factor_index)
                    exps.append(1)
                else:
                    exps[-1] += 1
                if residual == 1:
                    break
            if residual == 1:
                break
        if residual == 1:
            smooth += 1
        else:
            cofactor_count += 1
        count = len(cols)
        relations[index] = ((x, residual, a, b, count,
                             cols + [0] * (FB_MAX - count),
                             exps + [0] * (FB_MAX - count)))
    return {
        "device": "cpu",
        "candidates": candidates,
        "emitted": candidates,
        "smooth": smooth,
        "cofactor": cofactor_count,
        "overflow": 0,
        "warmup_seconds": 0.0,
        "kernel_seconds": 0.0,
        "process_seconds": time.perf_counter() - started,
        "factor_base": primes,
        "relations": relations,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--g", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--bound", type=int, default=13)
    parser.add_argument("--candidates", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    payload = json.dumps(collect_cpu(args.p, args.g, args.h, args.bound,
                                     args.candidates, args.seed))
    if args.output == "-":
        print(payload)
    else:
        with open(args.output, "w") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
