#!/usr/bin/env python3
import argparse
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=256)
    args = parser.parse_args()
    c = 2**32 + 977
    p = 2**256 - c
    mask = 2**256 - 1
    rng = random.Random(args.seed)

    def fold(value):
        return (value & mask) + c * (value >> 256)

    maximum = 0
    for _ in range(args.trials):
        x = rng.randrange(p)
        y = rng.randrange(p)
        product = x * y
        u = fold(product)
        v = fold(u)
        w = fold(v)
        assert w % p == product % p
        assert w < 2 * p
        residue = w - p if w >= p else w
        assert residue == product % p
        maximum = max(maximum, w.bit_length())
    print(f"verified {args.trials} random products")
    print(f"three-fold bound: w < 2p; maximum observed bit length: {maximum}")


if __name__ == "__main__":
    main()
