#!/usr/bin/env python3
import argparse
import csv
import itertools
import math
import random
import statistics
from pathlib import Path


def invmod(a, p):
    return pow(a % p, -1, p)


def add(P, Q, p, a):
    if P is None:
        return Q
    if Q is None:
        return P
    x, y = P
    X, Y = Q
    if x == X and (y + Y) % p == 0:
        return None
    if P == Q:
        if y % p == 0:
            return None
        slope = (3 * x * x + a) * invmod(2 * y, p) % p
    else:
        slope = (Y - y) * invmod(X - x, p) % p
    z = (slope * slope - x - X) % p
    return z, (slope * (x - z) - y) % p


def mul(k, P, p, a):
    R = None
    while k:
        if k & 1:
            R = add(R, P, p, a)
        P = add(P, P, p, a)
        k //= 2
    return R


def isprime(n):
    if n < 2:
        return False
    return all(n % d for d in range(2, math.isqrt(n) + 1))


def curve_points(p, a, b):
    points = []
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        for y in range(p):
            if (y * y - rhs) % p == 0:
                points.append((x, y))
    return points


def left_kernel(rows, modulus):
    matrix = [
        [rows[j][i] % modulus for j in range(len(rows))]
        for i in range(len(rows[0]))
    ]
    row_count = len(matrix)
    column_count = len(matrix[0])
    pivots = []
    pivot_row = 0
    for column in range(column_count):
        selected = next(
            (k for k in range(pivot_row, row_count) if matrix[k][column]),
            None,
        )
        if selected is None:
            continue
        matrix[pivot_row], matrix[selected] = matrix[selected], matrix[pivot_row]
        scale = invmod(matrix[pivot_row][column], modulus)
        matrix[pivot_row] = [value * scale % modulus for value in matrix[pivot_row]]
        for k in range(row_count):
            if k != pivot_row and matrix[k][column]:
                scale = matrix[k][column]
                matrix[k] = [
                    (x - scale * y) % modulus
                    for x, y in zip(matrix[k], matrix[pivot_row])
                ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == row_count:
            break
    if len(pivots) == column_count:
        return None
    free = next(c for c in range(column_count) if c not in pivots)
    vector = [0] * column_count
    vector[free] = 1
    for i, column in enumerate(pivots):
        vector[column] = (-matrix[i][free]) % modulus
    return vector


def recover(trial, points, generator, p, a, order, rng):
    secret = rng.randrange(1, order)
    target = mul(secret, generator, p, a)
    factor_bases = [rng.sample(points, 3) for _ in range(4)]
    columns = []
    column_ids = {}
    rows = []
    tags = []
    hits = 0
    for attempts in range(1, 20001):
        u = rng.randrange(order)
        v = rng.randrange(order)
        R = add(mul(u, generator, p, a), mul(v, target, p, a), p, a)
        decomposition = None
        for candidate in itertools.product(*factor_bases):
            subtotal = None
            for point in candidate:
                subtotal = add(subtotal, point, p, a)
            if subtotal == R:
                decomposition = candidate
                break
        if decomposition is None:
            continue
        hits += 1
        row = {}
        for i, point in enumerate(decomposition):
            key = (i, point)
            if key not in column_ids:
                column_ids[key] = len(columns)
                columns.append(key)
            column = column_ids[key]
            row[column] = (row.get(column, 0) + 1) % order
        rows.append(row)
        tags.append((u, v))
        if len(rows) < 3:
            continue
        dense = [[row.get(c, 0) for c in range(len(columns))] for row in rows]
        coefficients = left_kernel(dense, order)
        if coefficients is None:
            continue
        U = sum(c * u for c, (u, v) in zip(coefficients, tags)) % order
        V = sum(c * v for c, (u, v) in zip(coefficients, tags)) % order
        if V == 0:
            continue
        recovered = (-U * invmod(V, order)) % order
        relation = add(mul(U, generator, p, a), mul(V, target, p, a), p, a)
        assert relation is None
        assert recovered == secret
        return {
            "trial": trial,
            "attempts": attempts,
            "decompositions": hits,
            "rows": len(rows),
            "columns": len(columns),
            "kernel_nonzeros": sum(x != 0 for x in coefficients),
            "observed_rate": hits / attempts,
            "verified": 1,
        }
    raise RuntimeError(f"no recovery in trial {trial}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=lambda x: int(x, 0), default=0xECD1)
    parser.add_argument("--output", type=Path, default=Path("data/toy_results.csv"))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    found = None
    for p in range(503, 1200):
        if not isprime(p):
            continue
        for a in range(5):
            for b in range(1, 8):
                if (4 * a * a * a + 27 * b * b) % p == 0:
                    continue
                points = curve_points(p, a, b)
                order = len(points) + 1
                if isprime(order) and order > 500:
                    found = p, a, b, points, order
                    break
            if found:
                break
        if found:
            break
    p, a, b, points, order = found
    generator = points[0]
    results = [
        recover(trial, points, generator, p, a, order, rng)
        for trial in range(1, args.trials + 1)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    attempts = [row["attempts"] for row in results]
    hits = sum(row["decompositions"] for row in results)
    total_attempts = sum(attempts)
    print(f"curve: p={p}, a={a}, b={b}, prime order={order}")
    print(f"theoretical mu: {81 / order:.9f}")
    print(f"observed aggregate rate: {hits / total_attempts:.9f}")
    print(f"recoveries: {sum(row['verified'] for row in results)}/{args.trials}")
    print(f"median attempts: {statistics.median(attempts)}")
    print(f"output: {args.output}")


if __name__ == "__main__":
    main()
