#!/usr/bin/env python3
"""CPU reference for bounded compact DLP decomposition and relation solving.

The solver uses full multiplicative groups whose order is square-free.  This
keeps the reference linear algebra exact over prime fields and CRT-composable.
It is deliberately a correctness reference, not a practical-size attack.
"""

from dataclasses import dataclass, field
from itertools import product
import math
import random
import sys
import time


def is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    current = 3
    while current * current <= value:
        if value % current == 0:
            return False
        current += 2
    return True


def prime_divisors(value):
    factors = []
    remaining = value
    current = 2
    while current * current <= remaining:
        if remaining % current == 0:
            factors.append(current)
            while remaining % current == 0:
                remaining //= current
        current += 1 if current == 2 else 2
    if remaining > 1:
        factors.append(remaining)
    return factors


def square_free_factorization(value):
    factors = []
    remaining = value
    current = 2
    while current * current <= remaining:
        if remaining % current == 0:
            remaining //= current
            if remaining % current == 0:
                raise ValueError("only square-free group orders are supported")
            factors.append(current)
        current += 1 if current == 2 else 2
    if remaining > 1:
        factors.append(remaining)
    return factors


def primes_up_to(limit):
    if limit < 2:
        return []
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = [False] * len(sieve[i*i::i])
    return [i for i, is_prime in enumerate(sieve) if is_prime]


def primitive_root(p):
    if not is_prime(p):
        raise ValueError("modulus must be prime")
    if p == 2:
        return 1
    order = p - 1
    factors = prime_divisors(order)
    for candidate in range(2, p):
        if all(pow(candidate, order // q, p) != 1 for q in factors):
            return candidate
    raise ValueError("primitive root not found")


class BoundedPairCache:
    """Lazy, fixed-capacity cache of products of two factor-base primes."""

    def __init__(self, factor_base, capacity):
        if capacity < 0:
            raise ValueError("cache capacity cannot be negative")
        self.factor_base = tuple(factor_base)
        self.capacity = capacity
        self.entries = {}
        self.inserted = 0
        self.skipped = 0
        self.probes = 0
        self.hits = 0
        self.misses = 0
        self._generate()

    def _generate(self):
        for first, second in product(range(len(self.factor_base)), repeat=2):
            if len(self.entries) >= self.capacity:
                break
            value = self.factor_base[first] * self.factor_base[second]
            if value in self.entries:
                continue
            self.entries[value] = (first, second)
            self.inserted += 1

    def lookup(self, residual):
        self.probes += 1
        hit = self.entries.get(residual)
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        return hit

    def retained_bytes(self):
        return sys.getsizeof(self.entries) + sum(
            sys.getsizeof(key) + sys.getsizeof(value)
            for key, value in self.entries.items()
        )

    def stats(self):
        return {
            "capacity": self.capacity,
            "entries": len(self.entries),
            "inserted": self.inserted,
            "skipped": self.skipped,
            "probes": self.probes,
            "hits": self.hits,
            "misses": self.misses,
            "retained_bytes": self.retained_bytes(),
        }


@dataclass
class Relation:
    coefficients: dict
    rhs: int
    a: int
    b: int
    residual: int


@dataclass
class RelationStore:
    modulus: int
    factor_base: tuple
    rows: list = field(default_factory=list)
    verification_failures: int = 0

    def append(self, relation, p, g, h):
        columns = {index: value % self.modulus
                   for index, value in relation.coefficients.items()
                   if value % self.modulus}
        target_coefficient = (-relation.b) % self.modulus
        if target_coefficient:
            columns[len(self.factor_base)] = target_coefficient
        left = 1
        for index, coefficient in columns.items():
            base = self.factor_base[index] if index < len(self.factor_base) else h
            left = left * pow(base, coefficient, p) % p
        if left != pow(g, relation.a, p):
            self.verification_failures += 1
            return False
        self.rows.append((columns, relation.rhs % self.modulus))
        return True

    def stats(self):
        return {
            "relations": len(self.rows),
            "verification_failures": self.verification_failures,
            "retained_bytes": sum(sys.getsizeof(row[0]) for row in self.rows),
        }


def reduced_row_echelon(rows, modulus, unknowns):
    matrix = []
    rhs = []
    for coefficients, value in rows:
        row = {int(key): int(value) % modulus for key, value in coefficients.items()
               if int(key) < unknowns and int(value) % modulus}
        matrix.append(row)
        rhs.append(value % modulus)
    pivots = []
    for column in range(unknowns):
        pivot = next((i for i in range(len(pivots), len(matrix))
                      if matrix[i].get(column, 0) % modulus), None)
        if pivot is None:
            continue
        matrix[len(pivots)], matrix[pivot] = matrix[pivot], matrix[len(pivots)]
        rhs[len(pivots)], rhs[pivot] = rhs[pivot], rhs[len(pivots)]
        inverse = pow(matrix[len(pivots)][column], -1, modulus)
        matrix[len(pivots)] = {
            key: value * inverse % modulus
            for key, value in matrix[len(pivots)].items()
        }
        rhs[len(pivots)] = rhs[len(pivots)] * inverse % modulus
        for index, row in enumerate(matrix):
            if index == len(pivots):
                continue
            factor = row.get(column, 0) % modulus
            if not factor:
                continue
            merged = row.copy()
            for key, value in matrix[len(pivots)].items():
                merged[key] = (merged.get(key, 0) - factor * value) % modulus
            matrix[index] = {key: value for key, value in merged.items() if value % modulus}
            rhs[index] = (rhs[index] - factor * rhs[len(pivots)]) % modulus
        pivots.append(column)
    for row, value in zip(matrix, rhs):
        if not row and value % modulus:
            return None, None, None
    return matrix, rhs, pivots


def target_residues(rows, modulus, unknowns, target_column):
    matrix, rhs, pivots = reduced_row_echelon(rows, modulus, unknowns)
    if matrix is None:
        return []
    if target_column not in pivots:
        return list(range(modulus))
    row_index = pivots.index(target_column)
    pivot_row = matrix[row_index]
    if any(value % modulus for column, value in pivot_row.items()
           if column not in pivots):
        return list(range(modulus))
    return [rhs[row_index] % modulus]


def combine_scalar_residues(residue_lists, moduli):
    total = math.prod(moduli)
    states = [(0, 1)]
    for residues, modulus in zip(residue_lists, moduli):
        updated = []
        for residue, current_modulus in states:
            inverse = pow(current_modulus % modulus, -1, modulus)
            for value in residues:
                delta = ((value - residue) % modulus) * inverse % modulus
                updated.append((residue + current_modulus * delta,
                                current_modulus * modulus))
        states = updated
    return sorted({value % total for value, _ in states})


def solve_relations(rows, unknowns, modulus, target_column):
    factors = square_free_factorization(modulus)
    residue_lists = []
    for factor in factors:
        component_rows = [({int(k): int(v) % factor for k, v in coefficients.items()},
                           value % factor) for coefficients, value in rows]
        residues = target_residues(component_rows, factor, unknowns, target_column)
        if not residues:
            return []
        residue_lists.append(residues)
    return combine_scalar_residues(residue_lists, factors)


@dataclass
class FinderConfig:
    p: int
    smoothness_bound: int
    cache_capacity: int = 4096
    max_attempts: int = 200000
    seed: int = 20261209


class DlpDecomposer:
    def __init__(self, config):
        if not is_prime(config.p):
            raise ValueError("modulus must be prime")
        self.config = config
        self.g = primitive_root(config.p)
        self.order = config.p - 1
        square_free_factorization(self.order)
        self.factor_base = tuple(q for q in primes_up_to(config.smoothness_bound)
                                 if q != config.p)
        if not self.factor_base:
            raise ValueError("factor base is empty")
        self.cache = BoundedPairCache(self.factor_base, config.cache_capacity)
        self.store = RelationStore(self.order, self.factor_base)
        self.rng = random.Random(config.seed)
        self.attempts = 0
        self.candidates = 0
        self.direct_smooth = 0
        self.cache_closes = 0
        self.unsmooth = 0
        self.started = 0.0

    def _random_pair(self, h):
        return self.rng.randrange(self.order), self.rng.randrange(self.order)

    def _candidate(self, h, a, b):
        return pow(self.g, a, self.config.p) * pow(h, b, self.config.p) % self.config.p

    def _factor_candidate(self, value):
        residual = value
        coefficients = {}
        for index, prime in enumerate(self.factor_base):
            while residual % prime == 0:
                residual //= prime
                coefficients[index] = coefficients.get(index, 0) + 1
            if residual == 1:
                break
        return coefficients, residual

    def collect(self, h, relations_needed):
        self.started = time.perf_counter()
        while len(self.store.rows) < relations_needed and self.attempts < self.config.max_attempts:
            self.attempts += 1
            a, b = self._random_pair(h)
            value = self._candidate(h, a, b)
            self.candidates += 1
            coefficients, residual = self._factor_candidate(value)
            if residual == 1:
                self.direct_smooth += 1
            else:
                pair = self.cache.lookup(residual)
                if pair is None:
                    self.unsmooth += 1
                    continue
                first, second = pair
                coefficients[first] = coefficients.get(first, 0) + 1
                if second == first:
                    coefficients[first] += 1
                else:
                    coefficients[second] = coefficients.get(second, 0) + 1
                self.cache_closes += 1
            relation = Relation(coefficients, a, a, b, 1)
            relation.rhs = a
            self.store.append(relation, self.config.p, self.g, h)
        return {
            "attempts": self.attempts,
            "candidates": self.candidates,
            "relations": len(self.store.rows),
            "direct_smooth": self.direct_smooth,
            "cache_closes": self.cache_closes,
            "unsmooth": self.unsmooth,
            "seconds": time.perf_counter() - self.started,
            "cache": self.cache.stats(),
            "store": self.store.stats(),
        }

    def solve(self, h):
        unknowns = len(self.factor_base) + 1
        target_column = len(self.factor_base)
        candidates = []
        for d in solve_relations(self.store.rows, unknowns, self.order, target_column):
            if pow(self.g, d % self.order, self.config.p) == h:
                candidates.append(d % self.order)
        if not candidates:
            return None
        d = candidates[0]
        return {
            "scalar": d,
            "solutions_found": len(candidates),
            "verified": pow(self.g, d, self.config.p) == h,
        }

    def solve_target(self, h):
        required = len(self.factor_base) + 1
        collection = self.collect(h, required)
        result = self.solve(h)
        return {"collection": collection, "result": result}


def brute_force_dlp(p, g, h):
    value = 1
    for d in range(p - 1):
        if value == h:
            return d
        value = value * g % p
    return None


def toy_demo():
    config = FinderConfig(p=2311, smoothness_bound=13, cache_capacity=200, max_attempts=100000)
    decomposer = DlpDecomposer(config)
    rng = random.Random(97)
    secret = rng.randrange(config.p - 1)
    h = pow(decomposer.g, secret, config.p)
    report = decomposer.solve_target(h)
    report["secret"] = secret
    report["brute_force"] = brute_force_dlp(config.p, decomposer.g, h)
    return report


def self_check():
    report = toy_demo()
    result = report["result"]
    assert result is not None and result["verified"]
    assert result["scalar"] == report["secret"] == report["brute_force"]
    assert report["collection"]["store"]["verification_failures"] == 0
    return {"status": "passed", "secret": report["secret"], "report": report}


def main():
    if "--self-check" in sys.argv:
        import json
        print(json.dumps(self_check(), indent=2))
    else:
        import json
        print(json.dumps(toy_demo(), indent=2))


if __name__ == "__main__":
    main()
