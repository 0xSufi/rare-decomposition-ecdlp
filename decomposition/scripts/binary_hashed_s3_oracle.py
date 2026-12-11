#!/usr/bin/env python3
"""S3 decomposition with sign-closed binary-hash orbit bases.

The P-256 construction combines a shared degree-7 polynomial tag over
GF(2^256), which gives 8-wise-independent four-class labels, with an
independent full-rank binary syndrome for each class. Distinct labels make the
four orbit bases disjoint without enumerating them. The Z3 implementation
checks the construction on toy curves and makes no P-256 runtime claim.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import random
import time

import z3

if __package__:
    from .coordinate_oracle import FieldCircuit, formula_size
    from .hashed_s3_oracle import _s3_constraint
    from .relation_oracle import Arithmetic, Curve, square_root
    from .s3_common import validate_curve_domain, lift_s3
    from .toy_experiment import isprime
else:
    from coordinate_oracle import FieldCircuit, formula_size
    from hashed_s3_oracle import _s3_constraint
    from relation_oracle import Arithmetic, Curve, square_root
    from s3_common import validate_curve_domain, lift_s3
    from toy_experiment import isprime


def gf2_rank(rows):
    """Rank of integer-encoded binary row vectors."""
    basis = {}
    for value in rows:
        row = value
        while row:
            pivot = row.bit_length()-1
            if pivot in basis:
                row ^= basis[pivot]
            else:
                basis[pivot] = row
                break
    return len(basis)


def _gf2_poly_degree(value):
    return value.bit_length()-1


def _gf2_poly_mod(value, modulus):
    degree = _gf2_poly_degree(modulus)
    while value.bit_length()-1 >= degree:
        value ^= modulus << (value.bit_length()-1-degree)
    return value


def _gf2_poly_mul(left, right, modulus):
    result = 0
    while right:
        if right & 1:
            result ^= left
        right >>= 1
        left <<= 1
    return _gf2_poly_mod(result, modulus)


def _gf2_poly_square(value, modulus):
    squared = 0
    while value:
        low = value & -value
        squared |= 1 << (2*(low.bit_length()-1))
        value ^= low
    return _gf2_poly_mod(squared, modulus)


def _gf2_poly_gcd(left, right):
    while right:
        degree = _gf2_poly_degree(right)
        while left and left.bit_length()-1 >= degree:
            left ^= right << (left.bit_length()-1-degree)
        left, right = right, left
    return left


@lru_cache(maxsize=128)
def is_irreducible_binary_polynomial(modulus, n):
    """Rabin irreducibility test for a monic binary polynomial of degree n."""
    if n < 2 or _gf2_poly_degree(modulus) != n or not (modulus & 1):
        return False
    prime_divisors = set()
    remainder = n
    divisor = 2
    while divisor*divisor <= remainder:
        if remainder % divisor == 0:
            prime_divisors.add(divisor)
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 1
    if remainder > 1:
        prime_divisors.add(remainder)

    x, power = 0b10, 0b10
    checkpoints = {n//q for q in prime_divisors}
    for i in range(1, n+1):
        power = _gf2_poly_square(power, modulus)
        if i in checkpoints and _gf2_poly_gcd(power ^ x, modulus) != 1:
            return False
    return power == x


def random_irreducible_binary_polynomial(n, rng, max_attempts=10000):
    """Sample an irreducible degree-n polynomial over GF(2)."""
    if n < 2:
        raise ValueError("extension degree must be at least two")
    for _ in range(max_attempts):
        candidate = (1 << n) | (rng.getrandbits(n-1) << 1) | 1
        if is_irreducible_binary_polynomial(candidate, n):
            return candidate
    raise RuntimeError("could not sample an irreducible binary polynomial")


@dataclass(frozen=True)
class BinaryPolynomialTagHash:
    """Low-bit projection of a random polynomial over GF(2^n)."""

    n: int
    modulus: int
    coefficients: tuple
    output_bits: int = 2

    @property
    def degree(self):
        return len(self.coefficients)-1

    def validate(self):
        if not is_irreducible_binary_polynomial(self.modulus, self.n):
            raise ValueError("tag modulus must be irreducible of degree n")
        if len(self.coefficients) < 1 or any(
                coefficient < 0 or coefficient >= 1 << self.n
                for coefficient in self.coefficients):
            raise ValueError("invalid tag polynomial coefficients")
        if not 1 <= self.output_bits <= self.n:
            raise ValueError("invalid tag output width")

    def tag(self, x):
        value = self.coefficients[-1]
        for coefficient in reversed(self.coefficients[:-1]):
            value = _gf2_poly_mul(value, x, self.modulus) ^ coefficient
        return value & ((1 << self.output_bits)-1)


def random_binary_polynomial_tag(n, degree, output_bits, rng):
    modulus = random_irreducible_binary_polynomial(n, rng)
    coefficients = tuple(rng.getrandbits(n) for _ in range(degree+1))
    return BinaryPolynomialTagHash(n, modulus, coefficients, output_bits)


def _affine_solution_space(rows, offset, n):
    """Return (particular, nullspace basis) for M*x=offset over GF(2)."""
    if len(rows) != offset.bit_length() and offset >> len(rows):
        raise ValueError("offset does not fit the row count")
    work = [[row, (offset >> i) & 1] for i, row in enumerate(rows)]
    rank, pivots = 0, []
    for col in range(n):
        pivot = next((i for i in range(rank, len(work))
                      if (work[i][0] >> col) & 1), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        row, rhs = work[rank]
        for i in range(len(work)):
            if i != rank and ((work[i][0] >> col) & 1):
                work[i][0] ^= row
                work[i][1] ^= rhs
        pivots.append(col)
        rank += 1
        if rank == len(work):
            break
    for row, rhs in work[rank:]:
        if row == 0 and rhs:
            return None, None
    particular = 0
    for i, col in enumerate(pivots):
        if work[i][1]:
            particular |= 1 << col
    pivot_set = set(pivots)
    nullspace = []
    for free in range(n):
        if free in pivot_set:
            continue
        vector = 1 << free
        for i, pivot in enumerate(pivots):
            if (work[i][0] >> free) & 1:
                vector |= 1 << pivot
        nullspace.append(vector)
    return particular, tuple(nullspace)


@dataclass(frozen=True)
class BinaryLinearXOrbitBase:
    """A full-row-rank affine syndrome hash on n-bit x-coordinates."""

    p: int
    n: int
    rows: tuple
    offset: int

    @property
    def k(self):
        return len(self.rows)

    @property
    def rank(self):
        return gf2_rank(self.rows)

    @property
    def expected_full_points(self):
        return None

    def validate(self, curve):
        if self.p != curve.p or not isprime(self.p):
            raise ValueError("hash domain must use the curve's prime-field x-values")
        if self.n != self.p.bit_length() or not 1 <= self.k <= self.n:
            raise ValueError("invalid binary hash dimensions")
        if any(row < 0 or row >= 1 << self.n for row in self.rows):
            raise ValueError("binary hash row is outside its domain")
        if not 0 <= self.offset < 1 << self.k:
            raise ValueError("binary hash offset is outside its range")
        if self.rank != self.k:
            raise ValueError("binary hash matrix must have full row rank")

    def contains_x(self, x):
        if not 0 <= x < self.p:
            return False
        syndrome = 0
        for i, row in enumerate(self.rows):
            syndrome |= ((row & x).bit_count() & 1) << i
        return syndrome == self.offset

    def solution_space(self):
        particular, nullspace = _affine_solution_space(self.rows, self.offset, self.n)
        if particular is None:
            return ()
        return particular, nullspace

    def candidate_xs(self, max_candidates=None):
        """Enumerate the affine kernel coset; callers must charge this work."""
        particular, nullspace = self.solution_space()
        count = 1 << len(nullspace)
        if max_candidates is not None and count > max_candidates:
            raise RuntimeError(f"base enumeration needs {count} candidates, limit is {max_candidates}")
        value = particular
        previous_gray = 0
        for index in range(count):
            gray = index ^ (index >> 1)
            if index:
                changed = gray ^ previous_gray
                value ^= nullspace[changed.bit_length()-1]
            previous_gray = gray
            if value < self.p:
                yield value

    def selected_xs(self, curve, max_candidates=1 << 22):
        """Enumerate rational selected orbits (a wrapper/preprocessing task)."""
        self.validate(curve)
        result = []
        for x in self.candidate_xs(max_candidates=max_candidates):
            if square_root(x**3+curve.a*x+curve.b, curve.p) is not None:
                result.append(x)
        return tuple(result)

    def representatives(self, curve, max_candidates=1 << 22):
        representatives = []
        for x in self.selected_xs(curve, max_candidates=max_candidates):
            y = square_root(x**3+curve.a*x+curve.b, curve.p)
            if y is None or y == 0:
                raise AssertionError("odd prime-order curve has no rational 2-torsion")
            representatives.append((x, min(y, -y % curve.p)))
        return tuple(representatives)


@dataclass(frozen=True)
class PartitionedBinaryXOrbitBase:
    """One base in a disjoint polynomial-tag / binary-syndrome partition."""

    p: int
    n: int
    tag_hash: BinaryPolynomialTagHash
    partition: int
    syndrome: BinaryLinearXOrbitBase

    @property
    def k(self):
        return self.tag_hash.output_bits+self.syndrome.k

    @property
    def rank(self):
        return self.syndrome.rank

    def validate(self, curve):
        if self.p != curve.p or self.n != self.p.bit_length():
            raise ValueError("invalid partitioned hash domain")
        self.tag_hash.validate()
        self.syndrome.validate(curve)
        if self.tag_hash.n != self.n:
            raise ValueError("tag hash and orbit domain widths differ")
        if not 0 <= self.partition < 1 << self.tag_hash.output_bits:
            raise ValueError("partition label is outside the tag range")

    def contains_x(self, x):
        return (0 <= x < self.p
                and self.tag_hash.tag(x) == self.partition
                and self.syndrome.contains_x(x))

    def candidate_xs(self, max_candidates=None):
        """Enumerate the syndrome coset, then retain this tag class."""
        for x in self.syndrome.candidate_xs(max_candidates=max_candidates):
            if self.tag_hash.tag(x) == self.partition:
                yield x

    def selected_xs(self, curve, max_candidates=1 << 22):
        self.validate(curve)
        result = []
        for x in self.candidate_xs(max_candidates=max_candidates):
            if square_root(x**3+curve.a*x+curve.b, curve.p) is not None:
                result.append(x)
        return tuple(result)

    def representatives(self, curve, max_candidates=1 << 22):
        representatives = []
        for x in self.selected_xs(curve, max_candidates=max_candidates):
            y = square_root(x**3+curve.a*x+curve.b, curve.p)
            if y is None or y == 0:
                raise AssertionError("odd prime-order curve has no rational 2-torsion")
            representatives.append((x, min(y, -y % curve.p)))
        return tuple(representatives)


def _choose_k(order, expected_size, n):
    ratio = (order-1) // expected_size
    if ratio < 2:
        return min(n, 1)
    # Round log_2(ratio) to the nearest integer without floating point.
    # The resulting expected base size differs from B by at most sqrt(2).
    k = ratio.bit_length()-1
    if ratio*ratio >= 1 << (2*k+1):
        k += 1
    return min(n, k)


def random_binary_base(curve, expected_size, rng):
    if not 0 < expected_size < curve.order:
        raise ValueError("expected base size must be in (0,r)")
    n = curve.p.bit_length()
    k = _choose_k(curve.order, expected_size, n)
    while True:
        rows = tuple(rng.getrandbits(n) for _ in range(k))
        if gf2_rank(rows) == k:
            return BinaryLinearXOrbitBase(curve.p, n, rows, rng.getrandbits(k))


def random_partitioned_binary_bases(curve, expected_size, rng,
                                    arity=4, tag_bits=2):
    """Build disjoint bases using a 2m-wise-independent shared class hash.

    The tag polynomial has degree 2m-1 over GF(2^n). Its low tag_bits give
    independent class labels on every set of at most 2m distinct x-values.
    Each base selects one class and an independent residual binary syndrome.
    """
    if arity != 1 << tag_bits:
        raise ValueError("the class count must equal the number of tag labels")
    if not 0 < expected_size < curve.order:
        raise ValueError("expected base size must be in (0,r)")
    n = curve.p.bit_length()
    total_k = _choose_k(curve.order, expected_size, n)
    syndrome_k = total_k-tag_bits
    if syndrome_k < 1:
        raise ValueError("base size is too large for a nonempty syndrome")
    tag_hash = random_binary_polynomial_tag(n, 2*arity-1, tag_bits, rng)
    bases = []
    for partition in range(arity):
        while True:
            rows = tuple(rng.getrandbits(n) for _ in range(syndrome_k))
            if gf2_rank(rows) == syndrome_k:
                syndrome = BinaryLinearXOrbitBase(
                    curve.p, n, rows, rng.getrandbits(syndrome_k))
                bases.append(PartitionedBinaryXOrbitBase(
                    curve.p, n, tag_hash, partition, syndrome))
                break
    return tag_hash, tuple(bases)


def random_nonempty_partitioned_bases(curve, expected_size, rng,
                                      max_seed_attempts=10000,
                                      max_candidates=1 << 22):
    """Toy/reference wrapper that enumerates only to avoid empty test bases."""
    validate_curve_domain(curve)
    for attempt in range(1, max_seed_attempts+1):
        _, bases = random_partitioned_binary_bases(curve, expected_size, rng)
        selected = [base.selected_xs(curve, max_candidates=max_candidates)
                    for base in bases]
        if all(selected):
            # Different partition labels make cross-base collisions impossible.
            return bases, attempt
    raise RuntimeError("could not draw four nonempty partitioned bases")


def random_disjoint_binary_bases(curve, expected_size, rng,
                                 max_seed_attempts=10000,
                                 max_candidates=1 << 22):
    """Draw independent, full-rank orbit hashes with disjoint rational x-sets.

    The full-row-rank rejection probability is at most 2^(k-n+1). For the
    P-256 balance k≈205,n=256, so conditioning changes pairwise probabilities
    by only 1+O(2^-51). The x-set overlap rejection has expected cost
    1+O(B^2/r) in the rare regime.
    """
    validate_curve_domain(curve)
    for attempt in range(1, max_seed_attempts+1):
        bases = tuple(random_binary_base(curve, expected_size, rng) for _ in range(4))
        selected = [set(base.selected_xs(curve, max_candidates=max_candidates))
                    for base in bases]
        if any(not xs for xs in selected):
            continue
        if any(selected[i] & selected[j] for i in range(4) for j in range(i)):
            continue
        return bases, attempt
    raise RuntimeError("could not draw four nonempty disjoint binary-hash bases")


def _add_parity_constraints(solver, x, base):
    for row_index, mask in enumerate(base.rows):
        bits = [xbit == z3.BitVecVal(1, 1)
                for xbit in (z3.Extract(bit, bit, x)
                             for bit in range(base.n) if (mask >> bit) & 1)]
        parity = z3.BoolVal(False)
        for bit in bits:
            parity = z3.Xor(parity, bit)
        rhs = bool((base.offset >> row_index) & 1)
        solver.add(parity == rhs)


def _gf2_mul_bitvec(left, right, modulus, n):
    """Carryless polynomial multiplication modulo a degree-n GF(2) polynomial."""
    zero = z3.BitVecVal(0, n)
    reduction = z3.BitVecVal(modulus ^ (1 << n), n)
    result, term = zero, left
    for bit in range(n):
        condition = z3.Extract(bit, bit, right) == z3.BitVecVal(1, 1)
        result = result ^ z3.If(condition, term, zero)
        high = z3.Extract(n-1, n-1, term) == z3.BitVecVal(1, 1)
        term = (term << 1) ^ z3.If(high, reduction, zero)
    return result


def _add_orbit_constraints(solver, x, base):
    if isinstance(base, PartitionedBinaryXOrbitBase):
        tag = base.tag_hash
        value = z3.BitVecVal(tag.coefficients[-1], tag.n)
        for coefficient in reversed(tag.coefficients[:-1]):
            value = (_gf2_mul_bitvec(value, x, tag.modulus, tag.n)
                     ^ z3.BitVecVal(coefficient, tag.n))
        for bit in range(tag.output_bits):
            solver.add(z3.Extract(bit, bit, value)
                       == z3.BitVecVal((base.partition >> bit) & 1, 1))
        _add_parity_constraints(solver, x, base.syndrome)
    else:
        _add_parity_constraints(solver, x, base)


class BinaryHashedS3Oracle:
    """Z3 prototype for binary x-orbit hashes and the x-only S3 tree."""

    def __init__(self, curve, bases, encoding="fold", timeout_ms=1500, seed=73):
        started = time.perf_counter()
        validate_curve_domain(curve)
        if len(bases) != 4 or timeout_ms < 1:
            raise ValueError("four bases and a positive timeout are required")
        for base in bases:
            base.validate(curve)
        self.curve, self.bases = curve, tuple(bases)
        self.timeout_ms, self.seed, self.generation = timeout_ms, seed, 0
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=timeout_ms, random_seed=seed % (1 << 31))
        self.field = FieldCircuit(curve.p, self.solver, encoding)
        self.leaves = [self.field.variable(f"leaf_{i}") for i in range(4)]
        self.middle = [self.field.variable(f"middle_{i}") for i in range(2)]
        self.target_x = self.field.variable("target_x")
        for x, base in zip(self.leaves, self.bases):
            _add_orbit_constraints(self.solver, x, base)
        self.solver.add(self.leaves[0] != self.leaves[1],
                        self.leaves[2] != self.leaves[3])
        self.solver.add(
            _s3_constraint(self.field, curve, self.leaves[0], self.leaves[1], self.middle[0]),
            _s3_constraint(self.field, curve, self.leaves[2], self.leaves[3], self.middle[1]),
            _s3_constraint(self.field, curve, self.middle[0], self.middle[1], self.target_x))
        self.base_assertions = tuple(self.solver.assertions())
        self.metadata = {
            "engine": "z3-qf-bv-binary-orbit-s3",
            "ast_nodes": formula_size(self.base_assertions),
            "field_products": self.field.products,
            "hash_parities": sum(base.syndrome.k if isinstance(
                base, PartitionedBinaryXOrbitBase) else base.k for base in bases),
            "tag_hash_multiplications": sum(
                base.tag_hash.degree for base in bases
                if isinstance(base, PartitionedBinaryXOrbitBase)),
            "hash_input_bits": sum(base.k*base.n for base in bases),
            "encoding": encoding,
            "timeout_ms": timeout_ms,
            "build_seconds": time.perf_counter()-started,
            "z3_version": z3.get_version_string(),
        }

    def decompose(self, target):
        if target is None:
            raise ValueError("identity target is handled by the relation collector")
        if not self.curve.contains(target):
            raise ValueError("target is off curve")
        started = time.perf_counter()
        self.solver.push()
        status, result = None, None
        try:
            self.solver.add(self.target_x == target[0])
            status = self.solver.check()
            result = {"status": str(status), "reason": "", "points": None,
                      "solver_generation": self.generation, "reset_after_unknown": False}
            if status == z3.sat:
                model = self.solver.model()
                xs = tuple(model.eval(x, model_completion=True).as_long() for x in self.leaves)
                middle = tuple(model.eval(x, model_completion=True).as_long() for x in self.middle)
                result.update(lift_s3(self.curve, self.bases, xs, middle, target),
                              abscissae=xs, middle=middle)
            elif status == z3.unknown:
                result["reason"] = self.solver.reason_unknown()
            result["statistics"] = {key: value for key, value in self.solver.statistics()}
            return result
        finally:
            self.solver.pop()
            if status == z3.unknown:
                self.solver = z3.SolverFor("QF_BV")
                self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
                self.solver.add(*self.base_assertions)
                self.field.solver = self.solver
                self.generation += 1
                result["reset_after_unknown"] = True
            if result is not None:
                result["seconds"] = time.perf_counter()-started


def exhaustive_coverage(curve, bases):
    points = [tuple(point for rep in base.representatives(curve)
                    for point in (rep, (rep[0], -rep[1] % curve.p)))
              for base in bases]
    covered, arithmetic = set(), Arithmetic(curve)
    for tuple_points in product(*points):
        total = None
        for point in tuple_points:
            total = arithmetic.add(total, point)
        covered.add(total)
    return covered
