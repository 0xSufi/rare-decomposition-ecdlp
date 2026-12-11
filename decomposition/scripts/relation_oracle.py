#!/usr/bin/env python3
"""Exact target-conditioned decomposition and checkable ECDLP relations.

These are measured baselines, not the succinct subpolynomial oracle assumed
in paper.tex. The solver takes public points only. The secret belongs solely
to a caller that generates a test instance.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import product
from math import isqrt
import random

if __package__:
    from .toy_experiment import add, isprime, mul
else:
    from toy_experiment import add, isprime, mul


@dataclass(frozen=True)
class Curve:
    p: int
    a: int
    b: int
    order: int
    generator: tuple

    def contains(self, point):
        if point is None:
            return True
        x, y = point
        return (0 <= x < self.p and 0 <= y < self.p
                and (y*y - x*x*x - self.a*x - self.b) % self.p == 0)

    def validate(self, arithmetic=None):
        if not isprime(self.p) or not isprime(self.order) or self.p <= 3:
            raise ValueError("this reference implementation requires primes p > 3 and r")
        if (4*self.a**3 + 27*self.b**2) % self.p == 0:
            raise ValueError("singular curve")
        if self.generator is None or not self.contains(self.generator):
            raise ValueError("invalid generator")
        result = (arithmetic.mul(self.order, self.generator) if arithmetic else
                  mul(self.order, self.generator, self.p, self.a))
        if result is not None:
            raise ValueError("generator does not have the claimed prime order")


class Arithmetic:
    """Count group-law calls by stage, including identities and doublings.

    Field operations in elimination and hash probes have separate counters;
    adding them to group additions would not be a consistent work unit.
    """

    def __init__(self, curve):
        self.curve = curve
        self.counts = Counter()
        self.stage = "setup"

    @contextmanager
    def phase(self, name):
        previous = self.stage
        self.stage = name
        try:
            yield
        finally:
            self.stage = previous

    def tick(self, operation, count=1):
        self.counts[f"{self.stage}_{operation}"] += count

    def add(self, left, right):
        self.tick("group_additions")
        return add(left, right, self.curve.p, self.curve.a)

    def neg(self, point):
        return None if point is None else (point[0], -point[1] % self.curve.p)

    def mul(self, scalar, point):
        if scalar < 0:
            return self.mul(-scalar, self.neg(point))
        result = None
        while scalar:
            if scalar & 1:
                result = self.add(result, point)
            scalar >>= 1
            if scalar:
                point = self.add(point, point)
        return result

    def total_group_additions(self):
        return sum(v for k, v in self.counts.items() if k.endswith("_group_additions"))


def square_root(value, p):
    """Tonelli--Shanks; None means nonresidue, zero remains a valid root."""
    value %= p
    if value == 0:
        return 0
    if pow(value, (p - 1)//2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(value, (p + 1)//4, p)
    odd, power = p - 1, 0
    while odd % 2 == 0:
        odd //= 2
        power += 1
    nonresidue = 2
    while pow(nonresidue, (p - 1)//2, p) != p - 1:
        nonresidue += 1
    c = pow(nonresidue, odd, p)
    root = pow(value, (odd + 1)//2, p)
    t = pow(value, odd, p)
    while t != 1:
        exponent, current = 1, t*t % p
        while current != 1:
            current = current*current % p
            exponent += 1
        factor = pow(c, 1 << (power - exponent - 1), p)
        root = root*factor % p
        c = factor*factor % p
        t = t*c % p
        power = exponent
    return root


def sample_bases(arithmetic, size, rng, arity=4):
    """Sample points by coordinates, without a table of their logarithms.

    Benchmark curves have cofactor one; subgroup checks also make this usable
    for the stated prime subgroup on other small curves. Sampling excludes O.
    """
    curve = arithmetic.curve
    if not 1 <= size < curve.order:
        raise ValueError("factor-base size must be between 1 and r - 1")
    bases = []
    with arithmetic.phase("factor_base"):
        for _ in range(arity):
            points, seen = [], set()
            while len(points) < size:
                x = rng.randrange(curve.p)
                arithmetic.tick("sqrt_calls")
                y = square_root(x**3 + curve.a*x + curve.b, curve.p)
                if y is None:
                    continue
                # Reject one of the two encodings for y=0 to keep uniformity.
                sign = rng.randrange(2)
                if y == 0 and sign:
                    continue
                point = (x, -y % curve.p if sign else y)
                if point in seen or arithmetic.mul(curve.order, point) is not None:
                    continue
                seen.add(point)
                points.append(point)
            bases.append(tuple(points))
    return tuple(bases)


def s3(curve, x, y, z):
    """Third Semaev polynomial on y^2 = x^3 + a*x + b."""
    a, b, p = curve.a, curve.b, curve.p
    return ((x-y)**2*z*z - 2*((x+y)*(x*y+a)+2*b)*z
            + (x*y-a)**2 - 4*b*(x+y)) % p


class FourSumOracle:
    """Find A0+A1+A2+A3=R, or exhaustively establish absence.

    mitm: O(B^2) preprocessing, storage and worst-case query work.
    table: O(B^4) preprocessing, O(min(B^4,r)) storage, O(1) hash query.
    brute: O(B^4) worst-case query work, no sum table.
    All modes return the lexicographically first tuple of factor-base indices.
    Full points preserve signs and handle infinite partial sums correctly.
    """

    def __init__(self, arithmetic, bases, mode="mitm"):
        if mode not in ("mitm", "table", "brute"):
            raise ValueError("unknown oracle mode")
        if len(bases) != 4 or any(not base for base in bases):
            raise ValueError("four nonempty factor bases required")
        self.arithmetic, self.bases, self.mode = arithmetic, bases, mode
        self.left, self.right, self.table = [], {}, {}
        self.peak_point_records = sum(map(len, bases))
        with arithmetic.phase("preprocessing"):
            for base in bases:
                for point in base:
                    if not arithmetic.curve.contains(point):
                        raise ValueError("factor-base point is off curve")
                    if arithmetic.mul(arithmetic.curve.order, point) is not None:
                        raise ValueError("factor-base point is outside subgroup")
            if mode == "brute":
                return
            for i, j in product(range(len(bases[0])), range(len(bases[1]))):
                self.left.append((arithmetic.add(bases[0][i], bases[1][j]), (i, j)))
            right_pairs = []
            for i, j in product(range(len(bases[2])), range(len(bases[3]))):
                point = arithmetic.add(bases[2][i], bases[3][j])
                right_pairs.append((point, (i, j)))
                arithmetic.tick("hash_probes")
                self.right.setdefault(point, (i, j))
            if mode == "table":
                for left, indices in self.left:
                    for right, other in right_pairs:
                        point = arithmetic.add(left, right)
                        arithmetic.tick("hash_probes")
                        self.table.setdefault(point, indices + other)
            self.peak_point_records += (len(self.left) + len(right_pairs)
                                        + len(self.right) + len(self.table))
            if mode == "table":
                self.left.clear()
                self.right.clear()

    def decompose(self, target):
        # No tags u,v or generator/target logarithms enter this interface.
        arithmetic = self.arithmetic
        with arithmetic.phase("query"):
            arithmetic.tick("calls")
            if self.mode == "table":
                arithmetic.tick("hash_probes")
                return self.table.get(target)
            if self.mode == "mitm":
                for point, indices in self.left:
                    needed = arithmetic.add(target, arithmetic.neg(point))
                    arithmetic.tick("hash_probes")
                    other = self.right.get(needed)
                    if other is not None:
                        return indices + other
                return None
            for indices in product(*(range(len(base)) for base in self.bases)):
                subtotal = None
                for base, index in zip(self.bases, indices):
                    subtotal = arithmetic.add(subtotal, base[index])
                arithmetic.tick("tuple_checks")
                if subtotal == target:
                    return indices
            return None


class DependencyCollector:
    """Incremental modular elimination, retaining original-row provenance.

    A dependency with V=0 is recorded but never used to divide. Subsequent
    rows still get their own dependency: a previously useless kernel vector
    cannot mask a later informative one.
    """

    def __init__(self, modulus, arithmetic=None):
        self.modulus, self.arithmetic = modulus, arithmetic
        self.pivots, self.rows, self.tags = {}, [], []
        self.zero_denominators = 0

    def _subtract(self, dest, source, scale):
        for key, value in source.items():
            updated = (dest.get(key, 0) - scale*value) % self.modulus
            if updated:
                dest[key] = updated
            else:
                dest.pop(key, None)
        if self.arithmetic:
            self.arithmetic.counts["elimination_field_multiply_subtracts"] += len(source)

    def append(self, row, u, v):
        modulus = self.modulus
        row = {c: x % modulus for c, x in row.items() if x % modulus}
        combination = {len(self.rows): 1}
        self.rows.append(row.copy())
        self.tags.append((u % modulus, v % modulus))
        while row:
            column = min(row)
            if column not in self.pivots:
                inverse = pow(row[column], -1, modulus)
                if self.arithmetic:
                    self.arithmetic.counts["elimination_field_inversions"] += 1
                    self.arithmetic.counts["elimination_field_multiplies"] += len(row) + len(combination)
                row = {c: x*inverse % modulus for c, x in row.items()}
                combination = {c: x*inverse % modulus for c, x in combination.items()}
                self.pivots[column] = row, combination
                return None
            pivot, provenance = self.pivots[column]
            scale = row[column]
            self._subtract(row, pivot, scale)
            self._subtract(combination, provenance, scale)
        U = sum(coefficient*self.tags[i][0] for i, coefficient in combination.items()) % modulus
        V = sum(coefficient*self.tags[i][1] for i, coefficient in combination.items()) % modulus
        if not V:
            if U:
                raise ValueError("inconsistent relations: zero factor-base row but nonzero U*G")
            self.zero_denominators += 1
            return None
        return {"weights": combination, "U": U, "V": V,
                "scalar": -U*pow(V, -1, modulus) % modulus}


def verify_certificate(curve, target, certificate, arithmetic=None):
    """Verify original group relations, cancellation, and the final answer.

    Requires only public input and the certificate; no hidden scalar or
    benchmark fixture is consulted. Raises ValueError on an invalid proof.
    """
    arithmetic = arithmetic or Arithmetic(curve)
    if not curve.contains(target):
        raise ValueError("target is off curve")
    terms = certificate["terms"]
    if not terms:
        raise ValueError("empty certificate")
    columns = certificate["columns"]
    cancelled, U, V = Counter(), 0, 0
    with arithmetic.phase("certificate"):
        curve.validate(arithmetic)
        if arithmetic.mul(curve.order, target) is not None:
            raise ValueError("target is outside subgroup")
        for point in columns:
            if not curve.contains(point) or arithmetic.mul(curve.order, point) is not None:
                raise ValueError("invalid factor-base column")
        for term in terms:
            coefficient = term["weight"] % curve.order
            subtotal = None
            for column, entry in term["row"]:
                if not 0 <= column < len(columns):
                    raise ValueError("invalid column index")
                subtotal = arithmetic.add(subtotal, arithmetic.mul(entry % curve.order, columns[column]))
                cancelled[column] += coefficient*entry
            R = arithmetic.add(arithmetic.mul(term["u"] % curve.order, curve.generator),
                               arithmetic.mul(term["v"] % curve.order, target))
            if subtotal != R:
                raise ValueError("invalid original relation")
            U += coefficient*term["u"]
            V += coefficient*term["v"]
        U, V = U % curve.order, V % curve.order
        if any(value % curve.order for value in cancelled.values()):
            raise ValueError("factor-base columns do not cancel")
        if V == 0:
            raise ValueError("uninformative dependency: V=0")
        if (U, V) != (certificate["U"], certificate["V"]):
            raise ValueError("incorrect aggregate tags")
        scalar = -U*pow(V, -1, curve.order) % curve.order
        if scalar != certificate["scalar"] or arithmetic.mul(scalar, curve.generator) != target:
            raise ValueError("scalar does not reproduce target")
    return True


def pullback_certificate(curve, target, u, v, certificate, arithmetic=None):
    """Transport a verified relation on R=uG+vQ to the original public target Q.

    Each original tag (a,b) becomes (a+ub,vb). Thus (U,V) becomes
    (U+uV,vV); v must be nonzero to preserve scalar information.
    """
    if not 0 <= u < curve.order or not 0 < v < curve.order:
        raise ValueError('need canonical u and nonzero canonical v')
    arithmetic = arithmetic or Arithmetic(curve)
    with arithmetic.phase('certificate_pullback'):
        shifted = arithmetic.add(arithmetic.mul(u,curve.generator),arithmetic.mul(v,target))
        verify_certificate(curve,shifted,certificate,arithmetic)
        U = (certificate['U']+u*certificate['V']) % curve.order
        V = v*certificate['V'] % curve.order
        result = dict(columns=[None if point is None else tuple(point) for point in certificate['columns']],
                      U=U,V=V,scalar=-U*pow(V,-1,curve.order) % curve.order,
                      terms=[dict(weight=term['weight'],u=(term['u']+u*term['v']) % curve.order,
                                  v=v*term['v'] % curve.order,row=[list(entry) for entry in term['row']])
                             for term in certificate['terms']])
        verify_certificate(curve,target,result,arithmetic)
    return result


def solve(curve, target, size=3, seed=0, mode="mitm", max_attempts=100000):
    """Return a verified scalar certificate and stage-level group-law counts.

    A bounded run can fail with TimeoutError; a timeout is not evidence that
    no decomposition or logarithm exists. No precomputed group/log table is
    accepted by this public-input solver.
    """
    arithmetic = Arithmetic(curve)
    with arithmetic.phase("input_validation"):
        curve.validate(arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError("invalid target")
    rng = random.Random(seed)
    bases = sample_bases(arithmetic, size, rng)
    oracle = FourSumOracle(arithmetic, bases, mode)
    columns = [point for base in bases for point in base]
    collector = DependencyCollector(curve.order, arithmetic)
    for attempts in range(1, max_attempts + 1):
        u, v = rng.randrange(curve.order), rng.randrange(curve.order)
        with arithmetic.phase("targets"):
            R = arithmetic.add(arithmetic.mul(u, curve.generator), arithmetic.mul(v, target))
        witness = oracle.decompose(R)
        if witness is None:
            continue
        with arithmetic.phase("witness"):
            total = None
            row = {}
            for position, index in enumerate(witness):
                total = arithmetic.add(total, bases[position][index])
                row[position*size + index] = 1
            if total != R:
                raise ValueError("oracle returned invalid witness")
        result = collector.append(row, u, v)
        if result is None:
            continue
        certificate = {"columns": columns, "U": result["U"], "V": result["V"],
                       "scalar": result["scalar"], "terms": []}
        for i, weight in sorted(result["weights"].items()):
            tag_u, tag_v = collector.tags[i]
            certificate["terms"].append({"weight": weight, "u": tag_u, "v": tag_v,
                                         "row": sorted(collector.rows[i].items())})
        verify_certificate(curve, target, certificate, arithmetic)
        return {"certificate": certificate, "attempts": attempts,
                "relations": len(collector.rows), "rank": len(collector.pivots),
                "information_rank_gain": 1,
                "zero_denominators": collector.zero_denominators,
                "oracle_peak_point_records": oracle.peak_point_records,
                "group_additions": arithmetic.total_group_additions(),
                "counts": dict(arithmetic.counts)}
    raise TimeoutError(f"no informative dependency after {max_attempts} attempts")


def bsgs(curve, target):
    """Deterministic square-root baseline, with setup and verification counted."""
    arithmetic = Arithmetic(curve)
    with arithmetic.phase("input_validation"):
        curve.validate(arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError("invalid target")
    width = isqrt(curve.order - 1) + 1
    baby, point = {}, None
    with arithmetic.phase("preprocessing"):
        for j in range(width):
            arithmetic.tick("hash_probes")
            baby.setdefault(point, j)
            point = arithmetic.add(point, curve.generator)
    stride, point = arithmetic.neg(point), target
    with arithmetic.phase("query"):
        for i in range(width):
            arithmetic.tick("hash_probes")
            if point in baby:
                scalar = (i*width + baby[point]) % curve.order
                with arithmetic.phase("certificate"):
                    if arithmetic.mul(scalar, curve.generator) != target:
                        raise ValueError("invalid BSGS result")
                return {"scalar": scalar, "group_additions": arithmetic.total_group_additions(),
                        "counts": dict(arithmetic.counts), "oracle_peak_point_records": len(baby)}
            point = arithmetic.add(point, stride)
    raise ValueError("no logarithm in the claimed subgroup")


CURVES = (
    Curve(509, 3, 3, 541, (2, 148)),
    Curve(2039, 1, 8, 2113, (0, 637)),
    Curve(8191, 0, 7, 8011, (1, 256)),
    Curve(32749, 2, 7, 32707, (6, 5492)),
    Curve(131071, 3, 2, 131321, (0, 512)),
)


def read_instance(data):
    curve_data = dict(data["curve"])
    curve_data["generator"] = tuple(curve_data["generator"])
    curve = Curve(**curve_data)
    target = None if data["target"] is None else tuple(data["target"])
    return curve, target


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve_parser = commands.add_parser("solve", help="solve a small public-input JSON instance")
    solve_parser.add_argument("instance", type=Path)
    solve_parser.add_argument("--size", type=int, default=3)
    solve_parser.add_argument("--seed", type=int, default=0)
    solve_parser.add_argument("--mode", choices=("mitm", "table", "brute"), default="mitm")
    solve_parser.add_argument("--max-attempts", type=int, default=100000)
    solve_parser.add_argument("--output", type=Path, required=True)
    verify_parser = commands.add_parser("verify", help="independently verify a saved certificate")
    verify_parser.add_argument("certificate", type=Path)
    args = parser.parse_args()
    if args.command == "solve":
        curve, target = read_instance(json.loads(args.instance.read_text()))
        result = solve(curve, target, args.size, args.seed, args.mode, args.max_attempts)
        result.update(curve=asdict(curve), target=target)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"k={result['certificate']['scalar']}; verified; "
              f"{result['attempts']} attempts; {result['group_additions']} group additions")
    else:
        data = json.loads(args.certificate.read_text())
        curve, target = read_instance(data)
        curve.validate()
        certificate = data["certificate"]
        certificate["columns"] = [None if p is None else tuple(p) for p in certificate["columns"]]
        verify_certificate(curve, target, certificate)
        print(f"verified: k={certificate['scalar']}; U={certificate['U']}; V={certificate['V']}")


if __name__ == "__main__":
    main()
