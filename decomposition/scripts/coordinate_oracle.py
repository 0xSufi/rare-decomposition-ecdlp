#!/usr/bin/env python3
"""Experimental succinct, target-conditioned coordinate constraint oracle.

The oracle compiles full elliptic-curve addition constraints over bit vectors
and delegates witness search to Z3. A small circuit is NOT a search-time bound.
No factor-base or pair-sum table enters the circuit. UNSAT and UNKNOWN are
distinct; a timeout must never be reported as a proof of absence.

Optional dependency: z3-solver (tested with 4.16.0). Standard-library baselines
in relation_oracle.py do not depend on this module.
"""

from dataclasses import dataclass
from math import isqrt
import time

import z3

if __package__:
    from .relation_oracle import Arithmetic, DependencyCollector, square_root, s3, verify_certificate
    from .toy_experiment import isprime
else:
    from relation_oracle import Arithmetic, DependencyCollector, square_root, s3, verify_certificate
    from toy_experiment import isprime


@dataclass(frozen=True)
class AffineBase:
    """H(P)=(multiplier*enc(P)+offset) mod modulus < threshold.

    enc(x,y)=2*x+(y mod 2); enc(O)=2*p. The hash modulus is prime
    and larger than 2*p, and the multiplier is nonzero. The inverse
    enumerates only `threshold` encodings; it never scans the whole group.
    """

    modulus: int
    multiplier: int
    offset: int
    threshold: int

    def validate(self, curve):
        if not isprime(self.modulus) or self.modulus <= 2*curve.p:
            raise ValueError("hash modulus must be prime and greater than 2p")
        if not 1 <= self.multiplier < self.modulus:
            raise ValueError("nonzero canonical hash multiplier required")
        if not 0 <= self.offset < self.modulus or not 0 <= self.threshold <= self.modulus:
            raise ValueError("hash offset or threshold out of range")

    def contains(self, curve, point):
        if not curve.contains(point):
            return False
        encoded = 2*curve.p if point is None else 2*point[0] + (point[1] & 1)
        return (self.multiplier*encoded + self.offset) % self.modulus < self.threshold

    def enumerate(self, curve):
        """Reference/wrapper enumeration, deliberately separate from the oracle."""
        self.validate(curve)
        inverse = pow(self.multiplier, -1, self.modulus)
        points = []
        for h in range(self.threshold):
            encoded = inverse*(h-self.offset) % self.modulus
            if encoded == 2*curve.p:
                points.append(None)
            elif encoded < 2*curve.p:
                x, parity = divmod(encoded, 2)
                y = square_root(x**3 + curve.a*x + curve.b, curve.p)
                if y is not None:
                    if y & 1 != parity:
                        y = -y % curve.p
                    if y & 1 == parity:
                        points.append((x, y))
        return tuple(points)


def random_bases(curve, expected_size, rng, arity=4):
    if not 0 < expected_size <= curve.order:
        raise ValueError("expected base size must be in (0,r]")
    modulus = 2*curve.p + 1
    while not isprime(modulus):
        modulus += 2
    threshold = min(modulus, (expected_size*modulus + curve.order - 1)//curve.order)
    return tuple(AffineBase(modulus, rng.randrange(1, modulus), rng.randrange(modulus), threshold)
                 for _ in range(arity))


@dataclass(frozen=True)
class EncodedPoint:
    x: object
    y: object
    infinity: object


class FieldCircuit:
    """Exact finite-field arithmetic without overflow in modular products.

    remainder: a*b is widened to 2w bits before unsigned remainder by p.
    quotient: introduce canonical c,q<p and enforce a*b=q*p+c in 2w bits.
    fold: use p=2^w-c with 3c<=2^w, then fold high bits until below 2p.
    Both sides in the quotient encoding are <p^2<=2^(2w), so equality does
    not accidentally hold only modulo 2^(2w). Addition/subtraction use w+1.
    """

    def __init__(self, p, solver, encoding="quotient"):
        if encoding not in ("quotient", "remainder", "fold"):
            raise ValueError("unknown field encoding")
        self.p, self.width, self.solver, self.encoding = p, p.bit_length(), solver, encoding
        if encoding == "fold" and 3*((1 << self.width)-p) > (1 << self.width):
            raise ValueError("fold encoding needs p sufficiently close to a power of two")
        self.sequence, self.products = 0, 0

    def constant(self, value):
        return z3.BitVecVal(value % self.p, self.width)

    def variable(self, prefix):
        self.sequence += 1
        value = z3.BitVec(f"{prefix}_{self.sequence}", self.width)
        self.solver.add(z3.ULT(value, self.p))
        return value

    def add(self, left, right):
        total = z3.ZeroExt(1, left) + z3.ZeroExt(1, right)
        reduced = z3.If(z3.UGE(total, self.p), total-self.p, total)
        return z3.Extract(self.width-1, 0, reduced)

    def sub(self, left, right):
        total = z3.ZeroExt(1, left) + self.p - z3.ZeroExt(1, right)
        reduced = z3.If(z3.UGE(total, self.p), total-self.p, total)
        return z3.Extract(self.width-1, 0, reduced)

    def mul(self, left, right):
        for constant, other in ((left, right), (right, left)):
            if z3.is_bv_value(constant):
                if constant.as_long() == 0:
                    return self.constant(0)
                if constant.as_long() == 1:
                    return other
        self.products += 1
        product = z3.ZeroExt(self.width, left)*z3.ZeroExt(self.width, right)
        if self.encoding == "fold":
            constant = (1 << self.width)-self.p
            bound = (self.p-1)**2
            while bound >= 2*self.p:
                low = z3.Extract(self.width-1, 0, product)
                high = z3.Extract(product.size()-1, self.width, product)
                bound = (1 << self.width)-1 + constant*(bound >> self.width)
                size = max(self.width, bound.bit_length())
                product = (z3.ZeroExt(size-low.size(), low)
                           + constant*z3.ZeroExt(size-high.size(), high))
            reduced = z3.If(z3.UGE(product, self.p), product-self.p, product)
            return z3.Extract(self.width-1, 0, reduced)
        if self.encoding == "remainder":
            return z3.Extract(self.width-1, 0, z3.URem(product, self.p))
        result, quotient = self.variable("residue"), self.variable("quotient")
        self.solver.add(product == z3.ZeroExt(self.width, quotient)*self.p
                        + z3.ZeroExt(self.width, result))
        return result

    def power(self, value, exponent):
        result = self.constant(1)
        while exponent:
            if exponent & 1:
                result = self.mul(result, value)
            exponent >>= 1
            if exponent:
                value = self.mul(value, value)
        return result

    def point(self, curve, prefix, on_curve=True):
        point = EncodedPoint(self.variable(prefix+"_x"), self.variable(prefix+"_y"),
                             z3.Bool(prefix+"_infinity"))
        self.solver.add(z3.Implies(point.infinity, z3.And(point.x == 0, point.y == 0)))
        if on_curve:
            rhs = self.add(self.add(self.mul(self.mul(point.x, point.x), point.x),
                                    self.mul(self.constant(curve.a), point.x)),
                           self.constant(curve.b))
            self.solver.add(z3.Implies(z3.Not(point.infinity), self.mul(point.y, point.y) == rhs))
        return point

    @staticmethod
    def equal(left, right):
        return z3.And(left.x == right.x, left.y == right.y, left.infinity == right.infinity)

    def pin(self, point, value):
        return (z3.And(point.infinity, point.x == 0, point.y == 0) if value is None else
                z3.And(z3.Not(point.infinity), point.x == value[0], point.y == value[1]))

    def addition(self, curve, left, right, prefix, inversion="witness"):
        # Validity of the result follows from valid inputs and the complete
        # group law; no redundant curve equation is needed for intermediate sums.
        output = self.point(curve, prefix, on_curve=False)
        same_x = left.x == right.x
        cancellation = z3.And(same_x, self.add(left.y, right.y) == 0)
        square_x = self.mul(left.x, left.x)
        double_rhs = self.add(self.add(square_x, self.add(square_x, square_x)), self.constant(curve.a))
        if inversion == "power":
            numerator = z3.If(same_x, double_rhs, self.sub(right.y, left.y))
            denominator = z3.If(same_x, self.add(left.y, left.y), self.sub(right.x, left.x))
            slope = self.mul(numerator, self.power(denominator, curve.p-2))
            slope_constraint = z3.BoolVal(True)
        elif inversion == "witness":
            slope = self.variable(prefix+"_slope")
            normal_slope = self.mul(slope, self.sub(right.x, left.x)) == self.sub(right.y, left.y)
            double_slope = self.mul(slope, self.add(left.y, left.y)) == double_rhs
            slope_constraint = z3.If(same_x, double_slope, normal_slope)
        else:
            raise ValueError("unknown inversion mode")
        finite_sum = z3.And(
            z3.Not(output.infinity),
            slope_constraint,
            output.x == self.sub(self.sub(self.mul(slope, slope), left.x), right.x),
            output.y == self.sub(self.mul(slope, self.sub(left.x, output.x)), left.y))
        self.solver.add(z3.If(left.infinity, self.equal(output, right),
                             z3.If(right.infinity, self.equal(output, left),
                                   z3.If(cancellation, output.infinity, finite_sum))))
        return output

    def functional_addition(self, curve, left, right):
        """Straight-line addition circuit with no guessed slope/output bits."""
        same_x = left.x == right.x
        cancellation = z3.And(same_x, self.add(left.y, right.y) == 0)
        square = self.mul(left.x, left.x)
        numerator = z3.If(same_x, self.add(self.add(square, self.add(square, square)),
                                          self.constant(curve.a)), self.sub(right.y, left.y))
        denominator = z3.If(same_x, self.add(left.y, left.y), self.sub(right.x, left.x))
        slope = self.mul(numerator, self.power(denominator, curve.p-2))
        x = self.sub(self.sub(self.mul(slope, slope), left.x), right.x)
        y = self.sub(self.mul(slope, self.sub(left.x, x)), left.y)
        return EncodedPoint(
            z3.If(left.infinity, right.x, z3.If(right.infinity, left.x,
                                               z3.If(cancellation, self.constant(0), x))),
            z3.If(left.infinity, right.y, z3.If(right.infinity, left.y,
                                               z3.If(cancellation, self.constant(0), y))),
            z3.If(left.infinity, right.infinity, z3.If(right.infinity, left.infinity, cancellation)))

    def hash_encoding(self, curve, base, position):
        width = base.modulus.bit_length()
        hwidth = max(1, (base.threshold-1).bit_length())
        h = z3.BitVec(f"hash_output_{position}", hwidth)
        if base.threshold < 1 << hwidth:
            self.solver.add(z3.ULT(h, base.threshold))
        inverse = pow(base.multiplier, -1, base.modulus)
        offset = -inverse*base.offset % base.modulus
        encoded_wide = z3.URem(z3.ZeroExt(2*width-hwidth, h)*inverse + offset, base.modulus)
        encoded = z3.Extract(width-1, 0, encoded_wide)
        self.solver.add(z3.ULE(encoded, 2*curve.p))
        return encoded

    def sqrt(self, value):
        if self.p % 4 == 3:
            return self.power(value, (self.p+1)//4)
        if self.p % 8 == 5:
            root = self.power(value, (self.p+3)//8)
            return z3.If(self.mul(root, root) == value, root,
                         self.mul(root, self.constant(pow(2, (self.p-1)//4, self.p))))
        raise ValueError("deterministic lift currently requires p mod 4 = 3 or p mod 8 = 5")

    def functional_input(self, curve, base, position):
        encoded = self.hash_encoding(curve, base, position)
        infinity = encoded == 2*curve.p
        x = z3.If(infinity, self.constant(0), z3.Extract(self.width-1, 0, z3.LShR(encoded, 1)))
        rhs = self.add(self.add(self.mul(self.mul(x, x), x), self.mul(self.constant(curve.a), x)),
                       self.constant(curve.b))
        root = self.sqrt(rhs)
        y = z3.If(infinity, self.constant(0),
                  z3.If(z3.Extract(0, 0, root) == z3.Extract(0, 0, encoded),
                        root, self.sub(self.constant(0), root)))
        self.solver.add(z3.Implies(z3.Not(infinity),
                                   z3.And(self.mul(root, root) == rhs,
                                          z3.Extract(0, 0, y) == z3.Extract(0, 0, encoded))))
        return EncodedPoint(x, y, infinity)

    def membership(self, curve, point, base, position, lift="witness"):
        # A small hash-output interval is the only bounded candidate domain.
        # Inverting the affine hash avoids embedding a list of base points.
        encoded = self.hash_encoding(curve, base, position)
        self.solver.add(point.infinity == (encoded == 2*curve.p),
                        z3.Implies(z3.Not(point.infinity),
                                   z3.And(point.x == z3.Extract(self.width-1, 0, z3.LShR(encoded, 1)),
                                          z3.Extract(0, 0, point.y) == z3.Extract(0, 0, encoded))))
        if lift == "deterministic":
            rhs = self.add(self.add(self.mul(self.mul(point.x, point.x), point.x),
                                    self.mul(self.constant(curve.a), point.x)),
                           self.constant(curve.b))
            root = self.sqrt(rhs)
            chosen = z3.If(z3.Extract(0, 0, root) == z3.Extract(0, 0, encoded),
                           root, self.sub(self.constant(0), root))
            self.solver.add(z3.Implies(z3.Not(point.infinity),
                                       z3.And(self.mul(root, root) == rhs, point.y == chosen)))


def formula_size(assertions):
    seen, stack = set(), list(assertions)
    while stack:
        node = stack.pop()
        if node.get_id() not in seen:
            seen.add(node.get_id())
            stack.extend(node.children())
    return len(seen)


class CoordinateOracle:
    def __init__(self, curve, bases, encoding="quotient", timeout_ms=1000, random_seed=0,
                 lift="witness", inversion="witness", functional=False):
        start = time.perf_counter()
        if timeout_ms < 1:
            raise ValueError("timeout_ms must be positive")
        curve.validate()
        # We model E(F_p), not a hidden subgroup. A known prime-order generator
        # plus Hasse's interval proves E(F_p) has order r when r is its only
        # possible positive multiple in that interval.
        radius = isqrt(4*curve.p)
        if ((curve.p+1-radius+curve.order-1)//curve.order != 1
                or (curve.p+1+radius)//curve.order != 1):
            raise ValueError("coordinate oracle requires a certified cofactor-one curve")
        if len(bases) != 4:
            raise ValueError("four succinct bases required")
        for base in bases:
            base.validate(curve)
        if lift not in ("witness", "deterministic"):
            raise ValueError("unknown point-lifting mode")
        self.curve, self.bases, self.timeout_ms = curve, tuple(bases), timeout_ms
        self.random_seed, self.solver_generation = random_seed, 0
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=timeout_ms, random_seed=random_seed)
        self.field = FieldCircuit(curve.p, self.solver, encoding)
        if functional:
            if lift != "deterministic" or inversion != "power":
                raise ValueError("functional circuit requires deterministic lifting and power inverses")
            self.points = [self.field.functional_input(curve, base, i) for i, base in enumerate(bases)]
            left = self.field.functional_addition(curve, self.points[0], self.points[1])
            right = self.field.functional_addition(curve, self.points[2], self.points[3])
            self.output = self.field.functional_addition(curve, left, right)
        else:
            self.points = [self.field.point(curve, f"input_{i}", on_curve=(lift == "witness")) for i in range(4)]
            for i, (point, base) in enumerate(zip(self.points, bases)):
                self.field.membership(curve, point, base, i, lift)
            left = self.field.addition(curve, self.points[0], self.points[1], "left_sum", inversion)
            right = self.field.addition(curve, self.points[2], self.points[3], "right_sum", inversion)
            self.output = self.field.addition(curve, left, right, "total_sum", inversion)
        self.ast_nodes = formula_size(self.solver.assertions())
        self.base_assertions = tuple(self.solver.assertions())
        self.build_seconds = time.perf_counter()-start

    def decompose(self, target, timeout_ms=None):
        if not self.curve.contains(target):
            raise ValueError("target is off curve")
        start = time.perf_counter()
        status, result = None, None
        if timeout_ms is not None:
            self.solver.set(timeout=timeout_ms)
        else:
            self.solver.set(timeout=self.timeout_ms)
        self.solver.push()
        try:
            self.solver.add(self.field.pin(self.output, target))
            status = self.solver.check()
            result = {"status": str(status), "points": None, "reason": "", "s3_checks": 0,
                      "solver_generation": self.solver_generation, "reset_after_unknown": False}
            if status == z3.sat:
                model = self.solver.model()
                points = tuple(None if z3.is_true(model.eval(point.infinity, model_completion=True)) else
                               (model.eval(point.x, model_completion=True).as_long(),
                                model.eval(point.y, model_completion=True).as_long()) for point in self.points)
                arithmetic = Arithmetic(self.curve)
                for point, base in zip(points, self.bases):
                    if not base.contains(self.curve, point):
                        raise AssertionError("SMT witness failed membership verification")
                left, right = arithmetic.add(points[0], points[1]), arithmetic.add(points[2], points[3])
                if arithmetic.add(left, right) != target:
                    raise AssertionError("SMT witness failed group-sum verification")
                for A, B, C in ((points[0], points[1], left), (points[2], points[3], right), (left, right, target)):
                    if A is not None and B is not None and C is not None:
                        if s3(self.curve, A[0], B[0], C[0]) != 0:
                            raise AssertionError("lifted witness failed S3 verification")
                        result["s3_checks"] += 1
                result["points"] = points
            elif status == z3.unknown:
                result["reason"] = self.solver.reason_unknown()
            result["statistics"] = {key: value for key, value in self.solver.statistics()}
            result["seconds"] = time.perf_counter()-start
            return result
        finally:
            self.solver.pop()
            if status == z3.unknown:
                # Resource exhaustion in Z3 4.16.0's incremental QF_BV pipeline
                # can leave a subsequent model violating a retained assertion
                # (the regression test exercises this). Retain the immutable
                # formula, discard only the completed solver state, and charge
                # its replacement to this query. Do not retry or declare UNSAT.
                self.solver = z3.SolverFor("QF_BV")
                self.solver.set(timeout=self.timeout_ms, random_seed=self.random_seed)
                self.solver.add(*self.base_assertions)
                self.field.solver = self.solver
                self.solver_generation += 1
                result["reset_after_unknown"] = True
            if result is not None:
                result["seconds"] = time.perf_counter()-start


PROFILES = {
    "quotient": {"encoding": "quotient"},
    "remainder": {"encoding": "remainder"},
    "fold": {"encoding": "fold"},
    "functional": {"encoding": "fold", "lift": "deterministic", "inversion": "power", "functional": True},
}


def solve_coordinates(curve, target, expected_size=3, seed=73, profile="functional",
                      timeout_ms=1000, max_attempts=100, max_unknowns=3, max_seeds=32):
    """Attempt a public-input solve; budget exhaustion returns 'incomplete'.

    Only the outer relation collector enumerates bases, to assign columns and
    reject empty seeds. The constraint engine receives just the affine hashes.
    All setup, enumeration, failed attempts and certificate checks are timed.
    No asymptotic or fixed-budget recovery guarantee is made.
    """
    import random

    start = time.perf_counter()
    if timeout_ms < 1 or max_attempts < 1 or max_unknowns < 1 or max_seeds < 1:
        raise ValueError("all budgets must be positive")
    arithmetic = Arithmetic(curve)
    curve.validate(arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
        raise ValueError("invalid public target")
    rng = random.Random(seed)
    report = {"status": "incomplete", "reason": "empty_base_seed_limit", "certificate": None,
              "profile": profile, "timeout_ms": timeout_ms, "queries": [],
              "information_rank_gain": 0,
              "seed_attempts": 0, "hash_encodings_enumerated": 0,
              "unsat_queries": 0, "unknown_queries": 0, "relations": 0, "rank": 0}
    for _ in range(max_seeds):
        bases = random_bases(curve, expected_size, rng)
        expanded = tuple(base.enumerate(curve) for base in bases)
        report["seed_attempts"] += 1
        report["hash_encodings_enumerated"] += sum(base.threshold for base in bases)
        if all(expanded):
            break
    else:
        report["seconds"] = time.perf_counter()-start
        return report
    from dataclasses import asdict
    report["hashes"] = [asdict(base) for base in bases]
    report["base_sizes"] = list(map(len, expanded))
    columns, positions = [], []
    for base in expanded:
        positions.append({point: len(columns)+i for i, point in enumerate(base)})
        columns.extend(base)
    oracle = CoordinateOracle(curve, bases, timeout_ms=timeout_ms, random_seed=seed % (1 << 31),
                              **PROFILES[profile])
    report.update(ast_nodes=oracle.ast_nodes, field_products=oracle.field.products,
                  build_seconds=oracle.build_seconds, z3_version=z3.get_version_string())
    collector = DependencyCollector(curve.order, arithmetic)
    for attempt in range(max_attempts):
        u, v = rng.randrange(curve.order), rng.randrange(curve.order)
        R = arithmetic.add(arithmetic.mul(u, curve.generator), arithmetic.mul(v, target))
        query = oracle.decompose(R)
        query.update(attempt=attempt+1, target=R)
        report["queries"].append(query)
        if query["status"] == "unknown":
            report["unknown_queries"] += 1
            if report["unknown_queries"] >= max_unknowns:
                report["reason"] = "unknown_query_limit"
                break
            continue
        if query["status"] == "unsat":
            report["unsat_queries"] += 1
            continue
        row = {positions[i][point]: 1 for i, point in enumerate(query["points"])}
        dependency = collector.append(row, u, v)
        report.update(relations=len(collector.rows), rank=len(collector.pivots),
                      zero_denominators=collector.zero_denominators)
        if dependency is None:
            continue
        certificate = {"columns": columns, "U": dependency["U"], "V": dependency["V"],
                       "scalar": dependency["scalar"], "terms": []}
        for i, weight in sorted(dependency["weights"].items()):
            tag_u, tag_v = collector.tags[i]
            certificate["terms"].append({"weight": weight, "u": tag_u, "v": tag_v,
                                         "row": sorted(collector.rows[i].items())})
        verify_certificate(curve, target, certificate, arithmetic)
        report.update(status="recovered", reason="", certificate=certificate, information_rank_gain=1)
        break
    else:
        report["reason"] = "attempt_limit"
    report["seconds"] = time.perf_counter()-start
    report["wrapper_group_additions"] = arithmetic.total_group_additions()
    return report


def main():
    import argparse
    from dataclasses import asdict
    import json
    from pathlib import Path
    if __package__:
        from .relation_oracle import read_instance
    else:
        from relation_oracle import read_instance

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="public curve and target JSON")
    parser.add_argument("--expected-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--profile", choices=PROFILES, default="functional")
    parser.add_argument("--query-ms", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--max-unknowns", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_coordinates(curve, target, args.expected_size, args.seed, args.profile,
                               args.query_ms, args.max_attempts, args.max_unknowns)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    if report["status"] == "recovered":
        print(f"verified k={report['certificate']['scalar']}; {len(report['queries'])} queries; "
              f"{report['seconds']:.3f}s total")
    else:
        print(f"incomplete: {report['reason']}; {report['unknown_queries']} unresolved queries; "
              f"{report['seconds']:.3f}s total")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
