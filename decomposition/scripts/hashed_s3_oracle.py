#!/usr/bin/env python3
"""Target-conditioned S3 oracle with hashed, sign-closed x-orbit bases.

Each base is selected by a seeded affine hash h(x)=a*x+b (mod p) on
negation-orbits {A,-A}; when an x-coordinate is selected, both signs are
available.  This keeps the x-only S3 tree while making base membership a
single finite-field multiply-add and threshold test.  The hashes are
pairwise independent across distinct x-coordinates; opposite points share
one orbit and are handled by the orbit-aware coverage bound in paper.tex.

The Z3 backend here is a correctness/engineering prototype, not a P-256
runtime claim. UNKNOWN is never reported as absence.
"""

from dataclasses import asdict, dataclass
from itertools import product
import random
import time

import z3

if __package__:
    from .coordinate_oracle import FieldCircuit, formula_size
    from .relation_oracle import (Arithmetic, DependencyCollector, Curve,
                                  square_root, verify_certificate)
    from .s3_common import validate_curve_domain, lift_s3
    from .toy_experiment import isprime
else:
    from coordinate_oracle import FieldCircuit, formula_size
    from relation_oracle import (Arithmetic, DependencyCollector, Curve,
                                 square_root, verify_certificate)
    from s3_common import validate_curve_domain, lift_s3
    from toy_experiment import isprime


@dataclass(frozen=True)
class AffineXOrbitBase:
    """Select x-orbits with (multiplier*x+offset) mod p < threshold."""

    p: int
    multiplier: int
    offset: int
    threshold: int

    def validate(self, curve):
        if self.p != curve.p or not isprime(self.p):
            raise ValueError("hash field must be the curve's prime field")
        if not 1 <= self.multiplier < self.p:
            raise ValueError("hash multiplier must be nonzero modulo p")
        if not 0 <= self.offset < self.p or not 1 <= self.threshold <= self.p:
            raise ValueError("invalid affine x-hash offset or threshold")

    def contains_x(self, x):
        return 0 <= x < self.p and (self.multiplier*x+self.offset) % self.p < self.threshold

    def selected_xs(self, curve):
        """Enumerate selected rational x-values for charged wrapper setup."""
        self.validate(curve)
        inverse = pow(self.multiplier, -1, self.p)
        result = []
        for digest in range(self.threshold):
            x = inverse*(digest-self.offset) % self.p
            if square_root(x**3+curve.a*x+curve.b, self.p) is not None:
                result.append(x)
        return tuple(result)

    def representatives(self, curve):
        """One canonical representative per selected {A,-A} orbit."""
        representatives = []
        for x in self.selected_xs(curve):
            y = square_root(x**3+curve.a*x+curve.b, curve.p)
            if y is None or y == 0:
                raise AssertionError("odd prime-order curve has no rational 2-torsion")
            representatives.append((x, min(y, -y % curve.p)))
        return tuple(representatives)


def random_disjoint_bases(curve, expected_size, rng, max_seed_attempts=10000):
    """Draw four independent hashes and reject empty/overlapping x-bases.

    ``expected_size`` is the expected number of full points, so the threshold
    is approximately expected_size*p/(r-1).  In the rare regime, independently
    sampled bases overlap with probability O(B^2/r), hence this rejection has
    constant success probability asymptotically.
    """
    validate_curve_domain(curve)
    if not 0 < expected_size < curve.order:
        raise ValueError("expected base size must be in (0,r)")
    threshold = min(curve.p, (expected_size*curve.p + curve.order-2)//(curve.order-1))
    if threshold < 1:
        raise ValueError("hash threshold rounded to zero")
    for attempt in range(1, max_seed_attempts+1):
        bases = tuple(AffineXOrbitBase(curve.p, rng.randrange(1, curve.p),
                                      rng.randrange(curve.p), threshold)
                      for _ in range(4))
        selected = [set(base.selected_xs(curve)) for base in bases]
        if any(not xs for xs in selected):
            continue
        if any(selected[i] & selected[j] for i in range(4) for j in range(i)):
            continue
        return bases, attempt
    raise RuntimeError("could not draw four nonempty disjoint x-orbit bases")


def _s3_constraint(field, curve, x, y, z):
    """Symmetric S3 formula using five field products."""
    xy = field.mul(x, y)
    pair = field.sub(field.add(xy, field.mul(z, field.add(x, y))),
                     field.constant(curve.a))
    cubic = field.add(field.mul(xy, z), field.constant(curve.b))
    right = field.mul(field.add(field.add(x, y), z), cubic)
    twice = field.add(right, right)
    return field.mul(pair, pair) == field.add(twice, twice)


class HashedS3Oracle:
    """Exact x-only membership plus three anchored S3 equations.

    The oracle receives only four hash descriptions and the target. It does
    not receive enumerated base tables, target tags, or the unknown logarithm.
    """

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
            hashed = self.field.add(
                self.field.mul(self.field.constant(base.multiplier), x),
                self.field.constant(base.offset))
            self.solver.add(z3.ULT(hashed, base.threshold))
        # Disjoint x-orbit bases rule out identity child sums, for which the
        # affine S3 tree would need an explicit point at infinity.
        self.solver.add(self.leaves[0] != self.leaves[1],
                        self.leaves[2] != self.leaves[3])
        self.solver.add(
            _s3_constraint(self.field, curve, self.leaves[0], self.leaves[1], self.middle[0]),
            _s3_constraint(self.field, curve, self.leaves[2], self.leaves[3], self.middle[1]),
            _s3_constraint(self.field, curve, self.middle[0], self.middle[1], self.target_x))
        self.base_assertions = tuple(self.solver.assertions())
        self.metadata = {
            "engine": "z3-qf-bv-xorbit-s3",
            "ast_nodes": formula_size(self.base_assertions),
            "field_products": self.field.products,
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
        status = None
        result = None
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
    """Reference coverage from enumerated points; never used by the oracle."""
    points = [tuple(point for rep in base.representatives(curve)
                    for point in (rep, (rep[0], -rep[1] % curve.p)))
              for base in bases]
    covered = set()
    arithmetic = Arithmetic(curve)
    for tuple_points in product(*points):
        total = None
        for point in tuple_points:
            total = arithmetic.add(total, point)
        covered.add(total)
    return covered


def solve_hashed_s3(curve, target, expected_size=2, seed=73, encoding="fold",
                    timeout_ms=1500, max_attempts=1000, max_unknowns=1,
                    max_seed_attempts=10000):
    """Run the relation collector with the hashed x-orbit oracle on toy curves.

    The wrapper enumerates each base once to assign relation columns; the
    target-conditioned oracle gets only the affine-hash seeds. This function
    is an end-to-end validation path, not a practical P-256 attack.
    """
    if min(timeout_ms, max_attempts, max_unknowns, max_seed_attempts) < 1:
        raise ValueError("all budgets must be positive")
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    curve.validate(arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
        raise ValueError("invalid public target")
    rng = random.Random(seed)
    bases, seed_attempts = random_disjoint_bases(
        curve, expected_size, rng, max_seed_attempts)
    expanded = [base.representatives(curve) for base in bases]
    columns, positions = [], []
    for representatives in expanded:
        positions.append({point[0]: len(columns)+i
                          for i, point in enumerate(representatives)})
        columns.extend(representatives)
    oracle = HashedS3Oracle(curve, bases, encoding, timeout_ms, seed)
    collector = DependencyCollector(curve.order, arithmetic)
    report = {"status": "incomplete", "reason": "attempt_limit", "certificate": None,
              "seed_attempts": seed_attempts,
              "bases": [asdict(base) for base in bases],
              "base_sizes": [2*len(items) for items in expanded],
              "relations": 0, "rank": 0, "s3_hits": 0,
              "identity_relations": 0, "unknown_queries": 0, "queries": [],
              **oracle.metadata}
    for attempt in range(1, max_attempts+1):
        u, v = rng.randrange(curve.order), rng.randrange(curve.order)
        with arithmetic.phase("targets"):
            shifted = arithmetic.add(arithmetic.mul(u, curve.generator),
                                     arithmetic.mul(v, target))
        if shifted is None:
            query = {"status": "identity_relation", "target": None,
                     "attempt": attempt, "seconds": 0.0}
            report["identity_relations"] += 1
            dependency = collector.append({}, u, v)
        else:
            query = oracle.decompose(shifted)
            query.update(target=shifted, attempt=attempt)
            if query["status"] == "unknown":
                report["unknown_queries"] += 1
                report["queries"].append(query)
                if report["unknown_queries"] >= max_unknowns:
                    report["reason"] = "unknown_query_limit"
                    break
                continue
            if query["status"] == "sat":
                row = {positions[i][x]: sign for i, (x, sign) in
                       enumerate(zip(query["abscissae"], query["signs"]))}
                report["s3_hits"] += 1
                dependency = collector.append(row, u, v)
            else:
                dependency = None
        report["queries"].append(query)
        report.update(relations=len(collector.rows), rank=len(collector.pivots),
                      zero_denominators=collector.zero_denominators)
        if dependency is None:
            continue
        certificate = {"columns": columns, "U": dependency["U"],
                       "V": dependency["V"], "scalar": dependency["scalar"],
                       "terms": []}
        for index, weight in sorted(dependency["weights"].items()):
            tag_u, tag_v = collector.tags[index]
            certificate["terms"].append({
                "weight": weight, "u": tag_u, "v": tag_v,
                "row": sorted(collector.rows[index].items())})
        verify_certificate(curve, target, certificate, arithmetic)
        report.update(status="recovered", reason="", certificate=certificate,
                      information_rank_gain=1,
                      recovery_source="identity_collision" if shifted is None else "s3_dependency")
        break
    report.update(seconds=time.perf_counter()-started,
                  wrapper_group_additions=arithmetic.total_group_additions(),
                  counts=dict(arithmetic.counts))
    return report


def main():
    import argparse
    import json
    from pathlib import Path
    if __package__:
        from .relation_oracle import read_instance
    else:
        from relation_oracle import read_instance

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--encoding", choices=("fold", "quotient", "remainder"), default="fold")
    parser.add_argument("--query-ms", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    curve, target = read_instance(json.loads(args.instance.read_text()))
    rng = random.Random(args.seed)
    bases, seed_attempts = random_disjoint_bases(curve, args.size, rng)
    oracle = HashedS3Oracle(curve, bases, args.encoding, args.query_ms, args.seed)
    result = oracle.decompose(target)
    report = {"curve": asdict(curve), "target": target,
              "bases": [asdict(base) for base in bases],
              "seed_attempts": seed_attempts, "base_sizes": [len(b.representatives(curve))*2 for b in bases],
              **oracle.metadata, "query": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(f"{result['status']}: {result.get('seconds', 0):.3f}s; "
          f"{oracle.metadata['field_products']} field products")
    return 0 if result["status"] == "sat" else 2 if result["status"] == "unknown" else 1


if __name__ == "__main__":
    raise SystemExit(main())
