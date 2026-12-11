"""Solver-independent interval domains, rational lifting and relation collection."""

from dataclasses import dataclass
from itertools import product
from math import isqrt
import time

if __package__:
    from .relation_oracle import Arithmetic, DependencyCollector, square_root, s3, verify_certificate
else:
    from relation_oracle import Arithmetic, DependencyCollector, square_root, s3, verify_certificate


@dataclass(frozen=True)
class IntervalBase:
    lower: int
    upper: int

    def contains_x(self, x):
        return self.lower <= x < self.upper

    def representatives(self, curve):
        """Wrapper/reference enumeration; the constraint engine never calls it."""
        points = []
        for x in range(self.lower, self.upper):
            y = square_root(x**3+curve.a*x+curve.b, curve.p)
            if y is not None:
                points.append((x, min(y, -y % curve.p)))
        return tuple(points)


def random_intervals(curve, width, rng):
    if not 1 <= width <= curve.p//4:
        raise ValueError("need four disjoint nonempty intervals within F_p")
    blocks = rng.sample(range(curve.p//width), 4)
    return tuple(IntervalBase(i*width, (i+1)*width) for i in blocks)


def validate_curve_domain(curve, arithmetic=None):
    curve.validate(arithmetic)
    radius = isqrt(4*curve.p)
    if (curve.order <= 2 or (curve.p+1-radius+curve.order-1)//curve.order != 1
            or (curve.p+1+radius)//curve.order != 1):
        raise ValueError("the rational-lifting proof requires odd prime order and cofactor one")


def validate_domain(curve, bases):
    validate_curve_domain(curve)
    if len(bases) != 4:
        raise ValueError("four interval bases required")
    for i, base in enumerate(bases):
        if not 0 <= base.lower < base.upper <= curve.p:
            raise ValueError("invalid interval")
        for other in bases[:i]:
            if max(base.lower, other.lower) < min(base.upper, other.upper):
                raise ValueError("leaf intervals must be disjoint to exclude zero pair sums")


def symmetric_s3(curve, x, y, z):
    return ((x*y+x*z+y*z-curve.a)**2 - 4*(x+y+z)*(x*y*z+curve.b)) % curve.p


def lift_s3(curve, bases, abscissae, middle, target):
    arithmetic = Arithmetic(curve)
    representatives = []
    for x, base in zip(abscissae, bases):
        if not base.contains_x(x):
            raise AssertionError("S3 model violates a leaf interval")
        y = square_root(x**3+curve.a*x+curve.b, curve.p)
        if y is None or y == 0:
            raise AssertionError("S3 model violates the rational-lifting implication")
        representatives.append((x, min(y, -y % curve.p)))
    for a, b, c in ((abscissae[0], abscissae[1], middle[0]),
                    (abscissae[2], abscissae[3], middle[1]), (middle[0], middle[1], target[0])):
        if s3(curve, a, b, c) != 0:
            raise AssertionError("S3 model violates an original equation")
    pairs = []
    for position in (0, 2):
        candidates = {}
        for signs in product((1, -1), repeat=2):
            A, B = representatives[position:position+2]
            A = A if signs[0] == 1 else arithmetic.neg(A)
            B = B if signs[1] == 1 else arithmetic.neg(B)
            total = arithmetic.add(A, B)
            if total is not None and total[0] == middle[position//2]:
                candidates[total] = signs
        pairs.append(candidates)
    for right, signs_right in pairs[1].items():
        needed = arithmetic.add(target, arithmetic.neg(right))
        signs_left = pairs[0].get(needed)
        if signs_left is not None:
            signs = signs_left+signs_right
            points = tuple(P if s == 1 else arithmetic.neg(P) for P, s in zip(representatives, signs))
            total = None
            for point in points:
                total = arithmetic.add(total, point)
            if total != target:
                raise AssertionError("signed S3 witness fails full target verification")
            return {"representatives": tuple(representatives), "signs": signs, "points": points,
                    "lift_group_additions": arithmetic.total_group_additions(), "sqrt_calls": 4}
    raise AssertionError("S3 tree cannot be aligned to the prescribed signed target")


def collect_s3_relations(curve, target, oracle_factory, width=3, seed=73, timeout_ms=1500,
                         max_attempts=100, max_unknowns=1, max_seeds=128):
    import random
    from dataclasses import asdict
    if min(max_attempts, max_unknowns, max_seeds) < 1:
        raise ValueError("budgets must be positive")
    start = time.perf_counter()
    arithmetic = Arithmetic(curve)
    curve.validate(arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
        raise ValueError("invalid public target")
    rng = random.Random(seed)
    report = {"status": "incomplete", "reason": "empty_seed_limit", "certificate": None,
              "queries": [], "seed_attempts": 0, "base_sqrt_calls": 0, "unknown_queries": 0,
              "unsat_queries": 0, "relations": 0, "rank": 0, "information_rank_gain": 0,
              "s3_hits": 0, "identity_relations": 0, "recovery_source": None}
    for _ in range(max_seeds):
        bases = random_intervals(curve, width, rng)
        expanded = [base.representatives(curve) for base in bases]
        report["seed_attempts"] += 1
        report["base_sqrt_calls"] += sum(base.upper-base.lower for base in bases)
        if all(expanded):
            break
    else:
        report["seconds"] = time.perf_counter()-start
        return report
    columns, positions = [], []
    for base in expanded:
        positions.append({P[0]: len(columns)+i for i, P in enumerate(base)})
        columns.extend(base)
    oracle = oracle_factory(curve, bases, timeout_ms, seed)
    report.update(intervals=[asdict(b) for b in bases], base_columns=list(map(len, expanded)),
                  **oracle.metadata)
    collector = DependencyCollector(curve.order, arithmetic)
    for attempt in range(max_attempts):
        u, v = rng.randrange(curve.order), rng.randrange(curve.order)
        with arithmetic.phase("targets"):
            R = arithmetic.add(arithmetic.mul(u, curve.generator), arithmetic.mul(v, target))
        if R is None:
            # A direct group collision is informative exactly when v != 0.
            # Record it separately so it cannot be mistaken for an S3 hit.
            query = {"status": "identity_relation", "target": None, "attempt": attempt+1}
            report["queries"].append(query)
            report["identity_relations"] += 1
            dependency = collector.append({}, u, v)
        else:
            query = oracle.decompose(R)
            query.update(target=R, attempt=attempt+1)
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
            report["s3_hits"] += 1
            row = {positions[i][x]: sign for i, (x, sign) in enumerate(zip(query["abscissae"], query["signs"]))}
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
        report.update(status="recovered", reason="", certificate=certificate, information_rank_gain=1,
                      recovery_source="identity_collision" if R is None else "s3_dependency")
        break
    else:
        report["reason"] = "attempt_limit"
    report.update(seconds=time.perf_counter()-start, wrapper_group_additions=arithmetic.total_group_additions(),
                  counts=dict(arithmetic.counts))
    return report
