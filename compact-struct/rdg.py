#!/usr/bin/env python3
"""Bounded reusable residual graph for succinct four-summand Semaev search.

The oracle receives affine x-orbit descriptors, not enumerated factor bases.
Quotient lanes and caches are lazy. A lane exclusion is never global absence,
and every cached or solver-produced witness is checked with the group law.
"""

from collections import Counter, defaultdict, OrderedDict
from dataclasses import asdict
from itertools import product
import hashlib
import json
import time

import z3

from coordinate_oracle import FieldCircuit, formula_size
from hashed_s3_oracle import _s3_constraint
from relation_oracle import Arithmetic, s3, square_root
from s3_common import lift_s3, validate_curve_domain
from signed_pair_search import quadratic_coefficients
from toy_experiment import add


class ByteLRU:
    """An LRU whose charged size includes both serialized keys and values."""

    def __init__(self, capacity_bytes, on_remove=None):
        if capacity_bytes < 1:
            raise ValueError("cache capacity must be positive")
        self.capacity_bytes = capacity_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.invalidations = 0
        self.put_skipped = 0
        self.on_remove = on_remove

    @staticmethod
    def size_of(value):
        return len(repr(value).encode("utf-8"))

    def get(self, key):
        if key not in self.entries:
            self.misses += 1
            return None
        self.hits += 1
        value, _ = self.entries[key]
        self.entries.move_to_end(key)
        return value

    def _remove(self, key, evicted=False):
        value, size = self.entries.pop(key)
        self.bytes -= size
        if self.on_remove:
            self.on_remove(key)
        if evicted:
            self.evictions += 1
        return size

    def put(self, key, value):
        size = self.size_of(key) + self.size_of(value)
        if size > self.capacity_bytes:
            self.put_skipped += 1
            return False
        if key in self.entries:
            self._remove(key)
        while self.entries and self.bytes + size > self.capacity_bytes:
            oldest = next(iter(self.entries))
            self._remove(oldest, evicted=True)
        self.entries[key] = (value, size)
        self.bytes += size
        return True

    def clear(self):
        for key in list(self.entries):
            self._remove(key)
        self.invalidations += len(self.entries)
        self.bytes = 0

    def metadata(self):
        return {
            "capacity_bytes": self.capacity_bytes,
            "bytes": self.bytes,
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "invalidations": self.invalidations,
            "put_skipped": getattr(self, "put_skipped", 0),
        }


def quadratic_roots(curve, y, z):
    """Roots of S3(X,y,z), without scanning the field."""
    constant, linear, quadratic = quadratic_coefficients(curve, y, z)
    p = curve.p
    if quadratic == 0:
        if linear == 0:
            return ()
        return (-constant * pow(linear, -1, p) % p,)
    discriminant = (linear * linear - 4 * quadratic * constant) % p
    root = square_root(discriminant, p)
    if root is None:
        return ()
    denominator = pow(2 * quadratic, -1, p)
    first = (-linear + root) * denominator % p
    second = (-linear - root) * denominator % p
    return (first,) if first == second else (first, second)


def lane_value(value, bits, lane_end, width):
    if lane_end not in ("lsb", "msb"):
        raise ValueError("lane_end must be lsb or msb")
    if bits == 0:
        return 0
    if lane_end == "lsb":
        return value & ((1 << bits) - 1)
    return value >> (width - bits)


def lane_constraint(variable, bits, lane_end, expected, width):
    if bits == 0:
        return z3.BoolVal(True)
    if lane_end == "lsb":
        return z3.Extract(bits - 1, 0, variable) == expected
    return z3.Extract(width - 1, width - bits, variable) == expected


class PairS3Generator:
    """Lazy enumeration of one anchored two-summand Semaev system."""

    def __init__(self, curve, bases, encoding="fold", timeout_ms=1500, seed=73,
                 symmetry_breaking=False):
        self.curve = curve
        self.bases = tuple(bases)
        self.encoding = encoding
        self.timeout_ms = timeout_ms
        self.seed = seed
        self.symmetry_breaking = symmetry_breaking
        self.generation = 0
        self._build_solver()
        self.metadata = {
            "ast_nodes": formula_size(self.base_assertions),
            "field_products": self.field.products,
        }

    def _build_solver(self):
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
        self.field = FieldCircuit(self.curve.p, self.solver, self.encoding)
        self.leaves = [self.field.variable("pair_leaf_0"),
                       self.field.variable("pair_leaf_1")]
        self.middle = self.field.variable("pair_middle")
        for x, base in zip(self.leaves, self.bases):
            hashed = self.field.add(
                self.field.mul(self.field.constant(base.multiplier), x),
                self.field.constant(base.offset))
            self.solver.add(z3.ULT(hashed, base.threshold))
        self.solver.add(self.leaves[0] != self.leaves[1])
        if self.symmetry_breaking and self.bases[0] == self.bases[1]:
            self.solver.add(z3.ULT(self.leaves[0], self.leaves[1]))
        self.solver.add(_s3_constraint(self.field, self.curve,
                                       self.leaves[0], self.leaves[1], self.middle))
        self.base_assertions = tuple(self.solver.assertions())

    def _reset(self):
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
        self.solver.add(*self.base_assertions)
        self.field.solver = self.solver
        self.generation += 1

    def _lift_pair(self, xs, middle):
        representatives = []
        for x, base in zip(xs, self.bases):
            if not base.contains_x(x):
                raise ValueError("pair model violates leaf membership")
            y = square_root(x**3 + self.curve.a*x + self.curve.b, self.curve.p)
            if y is None or y == 0:
                raise ValueError("pair model has no rational leaf lift")
            representatives.append((x, min(y, -y % self.curve.p)))
        for signs in product((1, -1), repeat=2):
            points = tuple(point if sign == 1 else (point[0], -point[1] % self.curve.p)
                           for point, sign in zip(representatives, signs))
            total = add(points[0], points[1], self.curve.p, self.curve.a)
            if total is not None and total[0] == middle:
                return {"abscissae": tuple(xs), "middle": middle,
                        "representatives": tuple(representatives), "points": points,
                        "signs": signs, "sum": total}
        raise ValueError("pair model cannot be aligned to its middle root")

    def models(self, max_models, quotient_bits=0, lane=0, lane_end="lsb"):
        width = self.curve.p.bit_length()
        if max_models < 1:
            raise ValueError("pair model budget must be positive")
        if not 0 <= lane < (1 << quotient_bits):
            raise ValueError("invalid pair lane")
        status = None
        produced = 0
        self.solver.push()
        try:
            if quotient_bits:
                self.solver.add(lane_constraint(self.middle, quotient_bits,
                                                lane_end, lane, width))
            while produced < max_models:
                status = self.solver.check()
                if status == z3.unsat:
                    yield {"status": "exhausted", "models": produced}
                    return
                if status == z3.unknown:
                    yield {"status": "unknown", "reason": self.solver.reason_unknown(),
                           "models": produced}
                    return
                model = self.solver.model()
                xs = tuple(model.eval(x, model_completion=True).as_long() for x in self.leaves)
                middle = model.eval(self.middle, model_completion=True).as_long()
                produced += 1
                self.solver.add(z3.Or(self.leaves[0] != xs[0],
                                      self.leaves[1] != xs[1], self.middle != middle))
                try:
                    witness = self._lift_pair(xs, middle)
                except ValueError:
                    yield {"status": "nonrational", "models": produced}
                    continue
                yield {"status": "sat", "witness": witness, "models": produced}
            yield {"status": "budget", "models": produced}
        finally:
            self.solver.pop()
            if status == z3.unknown:
                self._reset()


class BoundedResidualDecompositionGraph:
    """Reusable S3 DAG with lazy quotient lanes and bounded verified caches."""

    def __init__(self, curve, bases, encoding="fold", timeout_ms=1500, seed=73,
                 residual_cache_bytes=65536, middle_cache_bytes=65536,
                 max_generation_queries=64, pair_setup=False, use_assumptions=False,
                 symmetry_breaking=False):
        started = time.perf_counter()
        validate_curve_domain(curve)
        if len(bases) != 4 or timeout_ms < 1 or max_generation_queries < 1:
            raise ValueError("four bases and positive timeout/generation limits are required")
        for base in bases:
            base.validate(curve)
        self.curve = curve
        self.bases = tuple(bases)
        self.encoding = encoding
        self.timeout_ms = timeout_ms
        self.seed = seed
        self.max_generation_queries = max_generation_queries
        self.generation = 0
        self.generation_queries = 0
        self.use_assumptions = use_assumptions
        self.symmetry_breaking = symmetry_breaking
        self.queries = 0
        self.counts = Counter()
        description = {
            "curve": asdict(curve),
            "bases": [asdict(base) for base in bases],
            "encoding": encoding,
        }
        self.structure_bytes = len(json.dumps(description, sort_keys=True).encode())
        self.structure_hash = hashlib.sha256(
            json.dumps(description, sort_keys=True).encode()).hexdigest()
        self.middle_side_keys = {0: set(), 1: set()}
        self.residuals = ByteLRU(residual_cache_bytes)
        self.middle_witnesses = ByteLRU(middle_cache_bytes, self._drop_middle_key)
        self._build_solver()
        self.pair_sets_complete = False
        self.pair_generators = None
        self.warm_reports = []
        if pair_setup:
            self.pair_generators = (
                PairS3Generator(curve, bases[:2], encoding, timeout_ms, seed,
                                symmetry_breaking),
                PairS3Generator(curve, bases[2:], encoding, timeout_ms, seed + 1,
                                symmetry_breaking),
            )
        self.metadata = {
            "engine": "bounded-residual-decomposition-graph",
            "structure_hash": self.structure_hash,
            "structure_bytes": self.structure_bytes,
            "ast_nodes": formula_size(self.base_assertions),
            "field_products": self.field.products,
            "encoding": encoding,
            "timeout_ms": timeout_ms,
            "max_generation_queries": max_generation_queries,
            "pair_setup": pair_setup,
            "use_assumptions": use_assumptions,
            "symmetry_breaking": symmetry_breaking,
            "pair_ast_nodes": ([generator.metadata["ast_nodes"]
                                for generator in self.pair_generators]
                               if self.pair_generators else []),
            "build_seconds": time.perf_counter() - started,
            "z3_version": z3.get_version_string(),
        }

    def _build_solver(self):
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
        self.field = FieldCircuit(self.curve.p, self.solver, self.encoding)
        self.leaves = [self.field.variable(f"leaf_{i}") for i in range(4)]
        self.middle = [self.field.variable(f"middle_{i}") for i in range(2)]
        self.target_x = self.field.variable("target_x")
        for x, base in zip(self.leaves, self.bases):
            hashed = self.field.add(
                self.field.mul(self.field.constant(base.multiplier), x),
                self.field.constant(base.offset))
            self.solver.add(z3.ULT(hashed, base.threshold))
        self.solver.add(self.leaves[0] != self.leaves[1],
                        self.leaves[2] != self.leaves[3])
        if self.symmetry_breaking:
            for first, second in ((0, 1), (2, 3)):
                if self.bases[first] == self.bases[second]:
                    self.solver.add(z3.ULT(self.leaves[first], self.leaves[second]))
        self.solver.add(
            _s3_constraint(self.field, self.curve,
                           self.leaves[0], self.leaves[1], self.middle[0]),
            _s3_constraint(self.field, self.curve,
                           self.leaves[2], self.leaves[3], self.middle[1]),
            _s3_constraint(self.field, self.curve,
                           self.middle[0], self.middle[1], self.target_x))
        self.base_assertions = tuple(self.solver.assertions())

    def _reset(self):
        self.solver = z3.SolverFor("QF_BV")
        self.solver.set(timeout=self.timeout_ms, random_seed=self.seed % (1 << 31))
        self.solver.add(*self.base_assertions)
        self.field.solver = self.solver
        self.generation += 1
        self.generation_queries = 0
        self.counts["solver_resets"] += 1

    @property
    def _coordinate_width(self):
        return self.curve.p.bit_length()

    def _lane_value(self, value, bits, lane_end):
        return lane_value(value, bits, lane_end, self._coordinate_width)

    def _lane_contains(self, middle, lane, quotient_bits, lane_end="lsb"):
        return all(self._lane_value(value, quotient_bits, lane_end) == expected
                   for value, expected in zip(middle, lane))

    def _residual_key(self, target, lane, quotient_bits, lane_end="lsb"):
        return (self.structure_hash, target, quotient_bits, lane_end, lane)

    def _verify(self, target, witness):
        xs = tuple(witness["abscissae"])
        middle = tuple(witness["middle"])
        points = tuple(witness["points"])
        if len(xs) != 4 or len(middle) != 2 or len(points) != 4:
            raise ValueError("malformed residual witness")
        if any(not base.contains_x(x) for base, x in zip(self.bases, xs)):
            raise ValueError("cached witness violates leaf membership")
        if any(point is None or not self.curve.contains(point) for point in points):
            raise ValueError("cached witness contains an invalid point")
        if any(point[0] != x for point, x in zip(points, xs)):
            raise ValueError("cached witness coordinates disagree")
        for left, right, parent in ((xs[0], xs[1], middle[0]),
                                    (xs[2], xs[3], middle[1]),
                                    (middle[0], middle[1], target[0])):
            if s3(self.curve, left, right, parent) != 0:
                raise ValueError("cached witness violates an S3 equation")
        total = None
        for point in points:
            total = add(total, point, self.curve.p, self.curve.a)
        if total != target:
            raise ValueError("cached witness fails full target verification")
        return True

    def _drop_middle_key(self, key):
        if key[0] != self.structure_hash:
            return
        self.middle_side_keys[key[1]].discard(key[2])

    def _cache_pair(self, side, witness):
        xs = witness["abscissae"]
        pair = witness["points"]
        opposite = (pair[1][0], -pair[1][1] % self.curve.p)
        pair_sums = ((add(pair[0], pair[1], self.curve.p, self.curve.a), False),
                     (add(pair[0], opposite, self.curve.p, self.curve.a), True))
        for pair_sum, negate_second in pair_sums:
            if pair_sum is None:
                continue
            if s3(self.curve, *xs, pair_sum[0]) != 0:
                raise ValueError("pair sum does not match a Semaev middle root")
            points = (pair[0], opposite) if negate_second else tuple(pair)
            signs = list(witness["signs"])
            if negate_second:
                signs[1] *= -1
            value = {
                "abscissae": tuple(xs),
                "representatives": tuple(witness["representatives"]),
                "points": points,
                "signs": tuple(signs),
                "sum": pair_sum,
            }
            key = (self.structure_hash, side, pair_sum[0])
            if self.middle_witnesses.put(key, value):
                self.middle_side_keys[side].add(pair_sum[0])

    def _cache_middle(self, witness):
        for side in range(2):
            pair_witness = {
                "abscissae": tuple(witness["abscissae"][2 * side:2 * side + 2]),
                "representatives": tuple(witness["representatives"][2 * side:2 * side + 2]),
                "points": tuple(witness["points"][2 * side:2 * side + 2]),
                "signs": tuple(witness["signs"][2 * side:2 * side + 2]),
            }
            self._cache_pair(side, pair_witness)

    def warm_pairs(self, max_models_per_side=16):
        if self.pair_generators is None:
            raise RuntimeError("pair generators were not constructed")
        started = time.perf_counter()
        complete = True
        models = 0
        nonrational = 0
        statuses = []
        for side, generator in enumerate(self.pair_generators):
            side_complete = False
            for event in generator.models(max_models_per_side):
                statuses.append(event["status"])
                if event["status"] == "sat":
                    self._cache_pair(side, event["witness"])
                    models += 1
                elif event["status"] == "nonrational":
                    nonrational += 1
                elif event["status"] == "exhausted":
                    side_complete = True
                else:
                    complete = False
            complete = complete and side_complete
        signature = (self.middle_witnesses.evictions,
                     self.middle_witnesses.invalidations,
                     getattr(self.middle_witnesses, "put_skipped", 0))
        self.pair_sets_complete = complete
        self.pair_complete_signature = signature
        report = {"complete": complete, "models": models, "nonrational": nonrational,
                  "statuses": statuses, "seconds": time.perf_counter() - started,
                  "middle_cache": self.middle_witnesses.metadata()}
        self.warm_reports.append(report)
        return report

    def _pair_sets_decisive(self):
        signature = (self.middle_witnesses.evictions,
                     self.middle_witnesses.invalidations,
                     getattr(self.middle_witnesses, "put_skipped", 0))
        return (self.pair_sets_complete and
                signature == getattr(self, "pair_complete_signature", None))

    def _middle_lookup(self, target, lane, quotient_bits, lane_end="lsb"):
        left_candidates = [x for x in self.middle_side_keys[0]
                           if self._lane_contains((x, 0), (lane[0], 0),
                                                  quotient_bits, lane_end)]
        right_candidates = [x for x in self.middle_side_keys[1]
                            if self._lane_contains((0, x), (0, lane[1]),
                                                   quotient_bits, lane_end)]
        if len(left_candidates) <= len(right_candidates):
            primary = [(0, x) for x in left_candidates]
        else:
            primary = [(1, x) for x in right_candidates]
        for primary_side, primary_x in primary:
            for secondary_x in quadratic_roots(self.curve, primary_x, target[0]):
                left_x = primary_x if primary_side == 0 else secondary_x
                right_x = secondary_x if primary_side == 0 else primary_x
                if not self._lane_contains((left_x, right_x), lane,
                                            quotient_bits, lane_end):
                    continue
                left = self.middle_witnesses.get((self.structure_hash, 0, left_x))
                right = self.middle_witnesses.get((self.structure_hash, 1, right_x))
                if left is None or right is None:
                    continue
                for left_multiplier in (1, -1):
                    for right_multiplier in (1, -1):
                        left_sum = left["sum"] if left_multiplier == 1 else (
                            None if left["sum"] is None else
                            (left["sum"][0], -left["sum"][1] % self.curve.p))
                        right_sum = right["sum"] if right_multiplier == 1 else (
                            None if right["sum"] is None else
                            (right["sum"][0], -right["sum"][1] % self.curve.p))
                        if add(left_sum, right_sum, self.curve.p, self.curve.a) != target:
                            continue
                        points = []
                        signs = []
                        for record, multiplier in ((left, left_multiplier),
                                                   (right, right_multiplier)):
                            for point, sign in zip(record["points"], record["signs"]):
                                points.append(point if multiplier == 1 else
                                              (point[0], -point[1] % self.curve.p))
                                signs.append(sign * multiplier)
                        witness = {
                            "abscissae": left["abscissae"] + right["abscissae"],
                            "middle": (left_x, right_x),
                            "representatives": (left["representatives"] +
                                                right["representatives"]),
                            "points": tuple(points),
                            "signs": tuple(signs),
                        }
                        self._verify(target, witness)
                        return witness
        return None

    def decompose(self, target, quotient_bits=0, lane=(0, 0), lane_end="lsb"):
        if target is None:
            raise ValueError("identity targets belong in the relation collector")
        if not self.curve.contains(target):
            raise ValueError("target is off curve")
        if lane_end not in ("lsb", "msb"):
            raise ValueError("lane_end must be lsb or msb")
        if not 0 <= quotient_bits < self.curve.p.bit_length():
            raise ValueError("invalid quotient width")
        if len(lane) != 2 or any(not 0 <= value < (1 << quotient_bits) for value in lane):
            raise ValueError("lane does not match quotient width")
        lane = tuple(lane)
        started = time.perf_counter()
        self.queries += 1
        self.counts["queries"] += 1
        reset_seconds = 0.0
        result = {
            "status": "unknown",
            "reason": "",
            "points": None,
            "target": target,
            "quotient_bits": quotient_bits,
            "lane_end": lane_end,
            "lane": lane,
            "query_index": self.queries,
            "solver_generation": self.generation,
            "source": "solver",
            "reset_before_check": False,
            "reset_after_unknown": False,
            "reset_seconds": 0.0,
        }

        key = self._residual_key(target, lane, quotient_bits, lane_end)
        cached = self.residuals.get(key)
        if cached is not None:
            result.update(cached, source="residual_cache")
            if cached["status"] == "sat":
                witness = cached["witness"]
                self._verify(target, witness)
                result.update(points=witness["points"], abscissae=witness["abscissae"],
                              middle=witness["middle"], signs=witness["signs"])
            result["seconds"] = time.perf_counter() - started
            return result

        witness = self._middle_lookup(target, lane, quotient_bits, lane_end)
        if witness is not None:
            result.update(status="sat", witness=witness, points=witness["points"],
                          abscissae=witness["abscissae"], middle=witness["middle"],
                          signs=witness["signs"], source="middle_cache")
            value = {"status": "sat", "witness": witness}
            self.residuals.put(key, value)
            result["seconds"] = time.perf_counter() - started
            return result

        if quotient_bits == 0 and self._pair_sets_decisive():
            result.update(status="unsat", source="complete_pair_sets")
            self.residuals.put(key, {"status": "unsat", "reason": ""})
            result["seconds"] = time.perf_counter() - started
            return result

        if self.generation_queries >= self.max_generation_queries:
            reset_started = time.perf_counter()
            self._reset()
            reset_seconds += time.perf_counter() - reset_started
            result["reset_before_check"] = True
            key = self._residual_key(target, lane, quotient_bits, lane_end)

        status = None
        assumptions = [self.target_x == target[0]]
        if quotient_bits:
            assumptions.extend(
                lane_constraint(variable, quotient_bits, lane_end, expected,
                                self._coordinate_width)
                for variable, expected in zip(self.middle, lane))
        try:
            if not self.use_assumptions:
                self.solver.push()
                self.solver.add(*assumptions)
            self.generation_queries += 1
            self.counts["solver_checks"] += 1
            status = (self.solver.check(*assumptions) if self.use_assumptions
                      else self.solver.check())
            result["statistics"] = {name: value for name, value in self.solver.statistics()}
            if status == z3.sat:
                model = self.solver.model()
                xs = tuple(model.eval(x, model_completion=True).as_long() for x in self.leaves)
                middle = tuple(model.eval(x, model_completion=True).as_long()
                               for x in self.middle)
                lifted = lift_s3(self.curve, self.bases, xs, middle, target)
                witness = dict(lifted, abscissae=xs, middle=middle)
                self._verify(target, witness)
                self._cache_middle(witness)
                result.update(status="sat", witness=witness, points=witness["points"],
                              abscissae=xs, middle=middle, signs=witness["signs"])
                self.residuals.put(key, {"status": "sat", "witness": witness})
            elif status == z3.unsat:
                exclusion = "unsat" if quotient_bits == 0 else "not_in_lane"
                result.update(status=exclusion, reason="lane_exclusion" if quotient_bits else "")
                self.residuals.put(key, {"status": exclusion,
                                         "reason": result["reason"]})
            else:
                result["reason"] = self.solver.reason_unknown()
        finally:
            if not self.use_assumptions:
                self.solver.pop()
            if status == z3.unknown:
                reset_started = time.perf_counter()
                self._reset()
                reset_seconds += time.perf_counter() - reset_started
                result["reset_after_unknown"] = True
            result["reset_seconds"] = reset_seconds
            result["solver_generation"] = self.generation
            result["seconds"] = time.perf_counter() - started
        return result

    def state_metadata(self):
        return {
            "generation": self.generation,
            "generation_queries": self.generation_queries,
            "residual_cache": self.residuals.metadata(),
            "middle_cache": self.middle_witnesses.metadata(),
            "pair_sets_complete": self.pair_sets_complete,
            "warm_reports": self.warm_reports,
            "counts": dict(self.counts),
        }
