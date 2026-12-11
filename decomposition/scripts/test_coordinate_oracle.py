"""Optional exactness checks for the coordinate engine and its exceptional cases."""

from itertools import product
import random
import unittest
from unittest.mock import patch

try:
    import z3
except ImportError:
    z3 = None

from relation_oracle import Curve, verify_certificate
from toy_experiment import add, curve_points, mul

if z3 is not None:
    from coordinate_oracle import (AffineBase, CoordinateOracle, FieldCircuit,
                                   PROFILES, random_bases, solve_coordinates)


@unittest.skipIf(z3 is None, "optional z3-solver dependency is not installed")
class CoordinateTests(unittest.TestCase):
    def test_hash_inverse_enumeration_matches_all_curve_points(self):
        curve = Curve(7, 0, 3, 13, (1, 2))
        points = [None] + curve_points(curve.p, curve.a, curve.b)
        for multiplier, offset, threshold in product((1, 3, 16), (0, 7, 16), (0, 1, 5, 17)):
            base = AffineBase(17, multiplier, offset, threshold)
            self.assertEqual(set(base.enumerate(curve)), {p for p in points if base.contains(curve, p)})

    def test_modular_gadgets_without_overflow(self):
        rng = random.Random(73)
        for p in (7, 13, 509, 2039, 8191):
            cases = (list(product(range(p), repeat=2)) if p < 20 else
                     list(product((0, 1, p-2, p-1), repeat=2))
                     + [(rng.randrange(p), rng.randrange(p)) for _ in range(10)])
            for encoding in ("quotient", "remainder", "fold"):
                solver = z3.SolverFor("QF_BV")
                solver.set(timeout=5000)
                field = FieldCircuit(p, solver, encoding)
                x, y = field.variable("x"), field.variable("y")
                result = field.mul(x, y)
                summed, difference = field.add(x, y), field.sub(x, y)
                for a, b in cases:
                    solver.push()
                    solver.add(x == a, y == b)
                    self.assertEqual(solver.check(), z3.sat, (p, encoding, a, b))
                    model = solver.model()
                    self.assertEqual(model.eval(result).as_long(), a*b % p)
                    self.assertEqual(model.eval(summed).as_long(), (a+b) % p)
                    self.assertEqual(model.eval(difference).as_long(), (a-b) % p)
                    solver.add(result != a*b % p)
                    self.assertEqual(solver.check(), z3.unsat, (p, encoding, a, b))
                    solver.pop()

    def test_complete_addition_including_two_torsion(self):
        # This field-level test deliberately includes points of order two;
        # the oracle itself is restricted to cofactor-one prime-order curves.
        curve = Curve(7, 1, 0, 2, (0, 0))
        points = [None] + curve_points(curve.p, curve.a, curve.b)
        for profile in PROFILES:
            encoding = PROFILES[profile]["encoding"]
            solver = z3.SolverFor("QF_BV")
            solver.set(timeout=5000)
            field = FieldCircuit(curve.p, solver, encoding)
            left, right = field.point(curve, "left"), field.point(curve, "right")
            output = (field.functional_addition(curve, left, right) if profile == "functional" else
                      field.addition(curve, left, right, "output"))
            for A, B in product(points, repeat=2):
                expected = add(A, B, curve.p, curve.a)
                solver.push()
                solver.add(field.pin(left, A), field.pin(right, B))
                self.assertEqual(solver.check(), z3.sat, (profile, A, B))
                solver.add(z3.Not(field.pin(output, expected)))
                self.assertEqual(solver.check(), z3.unsat, (profile, A, B))
                solver.pop()

    def test_all_targets_against_exhaustive_four_sums(self):
        curve = Curve(7, 0, 3, 13, (1, 2))
        rng = random.Random(73)
        while True:
            bases = random_bases(curve, 1, rng)
            expanded = [base.enumerate(curve) for base in bases]
            if all(expanded):
                break
        covered = set()
        for points in product(*expanded):
            total = None
            for point in points:
                total = add(total, point, curve.p, curve.a)
            covered.add(total)
        self.assertLess(len(covered), curve.order)
        for config in PROFILES.values():
            oracle = CoordinateOracle(curve, bases, timeout_ms=5000, **config)
            for target in [None] + curve_points(curve.p, curve.a, curve.b):
                result = oracle.decompose(target)
                self.assertEqual(result["status"], "sat" if target in covered else "unsat")

    def test_identity_cancellation_and_doubling_in_full_circuit(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        G, negative = curve.generator, (1, 9)
        for points in ((None, None, None, None), (G, negative, G, negative),
                       (G, G, None, None), (negative, negative, G, G)):
            bases = [AffineBase(29, 1, -(26 if P is None else 2*P[0]+(P[1] & 1)) % 29, 1)
                     for P in points]
            total = None
            for P in points:
                total = add(total, P, curve.p, curve.a)
            for config in PROFILES.values():
                oracle = CoordinateOracle(curve, bases, timeout_ms=5000, **config)
                self.assertEqual(oracle.decompose(total)["status"], "sat")
                self.assertEqual(oracle.decompose(add(total, G, curve.p, curve.a))["status"], "unsat")

    def test_empty_base_and_unknown_are_distinct(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = list(random_bases(curve, 1, random.Random(73)))
        empty = AffineBase(29, 1, 0, 0)
        oracle = CoordinateOracle(curve, [empty]+bases[1:], timeout_ms=5000)
        self.assertEqual(oracle.decompose(curve.generator)["status"], "unsat")
        oracle = CoordinateOracle(curve, bases, timeout_ms=5000)
        points = [base.enumerate(curve)[0] for base in bases]
        target = None
        for P in points:
            target = add(target, P, curve.p, curve.a)
        original_assertions = len(oracle.solver.assertions())
        oracle.solver.set(rlimit=1)
        result = oracle.decompose(target)
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["points"])
        self.assertTrue(result["reason"])
        self.assertEqual(len(oracle.solver.assertions()), original_assertions)
        oracle.solver.set(rlimit=0)
        self.assertEqual(oracle.decompose(target)["status"], "sat")

    def test_public_input_recovery_and_incomplete_budget(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for secret in (0, 1, 7, 18):
            target = mul(secret, curve.generator, curve.p, curve.a)
            result = solve_coordinates(curve, target, expected_size=1, timeout_ms=5000)
            self.assertEqual(result["status"], "recovered")
            self.assertEqual(result["certificate"]["scalar"], secret)
            self.assertTrue(verify_certificate(curve, target, result["certificate"]))
        result = solve_coordinates(curve, curve.generator, expected_size=1, timeout_ms=5000, max_attempts=1)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["reason"], "attempt_limit")
        self.assertIsNone(result["certificate"])

    def test_reject_nontrivial_cofactor_and_invalid_hash(self):
        curve = Curve(7, 1, 0, 2, (0, 0))
        with self.assertRaisesRegex(ValueError, "cofactor-one"):
            CoordinateOracle(curve, [AffineBase(17, 1, 0, 1)]*4)
        with self.assertRaises(ValueError):
            AffineBase(17, 0, 0, 1).validate(curve)

    def test_engine_never_enumerates_the_factor_bases(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [AffineBase(29, 1, -2 % 29, 1)]*4  # enc((1,4))=2
        target = mul(4, curve.generator, curve.p, curve.a)
        with patch.object(AffineBase, "enumerate", side_effect=AssertionError("hidden enumeration")):
            oracle = CoordinateOracle(curve, bases, timeout_ms=5000, **PROFILES["functional"])
            self.assertEqual(oracle.decompose(target)["status"], "sat")


if __name__ == "__main__":
    unittest.main()
