"""Algebraic identities, lifting, completeness, signs and scalar information."""

from itertools import product
import random
import unittest
from unittest.mock import patch

try:
    import z3
except ImportError:
    z3 = None

from relation_oracle import Curve, square_root, s3, verify_certificate
from toy_experiment import add, curve_points, mul

if z3 is not None:
    from s3_oracle import IntervalBase, S3Oracle, random_intervals, solve_s3, symmetric_s3


@unittest.skipIf(z3 is None, "optional z3-solver dependency is not installed")
class S3Tests(unittest.TestCase):
    def test_symmetric_identity_discriminant_and_rational_anchor(self):
        for curve in (Curve(7, 0, 3, 13, (1, 2)), Curve(13, 0, 2, 19, (1, 4))):
            f = lambda x: (x**3+curve.a*x+curve.b) % curve.p
            rational = {x for x in range(curve.p) if square_root(f(x), curve.p) is not None}
            for x, z in product(range(curve.p), repeat=2):
                A = (x-z)**2
                B = -2*((x+z)*(x*z+curve.a)+2*curve.b)
                C = (x*z-curve.a)**2-4*curve.b*(x+z)
                self.assertEqual((B*B-4*A*C) % curve.p, 16*f(x)*f(z) % curve.p)
                for y in range(curve.p):
                    value = s3(curve, x, y, z)
                    self.assertEqual(value, symmetric_s3(curve, x, y, z))
                    if value == 0 and z in rational:
                        self.assertIn(x, rational)
                        self.assertIn(y, rational)
        # An unanchored polynomial zero can live only on the quadratic twist.
        curve = Curve(13, 0, 2, 19, (1, 4))
        self.assertEqual(s3(curve, 0, 0, 0), 0)
        self.assertIsNone(square_root(2, 13))

    def test_all_nonzero_targets_match_exhaustive_signed_sums(self):
        for curve, width in ((Curve(13, 0, 2, 19, (1, 4)), 1),
                             (Curve(31, 0, 3, 43, (1, 2)), 2)):
            rng = random.Random(73)
            while True:
                bases = random_intervals(curve, width, rng)
                expanded = [b.representatives(curve) for b in bases]
                if all(expanded):
                    break
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            covered = set()
            for points in product(*signed):
                total = None
                for P in points:
                    total = add(total, P, curve.p, curve.a)
                covered.add(total)
            for encoding in ("fold", "quotient"):
                oracle = S3Oracle(curve, bases, encoding, timeout_ms=5000)
                for target in curve_points(curve.p, curve.a, curve.b):
                    result = oracle.decompose(target)
                    self.assertEqual(result["status"], "sat" if target in covered else "unsat")
                    if result["status"] == "sat":
                        total = None
                        for point in result["points"]:
                            total = add(total, point, curve.p, curve.a)
                        self.assertEqual(total, target)

    def test_sign_of_prescribed_target_is_respected(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        oracle = S3Oracle(curve, bases, timeout_ms=5000)
        target = None
        for base in bases:
            target = add(target, base.representatives(curve)[0], curve.p, curve.a)
        first = oracle.decompose(target)
        negative = (target[0], -target[1] % curve.p)
        second = oracle.decompose(negative)
        self.assertEqual(first["status"], "sat")
        self.assertEqual(second["status"], "sat")
        self.assertNotEqual(first["points"], second["points"])

    def test_reject_incomplete_domains_and_separate_unknown(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            S3Oracle(curve, [bases[0]]*4)
        with self.assertRaisesRegex(ValueError, "cofactor"):
            S3Oracle(Curve(7, 1, 0, 2, (0, 0)), [IntervalBase(i, i+1) for i in range(4)])
        oracle = S3Oracle(curve, bases, timeout_ms=5000)
        with self.assertRaisesRegex(ValueError, "identity"):
            oracle.decompose(None)
        with self.assertRaisesRegex(ValueError, "off curve"):
            oracle.decompose((0, 0))
        oracle.solver.set(rlimit=1)
        result = oracle.decompose(curve.generator)
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["points"])
        self.assertTrue(result["reset_after_unknown"])
        self.assertNotEqual(oracle.decompose(curve.generator)["status"], "unknown")

    def test_no_base_enumeration_inside_search_engine(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        with patch.object(IntervalBase, "representatives", side_effect=AssertionError("hidden base table")):
            oracle = S3Oracle(curve, bases, timeout_ms=5000)
            self.assertNotEqual(oracle.decompose(curve.generator)["status"], "unknown")

    def test_recovery_requires_informative_signed_relations(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for secret in (0, 1, 7, 18):
            target = mul(secret, curve.generator, curve.p, curve.a)
            result = solve_s3(curve, target, width=1, timeout_ms=5000)
            self.assertEqual(result["status"], "recovered")
            self.assertEqual(result["recovery_source"], "s3_dependency")
            self.assertEqual(result["certificate"]["scalar"], secret)
            self.assertNotEqual(result["certificate"]["V"], 0)
            self.assertTrue(all(term["row"] for term in result["certificate"]["terms"]))
            self.assertTrue(verify_certificate(curve, target, result["certificate"]))


if __name__ == "__main__":
    unittest.main()
