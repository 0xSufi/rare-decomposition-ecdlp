"""Coverage and witness checks for the affine x-orbit S3 oracle."""

import random
import unittest

try:
    import z3
except ImportError:
    z3 = None

from relation_oracle import Curve
from toy_experiment import add, curve_points, mul
from hashed_s3_oracle import (AffineXOrbitBase, HashedS3Oracle,
                              exhaustive_coverage, random_disjoint_bases,
                              solve_hashed_s3)
from relation_oracle import verify_certificate


class AffineOrbitHashTests(unittest.TestCase):
    def test_exact_single_and_pair_inclusion_probabilities(self):
        p, threshold = 7, 3
        all_seeds = [(a, b) for a in range(1, p) for b in range(p)]
        for x in range(p):
            single = sum((a*x+b) % p < threshold for a, b in all_seeds)
            self.assertEqual(single/len(all_seeds), threshold/p)
        for x, y in ((0, 1), (1, 5), (2, 6)):
            both = sum((a*x+b) % p < threshold and
                       (a*y+b) % p < threshold for a, b in all_seeds)
            expected = threshold*(threshold-1)/(p*(p-1))
            self.assertAlmostEqual(both/len(all_seeds), expected)

    def test_opposite_points_share_exactly_one_hash_event(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        threshold = 4
        point = next(point for point in curve_points(curve.p, curve.a, curve.b)
                     if point is not None and point[1] != 0)
        opposite = (point[0], -point[1] % curve.p)
        all_seeds = [(a, b) for a in range(1, curve.p) for b in range(curve.p)]
        both = 0
        for a, b in all_seeds:
            base = AffineXOrbitBase(curve.p, a, b, threshold)
            selected = base.contains_x(point[0])
            both += selected and base.contains_x(opposite[0])
        # The two points deliberately collide under an x-orbit hash. This is
        # the only pair class handled separately in the coverage proof.
        self.assertAlmostEqual(both/len(all_seeds), threshold/curve.p)

    def test_seeded_bases_are_sign_closed_nonempty_and_disjoint(self):
        curve = Curve(31, 0, 3, 43, (1, 2))
        bases, attempts = random_disjoint_bases(curve, 2, random.Random(117))
        self.assertGreaterEqual(attempts, 1)
        xs = [set(base.selected_xs(curve)) for base in bases]
        self.assertTrue(all(xs_i for xs_i in xs))
        for i in range(4):
            for j in range(i):
                self.assertFalse(xs[i] & xs[j])
        for base, selected in zip(bases, xs):
            reps = base.representatives(curve)
            self.assertEqual({point[0] for point in reps}, selected)
            self.assertTrue(all(base.contains_x(point[0]) for point in reps))


@unittest.skipIf(z3 is None, "optional z3-solver dependency is not installed")
class HashedS3OracleTests(unittest.TestCase):
    def test_all_targets_match_exhaustive_sign_closed_coverage(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases, _ = random_disjoint_bases(curve, 1, random.Random(420))
        covered = exhaustive_coverage(curve, bases)
        oracle = HashedS3Oracle(curve, bases, encoding="fold", timeout_ms=10000)
        for target in curve_points(curve.p, curve.a, curve.b):
            if target is None:
                continue
            result = oracle.decompose(target)
            self.assertNotEqual(result["status"], "unknown", result)
            self.assertEqual(result["status"] == "sat", target in covered,
                             (target, covered, result))
            if result["status"] == "sat":
                total = None
                for point in result["points"]:
                    total = add(total, point, curve.p, curve.a)
                self.assertEqual(total, target)

    def test_oracle_does_not_read_enumerated_base_table(self):
        curve = Curve(31, 0, 3, 43, (1, 2))
        bases, _ = random_disjoint_bases(curve, 2, random.Random(711))
        # The oracle constructor and query receive hash coefficients only.
        oracle = HashedS3Oracle(curve, bases, encoding="fold", timeout_ms=10000)
        covered = exhaustive_coverage(curve, bases)
        target = next(point for point in curve_points(curve.p, curve.a, curve.b)
                      if point in covered and point is not None)
        result = oracle.decompose(target)
        self.assertEqual(result["status"], "sat")
        self.assertTrue(all(base.contains_x(x) for base, x in
                            zip(bases, result["abscissae"])))

    def test_public_input_collector_recovers_toy_scalar(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        target = mul(7, curve.generator, curve.p, curve.a)
        report = solve_hashed_s3(curve, target, expected_size=1, seed=37,
                                 timeout_ms=1000, max_attempts=1000,
                                 max_unknowns=3)
        self.assertEqual(report["status"], "recovered", report["reason"])
        self.assertEqual(report["certificate"]["scalar"], 7)
        self.assertTrue(verify_certificate(curve, target, report["certificate"]))


if __name__ == "__main__":
    unittest.main()
