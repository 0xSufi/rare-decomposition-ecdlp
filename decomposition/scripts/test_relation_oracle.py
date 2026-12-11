"""Independent exhaustive, negative-control, and public-input recovery checks."""

from copy import deepcopy
from itertools import product
import random
import unittest

from relation_oracle import (Arithmetic, CURVES, Curve, DependencyCollector,
                             FourSumOracle, bsgs, s3, solve, square_root,
                             verify_certificate)
from toy_experiment import add, curve_points, mul


class OracleTests(unittest.TestCase):
    def test_square_roots_exhaustive(self):
        for p in (5, 7, 17, 97, 509):
            squares = {x*x % p for x in range(p)}
            for x in range(p):
                root = square_root(x, p)
                self.assertEqual(root is not None, x in squares)
                if root is not None:
                    self.assertEqual(root*root % p, x)

    def test_all_targets_match_exhaustive_search_with_degeneracies(self):
        curve = Curve(17, 2, 2, 19, (5, 1))
        G = curve.generator
        negative = (G[0], -G[1] % curve.p)
        # Identity, opposite points, repeated entries, doubling, duplicate sums.
        bases = ((None, G, G), (negative, G), (G, negative), (None, G))
        expected = {}
        for indices in product(*(range(len(base)) for base in bases)):
            point = None
            for base, i in zip(bases, indices):
                point = add(point, base[i], curve.p, curve.a)
            expected.setdefault(point, indices)
        for mode in ("brute", "mitm", "table"):
            oracle = FourSumOracle(Arithmetic(curve), bases, mode)
            for target in [None] + curve_points(curve.p, curve.a, curve.b):
                self.assertEqual(oracle.decompose(target), expected.get(target))

    def test_absence_is_exhaustive_and_cost_is_counted(self):
        curve = CURVES[0]
        bases = tuple(tuple(mul(i, curve.generator, curve.p, curve.a)
                            for i in (1, 2, 3)) for _ in range(4))
        for mode, query_additions in (("brute", 4*3**4), ("mitm", 3**2), ("table", 0)):
            arithmetic = Arithmetic(curve)
            oracle = FourSumOracle(arithmetic, bases, mode)
            self.assertIsNone(oracle.decompose(None))
            self.assertEqual(arithmetic.counts["query_group_additions"], query_additions)
            self.assertGreater(arithmetic.counts["preprocessing_group_additions"], 0)

    def test_s3_zero_is_not_a_scalar_relation(self):
        curve = CURVES[0]
        rng = random.Random(73)
        triples = 0
        collector = DependencyCollector(curve.order)
        for _ in range(50):
            u1, v1, u2, v2 = (rng.randrange(curve.order) for _ in range(4))
            Q = mul(127, curve.generator, curve.p, curve.a)
            P1 = add(mul(u1, curve.generator, curve.p, curve.a),
                     mul(v1, Q, curve.p, curve.a), curve.p, curve.a)
            P2 = add(mul(u2, curve.generator, curve.p, curve.a),
                     mul(v2, Q, curve.p, curve.a), curve.p, curve.a)
            total = add(P1, P2, curve.p, curve.a)
            if P1 is None or P2 is None or total is None:
                continue
            P3 = (total[0], -total[1] % curve.p)
            self.assertEqual(s3(curve, P1[0], P2[0], P3[0]), 0)
            # Manufacture the third point by addition: its known coefficients
            # are (-u1-u2,-v1-v2). Thus aggregate tags are exactly (0,0).
            self.assertIsNone(collector.append({}, u1+u2-u1-u2, v1+v2-v1-v2))
            triples += 1
        self.assertGreater(triples, 40)
        self.assertEqual(collector.zero_denominators, triples)

    def test_zero_denominator_does_not_mask_later_information(self):
        collector = DependencyCollector(19)
        self.assertIsNone(collector.append({0: 1}, 3, 0))
        self.assertIsNone(collector.append({0: 1}, 3, 0))
        # If Q=5G, 17G+Q=3G. This third row is informative.
        result = collector.append({0: 1}, 17, 1)
        self.assertEqual(result["scalar"], 5)
        self.assertEqual(collector.zero_denominators, 1)
        self.assertEqual(sum(result["weights"].values()) % 19, 0)

    def test_tampered_and_uninformative_certificates_rejected(self):
        curve = CURVES[0]
        target = mul(137, curve.generator, curve.p, curve.a)
        result = solve(curve, target, seed=123)
        certificate = result["certificate"]
        self.assertTrue(verify_certificate(curve, target, certificate))
        for key in ("U", "V", "scalar"):
            tampered = deepcopy(certificate)
            tampered[key] = (tampered[key] + 1) % curve.order
            with self.assertRaises(ValueError):
                verify_certificate(curve, target, tampered)
        tampered = deepcopy(certificate)
        tampered["terms"][0]["u"] += 1
        with self.assertRaises(ValueError):
            verify_certificate(curve, target, tampered)
        tautology = {"columns": [], "U": 0, "V": 0, "scalar": 0,
                     "terms": [{"row": [], "weight": 1, "u": 0, "v": 0}]}
        with self.assertRaisesRegex(ValueError, "V=0"):
            verify_certificate(curve, target, tautology)

    def test_every_scalar_on_small_curve(self):
        curve = Curve(17, 2, 2, 19, (5, 1))
        for secret in range(curve.order):
            target = mul(secret, curve.generator, curve.p, curve.a)
            self.assertEqual(bsgs(curve, target)["scalar"], secret)
            results = [solve(curve, target, 2, seed=secret, mode=mode)
                       for mode in ("brute", "mitm", "table")]
            self.assertEqual(results[0]["certificate"]["scalar"], secret)
            self.assertEqual(results[0]["certificate"], results[1]["certificate"])
            self.assertEqual(results[1]["certificate"], results[2]["certificate"])

    def test_invalid_inputs_and_timeout(self):
        curve = CURVES[0]
        with self.assertRaises(ValueError):
            solve(curve, (0, 0))
        with self.assertRaises(ValueError):
            solve(curve, curve.generator, size=0)
        with self.assertRaises(TimeoutError):
            solve(curve, curve.generator, max_attempts=0)


if __name__ == "__main__":
    unittest.main()
