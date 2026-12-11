"""Check exact polynomial encoding, field descent, informative recovery and budgets."""

from itertools import product
import random
import subprocess
import unittest
from unittest.mock import patch

from elimination_oracle import (EliminationOracle, find_msolve, interval_coefficients,
                                parse_parametrization, rational_models, s3_terms, solve_elimination)
from relation_oracle import Curve, s3, verify_certificate
from s3_common import IntervalBase, random_intervals
from toy_experiment import add, curve_points, mul

try:
    import flint
    MSOLVE = find_msolve()
except (ImportError, FileNotFoundError):
    MSOLVE = None


class PolynomialEncodingTests(unittest.TestCase):
    def test_interval_roots_and_canonical_coefficients(self):
        for p, base in ((31, IntervalBase(26, 31)), (8191, IntervalBase(8184, 8191))):
            coefficients = interval_coefficients(base, p)
            self.assertTrue(all(0 <= c < p for c in coefficients))
            self.assertEqual(len(coefficients), base.upper-base.lower+1)
            for value in range(p):
                residue = 0
                for coefficient in reversed(coefficients):
                    residue = (residue*value+coefficient) % p
                self.assertEqual(residue == 0, base.contains_x(value))

    def test_expansion_matches_original_s3_including_constant_anchor(self):
        rng = random.Random(11)
        curve = Curve(8191, 0, 7, 8011, (1, 256))
        for _ in range(100):
            values = [rng.randrange(curve.p) for _ in range(6)]
            for args, expected in ((('x0', 'x1', 't0'), s3(curve, *[values[i] for i in (0, 1, 4)])),
                                   (('t0', 't1', 7891), s3(curve, values[4], values[5], 7891))):
                total = 0
                for powers, coefficient in s3_terms(curve, args).items():
                    self.assertTrue(0 <= coefficient < curve.p)
                    term = coefficient
                    for value, exponent in zip(values, powers):
                        term = term*pow(value, exponent, curve.p) % curve.p
                    total += term
                self.assertEqual(total % curve.p, expected)

    def test_parser_rejects_wrong_field_or_noncanonical_coefficients(self):
        names = ['x0', 'x1', 'x2', 'x3', 't0', 't1']
        output = [0, [17, 6, 2, names, [0, 0, 0, 0, 0, 1],
                      [1, [[2, [14, 0, 1]], [0, [1]], [[[0, [0]]]]*5]]]]
        self.assertIsNotNone(parse_parametrization(repr(output)+':', 17))
        output[1][-1][1][2][0] = [[-1, [0]]]
        self.assertEqual(parse_parametrization(repr(output)+':', 17)['coordinates'][0], [0])
        with self.assertRaises(ValueError):
            parse_parametrization(repr(output)+':', 19)
        output[1][-1][1][0][1][0] = 31
        with self.assertRaises(ValueError):
            parse_parametrization(repr(output)+':', 17)
        self.assertIsNone(parse_parametrization('[-1]:', 17))
        with self.assertRaises(ValueError):
            parse_parametrization("__import__('os').getcwd()", 17)


@unittest.skipIf(MSOLVE is None, 'optional msolve and python-flint are not installed')
class EliminationTests(unittest.TestCase):
    def test_all_finite_targets_against_signed_tuple_enumeration(self):
        for curve, width in ((Curve(13, 0, 2, 19, (1, 4)), 1),
                             (Curve(31, 0, 3, 43, (1, 2)), 2)):
            rng = random.Random(73)
            while True:
                bases = random_intervals(curve, width, rng)
                expanded = [base.representatives(curve) for base in bases]
                if all(expanded):
                    break
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            covered = set()
            for points in product(*signed):
                total = None
                for point in points:
                    total = add(total, point, curve.p, curve.a)
                covered.add(total)
            oracle = EliminationOracle(curve, bases, binary=MSOLVE)
            for target in curve_points(curve.p, curve.a, curve.b):
                result = oracle.decompose(target)
                self.assertEqual(result['status'], 'sat' if target in covered else 'unsat')

    def test_public_recovery_produces_s3_certificate(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for scalar in (0, 1, 7, 18):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            report = solve_elimination(curve, target, width=1, binary=MSOLVE)
            self.assertEqual(report['status'], 'recovered')
            self.assertEqual(report['recovery_source'], 's3_dependency')
            self.assertEqual(report['certificate']['scalar'], scalar)
            self.assertTrue(verify_certificate(curve, target, report['certificate']))

    def test_extension_field_roots_are_excluded(self):
        param = dict(names=['x0', 'x1', 'x2', 'x3', 't0', 't1'], degree=2,
                     eliminant=[14, 0, 1], coordinates=[[0]]*5)
        self.assertEqual(rational_models(param, 17), [])  # 3 is not a square mod 17.
        param['eliminant'] = [13, 0, 1]
        self.assertEqual({m['t1'] for m in rational_models(param, 17)}, {2, 15})

    def test_timeout_fresh_query_and_rejected_domains(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        with patch.object(IntervalBase, 'representatives', side_effect=AssertionError('hidden point table')):
            oracle = EliminationOracle(curve, bases, binary=MSOLVE)
            with patch('elimination_oracle.subprocess.run', side_effect=subprocess.TimeoutExpired('msolve', 1)):
                result = oracle.decompose(curve.generator)
            self.assertEqual((result['status'], result['reason']), ('unknown', 'wall_timeout'))
            self.assertIsNone(result['points'])
            self.assertNotEqual(oracle.decompose(curve.generator)['status'], 'unknown')
        with self.assertRaisesRegex(ValueError, 'identity'):
            oracle.decompose(None)
        with self.assertRaisesRegex(ValueError, 'off curve'):
            oracle.decompose((0, 0))
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            EliminationOracle(curve, [bases[0]]*4, binary=MSOLVE)
        with patch('elimination_oracle.rational_models', return_value=[dict.fromkeys(('x0', 'x1', 'x2', 'x3', 't0', 't1'), 0)]):
            with self.assertRaises(AssertionError):
                oracle.decompose(curve.generator)


if __name__ == '__main__':
    unittest.main()
