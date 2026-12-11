"""Exact pair completeness, rational filtering, and informative target recovery."""

from itertools import product
import random
import subprocess
import unittest
from unittest.mock import patch

from elimination_oracle import find_msolve
from relation_oracle import Arithmetic, Curve, verify_certificate
from s3_common import IntervalBase, random_intervals
from split_elimination_oracle import SplitEliminationOracle, pair_witness, roots_polynomial, solve_split_elimination
from toy_experiment import add, curve_points, mul

try:
    import flint
    MSOLVE = find_msolve()
except (ImportError, FileNotFoundError):
    MSOLVE = None


@unittest.skipIf(MSOLVE is None, 'optional msolve and python-flint are not installed')
class SplitEliminationTests(unittest.TestCase):
    def test_pair_tables_and_all_targets_match_independent_group_sums(self):
        for curve, width in ((Curve(13, 0, 2, 19, (1, 4)), 1),
                             (Curve(31, 0, 3, 43, (1, 2)), 2)):
            rng = random.Random(73)
            while True:
                bases = random_intervals(curve, width, rng)
                expanded = [base.representatives(curve) for base in bases]
                if all(expanded):
                    break
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            oracle = SplitEliminationOracle(curve, bases, binary=MSOLVE)
            self.assertTrue(oracle.ready)
            for side in range(2):
                expected = {add(P, Q, curve.p, curve.a)[0]
                            for P, Q in product(signed[2*side], signed[2*side+1])}
                self.assertEqual(set(oracle.parts[side]), expected)
            covered = set()
            for points in product(*signed):
                total = None
                for point in points:
                    total = add(total, point, curve.p, curve.a)
                covered.add(total)
            with patch('split_elimination_oracle.pair_witness', side_effect=AssertionError('repeated preprocessing')):
                for target in curve_points(curve.p, curve.a, curve.b):
                    result = oracle.decompose(target)
                    self.assertEqual(result['status'], 'sat' if target in covered else 'unsat')

    def test_public_recovery_and_no_hidden_leaf_table(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        with patch.object(IntervalBase, 'representatives', side_effect=AssertionError('hidden point enumeration')):
            oracle = SplitEliminationOracle(curve, bases, binary=MSOLVE)
            self.assertNotEqual(oracle.decompose(curve.generator)['status'], 'unknown')
        for scalar in (0, 1, 7, 18):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            report = solve_split_elimination(curve, target, width=1, binary=MSOLVE)
            self.assertEqual(report['status'], 'recovered')
            self.assertEqual(report['recovery_source'], 's3_dependency')
            self.assertEqual(report['certificate']['scalar'], scalar)
            self.assertTrue(verify_certificate(curve, target, report['certificate']))

    def test_twist_pairs_and_invalid_models_are_not_retained(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        arithmetic = Arithmetic(curve)
        # S3(0,0,0)=0, but f(0)=2 is a nonsquare. The helper must filter it.
        self.assertIsNone(pair_witness(curve, [IntervalBase(0, 1)]*2,
                                       dict(x0=0, x1=0, t0=0), arithmetic))
        with self.assertRaisesRegex(AssertionError, 'membership'):
            pair_witness(curve, [IntervalBase(1, 2)]*2, dict(x0=0, x1=0, t0=0), arithmetic)
        with self.assertRaisesRegex(AssertionError, 'S3'):
            pair_witness(curve, [IntervalBase(0, 1)]*2, dict(x0=0, x1=0, t0=1), arithmetic)
        bases = [IntervalBase(x, x+1) for x in (0, 1, 3, 9)]
        oracle = SplitEliminationOracle(curve, bases, binary=MSOLVE)
        self.assertTrue(oracle.ready)
        self.assertEqual(oracle.parts[0], {})
        self.assertEqual(oracle.decompose(curve.generator)['status'], 'unsat')

    def test_setup_and_query_timeouts_remain_unknown(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        unknown = dict(status='unknown', reason='wall_timeout', formula_bytes=1,
                       statistics={}, parametrization=None, seconds=.1)
        with patch('split_elimination_oracle.run_msolve', return_value=unknown):
            failed = SplitEliminationOracle(curve, bases, binary=MSOLVE)
        self.assertFalse(failed.ready)
        self.assertEqual(failed.decompose(curve.generator)['reason'], 'preprocessing_timeout')
        oracle = SplitEliminationOracle(curve, bases, binary=MSOLVE)
        with patch('elimination_oracle.subprocess.run', side_effect=subprocess.TimeoutExpired('msolve', 1)):
            result = oracle.decompose(curve.generator)
        self.assertEqual((result['status'], result['reason']), ('unknown', 'wall_timeout'))
        self.assertIsNone(result['points'])
        self.assertNotEqual(oracle.decompose(curve.generator)['status'], 'unknown')
        with patch('split_elimination_oracle.rational_models', return_value=[dict(t0=0, t1=0)]):
            with self.assertRaisesRegex(AssertionError, 'pair membership'):
                oracle.decompose(curve.generator)

    def test_product_tree_has_exact_roots(self):
        for roots in ([], [2], [1, 7, 9, 12, 17]):
            polynomial = roots_polynomial(roots, 31)
            self.assertEqual({x for x in range(31) if polynomial(x) == 0}, set(roots))
            self.assertEqual(polynomial.degree(), len(roots))


if __name__ == '__main__':
    unittest.main()
