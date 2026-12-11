"""Native-field range semantics, exhaustive decomposition and scalar recovery."""

from itertools import product
import random
import subprocess
import unittest
from unittest.mock import patch

from finite_field_oracle import FiniteFieldOracle, find_cvc5, interval_formula, solve_finite_field
from relation_oracle import Curve, verify_certificate
from s3_common import IntervalBase, random_intervals
from toy_experiment import add, curve_points, mul

try:
    CVC5 = find_cvc5()
except FileNotFoundError:
    CVC5 = None


@unittest.skipIf(CVC5 is None, "optional cvc5 executable with CoCoA is not installed")
class FiniteFieldTests(unittest.TestCase):
    def test_every_finite_target_matches_signed_tuple_enumeration(self):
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
                for P in points:
                    total = add(total, P, curve.p, curve.a)
                covered.add(total)
            for profile in ('gb-poly', 'split-poly', 'gb-branch'):
                oracle = FiniteFieldOracle(curve, bases, profile, timeout_ms=5000, binary=CVC5)
                for target in curve_points(curve.p, curve.a, curve.b):
                    result = oracle.decompose(target)
                    self.assertEqual(result['status'], 'sat' if target in covered else 'unsat')
                    if result['status'] == 'sat':
                        total = None
                        for P in result['points']:
                            total = add(total, P, curve.p, curve.a)
                        self.assertEqual(total, target)

    def test_non_power_of_two_interval_does_not_wrap_modulo_p(self):
        for bit_mode in ('polynomial', 'branch'):
            lines, bits = interval_formula(IntervalBase(26, 31), 0, 31, bit_mode)
            self.assertEqual(len(bits), 3)
            for value in (0, 1, 25, 26, 29, 30):
                source = ('(set-logic QF_FF)\n(define-sort F () (_ FiniteField 31))\n'
                          +'\n'.join(lines)+f'\n(assert (= x0 (as ff{value} F)))\n(check-sat)\n')
                result = subprocess.run([CVC5, '--lang=smt2'], input=source, text=True,
                                        capture_output=True, check=True, timeout=5)
                self.assertEqual(result.stdout.strip(), 'sat' if 26 <= value < 31 else 'unsat')

    def test_public_recovery_has_informative_s3_provenance(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for scalar in (0, 1, 7, 18):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            report = solve_finite_field(curve, target, width=1, binary=CVC5)
            self.assertEqual(report['status'], 'recovered')
            self.assertEqual(report['recovery_source'], 's3_dependency')
            self.assertEqual(report['certificate']['scalar'], scalar)
            self.assertTrue(all(term['row'] for term in report['certificate']['terms']))
            self.assertTrue(verify_certificate(curve, target, report['certificate']))

    def test_timeout_is_unresolved_and_next_query_is_fresh(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        oracle = FiniteFieldOracle(curve, bases, binary=CVC5)
        with patch('finite_field_oracle.subprocess.run', side_effect=subprocess.TimeoutExpired('cvc5', 1)):
            result = oracle.decompose(curve.generator)
        self.assertEqual((result['status'], result['reason']), ('unknown', 'wall_timeout'))
        self.assertIsNone(result['points'])
        self.assertNotEqual(oracle.decompose(curve.generator)['status'], 'unknown')

    def test_no_hidden_enumeration_and_reject_bad_models(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        bases = [IntervalBase(x, x+1) for x in (9, 12, 3, 1)]
        with patch.object(IntervalBase, 'representatives', side_effect=AssertionError('hidden base table')):
            oracle = FiniteFieldOracle(curve, bases, binary=CVC5)
            self.assertNotEqual(oracle.decompose(curve.generator)['status'], 'unknown')
        output = 'sat\n'+'\n'.join(f'(define-fun {name} () (_ FiniteField 13) #f0m13)'
                                   for name in ('x0', 'x1', 'x2', 'x3', 't0', 't1'))
        with patch('finite_field_oracle.subprocess.run', return_value=subprocess.CompletedProcess([], 0, output, '')):
            with self.assertRaisesRegex(ValueError, 'interval'):
                oracle.decompose(curve.generator)
        with self.assertRaisesRegex(ValueError, 'identity'):
            oracle.decompose(None)
        with self.assertRaisesRegex(ValueError, 'off curve'):
            oracle.decompose((0, 0))
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            FiniteFieldOracle(curve, [bases[0]]*4, binary=CVC5)


if __name__ == '__main__':
    unittest.main()
