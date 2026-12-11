"""Coverage, finite intermediate sums, coherent signs, and direct informative rows."""

from itertools import product
import unittest
from unittest.mock import patch

from elimination_oracle import find_msolve
from relation_oracle import Curve, verify_certificate
from signed_power_oracle import solve_signed_powers
from toy_experiment import mul

try:
    import flint
    MSOLVE = find_msolve()
except (ImportError, FileNotFoundError):
    MSOLVE = None


class SignedPowerCoverageTests(unittest.TestCase):
    def test_every_scalar_and_every_proper_contiguous_block(self):
        for order in (5, 7, 11, 19, 43, 541):
            digits = (order-1).bit_length()
            counts = [0]*order
            for signs in product((-1, 1), repeat=digits):
                scalar = sum(s*(1 << i) for i, s in enumerate(signs)) % order
                counts[scalar] += 1
                for lower in range(digits):
                    subtotal = 0
                    for upper in range(lower, digits):
                        subtotal += signs[upper]*(1 << upper)
                        if lower or upper+1 < digits:
                            self.assertNotEqual(subtotal % order, 0)
            self.assertTrue(all(count in (1, 2) for count in counts))


@unittest.skipIf(MSOLVE is None, 'optional msolve and python-flint are not installed')
class SignedPowerOracleTests(unittest.TestCase):
    def test_every_target_and_exact_model_count(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            digits = (curve.order-1).bit_length()
            for shape in ('balanced', 'chain'):
                for reverse in (False, True):
                    for scalar in range(1, curve.order):
                        target = mul(scalar, curve.generator, curve.p, curve.a)
                        report = solve_signed_powers(curve, target, shape, reverse, binary=MSOLVE)
                        self.assertEqual(report['status'], 'recovered')
                        self.assertEqual(report['certificate']['scalar'], scalar)
                        self.assertEqual(report['certificate']['V'], 1)
                        self.assertEqual(report['recovery_source'], 'signed_power_tree')
                        self.assertEqual(report['field_variables'], digits-2)
                        self.assertEqual(report['s3_equations'], digits-1)
                        self.assertEqual(report['counts']['power_setup_group_additions'], digits-1)
                        first_digit_string = ((scalar+(1 << digits)-1)*pow(2, -1, curve.order)) % curve.order
                        expected_count = 1+int(first_digit_string+curve.order < (1 << digits))
                        self.assertEqual(len(report['models']), expected_count)
                        self.assertTrue(verify_certificate(curve, target, report['certificate']))

    def test_identity_unknown_and_fresh_query(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        identity = solve_signed_powers(curve, None, binary=MSOLVE)
        self.assertEqual(identity['recovery_source'], 'identity_target')
        self.assertEqual(identity['certificate']['scalar'], 0)
        self.assertIsNone(identity['query'])
        unknown = dict(status='unknown', reason='wall_timeout', statistics={}, parametrization=None)
        with patch('signed_power_oracle.run_msolve', return_value=unknown):
            report = solve_signed_powers(curve, curve.generator, binary=MSOLVE)
        self.assertEqual((report['status'], report['reason']), ('incomplete', 'wall_timeout'))
        self.assertIsNone(report['certificate'])
        self.assertEqual(report['information_rank_gain'], 0)
        self.assertEqual(solve_signed_powers(curve, curve.generator, binary=MSOLVE)['status'], 'recovered')

    def test_no_sum_table_and_rejected_models(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        with patch('relation_oracle.FourSumOracle', side_effect=AssertionError('hidden sum table')):
            report = solve_signed_powers(curve, curve.generator, binary=MSOLVE)
        self.assertEqual(len(report['points']), (curve.order-1).bit_length())
        with patch('signed_power_oracle.rational_models', return_value=[]):
            with self.assertRaisesRegex(AssertionError, 'coverage'):
                solve_signed_powers(curve, curve.generator, binary=MSOLVE)
        with self.assertRaisesRegex(ValueError, 'invalid public target'):
            solve_signed_powers(curve, (0, 0), binary=MSOLVE)
        with self.assertRaisesRegex(ValueError, 'tree shape'):
            solve_signed_powers(curve, curve.generator, shape='bad', binary=MSOLVE)

    def test_windowed_every_target_width_and_shape(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            digits = (curve.order-1).bit_length()
            for width in range(2, digits):
                lengths = [min(width, digits-lower) for lower in range(0, digits, width)]
                degrees = [1 << (length-1) for length in lengths]
                for shape in ('balanced', 'chain'):
                    for scalar in range(1, curve.order):
                        target = mul(scalar, curve.generator, curve.p, curve.a)
                        report = solve_signed_powers(curve, target, shape, True, binary=MSOLVE,
                                                     window_bits=width)
                        self.assertEqual(report['status'], 'recovered')
                        self.assertEqual(report['certificate']['scalar'], scalar)
                        self.assertEqual(report['certificate']['V'], 1)
                        self.assertEqual(report['window_degrees'], degrees)
                        self.assertEqual(report['window_records'], sum(degrees))
                        self.assertEqual(report['field_variables'],
                                         len(lengths)-2+sum(length > 1 for length in lengths))
                        first = ((scalar+(1 << digits)-1)*pow(2, -1, curve.order)) % curve.order
                        self.assertEqual(len(report['models']), 1+int(first+curve.order < 1 << digits))
                        self.assertTrue(verify_certificate(curve, target, report['certificate']))

    def test_window_budgets_and_invalid_membership(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        unknown = dict(status='unknown', reason='wall_timeout', statistics={}, parametrization=None)
        with patch('signed_power_oracle.run_msolve', return_value=unknown):
            report = solve_signed_powers(curve, curve.generator, binary=MSOLVE, window_bits=3)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['window_records'], 6)
        self.assertIsNone(report['certificate'])
        for width in (0, 5):
            with self.assertRaisesRegex(ValueError, 'window bits'):
                solve_signed_powers(curve, curve.generator, binary=MSOLVE, window_bits=width)
        report = solve_signed_powers(curve, curve.generator, binary=MSOLVE, window_bits=3)
        damaged = [dict(model, w0=0) for model in report['models']]
        with patch('signed_power_oracle.rational_models', return_value=damaged):
            with self.assertRaises(AssertionError):
                solve_signed_powers(curve, curve.generator, binary=MSOLVE, window_bits=3)


if __name__ == '__main__':
    unittest.main()
