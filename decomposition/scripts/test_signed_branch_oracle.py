"""Complete scalar coverage, branch budgets, and independent informative proofs."""

import unittest
from unittest.mock import patch

from elimination_oracle import find_msolve, rational_models, run_msolve
from relation_oracle import CURVES, Curve, verify_certificate
from signed_branch_oracle import solve_signed_branches
from toy_experiment import mul

try:
    import flint
    MSOLVE = find_msolve()
except (ImportError, FileNotFoundError):
    MSOLVE = None


@unittest.skipIf(MSOLVE is None, 'optional msolve and python-flint are not installed')
class SignedBranchOracleTests(unittest.TestCase):
    def test_same_root_block_without_propagation(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for width in range(2, 5):
            for shape in ('balanced', 'chain'):
                for scalar in range(1, curve.order):
                    target = mul(scalar, curve.generator, curve.p, curve.a)
                    result = solve_signed_branches(curve, target, width, 'root-x', shape=shape,
                                                   reverse=True, binary=MSOLVE)
                    self.assertEqual(result['status'], 'recovered')
                    self.assertFalse(result['propagated_root'])
                    self.assertEqual(result['recovery_source'], 'signed_power_branch')
                    self.assertEqual(result['certificate']['scalar'], scalar)
                    self.assertTrue(verify_certificate(curve, target, result['certificate']))
                    self.assertEqual(result['branches_total'], 1 << (result['branch_bits']-1))

    def test_root_propagation_every_target_width_and_shape(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            digits = (curve.order-1).bit_length()
            for width in range(2, digits):
                degrees = [1 << (min(width, digits-i)-1) for i in range(0, digits, width)]
                for shape in ('balanced', 'chain'):
                    for scalar in range(1, curve.order):
                        target = mul(scalar, curve.generator, curve.p, curve.a)
                        result = solve_signed_branches(curve, target, width, 'root', shape=shape,
                                                       reverse=True, binary=MSOLVE)
                        self.assertEqual(result['status'], 'recovered')
                        self.assertEqual(result['recovery_source'], 'signed_power_root')
                        self.assertEqual(result['certificate']['scalar'], scalar)
                        self.assertEqual(result['certificate']['V'], 1)
                        self.assertEqual(len(result['models']), 1)
                        self.assertTrue(verify_certificate(curve, target, result['certificate']))
                        self.assertEqual(result['branches_total'], 1 << result['branch_bits'])
                        self.assertEqual(result['excluded_branches'], result['branches_tried']-1)
                        self.assertEqual(result['unknown_branches'], 0)
                        self.assertEqual(result['window_degrees'], degrees)
                        self.assertEqual(result['s3_equations'], len(degrees)-2)
                        self.assertEqual(result['queries'][-1]['sign'], 1 if
                                         result['branches_tried'] % 2 else -1)
                        if len(degrees) == 2:
                            self.assertEqual(result['field_variables'], 0)
                            self.assertTrue(all(q['engine'] == 'constant' for q in result['queries']))

    def test_root_zero_residual_lookup_and_unsupported_shape(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        result = solve_signed_branches(curve, curve.generator, 2, 'root', binary=MSOLVE)
        self.assertEqual(result['queries'][0]['reason'], 'zero_residual')
        self.assertEqual(result['queries'][0]['constant_models'], 0)
        self.assertEqual(result['certificate']['scalar'], 1)
        target = mul(2, curve.generator, curve.p, curve.a)
        with patch('signed_branch_oracle.run_msolve', side_effect=AssertionError('unexpected F4 query')):
            result = solve_signed_branches(curve, target, 3, 'root', binary=MSOLVE)
        self.assertEqual(result['certificate']['scalar'], 2)
        self.assertTrue(any(q['reason'] == 'leaf_membership' for q in result['queries']))
        curve = CURVES[0]
        target = mul(137, curve.generator, curve.p, curve.a)
        with self.assertRaisesRegex(ValueError, 'leaf below the root'):
            solve_signed_branches(curve, target, 2, 'root', binary=MSOLVE)
        result = solve_signed_branches(curve, target, 2, 'root', shape='chain', binary=MSOLVE)
        self.assertEqual(result['certificate']['scalar'], 137)
        self.assertTrue(verify_certificate(curve, target, result['certificate']))

    def test_every_target_width_selection_and_shape(self):
        for curve in (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2))):
            digits = (curve.order-1).bit_length()
            for width in range(2, digits):
                degrees = [1 << (min(width, digits-i)-1) for i in range(0, digits, width)]
                for selection in ('smallest', 'largest'):
                    for shape in ('balanced', 'chain'):
                        for scalar in range(1, curve.order):
                            target = mul(scalar, curve.generator, curve.p, curve.a)
                            result = solve_signed_branches(curve, target, width, selection, shape=shape,
                                                           reverse=True, binary=MSOLVE)
                            self.assertEqual(result['status'], 'recovered')
                            self.assertEqual(result['certificate']['scalar'], scalar)
                            self.assertEqual(result['certificate']['V'], 1)
                            self.assertTrue(verify_certificate(curve, target, result['certificate']))
                            self.assertEqual(result['window_degrees'], degrees)
                            self.assertEqual(result['window_records'], sum(degrees))
                            count = (min if selection == 'smallest' else max)(d for d in degrees if d > 1)
                            self.assertEqual(result['branches_total'], count)
                            self.assertLessEqual(result['branches_tried'], count)
                            self.assertEqual(result['excluded_branches'], result['branches_tried']-1)
                            self.assertEqual(result['unknown_branches'], 0)
                            self.assertEqual(result['field_variables'],
                                             len(degrees)-3+sum(d > 1 for d in degrees))

    def test_unknown_branch_does_not_preclude_later_recovery(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        for mode, scalar, expected_branches in (('smallest', 1, 2), ('root', 2, 3)):
            calls = 0

            def query(*args):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return dict(status='unknown', reason='wall_timeout', parametrization=None, seconds=0)
                return run_msolve(*args)

            target = mul(scalar, curve.generator, curve.p, curve.a)
            with patch('signed_branch_oracle.run_msolve', side_effect=query):
                result = solve_signed_branches(curve, target, 2, mode, binary=MSOLVE)
            self.assertEqual(result['status'], 'recovered')
            self.assertEqual(result['branches_tried'], expected_branches)
            self.assertEqual(result['unknown_branches'], 1)
            self.assertEqual(result['certificate']['scalar'], scalar)
            self.assertTrue(verify_certificate(curve, target, result['certificate']))

    def test_unresolved_branches_and_global_budget(self):
        curve = Curve(13, 0, 2, 19, (1, 4))

        def unknown(*args):
            return dict(status='unknown', reason='wall_timeout', parametrization=None, seconds=0)

        with patch('signed_branch_oracle.run_msolve', side_effect=unknown):
            result = solve_signed_branches(curve, curve.generator, 2, binary=MSOLVE)
        self.assertEqual((result['status'], result['reason']), ('incomplete', 'unresolved_branches'))
        self.assertEqual(result['branches_tried'], result['branches_total'])
        self.assertEqual(result['unknown_branches'], result['branches_total'])
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['information_rank_gain'], 0)
        clock = [0]

        def exhaust(*args):
            self.assertLessEqual(args[-2], .001)
            clock[0] += .003
            return unknown()

        with patch('signed_branch_oracle.time.perf_counter', side_effect=lambda: clock[0]):
            with patch('signed_branch_oracle.run_msolve', side_effect=exhaust):
                result = solve_signed_branches(curve, curve.generator, 2, search_ms=1, binary=MSOLVE)
        self.assertEqual((result['status'], result['reason']), ('incomplete', 'search_budget'))
        self.assertEqual(result['branches_tried'], 1)
        self.assertIsNone(result['certificate'])
        self.assertEqual(solve_signed_branches(curve, curve.generator, 2, binary=MSOLVE)['status'], 'recovered')

    def test_reject_invalid_models_and_false_total_exclusion(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        with patch('signed_branch_oracle.run_msolve', side_effect=lambda *args:
                   dict(status='solved', parametrization=None, seconds=0)):
            with self.assertRaisesRegex(AssertionError, 'all branches'):
                solve_signed_branches(curve, curve.generator, 2, binary=MSOLVE)
        def damage(parametrization, p):
            return [dict(model, w1=0) for model in rational_models(parametrization, p)]

        with patch('signed_branch_oracle.rational_models', side_effect=damage):
            with self.assertRaises(AssertionError):
                solve_signed_branches(curve, curve.generator, 2, binary=MSOLVE)

    def test_identity_and_bad_inputs(self):
        curve = Curve(13, 0, 2, 19, (1, 4))
        result = solve_signed_branches(curve, None, 2, binary=MSOLVE)
        self.assertEqual(result['certificate']['scalar'], 0)
        self.assertEqual(result['branches_tried'], 0)
        self.assertTrue(verify_certificate(curve, None, result['certificate']))
        for options in (dict(window_bits=1), dict(window_bits=5), dict(window_bits=2, search_ms=0),
                        dict(window_bits=2, query_ms=0), dict(window_bits=2, branch='bad'),
                        dict(window_bits=2, shape='bad')):
            with self.assertRaises(ValueError):
                solve_signed_branches(curve, curve.generator, binary=MSOLVE, **options)
        with self.assertRaisesRegex(ValueError, 'invalid public target'):
            solve_signed_branches(curve, (0, 0), 2, binary=MSOLVE)


if __name__ == '__main__':
    unittest.main()
