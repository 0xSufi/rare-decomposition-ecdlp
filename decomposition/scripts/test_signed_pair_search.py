"""Norm identities, exact absent/present queries, and public-input recovery."""

import unittest
from unittest.mock import patch

from relation_oracle import Arithmetic, Curve, s3, verify_certificate
from signed_branch_oracle import solve_signed_branches
from signed_pair_search import SignedPairSearch, quadratic_coefficients
from signed_power_oracle import build_window_tree
from toy_experiment import add, mul

try:
    import flint
except ImportError:
    flint = None


CURVES = (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2)))


class NormIdentityTests(unittest.TestCase):
    def test_quadratic_identity_including_diagonal(self):
        for curve in CURVES:
            for y in range(curve.p):
                for z in range(curve.p):
                    c0, c1, c2 = quadratic_coefficients(curve, y, z)
                    for x in range(curve.p):
                        self.assertEqual((c0+c1*x+c2*x*x) % curve.p, s3(curve, x, y, z))


@unittest.skipIf(flint is None, 'optional python-flint is not installed')
class SignedPairSearchTests(unittest.TestCase):
    def windows(self, curve):
        arithmetic = Arithmetic(curve)
        points = [curve.generator]
        for _ in range((curve.order-1).bit_length()-1):
            points.append(arithmetic.add(points[-1], points[-1]))
        return build_window_tree(arithmetic, points, curve.generator, 2)[3]

    def test_all_finite_targets_against_full_signed_sums(self):
        for curve in CURVES:
            windows = self.windows(curve)
            for left, right in zip(windows, windows[1:]):
                expected = {}
                for lp, _ in left['records'].values():
                    for rp, _ in right['records'].values():
                        model = {w['value']: point[0] for w, point in ((left, lp), (right, rp))
                                 if isinstance(w['value'], str)}
                        for sign_l in (1, -1):
                            for sign_r in (1, -1):
                                target = add((lp[0], sign_l*lp[1] % curve.p),
                                             (rp[0], sign_r*rp[1] % curve.p), curve.p, curve.a)
                                self.assertIsNotNone(target)
                                self.assertNotIn(target, expected)
                                expected[target] = model
                for backend in ('norm', 'scan'):
                    search = SignedPairSearch(curve, left, right, backend)
                    for scalar in range(1, curve.order):
                        target = mul(scalar, curve.generator, curve.p, curve.a)
                        result = search.query(Arithmetic(curve), target, 2)
                        self.assertEqual(result['status'], 'solved')
                        self.assertEqual(result['models'], [expected[target]] if target in expected else [])
                        if backend == 'norm':
                            n = len(search.right['records'])
                            self.assertEqual(result['quadratic_factors'], n)
                            self.assertEqual(result['product_multiplications'], n-1)
                            self.assertEqual(result['gcd_degree'], int(target in expected))
                            self.assertEqual(result['norm_degree'], 2*n-int(target[0] in search.right['records']))

    def test_cooperative_timeout_and_bad_domains(self):
        curve = CURVES[0]
        windows = self.windows(curve)
        for backend in ('norm', 'scan'):
            search = SignedPairSearch(curve, windows[0], windows[1], backend)
            result = search.query(Arithmetic(curve), curve.generator, 0)
            self.assertEqual(result['status'], 'unknown')
            self.assertEqual(result['models'], [])
            self.assertEqual(search.query(Arithmetic(curve), curve.generator, 2)['status'], 'solved')
            with self.assertRaisesRegex(ValueError, 'finite curve target'):
                search.query(Arithmetic(curve), None, 2)
        with self.assertRaisesRegex(ValueError, 'adjacent windows'):
            SignedPairSearch(curve, windows[0], windows[2])

    def test_every_small_target_width_and_shape_without_msolve(self):
        with patch('signed_branch_oracle.find_msolve', side_effect=AssertionError('unexpected F4 backend')):
            for curve in CURVES:
                for width in range(2, (curve.order-1).bit_length()):
                    for backend in ('norm', 'scan'):
                        for shape in ('balanced', 'chain'):
                            for scalar in range(1, curve.order):
                                target = mul(scalar, curve.generator, curve.p, curve.a)
                                result = solve_signed_branches(curve, target, width, 'root', shape=shape,
                                                               reverse=True, backend=backend)
                                self.assertEqual(result['status'], 'recovered')
                                self.assertIsNone(result['msolve_version'])
                                self.assertEqual(result['certificate']['scalar'], scalar)
                                self.assertEqual(result['certificate']['V'], 1)
                                self.assertTrue(verify_certificate(curve, target, result['certificate']))

    def test_incomplete_pair_search_never_becomes_exclusion(self):
        curve = CURVES[1]
        with patch('signed_pair_search.SignedPairSearch.query', side_effect=lambda *args:
                   dict(status='unknown', reason='wall_timeout', engine='norm-gcd',
                        parametrization=None, models=[], seconds=0)):
            result = solve_signed_branches(curve, curve.generator, 2, 'root', backend='norm')
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['reason'], 'unresolved_branches')
        self.assertIsNone(result['certificate'])
        self.assertGreater(result['unknown_branches'], 0)
        self.assertEqual(result['information_rank_gain'], 0)
        with self.assertRaisesRegex(ValueError, 'require root'):
            solve_signed_branches(curve, curve.generator, 2, 'smallest', backend='norm')
        curve = Curve(509, 3, 3, 541, (2, 148))
        with self.assertRaisesRegex(ValueError, 'at most three windows'):
            solve_signed_branches(curve, curve.generator, 2, 'root', shape='chain', backend='norm')


if __name__ == '__main__':
    unittest.main()
