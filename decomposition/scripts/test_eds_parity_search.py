"""Public recovery, bounded failure, coordinate invariance, and integer wraps."""

import random
import unittest
from unittest.mock import patch

from eds_parity_search import solve_parity_search
from eds_public_audit import DivisionValues,character,normalize_character,perfect_value,rescale
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import mul


SMALL = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class ParitySearchTests(unittest.TestCase):
    def test_exhaustive_recovery_and_original_relation_certificates(self):
        for curve in SMALL:
            cap = (1 << ((curve.order-1).bit_length()+1))-1
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                for mode in ('eds','zero'):
                    result = solve_parity_search(curve,target,cap,mode)
                    self.assertEqual(result['status'],'recovered')
                    self.assertEqual(result['certificate']['scalar'],k)
                    self.assertEqual(result['certificate']['V'],1)
                    self.assertTrue(verify_certificate(curve,target,result['certificate']))
                    self.assertLessEqual(result['nodes'],cap)
                    self.assertGreater(result['group_additions'],0)
                    if mode=='eds':
                        self.assertEqual(result['character_calls'],result['cached_points']+(target is not None))
                        self.assertEqual(result['phi_calls'],0)
                    else:
                        self.assertEqual(result['phi_calls'],0)

    def test_budget_exhaustion_is_not_a_false_relation_or_impossibility_claim(self):
        curve = SMALL[1]
        target = mul(17,curve.generator,curve.p,curve.a)
        result = solve_parity_search(curve,target,1)
        self.assertEqual(result['status'],'incomplete')
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['nodes'],1)
        self.assertGreater(result['frontier_remaining'],0)
        for cap in (0,-1,1.5,True):
            with self.assertRaises(ValueError):
                solve_parity_search(curve,target,cap)
        with self.assertRaises(ValueError):
            solve_parity_search(curve,(0,0))
        with self.assertRaises(ValueError):
            solve_parity_search(curve,target,preference='unknown')

    def test_wrong_character_preferences_cannot_forge_a_certificate(self):
        curve = SMALL[1]
        target = mul(29,curve.generator,curve.p,curve.a)
        with patch('eds_parity_search.perfect_value',return_value=1):
            result = solve_parity_search(curve,target,127,character_backend='division')
        self.assertEqual(result['certificate']['scalar'],29)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        result['certificate']['scalar'] = 28
        with self.assertRaises(ValueError):
            verify_certificate(curve,target,result['certificate'])

    def test_coordinate_normalization_preserves_branch_order(self):
        for curve in SMALL:
            for k in (2,7,curve.order-2):
                target = mul(k,curve.generator,curve.p,curve.a)
                original = solve_parity_search(curve,target,127)
                for u in (2,3,curve.p-1):
                    transformed,mapped = rescale(curve,target,u)
                    result = solve_parity_search(transformed,mapped,127)
                    self.assertEqual(result['certificate']['scalar'],k)
                    for key in ('nodes','phi_calls','cached_points','peak_frontier'):
                        self.assertEqual(result[key],original[key])

    def test_anti_period_and_unknown_wrap_sign_against_public_points(self):
        for original in SMALL:
            curve,_,_,_ = normalize_character(original,original.generator,random.Random(73))
            r,p = curve.order,curve.p
            values = DivisionValues(curve,curve.generator)
            C = lambda n: character(values.value(n),p)
            arithmetic = Arithmetic(curve)
            f = lambda n: character(perfect_value(curve,arithmetic.mul(n % r,curve.generator)),p)
            self.assertEqual(sum(C(n) for n in range(1,2*r+1)),0)
            for n in range(-2*r,2*r):
                self.assertEqual(C(n+r),-C(n))
            canonical_sum = sum(C(n) for n in range(1,r))
            # One-period shifted bias depends on the unknown prefix, even when
            # the canonical bias is known. Test the complete public sum directly.
            prefix = 0
            for k in range(1,r):
                public_sum = sum((-1 if j % 2 else 1)*f(k+j)*f(k) for j in range(r))
                self.assertEqual(public_sum,C(k)*(canonical_sum-2*prefix))
                prefix += C(k)
            mismatches = 0
            for k in range(1,r):
                for j in (-r-3,-1,0,1,3,r-1,r,r+1,2*r+5):
                    n = k+j
                    if n % r==0:
                        continue
                    public = (-1 if j % 2 else 1)*f(n)*f(k)
                    self.assertEqual(public,C(n)*C(k))
                    wrap = -1 if (n//r) % 2 else 1
                    self.assertEqual(public,wrap*C(n % r)*C(k))
                    mismatches += public!=C(n % r)*C(k)
            self.assertGreater(mismatches,0)
            if p % 4==1:
                self.assertEqual(sum(C(k) for k in range(1,r)),0)


if __name__=='__main__':
    unittest.main()
