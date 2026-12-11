"""Exact interval decisions, independent products, witnesses, and charged setup."""

import importlib.util
from math import isqrt
import unittest
from unittest.mock import patch

from interval_norm_oracle import BudgetExpired,IntervalNorm,index_shape,solve_interval_norm
from interval_product import IntervalProduct
from relation_oracle import CURVES,Curve,verify_certificate
from signed_pair_search import quadratic_coefficients
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class IntervalNormTests(unittest.TestCase):
    def test_all_targets_and_lengths_including_integer_wraps(self):
        for curve in SMALL:
            for lower in (0,-3,curve.order+4,2**128+3):
                for length in range(1,curve.order+1):
                    engine = IntervalNorm(curve,lower,lower+length-1)
                    for k in range(curve.order):
                        target = mul(k,curve.generator,curve.p,curve.a)
                        result = engine.query(target)
                        expected = (k-lower) % curve.order<length
                        self.assertEqual(result['interval_membership'],expected)
                        self.assertEqual(result['status'],'recovered' if expected else 'absent')
                        if expected:
                            self.assertEqual(result['certificate']['scalar'],k)
                            self.assertTrue(verify_certificate(curve,target,result['certificate']))
                        else:
                            self.assertIsNone(result['certificate'])

    def test_resultant_identity_against_every_explicit_polynomial_value(self):
        # This O(r*p) diagnostic is not available to the oracle. Test all field
        # abscissae, including those without rational lifts, and degree drops.
        for curve in SMALL[1:]:
            for roots in range(1,(curve.order+1)//2):
                engine = IntervalNorm(curve,0,2*roots-1)
                explicit = [mul(n*engine.half % curve.order,curve.generator,curve.p,curve.a)[0]
                            for n in range(1,2*roots,2)]
                denominator = 1
                for x in engine.giants:
                    for y in engine.babies:
                        denominator = denominator*(x-y)**2 % curve.p
                self.assertNotEqual(denominator,0)
                for value in range(curve.p):
                    factors = [engine.ctx(quadratic_coefficients(curve,y,value)) for y in engine.babies]
                    norm = engine.product(factors,report={'query_product_multiplications':0})
                    predicted = int(engine.membership.resultant(norm))*pow(denominator,-1,curve.p) % curve.p
                    for x in engine.tail:
                        predicted = predicted*(value-x) % curve.p
                    direct = 1
                    for x in explicit:
                        direct = direct*(value-x) % curve.p
                    self.assertEqual(predicted,direct)

    def test_index_coverage_all_widths_and_record_floor(self):
        for roots in range(2,200):
            for width in range(1,roots//2+1):
                a,b,c = index_shape(roots,width)
                labels = [2*b*(2*i+1)+s*(2*j+1) for i in range(a) for j in range(b) for s in (-1,1)]
                labels += list(range(4*a*b+1,2*roots,2))
                self.assertEqual(sorted(labels),list(range(1,2*roots,2)))
                self.assertEqual(2*a*b+c,roots)
                self.assertGreaterEqual((a+b+c)**2,2*roots)
        curve = SMALL[-1]
        for width in range(1,((curve.order-1)//2)//2+1):
            engine = IntervalNorm(curve,0,curve.order-1,width)
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                self.assertEqual(engine.query(target)['certificate']['scalar'],k)
        a,b,c = index_shape(10**30)
        self.assertGreaterEqual((a+b+c)**2,2*10**30)

    def test_relation_erased_by_rational_product_is_recovered(self):
        curve = SMALL[1]
        target = mul(16,curve.generator,curve.p,curve.a)
        cancelled = IntervalProduct(curve,2,4).evaluate(target)
        self.assertEqual(cancelled['value'],12)
        self.assertIsNone(cancelled['interval_membership'])
        # Q+jG in {O,+G,-G}, j in [2,4], means k in [-5,-1].
        result = solve_interval_norm(curve,target,-5,-1)
        self.assertEqual(result['certificate']['scalar'],16)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        absent = solve_interval_norm(curve,mul(3,curve.generator,curve.p,curve.a),-5,-1)
        self.assertEqual(absent['status'],'absent')

    def test_expired_setup_or_query_never_means_absence(self):
        curve = SMALL[-1]
        target = mul(17,curve.generator,curve.p,curve.a)
        result = solve_interval_norm(curve,target,max_seconds=1e-12)
        self.assertEqual(result['status'],'unknown')
        self.assertIsNone(result['interval_membership'])
        engine = IntervalNorm(curve,0,curve.order-1)
        engine.deadline = 0
        self.assertEqual(engine.query(target)['status'],'unknown')
        engine.deadline = None
        with patch.object(engine,'product',side_effect=BudgetExpired):
            result = engine.query(target)
            self.assertEqual(result['status'],'unknown')
            self.assertIsNone(result['certificate'])

    def test_public_input_recovery_has_no_reference_log_or_full_interval_table(self):
        curve = CURVES[-1]
        # Use a known valid public coordinate from the frozen fixture file.
        import json
        from pathlib import Path
        instances = json.loads((Path(__file__).resolve().parents[1]/'data/eds_parity_instances.json').read_text())
        target = tuple(next(row['target'] for row in instances if row['curve']['order']==curve.order))
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference log called')):
            result = solve_interval_norm(curve,target)
        self.assertEqual(result['status'],'recovered')
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        self.assertGreaterEqual(result['index_records']**2,curve.order-1)
        self.assertLess(result['index_records'],4*isqrt(curve.order))
        self.assertLessEqual(result['norm_degree'],2*result['baby_records'])
        self.assertEqual(result['gcd_degree'],1)

    def test_invalid_inputs_and_tampered_certificates(self):
        curve = SMALL[1]
        for lower,upper in ((2,1),(0,curve.order),(False,3),(1.5,3)):
            with self.assertRaises(ValueError):
                IntervalNorm(curve,lower,upper)
        for width in (0,-1,1.5,True,100):
            with self.assertRaises(ValueError):
                IntervalNorm(curve,0,curve.order-1,width)
        for budget in (0,-1,True,float('nan'),float('inf'),'2'):
            with self.assertRaises(ValueError):
                solve_interval_norm(curve,curve.generator,max_seconds=budget)
        with self.assertRaises(ValueError):
            solve_interval_norm(curve,(0,0))
        result = solve_interval_norm(curve,curve.generator)
        result['certificate']['scalar'] = 2
        with self.assertRaises(ValueError):
            verify_certificate(curve,curve.generator,result['certificate'])


if __name__=='__main__':
    unittest.main()
