"""Independent regularization, boundary relations, and lost interior witnesses."""

import unittest
from unittest.mock import patch

from eds_public_audit import perfect_value
from interval_product import IntervalProduct,product_divisor,scan_regularized_product
from relation_oracle import CURVES,Curve,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class IntervalProductTests(unittest.TestCase):
    def test_every_small_target_and_interval_length_with_exact_hit_counts(self):
        for curve in SMALL:
            r = curve.order
            for length in range(1,r-2):
                engine = IntervalProduct(curve,2,length+1)
                hits,boundaries,cancelled = 0,0,0
                for k in range(r):
                    target = mul(k,curve.generator,curve.p,curve.a)
                    compact = engine.evaluate(target)
                    direct = scan_regularized_product(curve,target,2,length+1)
                    self.assertEqual((compact['status'],compact['value']),
                                     (direct['status'],direct['value']))
                    hits += direct['interval_membership']
                    if compact['boundary_certificate']:
                        boundaries += 1
                        certificate = compact['boundary_certificate']
                        self.assertEqual(certificate['scalar'],k)
                        self.assertTrue(verify_certificate(curve,target,certificate))
                    else:
                        self.assertIsNone(compact['interval_membership'])
                        cancelled += direct['interval_membership']
                    for witness in direct['witnesses']:
                        self.assertEqual(witness['scalar'],k)
                self.assertEqual(hits,length+2)
                self.assertEqual(boundaries,3 if length==1 else 4)
                self.assertEqual(cancelled,max(0,length-2))

    def test_arbitrary_integer_translations_and_phi_endpoint_formula(self):
        curve = SMALL[1]
        r,p = curve.order,curve.p
        c = perfect_value(curve,curve.generator)
        for lower in (-2*r-3,-1,0,1,2,r+3,2**128+3):
            for length in (1,2,5,r-3):
                upper = lower+length-1
                engine = IntervalProduct(curve,lower,upper)
                for k in range(r):
                    target = mul(k,curve.generator,p,curve.a)
                    compact = engine.evaluate(target)
                    direct = scan_regularized_product(curve,target,lower,upper)
                    self.assertEqual((compact['status'],compact['value']),
                                     (direct['status'],direct['value']))
                    phi = lambda j: perfect_value(curve,mul((k+j) % r,curve.generator,p,curve.a))
                    denominator = phi(lower)*phi(upper) % p
                    if denominator:
                        expected = pow(c,-2*length,p)*phi(lower-1)*phi(upper+1)*pow(denominator,-1,p) % p
                        self.assertEqual(compact['value'],expected)
                    else:
                        self.assertEqual(compact['status'],'pole')

    def test_nonzero_regularized_product_is_not_absence(self):
        curve = SMALL[1]
        target = mul(16,curve.generator,curve.p,curve.a)
        compact = IntervalProduct(curve,2,4).evaluate(target)
        direct = scan_regularized_product(curve,target,2,4)
        self.assertEqual(compact['status'],'regular')
        self.assertNotEqual(compact['value'],0)
        self.assertIsNone(compact['interval_membership'])
        self.assertIsNone(compact['boundary_certificate'])
        self.assertEqual([row['multiple'] for row in direct['witnesses']],[-1,0,1])
        self.assertEqual(direct['valuation'],0)
        self.assertTrue(direct['interval_membership'])

    def test_removable_line_intersection_vertical_lines_and_tangency(self):
        curve = SMALL[2]
        engine = IntervalProduct(curve,2,6)
        target = mul(8,curve.generator,curve.p,curve.a)
        result = engine.evaluate(target)
        self.assertTrue(result['removable_line_intersection'])
        self.assertEqual(result['value'],scan_regularized_product(curve,target,2,6)['value'])
        vertical = IntervalProduct(curve,2,curve.order-2)
        self.assertEqual(vertical.numerator_line[1],0)
        self.assertEqual(vertical.denominator_line[1],0)
        self.assertEqual(vertical.evaluate(None)['value'],
                         scan_regularized_product(curve,None,2,curve.order-2)['value'])
        tangent = IntervalProduct(curve,2,2)
        for k in range(curve.order):
            target = mul(k,curve.generator,curve.p,curve.a)
            self.assertEqual(tangent.evaluate(target)['value'],
                             scan_regularized_product(curve,target,2,2)['value'])

    def test_divisor_cancellation_and_no_hidden_scan_in_public_evaluator(self):
        for r in (7,19,43):
            for length in range(1,r-2):
                divisor = product_divisor(2,length+1,r)
                self.assertEqual(sum(v for v in divisor.values() if v>0),2)
                self.assertEqual(sum(v for v in divisor.values() if v<0),-2)
                self.assertEqual(sum(k*v for k,v in divisor.items()) % r,0)
                self.assertLessEqual(len(divisor),4)
        curve = CURVES[-1]
        length = (curve.order-1)//2
        with patch('interval_product.scan_regularized_product',side_effect=AssertionError('hidden scan')):
            with patch('interval_product.product_divisor',side_effect=AssertionError('hidden divisor scan')):
                engine = IntervalProduct(curve,2,length+1)
                result = engine.evaluate(curve.generator)
        self.assertLess(engine.recurrence_steps,12*(length+2).bit_length())
        self.assertLess(engine.setup_group_additions,20*curve.order.bit_length())
        self.assertIsNone(result['interval_membership'])

    def test_invalid_intervals_and_points(self):
        curve = SMALL[1]
        for lower,upper in ((3,2),(2,curve.order-1),(1.5,4),(False,3)):
            with self.assertRaises(ValueError):
                IntervalProduct(curve,lower,upper)
        with self.assertRaises(ValueError):
            IntervalProduct(curve,2,4).evaluate((0,0))
        with self.assertRaises(ValueError):
            scan_regularized_product(curve,(0,0),2,4)


if __name__=='__main__':
    unittest.main()
