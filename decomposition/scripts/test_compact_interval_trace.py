"""Compact interval sums, trace-dual extraction, and conditional recovery."""

from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from compact_interval_trace import (CompactIntervalTrace,describe_interval,evaluate_recipe,
                                    interval_recipe,recipe_polynomials,recover_from_half_bits,solve)
from frobenius_label_audit import SMALL
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import mul
from trace_weight_degree import pole_degree


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class CompactIntervalTraceTests(unittest.TestCase):
    def test_all_partial_sums_degrees_and_membership_bits(self):
        checks = 0
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            engine = CompactIntervalTrace(curve)
            field = engine.field
            total,current = field.ctx(0),engine.seed
            for m in range(curve.order+1):
                recipe = interval_recipe(curve,m,engine.normalization,Arithmetic(curve))
                self.assertEqual(evaluate_recipe(field,recipe),total)
                numerator,denominator = recipe_polynomials(curve,recipe)
                self.assertEqual(pole_degree(curve,numerator,denominator)[0],0 if m in (0,curve.order) else 2)
                for k in range(curve.order):
                    self.assertEqual(engine.bit(mul(k,curve.generator,curve.p,curve.a),m),int(k<m))
                    checks += 1
                total = (total+current) % field.modulus
                current = current.powmod(curve.p,field.modulus)
            self.assertEqual(engine.orbit_rank,curve.order)
        self.assertEqual(checks,2384)

    def test_every_small_scalar_recovered_with_query_bound(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            engine = CompactIntervalTrace(curve)
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                report = engine.query(target)
                self.assertEqual(report['status'],'recovered')
                self.assertEqual(report['certificate']['scalar'],k)
                self.assertLessEqual(report['half_bit_queries'],2*(curve.order-1).bit_length())
                self.assertEqual(report['query_coefficient_visits'],curve.order*report['half_bit_queries'])
                verify_certificate(curve,target,report['certificate'])

    def test_dual_trace_against_explicit_frobenius_sums(self):
        for curve in SMALL:
            engine = CompactIntervalTrace(curve)
            field = engine.field
            power = field.ctx(1)
            for expected in engine.functional:
                current = engine.dual*power % field.modulus
                total = field.ctx(0)
                for _ in range(curve.order):
                    total += current
                    current = current.powmod(curve.p,field.modulus)
                self.assertEqual(total,expected)
                power = power*field.base[0] % field.modulus

    def test_recipe_is_extension_free_and_normalization_handles_zero_trace(self):
        curve = SMALL[0]
        with patch('compact_interval_trace.LangFiber',side_effect=AssertionError('extension built')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')):
            report = describe_interval(curve,3)
        self.assertEqual(report['status'],'weight_described')
        self.assertIsNone(report['certificate'])
        self.assertEqual(report['normalization']['order_coefficient'],0)
        self.assertNotEqual(report['normalization']['b'],0)
        self.assertLess(report['miller_steps'],4*curve.order.bit_length())
        opposite = replace(curve,generator=(curve.generator[0],-curve.generator[1] % curve.p))
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')), \
             patch('lang_fiber_oracle.LangFiber.query',side_effect=AssertionError('orbit scan called')):
            result = solve(opposite,curve.generator)
        self.assertEqual(result['certificate']['scalar'],curve.order-1)

    def test_unknown_invalid_and_false_bits_do_not_forge_certificates(self):
        curve = SMALL[2]
        for value,reason in ((None,'membership_unknown'),(2,'invalid_membership_bit'),
                             (0.0,'invalid_membership_bit'),(0,'point_verification_failed')):
            report = recover_from_half_bits(curve,curve.generator,lambda point:value)
            self.assertEqual(report['status'],'unknown')
            self.assertEqual(report['reason'],reason)
            self.assertIsNone(report['certificate'])

    def test_invalid_inputs_and_degree_caps(self):
        curve = SMALL[0]
        engine = CompactIntervalTrace(curve)
        for m in (-1,curve.order+1,True,2.5):
            with self.assertRaises(ValueError):
                interval_recipe(curve,m,engine.normalization,Arithmetic(curve))
        with self.assertRaises(ValueError):
            engine.bit((0,0))
        with patch('compact_interval_trace.CompactIntervalTrace',side_effect=AssertionError('oversize allocation')):
            report = solve(curve,curve.generator,max_degree=curve.order-1)
        self.assertEqual((report['status'],report['reason']),('unknown','explicit_representation_limit'))
        for bound in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                solve(curve,curve.generator,max_degree=bound)


if __name__=='__main__':
    unittest.main()
