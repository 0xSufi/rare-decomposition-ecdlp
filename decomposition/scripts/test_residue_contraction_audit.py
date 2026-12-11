"""Boundary contraction, normalized cocycles, and the global obstruction."""

from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from frobenius_label_audit import SMALL
from lang_fiber_oracle import LangFiber,new_stats
from relation_oracle import Arithmetic,Curve
from residue_contraction_audit import (boundary_trace,census,describe_ratio,evaluate_ratio,
                                       expanded_section,ratio_recipe)
from toy_experiment import mul


CASES = SMALL+(Curve(19,2,10,17,(3,9)),)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class ResidueContractionTests(unittest.TestCase):
    def test_all_small_boundary_traces_sections_and_weighted_identities(self):
        reports = [census(curve) for curve in CASES]
        self.assertEqual(sum(r['boundary_checks'] for r in reports),10536)
        self.assertEqual(sum(r['weighted_checks'] for r in reports),2634)
        self.assertEqual(sum(r['ratio_checks'] for r in reports),86)
        for report in reports:
            self.assertEqual(report['section_pole_degree'],report['curve']['order'])
            self.assertEqual(report['section_at_infinity'],1)
            self.assertEqual(report['section_at_lang'],0)
            self.assertTrue(report['reciprocal_derivative_checked'])

    def test_norms_and_cocycle_on_a_different_fiber(self):
        for curve in CASES:
            other = replace(curve,generator=mul(2,curve.generator,curve.p,curve.a))
            field = LangFiber(other)
            L,ctx = field.modulus,field.ctx
            points = [mul(j,curve.generator,curve.p,curve.a) for j in range(curve.order)]
            cache = {}
            recipes = [ratio_recipe(curve,P,cache=cache) for P in points]
            values = [evaluate_ratio(field,recipe) for recipe in recipes]
            for value in values:
                current,total = value,ctx(1)
                for _ in range(curve.order):
                    total = total*current % L
                    current = current.powmod(curve.p,L)
                self.assertEqual(total,ctx(1))
            for j,Q in enumerate(points):
                shifted = field.translate(field.base,Q,new_stats())
                for i,recipe in enumerate(recipes):
                    product = evaluate_ratio(field,recipe,shifted)*values[j] % L
                    self.assertEqual(product,values[(i+j) % curve.order])

    def test_section_is_nonzero_off_the_selected_fiber(self):
        for curve in CASES:
            other = replace(curve,generator=mul(2,curve.generator,curve.p,curve.a))
            field = LangFiber(other)
            (A,C),D,recipes = expanded_section(curve,field.ctx)
            value = (A+field.base[1]*C)*D.inverse_mod(field.modulus) % field.modulus
            self.assertTrue(value)
            total = sum((evaluate_ratio(field,recipe) for recipe in recipes),field.ctx(0)) % field.modulus
            self.assertEqual(value,total)
            self.assertEqual(A.leading_coefficient(),D.leading_coefficient())
            self.assertLess(2*C.degree()+3,2*D.degree())

    def test_boundary_value_does_not_determine_the_interval_bit(self):
        curve = SMALL[2]
        h = (curve.order-1)//2
        inside = boundary_trace(curve,curve.generator,h)
        outside = boundary_trace(curve,mul(h+1,curve.generator,curve.p,curve.a),h)
        self.assertEqual(inside['value'],0)
        self.assertEqual(outside['value'],0)
        for m in range(1,curve.order):
            values = [boundary_trace(curve,mul(k,curve.generator,curve.p,curve.a),m)['value']
                      for k in range(curve.order)]
            self.assertEqual(sum(v!=0 for v in values),2)
        self.assertIsNone(inside['certificate'])

    def test_public_recipes_construct_no_extension_and_handle_sign(self):
        curve = SMALL[2]
        with patch('residue_contraction_audit.CompactIntervalTrace',side_effect=AssertionError('dual constructed')), \
             patch('lang_fiber_oracle.LangFiber',side_effect=AssertionError('field constructed')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')):
            for point in (None,curve.generator,Arithmetic(curve).neg(curve.generator)):
                report = describe_ratio(curve,point)
                self.assertEqual(report['status'],'residue_ratio_described')
                self.assertIsNone(report['certificate'])
            result = boundary_trace(curve,Arithmetic(curve).neg(curve.generator),3)
            self.assertEqual(result['value'],1)
            self.assertIsNone(result['certificate'])
            self.assertEqual(boundary_trace(curve,None,3,-1)['value'],
                             boundary_trace(curve,None,3,100*curve.order-1)['value'])
        opposite = replace(curve,generator=Arithmetic(curve).neg(curve.generator))
        report = census(opposite,False)
        self.assertEqual(report['ratio_checks'],curve.order)

    def test_invalid_inputs_are_rejected(self):
        curve = SMALL[0]
        for length in (-1,curve.order+1,True,1.5):
            with self.assertRaises(ValueError):
                boundary_trace(curve,curve.generator,length)
        for shift in (False,1.5):
            with self.assertRaises(ValueError):
                boundary_trace(curve,curve.generator,1,shift)
        with self.assertRaises(ValueError):
            describe_ratio(curve,(0,0))
        anomalous = Curve(7,0,5,7,(3,2))
        with self.assertRaises(ValueError):
            boundary_trace(anomalous,anomalous.generator,2)
        with self.assertRaises(ValueError):
            describe_ratio(anomalous,anomalous.generator)


if __name__=='__main__':
    unittest.main()
