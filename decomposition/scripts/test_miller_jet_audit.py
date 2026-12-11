"""Exact compact-function derivatives, removable factors, and label degree."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from miller_jet_audit import (endpoint_kernel,local_factor,miller_jet,
                              predicted_log_derivative,scalar_label_polynomials,
                              symbolic_miller_identity,y_series)
from relation_oracle import Curve,read_instance
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class MillerJetTests(unittest.TestCase):
    def test_all_regular_subgroup_targets_including_removable_intermediate_factors(self):
        total,regularized,tangents = 0,0,0
        for curve in SMALL:
            points = [mul(k,curve.generator,curve.p,curve.a) for k in range(curve.order)]
            for n in list(range(2,curve.order))+[curve.order+1]:
                endpoint = points[n % curve.order]
                for target in points[1:]:
                    if target in (curve.generator,endpoint):
                        continue
                    result = miller_jet(curve,target,n)
                    self.assertEqual(result['logarithmic_derivative'],predicted_log_derivative(curve,n,target))
                    self.assertNotEqual(result['value'],0)
                    self.assertEqual(result['local_valuation'],0)
                    self.assertEqual(result['negative_log_coefficients'],[0,0])
                    self.assertLess(result['miller_steps'],2*n.bit_length())
                    if n==curve.order+1 or n % curve.p==0:
                        self.assertEqual(result['generator_derivative'],0)
                    total += 1
                    regularized += result['regularized_factors']
                    tangents += result['tangent_factors_regularized']
        self.assertEqual((total,regularized,tangents),(1995,1088,153))

    @unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
    def test_symbolic_first_and_second_derivative_identities_over_function_field(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            for n in list(range(1,curve.order))+[curve.order+1]:
                result = symbolic_miller_identity(curve,n)
                self.assertTrue(result['first_derivative_identity'])
                if n==curve.order+1:
                    self.assertTrue(result['second_derivative_identity'])
                else:
                    self.assertIsNone(result['second_derivative_identity'])

    @unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
    def test_scalar_label_function_degree_and_unique_wraparound_defect(self):
        for curve in SMALL:
            report = scalar_label_polynomials(curve)
            self.assertEqual(report['pole_degree'],curve.order)
            self.assertGreaterEqual(2*report['pole_degree'],curve.order-1)
            h = (curve.order-1)//2
            self.assertEqual(report['values'][0],0)
            self.assertEqual([i for i,x in enumerate(report['translation_defects']) if x],[h])
            self.assertEqual(report['translation_defects'][h],-curve.order % curve.p)
            self.assertEqual(report['proved_lower_bound'],h)
        anomalous = scalar_label_polynomials(Curve(7,0,5,7,(3,2)))
        self.assertIsNone(anomalous['proved_lower_bound'])
        self.assertFalse(any(anomalous['translation_defects']))

    def test_public_miller_path_has_no_logarithm_or_expanded_polynomial_oracle(self):
        path = Path(__file__).resolve().parents[1]/'data/interval_norm_instances.json'
        fixtures = json.loads(path.read_text())
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')), \
             patch('miller_jet_audit.scalar_label_polynomials',side_effect=AssertionError('full kernel expanded')), \
             patch('miller_jet_audit.symbolic_miller_identity',side_effect=AssertionError('symbolic diagnostic called')):
            for instance in fixtures:
                curve,target = read_instance(instance)
                result = miller_jet(curve,target)
                self.assertEqual(result['index'],curve.order+1)
                self.assertEqual(result['generator_derivative'],0)
                self.assertEqual(result['logarithmic_derivative'],0)
                self.assertLess(result['miller_steps'],2*(curve.order+1).bit_length())

    def test_local_series_and_invalid_inputs(self):
        for curve in SMALL:
            for k in range(1,curve.order):
                Q = mul(k,curve.generator,curve.p,curve.a)
                series = y_series(curve,Q)
                square = [sum(series[i]*series[n-i] for i in range(n+1)) % curve.p for n in range(5)]
                self.assertEqual(square,[Q[1]**2 % curve.p,(3*Q[0]**2+curve.a) % curve.p,
                                         3*Q[0] % curve.p,1,0])
        curve = SMALL[1]
        target = mul(3,curve.generator,curve.p,curve.a)
        for n in (0,-1,True,2.5,curve.order,curve.order+2):
            with self.assertRaises(ValueError):
                miller_jet(curve,target,n)
        for Q in (None,(0,0),curve.generator):
            with self.assertRaises(ValueError):
                miller_jet(curve,Q)
        with self.assertRaises(ValueError):
            miller_jet(curve,target,3)
        with self.assertRaises(ValueError):
            endpoint_kernel(curve,target,target)
        with self.assertRaises(ValueError):
            local_factor([0,0,0,1,0],[1],curve.p)
        identity = miller_jet(curve,curve.generator,1)
        self.assertEqual((identity['value'],identity['generator_derivative']),(1,0))


if __name__=='__main__':
    unittest.main()
