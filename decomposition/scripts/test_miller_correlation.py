"""A short correlation evaluator checked against expanded, independent data."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from audit_miller_correlation import (ANOMALOUS,SMALL,audit_curve,expanded_coefficient,
                                      reference_slope)
from miller_correlation import evaluate_correlation,first_coefficient
from relation_oracle import Arithmetic,Curve,read_instance
from toy_experiment import add,mul


class MillerCorrelationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
    def test_explicit_extension_traces_and_all_addition_laws(self):
        correlations,pairs = 0,0
        for curve in SMALL+(ANOMALOUS,):
            report = audit_curve(curve)
            by_scalar = {row['reference_scalar']:row['result'] for row in report['rows']}
            for k,result in by_scalar.items():
                opposite = by_scalar[curve.order-k]
                self.assertEqual(result['centered_correlation'],opposite['centered_correlation'])
                self.assertEqual((result['first_laurent_coefficient']+
                                  opposite['first_laurent_coefficient']) % curve.p,0)
                self.assertIsNone(result['certificate'])
                self.assertLess(result['miller_steps'],2*curve.order.bit_length())
            correlations += len(report['rows'])
            pairs += report['cocycle_pairs']
            if curve.order!=curve.p:
                self.assertGreater(report['nonzero_additivity_defects'],0)
                self.assertFalse(report['anomalous_control_scalars'])
            else:
                self.assertEqual(report['anomalous_control_scalars'],list(range(curve.order)))
        self.assertEqual((correlations,pairs),(72,2308))

    @unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
    def test_binary_coefficient_against_expanded_linear_chain_through_infinity(self):
        for curve in SMALL+(ANOMALOUS,):
            for index in range(1,2*curve.order+2):
                coefficient,endpoint,_ = first_coefficient(curve,curve.generator,index,Arithmetic(curve))
                expanded = expanded_coefficient(curve,curve.generator,index)
                self.assertEqual(coefficient,expanded['coefficient'])
                self.assertEqual(endpoint,mul(index,curve.generator,curve.p,curve.a))

    def test_public_path_needs_no_extension_or_reference_logarithm(self):
        fixtures = json.loads((Path(__file__).resolve().parents[1]/'data/interval_norm_instances.json').read_text())
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')), \
             patch('lang_fiber_oracle.LangFiber',side_effect=AssertionError('extension constructed')), \
             patch('audit_miller_correlation.expanded_coefficient',side_effect=AssertionError('function expanded')), \
             patch('audit_miller_correlation.field_correlation',side_effect=AssertionError('explicit trace called')):
            for instance in fixtures:
                curve,Q = read_instance(instance)
                result = evaluate_correlation(curve,Q)
                g = evaluate_correlation(curve,curve.generator)['first_laurent_coefficient']
                total = add(Q,curve.generator,curve.p,curve.a)
                combined = evaluate_correlation(curve,total)['first_laurent_coefficient'] if total else 0
                self.assertEqual((combined-result['first_laurent_coefficient']-g) % curve.p,
                                 -curve.order*reference_slope(curve,Q,curve.generator) % curve.p)
                self.assertEqual(result['status'],'feature_evaluated')
                self.assertIsNone(result['certificate'])
                self.assertLess(result['miller_steps'],2*curve.order.bit_length())

    def test_nonanomalous_ratio_is_rejected_by_full_point_comparison(self):
        curve = SMALL[2]
        Q = mul(2,curve.generator,curve.p,curve.a)
        c1 = evaluate_correlation(curve,curve.generator)['first_laurent_coefficient']
        c2 = evaluate_correlation(curve,Q)['first_laurent_coefficient']
        self.assertEqual((c1,c2),(23,6))
        ratio = c2*pow(c1,-1,curve.p) % curve.p
        self.assertEqual(ratio,7)
        self.assertNotEqual(mul(ratio,curve.generator,curve.p,curve.a),Q)

    def test_anomalous_control_is_additive_and_recovers_all_finite_scalars(self):
        curve = ANOMALOUS
        c1 = evaluate_correlation(curve,curve.generator)['first_laurent_coefficient']
        self.assertEqual(c1,4)
        for k in range(1,curve.order):
            Q = mul(k,curve.generator,curve.p,curve.a)
            coefficient = evaluate_correlation(curve,Q)['first_laurent_coefficient']
            candidate = coefficient*pow(c1,-1,curve.p) % curve.p
            self.assertEqual(candidate,k)
            self.assertEqual(mul(candidate,curve.generator,curve.p,curve.a),Q)

    def test_invalid_inputs(self):
        for target in (None,(0,0),(-1,2)):
            with self.assertRaises(ValueError):
                evaluate_correlation(SMALL[1],target)
        with self.assertRaises(ValueError):
            evaluate_correlation(Curve(13,0,1,3,(0,1)),(0,1))


if __name__=='__main__':
    unittest.main()
