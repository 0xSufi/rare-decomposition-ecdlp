"""Exact tests of the specified rational Miller-circuit spaces."""

import importlib.util
import unittest

from audit_miller_correlation import reference_slope
from frobenius_label_audit import FrobeniusLabels,SMALL
from relation_oracle import Curve
from toy_experiment import add
from trace_weight_circuit_audit import (audit_curve,circuit_features,normalized_miller,
                                         rational_fit)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class TraceWeightCircuitTests(unittest.TestCase):
    def test_miller_integer_indices_against_independent_linear_chain(self):
        for curve in SMALL:
            field = FrobeniusLabels(curve).field
            X,Y = field.base
            L = field.modulus
            for index in (1,2,curve.p,curve.order-1,curve.order,curve.order+1,2*curve.order+1):
                value,current = field.ctx(1),curve.generator
                for _ in range(1,index):
                    S = add(current,curve.generator,curve.p,curve.a)
                    if current is None:
                        factor = field.ctx(1)
                    elif S is None:
                        factor = X-current[0]
                    else:
                        slope = reference_slope(curve,current,curve.generator)
                        factor = (-(Y-current[1]-slope*(X-current[0]))
                                  *(X-S[0]).inverse_mod(L)) % L
                    value,current = value*factor % L,S
                actual,steps = normalized_miller(field,index)
                self.assertEqual(actual,value)
                self.assertLessEqual(steps,2*index.bit_length()-2)
            M = normalized_miller(field,curve.order)[0]
            self.assertEqual(normalized_miller(field,curve.order+1)[0],M)
            self.assertEqual(normalized_miller(field,2*curve.order+1)[0],M*M % L)

    def test_exact_rational_fit_positive_negative_and_dependent_features(self):
        field = FrobeniusLabels(SMALL[1]).field
        one,zero = field.ctx(1),field.ctx(0)
        M = normalized_miller(field,field.curve.order)[0]
        features = [('zero',zero),('one',one),('M',M),('twice_M',2*M),('one_again',one)]
        represented = rational_fit(field,M,features)
        self.assertEqual(represented['span_dimension'],2)
        self.assertEqual(represented['status'],'represented')
        self.assertFalse(represented['dimension_forces_representation'])
        self.assertEqual(represented['basis_indices'],[1,2])
        # M has prime field degree 19. M^2 cannot be a degree-one quotient
        # in M, since this would give a nonzero polynomial of degree <=3.
        square = M*M % field.modulus
        excluded = rational_fit(field,square,features)
        self.assertEqual(excluded['status'],'excluded')
        self.assertEqual(excluded['quotient_matrix_rank'],4)
        self.assertEqual(rational_fit(field,square,features+[('square',square)])['status'],'represented')
        self.assertEqual(rational_fit(field,zero,[('zero',zero)])['status'],'excluded')

    def test_signed_shift_features_are_actual_frobenius_conjugates(self):
        for curve in SMALL:
            field = FrobeniusLabels(curve).field
            features,grammar = circuit_features(field,4)
            values = dict(features)
            M = values['order:0']
            self.assertEqual(values['order_shift_plus:0'],M.powmod(curve.p,field.modulus))
            self.assertEqual(values['order_shift_minus:0'].powmod(curve.p,field.modulus),M)
            self.assertEqual(values['order_inverse:0']*M % field.modulus,field.ctx(1))
            self.assertEqual(len(features),4*grammar['seed_count'])
            for recipe in grammar['seed_recipes']:
                self.assertLessEqual(recipe['miller_steps'],2*recipe['index'].bit_length()-2)

    def test_small_curve_fit_and_dual_pairing_audits(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            report = audit_curve(curve)
            self.assertEqual(report['status'],'audited')
            self.assertEqual(report['positive_control']['status'],'represented')
            self.assertEqual(report['families'][-1]['result']['status'],'represented')
            self.assertTrue(report['families'][-1]['result']['dimension_forces_representation'])
            self.assertEqual(report['dual_pairing_checks'],0 if curve.p==curve.order else curve.order)
            self.assertEqual(report['half_interval_checks'],report['dual_pairing_checks'])
            self.assertEqual(report['half_interval_applicable'],curve.p!=curve.order)
            if curve.p==curve.order:
                self.assertIsNone(report['half_interval_weight'])
                self.assertIsNone(report['families'][0]['half_interval_result'])
            else:
                self.assertEqual(report['families'][-1]['half_interval_result']['status'],'represented')
            if curve.order==43:
                self.assertEqual(report['families'][0]['result']['status'],'excluded')

    def test_dimension_forced_representation_is_flagged(self):
        engine = FrobeniusLabels(SMALL[1])
        field = engine.field
        X = field.base[0]
        features = [(str(i),X**i % field.modulus) for i in range(10)]
        result = rational_fit(field,engine.weight,features)
        self.assertEqual(result['status'],'represented')
        self.assertTrue(result['dimension_forces_representation'])
        witness = result['witness']
        A,B = field.ctx(witness['numerator_value']),field.ctx(witness['denominator_value'])
        self.assertTrue(B)
        self.assertEqual(A,engine.weight*B % field.modulus)

    def test_invalid_parameters_are_rejected(self):
        field = FrobeniusLabels(SMALL[0]).field
        for index in (0,-1,True,2.5):
            with self.assertRaises(ValueError):
                normalized_miller(field,index)
        for bound in (0,-1,True,2.5,9):
            with self.assertRaises(ValueError):
                circuit_features(field,bound)
        with self.assertRaises(ValueError):
            rational_fit(field,field.ctx(1),[])


if __name__=='__main__':
    unittest.main()
