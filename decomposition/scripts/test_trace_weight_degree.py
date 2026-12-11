"""Rational degree certificates, including common zeros and short circuits."""

import importlib.util
import unittest

from audit_miller_correlation import reference_slope
from frobenius_label_audit import FrobeniusLabels,SMALL
from relation_oracle import Curve
from toy_experiment import add
from trace_weight_degree import (at_lang,audit_curve,certify_weight,miller_control,
                                  pole_degree,quotient_system,rr_basis)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class TraceWeightDegreeTests(unittest.TestCase):
    def test_minimum_degree_certificates_for_actual_scalar_label_weights(self):
        for curve,degree in zip(SMALL+(Curve(7,0,5,7,(3,2)),),(3,10,22,4)):
            report = audit_curve(curve)
            certificate = report['label_weight']
            self.assertEqual(certificate['certified_minimum_degree'],degree)
            self.assertEqual(certificate['status'],'minimum_certified')
            self.assertEqual(certificate['initial_nullity'],1)
            self.assertIn(certificate['minimum_checks'][0]['nullity'],(0,1))
            self.assertFalse(report['miller_control']['affine_weight_fit'])
            self.assertLess(report['miller_control']['miller_steps'],2*curve.order.bit_length())

    def test_generic_fiber_degree_cancels_all_common_finite_zeros(self):
        engine = FrobeniusLabels(SMALL[1])
        curve,ctx = engine.curve,engine.field.ctx
        X,zero,one = ctx([0,1]),ctx(0),ctx(1)
        g,y = curve.generator
        cases = [((X,zero),(one,zero),2),((zero,one),(one,zero),3),
                 ((ctx(y),one),(X-g,zero),2),((one,zero),(X,zero),2),
                 ((X**curve.p,zero),(one,zero),2*curve.p),
                 ((X,zero),(X,zero),0),((zero,zero),(one,zero),0)]
        for numerator,denominator,expected in cases:
            self.assertEqual(pole_degree(curve,numerator,denominator)[0],expected)
            # Multiply both by Y, which adds branch-point common zeros.
            cubic = X**3+curve.a*X+curve.b
            scaled_num = cubic*numerator[1],numerator[0]
            scaled_den = cubic*denominator[1],denominator[0]
            self.assertEqual(pole_degree(curve,scaled_num,scaled_den)[0],expected)

    def test_known_low_degree_elements_get_exact_global_minima(self):
        engine = FrobeniusLabels(SMALL[2])
        field = engine.field
        X,Y = field.base
        g,y = engine.curve.generator
        kernel = (Y+y)*(X-g).inverse_mod(field.modulus) % field.modulus
        for value,degree in ((field.ctx(0),0),(field.ctx(2),0),(X,2),(Y,3),(kernel,2)):
            certificate = certify_weight(field,value)
            self.assertEqual(certificate['certified_minimum_degree'],degree)
            numerator = tuple(field.ctx(q) for q in certificate['numerator'])
            denominator = tuple(field.ctx(q) for q in certificate['denominator'])
            self.assertEqual(at_lang(field,numerator),value*at_lang(field,denominator) % field.modulus)

    def test_short_miller_control_against_independent_expanded_linear_chain(self):
        for curve in SMALL:
            engine = FrobeniusLabels(curve)
            field = engine.field
            ctx = field.ctx
            X,zero,one = ctx([0,1]),ctx(0),ctx(1)
            cubic = X**3+curve.a*X+curve.b
            A,B,D = one,zero,one
            P = current = curve.generator
            for _ in range(1,curve.order):
                S = add(current,P,curve.p,curve.a)
                if S is None:
                    A,B = A*(X-P[0]),B*(X-P[0])
                else:
                    slope = reference_slope(curve,current,P)
                    line = -current[1]-slope*(X-current[0])
                    A,B,D = -(A*line+cubic*B),-(A+B*line),D*(X-S[0])
                current = S
            explicit = at_lang(field,(A,B))*at_lang(field,(D,zero)).inverse_mod(field.modulus) % field.modulus
            value,steps = miller_control(field)
            self.assertEqual(value,explicit)
            self.assertEqual(pole_degree(curve,(A,B),(D,zero))[0],curve.order)
            self.assertLess(steps,2*curve.order.bit_length())

    def test_basis_poles_and_evaluation_injectivity(self):
        from flint import nmod_mat
        field = FrobeniusLabels(SMALL[1]).field
        for degree in range(field.curve.order):
            basis = rr_basis(field.ctx,degree)
            self.assertEqual(len(basis),max(1,degree))
            values = [at_lang(field,b) for b in basis]
            matrix = nmod_mat([[int(v[j]) for v in values] for j in range(field.curve.order)],field.curve.p)
            self.assertEqual(matrix.rank(),len(basis))

    def test_invalid_bounds_and_zero_denominators(self):
        engine = FrobeniusLabels(SMALL[0])
        field = engine.field
        for degree in (-1,True,2.5):
            with self.assertRaises(ValueError):
                rr_basis(field.ctx,degree)
        for degree in (-1,field.curve.order):
            with self.assertRaises(ValueError):
                quotient_system(field,engine.weight,degree)
        with self.assertRaises(ValueError):
            pole_degree(field.curve,(field.ctx(1),field.ctx(0)),(field.ctx(0),field.ctx(0)))


if __name__=='__main__':
    unittest.main()
