"""Independent division coordinates, affine jets, and missing derivative checks."""

import unittest

from kernel_jet_audit import (Dual,division_point_jet,evaluate_kernel_jet,jet_add,
                              lift_point,polynomial_at_generator,recover_from_supplied_jet)
from relation_oracle import CURVES,Curve,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class KernelJetTests(unittest.TestCase):
    def test_dual_ring_and_inversion(self):
        for p in (5,13):
            for a in range(p):
                for b in range(p):
                    x = Dual(a,b,p)
                    self.assertEqual(x*x,Dual(a*a,2*a*b,p))
                    self.assertEqual(x**0,1)
                    self.assertEqual(x**p,Dual(a,0,p))
                    self.assertEqual((x+3)-3,x)
                    if a:
                        self.assertEqual(x*x**-1,1)
                        self.assertEqual(x/x,1)
                        self.assertEqual(pow(x,-2,p),x**-1*x**-1)
                    else:
                        with self.assertRaises(ZeroDivisionError):
                            x**-1
        with self.assertRaises(ValueError):
            Dual(1,2,5)+Dual(1,2,7)

    def test_division_coordinates_against_independent_group_differentials(self):
        for curve in SMALL:
            for n in range(-curve.order,2*curve.order):
                if n % curve.order==0:
                    continue
                point = mul(n % curve.order,curve.generator,curve.p,curve.a)
                for tangent in (0,1,2):
                    jet,_ = division_point_jet(curve,n,tangent)
                    self.assertEqual((jet[0].value,jet[1].value),point)
                    self.assertEqual(jet,lift_point(curve,point,n*tangent))
        curve = CURVES[-1]
        n = 2**256+12345
        jet,steps = division_point_jet(curve,n)
        point = mul(n % curve.order,curve.generator,curve.p,curve.a)
        self.assertEqual(jet,lift_point(curve,point,n))
        self.assertLess(steps,16*n.bit_length())

    def test_affine_dual_arithmetic_matches_division_polynomial_jets(self):
        for curve in SMALL:
            G = lift_point(curve,curve.generator)
            point = G
            for n in range(1,curve.order):
                expected,_ = division_point_jet(curve,n)
                self.assertEqual(point,expected)
                x,y = point
                self.assertEqual(y*y-x**3-curve.a*x-curve.b,0)
                if n+1<curve.order:
                    point = jet_add(curve,point,G)
            with self.assertRaises(ValueError):
                jet_add(curve,point,G)

    def test_all_small_targets_and_conditional_recovery(self):
        for curve in SMALL:
            coefficients = polynomial_at_generator(curve,range(1,(curve.order+1)//2))
            for k in range(1,curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                jet = evaluate_kernel_jet(curve,target)
                result = recover_from_supplied_jet(curve,target,jet)
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertTrue(verify_certificate(curve,target,result['certificate']))
                signed = k if k<=(curve.order-1)//2 else k-curve.order
                self.assertEqual(result['residue_mod_p'],signed % curve.p)
                self.assertLessEqual(len(result['signed_candidates']),2)
                dx = sum(i*c*pow(target[0],i-1,curve.p) for i,c in enumerate(coefficients) if i) % curve.p
                self.assertEqual(jet['x_derivative'],dx)
                self.assertEqual(jet['generator_derivative'],-2*signed*target[1]*dx % curve.p)
                self.assertEqual(jet['factors'],(curve.order-1)//2)

    def test_identical_kernel_polynomials_have_different_generator_derivatives(self):
        curve = SMALL[1]
        half = polynomial_at_generator(curve,range(1,10))
        odd = polynomial_at_generator(curve,range(1,19,2))
        self.assertEqual(half,odd)
        target = (2,7)
        first = evaluate_kernel_jet(curve,target)
        second = evaluate_kernel_jet(curve,target,'odd')
        self.assertEqual((first['value'],first['x_derivative'],first['generator_derivative']),(0,2,9))
        self.assertEqual((second['value'],second['x_derivative'],second['generator_derivative']),(0,2,8))
        for substituted in (dict(first,generator_derivative=0),dict(second,labels='half')):
            with self.assertRaises(ValueError):
                recover_from_supplied_jet(curve,target,substituted)

    def test_reducing_indices_mod_r_loses_the_tangent_and_anomalous_control(self):
        for curve in SMALL:
            first,_ = division_point_jet(curve,2)
            shifted,_ = division_point_jet(curve,2+curve.order)
            self.assertEqual((first[0].value,first[1].value),(shifted[0].value,shifted[1].value))
            self.assertNotEqual(first[0].linear,shifted[0].linear)
            self.assertEqual((shifted[0].linear-first[0].linear) % curve.p,
                             2*curve.order*first[1].value % curve.p)
        anomalous = Curve(7,0,5,7,(3,2))
        anomalous.validate()
        first,_ = division_point_jet(anomalous,2)
        shifted,_ = division_point_jet(anomalous,9)
        self.assertEqual(first,shifted)
        for k in range(1,7):
            target = mul(k,anomalous.generator,7,0)
            half = evaluate_kernel_jet(anomalous,target)
            odd = evaluate_kernel_jet(anomalous,target,'odd')
            self.assertEqual(half['generator_derivative'],odd['generator_derivative'])

    def test_invalid_inputs_and_derivatives(self):
        curve = SMALL[1]
        for target in (None,(0,0)):
            with self.assertRaises(ValueError):
                evaluate_kernel_jet(curve,target)
        with self.assertRaises(ValueError):
            evaluate_kernel_jet(curve,curve.generator,'unknown')
        with self.assertRaises(ValueError):
            division_point_jet(curve,curve.order)
        for jet in (dict(value=1,x_derivative=1,generator_derivative=1),
                    dict(value=0,x_derivative=0,generator_derivative=1),
                    dict(value=0,x_derivative=1,generator_derivative=1,labels='odd')):
            with self.assertRaises(ValueError):
                recover_from_supplied_jet(curve,curve.generator,jet)


if __name__=='__main__':
    unittest.main()
