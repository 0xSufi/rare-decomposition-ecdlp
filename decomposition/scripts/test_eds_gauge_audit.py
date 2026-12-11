"""Exact full-value classification and independent checks of gauge freedom."""

import random
import unittest

from eds_gauge_audit import (MissingNormalizationPhase,PublicNet,constant_quadratic_phase,
                             coordinates_from_block,recurrence_residual,recurrence_terms)
from eds_public_audit import DivisionValues,combine_terms,normalization_exponent
from relation_oracle import Curve
from toy_experiment import mul


SMALL = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class GaugeTests(unittest.TestCase):
    def test_constant_phase_criterion_matches_every_field_exponent(self):
        for p in (13,31):
            for c in range(1,p):
                for A in range(-4,5):
                    for B in range(-4,5):
                        expected = all(pow(c,A*k*k+B*k,p)==1 for k in range(p-1))
                        self.assertEqual(constant_quadratic_phase(c,A,B,p),expected)
            # Coefficients need not vanish separately: k(k+1) is always even.
            self.assertTrue(constant_quadratic_phase(p-1,1,1,p))
            self.assertFalse(constant_quadratic_phase(p-1,1,0,p))
            with self.assertRaises(ValueError):
                constant_quadratic_phase(0,0,0,p)

    def test_public_full_products_match_integer_reference_terms(self):
        rng = random.Random(73)
        count = 0
        for curve in SMALL:
            values = DivisionValues(curve,curve.generator)
            for _ in range(100):
                k = rng.randrange(1,curve.order)
                net = PublicNet(curve,mul(k,curve.generator,curve.p,curve.a))
                terms = [(rng.randrange(-3,4),rng.randrange(-2*curve.order,2*curve.order),
                          rng.choice((-2,-1,1,2))) for _ in range(4)]
                A,B,_ = normalization_exponent(terms)
                terms += [(1,1,-B//2),(1,0,-A+B//2)]
                terms = combine_terms(terms)
                self.assertEqual(normalization_exponent(terms)[:2],(0,0))
                factors = [values.value(a*k+b) for a,b,e in terms]
                if any(value==0 for value in factors):
                    with self.assertRaises(ValueError):
                        net.product_value(terms)
                    continue
                expected = 1
                for value,(_,_,e) in zip(factors,terms):
                    expected = expected*pow(value,e,curve.p) % curve.p
                self.assertEqual(net.product_value(terms)['value'],expected)
                count += 1
        self.assertGreater(count,100)

    def test_gauges_preserve_rows_coordinates_composition_and_zero_locus(self):
        rng = random.Random(73)
        for curve in SMALL:
            p,r = curve.p,curve.order
            values = DivisionValues(curve,curve.generator)
            for k in (2,7,r-1):
                net = PublicNet(curve,mul(k,curve.generator,p,curve.a))
                correct = (pow(net.c,-k*k,p),pow(net.c,-2*k,p))
                for _ in range(20):
                    A,B = rng.randrange(1,p),rng.randrange(1,p)
                    for a,b in ((0,0),(0,r),(1,-k),(0,-7),(1,3),(2,-3),(-2,r+1)):
                        point = mul((a*k+b) % r,curve.generator,p,curve.a)
                        self.assertEqual(coordinates_from_block(net,A,B,a,b),point)
                        actual = net.value(A,B,a,b)
                        self.assertEqual(actual==0,point is None)
                        self.assertEqual(net.value(*correct,a,b),values.value(a*k+b))
                        if a==0:
                            self.assertEqual(actual,values.value(b))
                        if point is not None:
                            local = DivisionValues(curve,point)
                            for n in (-5,2,3,r):
                                self.assertEqual(net.value(A,B,n*a,n*b)*pow(actual,-n*n,p) % p,
                                                 local.value(n))
                    vectors = [tuple(rng.randrange(-4,5) for _ in range(2)) for _ in range(4)]
                    self.assertEqual(recurrence_residual(net,A,B,vectors),0)
                    # The three monomials have identical gauge exponents as
                    # integers, not merely after reducing modulo p-1.
                    moments = [(sum(a*a for a,b in row),sum(a*b for a,b in row),
                                sum(b*b for a,b in row)) for row in recurrence_terms(*vectors)]
                    self.assertEqual(moments[0],moments[1])
                    self.assertEqual(moments[1],moments[2])

    def test_wrong_compatible_phase_and_public_unit_normalization(self):
        curve = SMALL[0]
        k,p = 14,curve.p
        net = PublicNet(curve,mul(k,curve.generator,p,curve.a))
        W = DivisionValues(curve,curve.generator).value
        actual_ratio = W(k+1)*pow(W(k),-1,p) % p
        wrong_ratio = net.value(1,1,1,1)*pow(net.value(1,1,1,0),-1,p) % p
        self.assertEqual((actual_ratio,wrong_ratio),(1,9))
        # A=B=1 is the candidate t=0 phase, so subgroup compatibility alone
        # does not remove this wrong value.
        self.assertEqual(coordinates_from_block(net,1,1,1,0),net.target)
        with self.assertRaises(MissingNormalizationPhase):
            net.product_value([(1,1,1),(1,0,-1)])
        units = net.unit_gauge()
        for a,b in ((1,0),(0,1),(1,1)):
            self.assertEqual(net.value(*units,a,b),1)
        self.assertEqual(net.value(*units,1,-1),(curve.generator[0]-net.target[0]) % p)
        self.assertEqual(net.value(*units,2,0),2*net.target[1] % p)
        self.assertNotEqual(net.value(*units,1,0),W(k))

    def test_integer_labels_and_invalid_requests(self):
        curve = SMALL[0]
        net = PublicNet(curve,mul(7,curve.generator,curve.p,curve.a))
        self.assertEqual(net.point(1,0),net.point(1+curve.order,0))
        self.assertNotEqual(net.value(2,3,1,0),net.value(2,3,1+curve.order,0))
        for A,B in ((0,1),(1,0),(curve.p,3)):
            with self.assertRaises(ValueError):
                net.value(A,B,1,0)
        with self.assertRaises(ValueError):
            PublicNet(curve,(0,0))
        with self.assertRaises(ValueError):
            net.point(1.5,0)
        with self.assertRaises(ValueError):
            net.product_value([(0,0,1)])
        inverse = PublicNet(curve,(curve.generator[0],-curve.generator[1] % curve.p))
        with self.assertRaises(ValueError):
            inverse.unit_gauge()


if __name__=='__main__':
    unittest.main()
