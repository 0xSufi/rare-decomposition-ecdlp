import importlib.util
from fractions import Fraction
from math import gcd,isqrt,lcm
import unittest

from eds_public_audit import DivisionValues,character
from fourier_phase_oracle import ball_precision
from frobenius_label_audit import SMALL
from toy_experiment import mul


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class DivisionSpectrumTests(unittest.TestCase):
    def test_multiplier_orbits_cover_all_units_and_preserve_products(self):
        from division_spectrum_audit import dilation_classes
        for c in SMALL:
            r=c.order;s=character(-1,c.p)
            g=[0]+[character(2*mul(j,c.generator,c.p,c.a)[1],c.p) for j in range(1,r)]
            classes=dilation_classes(r)
            self.assertEqual(sorted(n for orbit in classes for n in orbit),list(range(1,r)))
            for orbit in classes:
                n=orbit[0];inverse=pow(n,-1,r)
                for j in range(r):
                    self.assertEqual(g[j]*g[-n*j%r],s*g[j]*g[n*j%r])
                    self.assertEqual(g[j]*g[inverse*j%r],
                                     g[inverse*j%r]*g[n*inverse*j%r])
        for r in (True,4,9):
            with self.assertRaises(ValueError):dilation_classes(r)

    def test_every_known_index_modulo_twice_the_order_matches_the_family(self):
        for c in SMALL:
            r=c.order;half=pow(2,-1,r)
            g=[0]+[character(2*mul(j,c.generator,c.p,c.a)[1],c.p) for j in range(1,r)]
            for j in range(1,r):
                values=DivisionValues(c,mul(j,c.generator,c.p,c.a))
                for index in range(2*r):
                    expected=0 if index%r==0 else (g[index*half*j%r]*g[half*j%r]
                                                  if index%2 else g[(index//2)*j%r])
                    self.assertEqual(character(values.value(index),c.p),expected)

    def test_gauss_reduction_is_shortest_by_independent_small_enumeration(self):
        from division_spectrum_audit import short_fraction
        for r in (5,7,13,17,19,43):
            for n in range(1,r):
                result=short_fraction(n,r);a,b=result['numerator'],result['denominator']
                self.assertEqual((a-n*b)%r,0);self.assertEqual(gcd(a,b),1)
                limit=isqrt(result['squared_norm'])
                candidates=[x*x+y*y for x in range(-limit,limit+1)
                            for y in range(-limit,limit+1) if (x or y) and (x-n*y)%r==0]
                self.assertEqual(result['squared_norm'],min(candidates))
        for n,r in ((0,7),(7,7),(True,7),(2,4)):
            with self.assertRaises(ValueError):short_fraction(n,r)

    def test_geometric_branch_cancellation_in_full_torsion_coordinates(self):
        from division_spectrum_audit import pullback_bound
        with ball_precision(128):
            for a in range(1,8):
                for b in range(1,8):
                    m=2*lcm(a,b)
                    left={(x,y) for x in range(m) for y in range(m)
                          if 2*a*x%m==0 and 2*a*y%m==0}
                    right={(x,y) for x in range(m) for y in range(m)
                           if 2*b*x%m==0 and 2*b*y%m==0}
                    conductor,_=pullback_bound(101,103,a,b)
                    self.assertEqual(conductor,len(left.symmetric_difference(right)))
                    self.assertNotIn((0,0),left.symmetric_difference(right))

    def test_constant_case_keeps_the_missing_identity_correction(self):
        from flint import arb
        from division_spectrum_audit import pullback_bound
        from fourier_signal_audit import spectrum
        with ball_precision(128):
            for c in SMALL:
                for a,b in ((1,1),(1,-1),(2,2),(2,-2)):
                    degree,bound=pullback_bound(c.p,c.order,a,b)
                    self.assertEqual(degree,0);self.assertTrue(bound.contains(arb(1)/c.order))
                    constant=character(a*b,c.p)
                    result=spectrum([0]+[constant]*(c.order-1))
                    self.assertLessEqual(Fraction(result['maximum_lower']),Fraction(1,c.order))
                    self.assertGreaterEqual(Fraction(result['maximum_upper']),Fraction(1,c.order))
        for a,b in ((0,1),(5,1),(7,1)):
            with self.assertRaises(ValueError):pullback_bound(5,7,a,b)

    def test_exhaustive_small_scans_cover_every_known_index_spectrum(self):
        from division_spectrum_audit import audit_curve
        from fourier_signal_audit import spectrum
        with ball_precision(192):
            for c in SMALL:
                report=audit_curve(c)
                self.assertEqual(report['covered_nonzero_multipliers'],c.order-1)
                upper=Fraction(report['all_known_indices_maximum_upper'])
                g=report['ordinate_values'];half=pow(2,-1,c.order)
                for n in range(2*c.order):
                    values=[0 if n%c.order==0 else
                            (g[n*half*j%c.order]*g[half*j%c.order] if n%2 else g[(n//2)*j%c.order])
                            for j in range(c.order)]
                    direct=spectrum(values)
                    self.assertLessEqual(Fraction(direct['maximum_upper']),upper)
        with self.assertRaises(ValueError):audit_curve(SMALL[2],order_cap=19)

    def test_gate_sample_floor_is_a_conservative_necessary_integer(self):
        from flint import arb
        from division_spectrum_audit import gate_sample_floor
        with ball_precision(128):
            for r,cap in ((541,Fraction(1,5)),(2113,Fraction(1,10)),(8011,Fraction(1,20))):
                floor=gate_sample_floor(r,cap)
                M=(r-1).bit_length()+2
                radius=(arb(4)*arb(80*M).log()/(floor-1)).sqrt()
                self.assertTrue(4*radius>=arb(cap.numerator)/cap.denominator)
        with self.assertRaises(ValueError):gate_sample_floor(7,0)


if __name__=='__main__':
    unittest.main()
