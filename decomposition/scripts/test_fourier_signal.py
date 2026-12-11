import importlib.util
from fractions import Fraction
import unittest
from unittest.mock import patch

from fourier_phase_oracle import ball_precision,recover_with_feature,unit_phase
from frobenius_label_audit import SMALL
from miller_correlation import first_coefficient
from miller_fourier_feature import FEATURES,MillerFeature
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import add,mul


class MillerFeatureTests(unittest.TestCase):
    def test_feature_values_and_costs_match_explicit_public_formulas(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            for name in FEATURES:
                arithmetic=Arithmetic(curve);feature=MillerFeature(curve,arithmetic,name)
                self.assertEqual(feature(None),0)
                for k in range(1,curve.order):
                    point=mul(k,curve.generator,curve.p,curve.a)
                    c,_,_=first_coefficient(curve,point,curve.order,Arithmetic(curve))
                    x,y=point
                    from eds_public_audit import character
                    expected={'coefficient_character':character(c,curve.p),
                        'coefficient_threshold':1 if 2*(feature.scale*c % curve.p)<curve.p else -1,
                        'correlation_character':character(
                            -2*y*c+curve.order*(2*x*x+curve.a),curve.p)}[name]
                    self.assertEqual(feature(point),expected)
                metadata=feature.metadata()
                self.assertEqual(metadata['calls'],curve.order)
                self.assertEqual(metadata['labelled_setup_points'],0)
                self.assertEqual(metadata['coefficient_calls'],curve.order-1+
                                 int(name=='coefficient_threshold'))
                self.assertEqual(metadata['miller_steps'],arithmetic.total_group_additions())

    def test_zero_generator_coefficient_falls_back_to_nonzero_scale(self):
        curve=SMALL[0]
        with patch('miller_fourier_feature.first_coefficient',return_value=(0,None,{})):
            feature=MillerFeature(curve,Arithmetic(curve))
            self.assertEqual(feature.scale,1)
            self.assertEqual(feature(curve.generator),1)
        with self.assertRaises(ValueError):MillerFeature(curve,Arithmetic(curve),'bad')

    def test_coefficient_addition_law_and_anomalous_linear_control(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            points=[mul(k,curve.generator,curve.p,curve.a) for k in range(curve.order)]
            coefficients={None:0}
            for point in points[1:]:
                coefficients[point]=first_coefficient(curve,point,curve.order,Arithmetic(curve))[0]
            for P in points[1:]:
                for Q in points[1:]:
                    R=add(P,Q,curve.p,curve.a)
                    if R is None:slope=0
                    elif P==Q:slope=(3*P[0]**2+curve.a)*pow(2*P[1],-1,curve.p) % curve.p
                    else:slope=(Q[1]-P[1])*pow(Q[0]-P[0],-1,curve.p) % curve.p
                    self.assertEqual(coefficients[R],
                        (coefficients[P]+coefficients[Q]-curve.order*slope) % curve.p)
            if curve.p==curve.order:
                for k,P in enumerate(points):
                    self.assertEqual(coefficients[P],k*coefficients[curve.generator] % curve.p)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class CertifiedSpectrumTests(unittest.TestCase):
    def test_native_dft_sign_normalization_and_all_frequency_enclosure(self):
        from flint import acb,arb
        from fourier_signal_audit import spectrum
        with ball_precision(128):
            for r in (7,19,43):
                for frequency in (1,r-1):
                    values=[unit_phase(frequency*j,r) for j in range(r)]
                    result=spectrum(values)
                    self.assertEqual(result['display_frequency'],frequency)
                    self.assertLessEqual(Fraction(result['maximum_lower']),1)
                    self.assertGreaterEqual(Fraction(result['maximum_upper']),1)
                values=[acb((j*j % 7)-3) for j in range(r)]
                fast=acb.dft(values)
                report=spectrum(values)
                for a in range(1,r):
                    direct=sum((v*unit_phase(-a*j,r) for j,v in enumerate(values)),acb(0))/r
                    self.assertTrue((fast[a]/r).overlaps(direct))
                    q=Fraction(report['maximum_upper'])
                    self.assertTrue(abs(direct)<arb(q.numerator)/q.denominator)
        with self.assertRaises(ValueError):spectrum([1,2])

    def test_outward_grid_contains_exact_arb_endpoints(self):
        from flint import arb
        from fourier_signal_audit import exact_endpoint,outward_grid
        with ball_precision(128):
            for z in (arb(0),arb(1),arb(2).sqrt(),-arb(2).sqrt(),arb('0 +/- .1')):
                self.assertLessEqual(outward_grid(z),exact_endpoint(z))
                self.assertGreaterEqual(outward_grid(z,True),exact_endpoint(z,True))

    def test_complete_small_spectra_and_all_additive_parameters(self):
        from fourier_signal_audit import SMALL_CASES,audit_curve,conductor_bound
        for curve in SMALL_CASES:
            report=audit_curve(curve,all_additive=True)
            self.assertEqual(report['labelled_points'],curve.order)
            self.assertEqual(report['coefficient_calls'],curve.order-1)
            self.assertEqual(len(report['spectra']),5+curve.p-1)
            self.assertIsNone(conductor_bound(curve,'coefficient_character'))
            self.assertIsNone(conductor_bound(curve,'correlation_character'))
            if curve.p==curve.order:
                self.assertIsNone(conductor_bound(curve,'coefficient_additive_1'))
                self.assertIsNone(conductor_bound(curve,'coefficient_threshold'))
                peak=report['spectra']['coefficient_additive_1']
                self.assertEqual(peak['display_frequency'],1)
                self.assertLessEqual(Fraction(peak['maximum_lower']),Fraction(curve.order-1,curve.order))
                self.assertGreaterEqual(Fraction(peak['maximum_upper']),Fraction(curve.order-1,curve.order))

    def test_fresh_miller_recovery_does_not_use_a_labelled_scan(self):
        from fourier_signal_audit import ANOMALOUS
        curve=ANOMALOUS;target=mul(5,curve.generator,curve.p,curve.a)
        with patch('fourier_signal_audit.audit_curve',side_effect=AssertionError('orbit scan')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference log')):
            result=recover_with_feature(curve,target,MillerFeature,samples=4096,seed=37)
        self.assertEqual(result['status'],'recovered')
        self.assertEqual(result['certificate']['scalar'],5)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        self.assertEqual(result['feature']['labelled_setup_points'],0)
        self.assertEqual(result['feature_calls'],result['feature']['calls'])

    def test_all_miller_features_full_orbit_verify_or_return_unknown(self):
        curve=SMALL[1]
        for name in FEATURES:
            for k in (1,curve.order-2):
                target=mul(k,curve.generator,curve.p,curve.a)
                result=recover_with_feature(curve,target,lambda c,a:MillerFeature(c,a,name),
                                            sampling_mode='full_orbit')
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertTrue(verify_certificate(curve,target,result['certificate']))
        result=recover_with_feature(curve,curve.generator,MillerFeature,samples=16,seed=37)
        self.assertEqual(result['reason'],'weak_calibration')
        self.assertIsNone(result['certificate'])


if __name__=='__main__':
    unittest.main()
