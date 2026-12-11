"""Robust integer phase decoding, certified rounding, and public recovery."""

from fractions import Fraction
import importlib.util
from math import gcd
import random
import unittest
from unittest.mock import patch

from fourier_phase_oracle import (PublicFeature,ball_precision,decode_phase_bins,
                                 quantize_phase,recover_with_feature,unit_phase)
from frobenius_label_audit import SMALL
from relation_oracle import Curve,verify_certificate
from toy_experiment import mul


class ConstantFeature:
    def __init__(self,value=0):self.value,self.calls=value,0
    def __call__(self,point):self.calls+=1;return self.value
    def metadata(self):return dict(name='constant_test',calls=self.calls,labelled_setup_points=0)


class PhaseDecoderTests(unittest.TestCase):
    def test_adversarial_coarse_errors_and_large_integer_scalars(self):
        rng=random.Random(20261207)
        for r in (7,19,43,541,2113,2**256-189,2**521-1):
            a=3
            while gcd(a,r)!=1:a+=1
            labels=list(range(r)) if r<100 else [0,1,r//2,r-1]+[rng.randrange(r) for _ in range(64)]
            for k in labels:
                observations=[]
                for i in range((r-1).bit_length()+1):
                    residue=a*pow(2,i,r)*k % r
                    nearest=(2*1024*residue+r)//(2*r)
                    observations.append((nearest+rng.randrange(-127,128)) % 1024)
                decoded=decode_phase_bins(r,a,observations)
                self.assertEqual(decoded['scalar'],k)
                self.assertEqual(decoded['frequency_residue'],a*k % r)

    def test_invalid_transcripts_and_ambiguous_halves(self):
        self.assertIsNone(decode_phase_bins(7,1,[0,0,0,8],16))
        for args in ((8,1,[0]*4),(7,0,[0]*4),(7,1,[0]*3),(7,1,[0,0,0,1024]),
                     (7,1,[0,0,0,True]),(7,1,[0]*4,17)):
            with self.assertRaises(ValueError):decode_phase_bins(*args)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class FourierRecoveryTests(unittest.TestCase):
    def test_certified_phase_bins_across_the_argument_branch_cut(self):
        from flint import acb,arb
        with ball_precision():
            for j in range(1024):
                z=unit_phase(16*j+7,16384)
                got=quantize_phase(z)
                self.assertIsNotNone(got)
                difference=(16*got-(16*j+7)) % 16384
                self.assertLess(min(difference,16384-difference),16)
            self.assertIsNone(quantize_phase(acb(0)))
            self.assertIsNone(quantize_phase(acb(arb('0 +/- 1'),arb('0 +/- 1'))))

    def test_all_small_targets_with_full_orbit_and_both_frequency_signs(self):
        cases=SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)))
        for curve in cases:
            for k in range(curve.order):
                target=mul(k,curve.generator,curve.p,curve.a)
                for a in (1,-1):
                    result=recover_with_feature(curve,target,frequency=a,sampling_mode='full_orbit')
                    self.assertEqual(result['status'],'recovered')
                    self.assertEqual(result['certificate']['scalar'],k)
                    self.assertTrue(verify_certificate(curve,target,result['certificate']))
                    if not k:continue
                    self.assertEqual(result['feature_calls'],curve.order*(result['dyadic_depth']+2))
                    for row in result['phases']:
                        residue=a*pow(2,row['scale'],curve.order)*k % curve.order
                        difference=(row['bin']*curve.order-1024*residue) % (1024*curve.order)
                        self.assertLess(min(difference,1024*curve.order-difference),curve.order)

    def test_random_samples_give_verified_relations_without_reference_helpers(self):
        for curve in SMALL:
            target=mul(curve.order-2,curve.generator,curve.p,curve.a)
            with patch('relation_oracle.bsgs',side_effect=AssertionError('reference log')), \
                 patch('eds_public_audit.DivisionValues',side_effect=AssertionError('division')):
                result=recover_with_feature(curve,target,samples=16384,seed=37)
            self.assertEqual(result['certificate']['scalar'],curve.order-2)
            self.assertEqual(result['feature_calls'],16384*(result['dyadic_depth']+2))
            self.assertEqual(result['feature']['labelled_setup_points'],0)
            self.assertEqual(len(result['sample_indices']),16384)

    def test_weak_features_and_full_orbit_limits_do_not_use_label_lookup(self):
        curve=SMALL[1]
        for value in (0,1,-1):
            result=recover_with_feature(curve,curve.generator,lambda c,a:ConstantFeature(value),
                                        sampling_mode='full_orbit')
            self.assertEqual(result['reason'],'weak_calibration')
            self.assertIsNone(result['certificate']);self.assertEqual(result['phases'],[])
            self.assertEqual(result['feature_calls'],curve.order)
        result=recover_with_feature(curve,curve.generator,samples=16,seed=4)
        self.assertEqual(result['reason'],'weak_calibration')
        result=recover_with_feature(curve,curve.generator,lambda c,a:self.fail('feature setup'),
                                    sampling_mode='full_orbit',full_orbit_cap=18)
        self.assertEqual(result['reason'],'full_orbit_limit')
        self.assertEqual(result['feature_calls'],0)

    def test_bad_phase_answers_cannot_forge_a_relation(self):
        curve=SMALL[1]
        with patch('fourier_phase_oracle.quantize_phase',return_value=0):
            result=recover_with_feature(curve,curve.generator,sampling_mode='full_orbit')
        self.assertEqual(result['reason'],'point_verification_failed')
        self.assertIsNone(result['certificate'])
        with patch('fourier_phase_oracle.quantize_phase',return_value=None):
            result=recover_with_feature(curve,curve.generator,sampling_mode='full_orbit')
        self.assertEqual(result['reason'],'uncertified_phase')
        self.assertIsNone(result['certificate'])

    def test_identity_invalid_inputs_and_precision_restoration(self):
        from flint import ctx
        curve=SMALL[1];previous=ctx.prec
        result=recover_with_feature(curve,None,lambda c,a:self.fail('identity evaluated'))
        self.assertEqual(result['certificate']['scalar'],0)
        self.assertEqual(result['feature_calls'],0)
        for kwargs in (dict(samples=True),dict(samples=0),dict(frequency=0),dict(seed=True),
                       dict(failure_probability='nan'),dict(failure_probability=1),
                       dict(sampling_mode='bad'),dict(full_orbit_cap=0)):
            with self.assertRaises(ValueError):recover_with_feature(curve,curve.generator,**kwargs)
        with self.assertRaises(ValueError):recover_with_feature(curve,(0,0))
        with self.assertRaises(ValueError):
            recover_with_feature(curve,curve.generator,lambda c,a:ConstantFeature(float('nan')),
                                 sampling_mode='full_orbit')
        self.assertEqual(ctx.prec,previous)
        result=recover_with_feature(curve,curve.generator,sampling_mode='full_orbit',
                                    failure_probability=Fraction(1,20))
        self.assertEqual(result['status'],'recovered');self.assertEqual(ctx.prec,previous)

    def test_public_coordinate_features_at_identity_and_signed_indices(self):
        from relation_oracle import Arithmetic
        curve=SMALL[1]
        for name in ('ordinate','x_threshold','division'):
            feature=PublicFeature(curve,Arithmetic(curve),name,-3)
            self.assertEqual(feature(None),0)
            for k in range(1,curve.order):
                self.assertIn(feature(mul(k,curve.generator,curve.p,curve.a)),(-1,1))
            self.assertEqual(feature.metadata()['calls'],curve.order)


if __name__=='__main__':
    unittest.main()
