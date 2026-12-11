import importlib.util
from fractions import Fraction
from itertools import product
import random
import unittest
from unittest.mock import patch

from eds_public_audit import DivisionValues,character,perfect_value,rescale
from frobenius_label_audit import SMALL
from relation_oracle import Arithmetic,Curve,verify_certificate
from shifted_normalizer import ShiftedNormalizerFeature
from toy_experiment import mul


class ShiftedNormalizerTests(unittest.TestCase):
    def test_public_values_match_generator_composition_and_count_setup(self):
        for c in SMALL+(Curve(7,0,5,7,(3,2)),):
            base=perfect_value(c,c.generator);reference=DivisionValues(c,c.generator)
            for t in (-c.p-1,0,1,c.p+2):
                arithmetic=Arithmetic(c);feature=ShiftedNormalizerFeature(c,arithmetic,t)
                self.assertEqual(feature(None),0)
                for k in range(1,c.order):
                    P=mul(k,c.generator,c.p,c.a)
                    normalized=pow(base,k*k-1,c.p)*reference.value(k)%c.p
                    self.assertEqual(feature(P),character(normalized+t,c.p))
                    self.assertEqual(feature.normalizer(P),perfect_value(c,P))
                meta=feature.metadata()
                self.assertEqual(meta['calls'],c.order)
                self.assertEqual(meta['normalizer_calls'],1+2*(c.order-1))
                self.assertEqual(meta['character_calls'],c.order-1)
                self.assertEqual(meta['field_inversions'],1+2*meta['normalizer_calls'])
                self.assertEqual(meta['labelled_setup_points'],0)
                self.assertEqual(meta['known_division_indices'],[c.p-1,c.p-1+c.order])
                self.assertEqual(arithmetic.total_group_additions(),0)

    def test_odd_normalizer_offset_reflection_and_all_affine_characters(self):
        for c in SMALL:
            points=[mul(k,c.generator,c.p,c.a) for k in range(c.order)]
            raw=[perfect_value(c,P) for P in points];base=raw[1]
            normalized=[v*pow(base,-1,c.p)%c.p for v in raw]
            for k in range(c.order):self.assertEqual(normalized[-k%c.order],-normalized[k]%c.p)
            vectors={t:[0]+[character(v+t,c.p) for v in normalized[1:]] for t in range(c.p)}
            for t in range(c.p):
                for k in range(c.order):
                    self.assertEqual(vectors[-t%c.p][k],character(-1,c.p)*vectors[t][-k%c.order])
            for a in range(1,c.p):
                for b in range(c.p):
                    t=b*pow(a*base,-1,c.p)%c.p
                    self.assertEqual([0]+[character(a*v+b,c.p) for v in raw[1:]],
                                     [character(a*base,c.p)*v for v in vectors[t]])

    def test_coordinate_scaling_invariance_and_shift_zero(self):
        for c in SMALL:
            for u in range(1,c.p):
                transformed,_=rescale(c,c.generator,u)
                for t in (0,1,3):
                    original=ShiftedNormalizerFeature(c,Arithmetic(c),t)
                    changed=ShiftedNormalizerFeature(transformed,Arithmetic(transformed),t)
                    for k in range(c.order):
                        P=mul(k,c.generator,c.p,c.a);_,T=rescale(c,P,u)
                        self.assertEqual(original(P),changed(T))
            self.assertEqual(ShiftedNormalizerFeature(c,Arithmetic(c),-1)(c.generator),0)

    def test_domain_checks_and_no_reference_log_or_full_orbit_setup(self):
        c=SMALL[1]
        for t in (True,1.0,'1'):
            with self.assertRaises(ValueError):ShiftedNormalizerFeature(c,Arithmetic(c),t)
        invalid=Curve(11,1,7,5,(1,3))
        with self.assertRaises(ValueError):ShiftedNormalizerFeature(invalid,Arithmetic(invalid))
        with patch('eds_public_audit.perfect_value',side_effect=AssertionError('reference normalizer')), \
             patch.object(Arithmetic,'mul',side_effect=AssertionError('label enumeration')):
            feature=ShiftedNormalizerFeature(c,Arithmetic(c))
            self.assertIn(feature(c.generator),(-1,0,1))
        with self.assertRaises(ValueError):feature((0,0))


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class ExactMomentTests(unittest.TestCase):
    def test_convolution_and_energy_against_naive_integer_cyclic_products(self):
        from shifted_normalizer_audit import cyclic_moment
        rng=random.Random(37)
        for r in (3,5,7,19):
            vectors=[[1]*r,[0]*r,[1]+[0]*(r-1),[rng.randrange(-3,4) for _ in range(r)]]
            for values in vectors:
                for power in (1,2,3,4):
                    q=[1]+[0]*(r-1)
                    for _ in range(power):
                        q=[sum(q[j]*values[(k-j)%r] for j in range(r)) for k in range(r)]
                    report=cyclic_moment(values,power)
                    self.assertEqual(report['convolution_energy'],sum(v*v for v in q))
                    self.assertEqual(2*report['conjugate_pair_budget'],
                                     r*sum(v*v for v in q)-sum(values)**(2*power))
        for values in ([],[1,2],[1,2,3,4],[1,True,0],[1,2.0,3]):
            with self.assertRaises(ValueError):cyclic_moment(values)
        for power in (True,0,-1,2.0):
            with self.assertRaises(ValueError):cyclic_moment([1,2,3],power)

    def test_moment_identity_matches_direct_complex_sums(self):
        from flint import acb,arb
        from fourier_phase_oracle import ball_precision,unit_phase
        from shifted_normalizer_audit import cyclic_moment,moment_upper
        with ball_precision(192):
            for r in (3,7,19):
                for values in ([1]*r,[0]*r,[1]+[0]*(r-1),[(j*j%7)-3 for j in range(r)]):
                    transform=[sum((v*unit_phase(-a*j,r) for j,v in enumerate(values)),acb(0))
                               for a in range(r)]
                    for power in (1,2,3):
                        report=cyclic_moment(values,power);upper=moment_upper(report)
                        moment=sum((abs(z)**(2*power) for z in transform[1:]),arb(0))
                        self.assertTrue(moment.contains(2*report['conjugate_pair_budget']))
                        cap=arb(upper.numerator)/upper.denominator
                        for z in transform[1:]:
                            # Constant vectors give exact zero; direct sums can
                            # enclose zero without having an exactly zero radius.
                            self.assertTrue(abs(z)/r<=cap or (abs(z)/r-cap).contains(0))

    def test_outward_root_is_proved_by_integer_inequalities(self):
        from shifted_normalizer_audit import moment_upper
        for power,budget,bits in product((1,2,3,7),(0,1,2,63,64,65,10**80+17),(1,7,70)):
            moment=dict(order=19,power=power,conjugate_pair_budget=budget)
            upper=moment_upper(moment,bits);degree=2*power
            self.assertGreaterEqual((upper*19)**degree,budget)
            previous=upper-Fraction(1,19*(1<<bits))
            if budget:self.assertLess((previous*19)**degree,budget)

    def test_exhaustive_small_shift_spectra_fit_all_moment_caps(self):
        from flint import acb,arb
        from fourier_phase_oracle import ball_precision
        from shifted_normalizer_audit import audit_curve,moment_upper,shifted_values
        with ball_precision(128):
            for c in SMALL:
                scan=audit_curve(c);self.assertEqual(scan['covered_field_offsets'],c.p)
                self.assertEqual(scan['certified_offset_frequency_pairs'],c.p*(c.order-1))
                for row in scan['offsets']:
                    upper=moment_upper(row['moment']);cap=arb(upper.numerator)/upper.denominator
                    for t in {row['offset'],(-row['offset'])%c.p}:
                        f=shifted_values(scan['normalized_values'],c.p,t)
                        self.assertEqual(f[0],0)
                        self.assertTrue(all(abs(z)/c.order<cap for z in acb.dft(f)[1:]))

    def test_public_full_orbit_recovery_and_weak_calibration(self):
        from fourier_phase_oracle import recover_with_feature
        for c in SMALL:
            for k in (0,1,c.order-2):
                target=mul(k,c.generator,c.p,c.a)
                result=recover_with_feature(c,target,ShiftedNormalizerFeature,sampling_mode='full_orbit')
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertTrue(verify_certificate(c,target,result['certificate']))
        c=SMALL[1]
        result=recover_with_feature(c,c.generator,ShiftedNormalizerFeature,samples=16,seed=37)
        self.assertEqual(result['reason'],'weak_calibration');self.assertIsNone(result['certificate'])
        result=recover_with_feature(c,c.generator,ShiftedNormalizerFeature,
                                    sampling_mode='full_orbit',full_orbit_cap=3)
        self.assertEqual(result['reason'],'full_orbit_limit');self.assertIsNone(result['certificate'])


if __name__=='__main__':
    unittest.main()
