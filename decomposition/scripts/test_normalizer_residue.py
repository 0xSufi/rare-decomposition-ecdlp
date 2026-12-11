import importlib.util
from fractions import Fraction
from itertools import product
import unittest
from unittest.mock import patch

from eds_public_audit import perfect_value
from fourier_phase_oracle import ball_precision,recover_with_feature,unit_phase
from frobenius_label_audit import SMALL
from normalizer_residue import NormalizerResidue,ResidueSetFeature,factor_order,square_multiple
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import mul


class NormalizerResidueTests(unittest.TestCase):
    def test_minimal_square_multiple_against_integer_enumeration(self):
        for d in range(2,151):
            m=square_multiple(d)
            self.assertEqual(m*m%d,0)
            self.assertTrue(all(k*k%d for k in range(1,m)))
            factors,_=factor_order(d);reconstructed=1
            for p,e in factors.items():reconstructed*=p**e
            self.assertEqual(reconstructed,d)
        for d in (True,0,1,-2,2.0):
            with self.assertRaises(ValueError):square_multiple(d)

    def test_all_small_full_normalizer_residues_and_divisor_compatibility(self):
        for c in SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2))):
            orders=[d for d in range(2,c.p) if (c.p-1)%d==0]
            evaluators={d:NormalizerResidue(c,Arithmetic(c),d) for d in orders}
            for k in range(c.order):
                P=mul(k,c.generator,c.p,c.a);reference=perfect_value(c,P)
                values={d:e(P) for d,e in evaluators.items()}
                for d,value in values.items():
                    self.assertEqual(value,pow(reference,(c.p-1)//d,c.p))
                    for smaller in orders:
                        if d%smaller==0:self.assertEqual(pow(value,d//smaller,c.p),values[smaller])

    def test_public_evaluator_avoids_the_full_normalizer_and_counts_known_work(self):
        c=SMALL[1];arithmetic=Arithmetic(c)
        with patch('eds_public_audit.perfect_value',side_effect=AssertionError('full normalizer')):
            feature=ResidueSetFeature(c,arithmetic,3,(1,3,3))
            self.assertEqual(feature(None),0)
            for j in range(1,c.order):self.assertIn(feature(mul(j,c.generator,c.p,c.a)),(-1,1))
        meta=feature.metadata();scalar=pow(3,-1,c.order)
        self.assertEqual(meta['labelled_setup_points'],0)
        self.assertEqual(meta['calls'],c.order);self.assertEqual(meta['finite_calls'],c.order-1)
        self.assertEqual(meta['setup_membership_checks'],3)
        self.assertEqual(meta['division_recurrence_steps'],0)
        self.assertEqual(arithmetic.total_group_additions(),
                         (c.order-1)*(scalar.bit_length()+scalar.bit_count()-1))

    def test_domain_and_residue_set_validation(self):
        c=SMALL[0]
        for d in (True,0,1,3,6):
            with self.assertRaises(ValueError):NormalizerResidue(c,Arithmetic(c),d)
        c2=Curve(11,1,7,5,(1,3))
        with self.assertRaises(ValueError):NormalizerResidue(c2,Arithmetic(c2),2)
        for accepted in ((0,),(True,),(5,),(2,)):
            with self.assertRaises(ValueError):ResidueSetFeature(c,Arithmetic(c),2,accepted)
        with self.assertRaises(ValueError):NormalizerResidue(c,Arithmetic(c),2)((0,0))
        self.assertEqual(ResidueSetFeature(c,Arithmetic(c),2,())(c.generator),-1)

    def test_known_division_index_is_not_reduced_modulo_the_group_order(self):
        from eds_public_audit import DivisionValues
        c=Curve(11,2,7,7,(6,2));c.validate()
        evaluator=NormalizerResidue(c,Arithmetic(c),10)
        self.assertEqual(evaluator.multiplier,10)
        differences=0
        for j in range(1,c.order):
            P=mul(j,c.generator,c.p,c.a);H=mul(evaluator.inverse_multiplier,P,c.p,c.a)
            value=evaluator(P)
            self.assertEqual(value,perfect_value(c,P))
            differences+=value!=DivisionValues(c,H).value(3)
        self.assertGreater(differences,0)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class NormalizerResidueSpectrumTests(unittest.TestCase):
    def test_all_boolean_maps_fit_the_certified_indicator_envelope(self):
        from flint import acb,arb
        from audit_normalizer_residue import residue_spectra
        with ball_precision(128):
            for c in SMALL:
                points=[mul(j,c.generator,c.p,c.a) for j in range(c.order)]
                for d in range(2,7):
                    if (c.p-1)%d:continue
                    evaluator=NormalizerResidue(c,Arithmetic(c),d)
                    report=residue_spectra(c,[evaluator(P) for P in points],d)
                    q=Fraction(report['all_bounded_maps_upper']);cap=arb(q.numerator)/q.denominator
                    labels=report['labels']
                    for signs in product((-1,1),repeat=d):
                        transformed=acb.dft([0]+[signs[label] for label in labels[1:]])
                        self.assertTrue(all(abs(z/c.order)<cap for z in transformed[1:]))
                    weights=[unit_phase(j*j,17) for j in range(d)]
                    transformed=acb.dft([0]+[weights[label] for label in labels[1:]])
                    self.assertTrue(all(abs(z/c.order)<cap for z in transformed[1:]))

    def test_character_and_all_map_bounds_preserve_lower_order_powers(self):
        from audit_normalizer_residue import residue_bounds
        from flint import arb
        with ball_precision(128):
            one,all_maps=residue_bounds(13,19,4)
            self.assertTrue(one.contains(4*arb(13).sqrt()/19))
            self.assertTrue(all_maps.contains(arb(1+13*48).sqrt()/19))
            one,all_maps=residue_bounds(13,19,3)
            self.assertTrue(one.contains(9*arb(13).sqrt()/19))
            self.assertTrue(all_maps.contains(arb(1+13*162).sqrt()/19))

    def test_transform_summary_and_root_setup_against_direct_sums(self):
        from audit_normalizer_residue import summarize_transform,residue_roots
        from flint import acb,arb
        with ball_precision(128):
            for c in SMALL:
                r=c.order;values=[(j*j%5)-2 for j in range(r)]
                transformed=[z/r for z in acb.dft(values)];report=summarize_transform(transformed)
                q=Fraction(report['maximum_upper']);upper=arb(q.numerator)/q.denominator
                for a in range(1,r):
                    direct=sum((v*unit_phase(-a*j,r) for j,v in enumerate(values)),acb(0))/r
                    self.assertTrue(transformed[a].overlaps(direct));self.assertTrue(abs(direct)<upper)
                for d in range(2,c.p):
                    if (c.p-1)%d:continue
                    roots,cost=residue_roots(c.p,d)
                    self.assertEqual(set(roots),{x for x in range(1,c.p) if pow(x,d,c.p)==1})
                    self.assertEqual(cost['lookup_entries'],d)

    def test_public_residue_features_recover_full_orbits_and_reject_weak_samples(self):
        for c in SMALL:
            for d in range(2,7):
                if (c.p-1)%d:continue
                target=mul(c.order-2,c.generator,c.p,c.a)
                result=recover_with_feature(c,target,lambda c,a:ResidueSetFeature(c,a,d),
                                            sampling_mode='full_orbit')
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],c.order-2)
                self.assertTrue(verify_certificate(c,target,result['certificate']))
        c=SMALL[1]
        result=recover_with_feature(c,c.generator,lambda c,a:ResidueSetFeature(c,a,3),samples=16,seed=37)
        self.assertEqual(result['reason'],'weak_calibration');self.assertIsNone(result['certificate'])


if __name__=='__main__':
    unittest.main()
