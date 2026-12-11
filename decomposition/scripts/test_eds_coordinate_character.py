"""Independent division recurrences and equivalent public search backends."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from eds_coordinate_character import (character_from_half,coordinate_character,
                                      division_character,phi_character)
from eds_parity_search import solve_parity_search
from eds_public_audit import DivisionValues,character,perfect_value,rescale
from frobenius_label_audit import SMALL
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import mul


CASES = SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)))


class CoordinateCharacterTests(unittest.TestCase):
    def test_every_small_point_against_full_normalizer(self):
        for curve in CASES:
            for k in range(curve.order):
                P=mul(k,curve.generator,curve.p,curve.a)
                expected=character(perfect_value(curve,P),curve.p)
                self.assertEqual(phi_character(curve,P),expected)
                half=mul(pow(2,-1,curve.order),P,curve.p,curve.a)
                self.assertEqual(character_from_half(curve,half),expected)

    def test_signed_and_large_known_indices_against_division_recurrences(self):
        for curve in CASES:
            for k in range(1,curve.order):
                P=mul(k,curve.generator,curve.p,curve.a)
                values=DivisionValues(curve,P)
                indices=list(range(-2*curve.order,2*curve.order+1))+[2**256+37,-2**256-37]
                for n in indices:
                    self.assertEqual(division_character(curve,P,n),character(values.value(n),curve.p))

    def test_composition_formula_also_works_without_coprime_normalizer(self):
        # A valid order-five subgroup over F_11; Phi is unavailable since 5|10.
        curve=Curve(11,1,7,5,(1,3));curve.validate()
        for k in range(1,5):
            P=mul(k,curve.generator,curve.p,curve.a);values=DivisionValues(curve,P)
            with self.assertRaises(ValueError):
                phi_character(curve,P)
            for n in range(-21,22):
                self.assertEqual(division_character(curve,P,n),character(values.value(n),curve.p))

    def test_index_parity_must_not_be_reduced_and_scaling_is_preserved(self):
        curve=SMALL[1]
        self.assertNotEqual(division_character(curve,curve.generator,1),
                            division_character(curve,curve.generator,curve.order+1))
        for k in range(1,curve.order):
            P=mul(k,curve.generator,curve.p,curve.a)
            for u in (2,3,curve.p-1):
                transformed,mapped=rescale(curve,P,u)
                self.assertEqual(coordinate_character(transformed,mapped),
                                 character(u,curve.p)*coordinate_character(curve,P))
                for n in (-2,3,curve.order+1):
                    self.assertEqual(division_character(transformed,mapped,n),
                                     character(pow(u,n*n-1,curve.p),curve.p)*division_character(curve,P,n))

    def test_complete_small_search_decisions_are_identical(self):
        keys=('status','certificate','nodes','cached_points','peak_frontier',
              'frontier_remaining','group_additions','counts','character_calls','decision_sha256')
        for curve in SMALL[1:]:
            for k in range(curve.order):
                P=mul(k,curve.generator,curve.p,curve.a)
                old=solve_parity_search(curve,P,127,character_backend='division')
                new=solve_parity_search(curve,P,127,character_backend='coordinate')
                for key in keys:self.assertEqual(new[key],old[key],key)
                self.assertEqual(new['certificate']['scalar'],k)
                self.assertEqual(new['phi_calls'],0)
                self.assertEqual(old['phi_calls'],old['character_calls'])

    def test_public_search_never_calls_division_polynomials_or_reference_log(self):
        curve=SMALL[2];target=mul(29,curve.generator,curve.p,curve.a)
        with patch('eds_parity_search.perfect_value',side_effect=AssertionError('normalizer')), \
             patch('eds_public_audit.DivisionValues',side_effect=AssertionError('division')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference log')):
            result=solve_parity_search(curve,target,127)
        self.assertEqual(result['certificate']['scalar'],29)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        self.assertEqual(result['phi_calls'],0)

    def test_false_preferences_and_budget_cannot_create_false_relations(self):
        curve=SMALL[2];target=mul(29,curve.generator,curve.p,curve.a)
        with patch('eds_parity_search.character_from_half',return_value=1):
            result=solve_parity_search(curve,target,127)
        self.assertEqual(result['certificate']['scalar'],29)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        result=solve_parity_search(curve,target,1)
        self.assertEqual(result['status'],'incomplete');self.assertIsNone(result['certificate'])
        result=solve_parity_search(curve,target,127,preference='zero')
        self.assertEqual(result['character_calls'],0)

    def test_invalid_inputs_and_reuse_of_a_precomputed_half(self):
        curve=SMALL[1]
        for P in ((0,0),None):
            with self.assertRaises(ValueError):division_character(curve,P,1)
        for n in (True,1.5,'2'):
            with self.assertRaises(ValueError):division_character(curve,curve.generator,n)
        with self.assertRaises(ValueError):coordinate_character(curve,(0,0))
        with self.assertRaises(ValueError):coordinate_character(replace(curve,order=4),curve.generator)
        with self.assertRaises(ValueError):solve_parity_search(curve,curve.generator,character_backend='bad')
        ar=Arithmetic(curve);half=ar.mul(pow(2,-1,curve.order),curve.generator)
        count=ar.total_group_additions()
        self.assertEqual(character_from_half(curve,half),character(perfect_value(curve,curve.generator),curve.p))
        self.assertEqual(ar.total_group_additions(),count)


if __name__=='__main__':
    unittest.main()
