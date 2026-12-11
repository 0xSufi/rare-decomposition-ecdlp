"""Independent group identities, normalization, and the missing residue bit."""

import random
import unittest

from eds_public_audit import (DivisionValues,MissingResidueBit,character,combine_terms,
                              normalization_exponent,normalize_character,
                              parity_from_supplied_residue,perfect_value,
                              public_product_character,rescale)
from relation_oracle import Arithmetic,CURVES,Curve


SMALL = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class DivisionValueTests(unittest.TestCase):
    def test_coordinates_ward_recurrence_and_multiplication_composition(self):
        for curve in SMALL:
            p = curve.p
            arithmetic = Arithmetic(curve)
            values = DivisionValues(curve,curve.generator)
            W = values.value
            for n in range(1,2*curve.order):
                point = arithmetic.mul(n,curve.generator)
                if point is None:
                    self.assertEqual(W(n),0)
                else:
                    predicted = (curve.generator[0]-W(n-1)*W(n+1)*pow(W(n),-2,p)) % p
                    self.assertEqual(predicted,point[0])
            for m in range(1,8):
                for n in range(1,2*curve.order):
                    self.assertEqual(W(n+m)*W(n-m) % p,
                                     (W(n+1)*W(n-1)*W(m)**2-W(m+1)*W(m-1)*W(n)**2) % p)
                point = arithmetic.mul(m,curve.generator)
                other = DivisionValues(curve,point)
                for n in (1,2,3,7,curve.order,curve.order+1):
                    self.assertEqual(W(m*n),other.value(n)*pow(W(m),n*n,p) % p)

    def test_large_integer_indices_and_no_group_order_reduction(self):
        curve = SMALL[0]
        base = perfect_value(curve,curve.generator)
        values = DivisionValues(curve,curve.generator)
        n = 2**256+123456789
        residue = n % curve.order
        expected = values.value(residue)*pow(base,residue*residue-n*n,curve.p) % curve.p
        self.assertEqual(values.value(n),expected)
        self.assertLess(values.steps,10*n.bit_length())
        self.assertNotEqual(values.value(1),values.value(1+curve.order))
        self.assertEqual(values.value(-n),-values.value(n) % curve.p)

    def test_point_function_normalization_and_scaling(self):
        for curve in SMALL:
            arithmetic = Arithmetic(curve)
            base = perfect_value(curve,curve.generator)
            values = DivisionValues(curve,curve.generator)
            self.assertNotEqual(base,1)  # Explicit n=1 counterexample to v2 (4).
            for n in range(1,curve.order):
                point = arithmetic.mul(n,curve.generator)
                phi = perfect_value(curve,point)
                self.assertEqual(phi,pow(base,n*n,curve.p)*values.value(n) % curve.p)
                self.assertEqual(phi*pow(base,-1,curve.p) % curve.p,
                                 pow(base,n*n-1,curve.p)*values.value(n) % curve.p)
                for u in (2,3,curve.p-1):
                    transformed,target = rescale(curve,point,u)
                    self.assertEqual(perfect_value(transformed,target),phi*pow(u,-1,curve.p) % curve.p)
            with self.assertRaises(ValueError):
                rescale(curve,curve.generator,0)
        # This fixture exercises randomized nonsquare scaling, not just u=1.
        curve = CURVES[-1]
        self.assertEqual(character(perfect_value(curve,curve.generator),curve.p),1)
        transformed,target,u,base = normalize_character(curve,curve.generator,random.Random(73))
        self.assertNotEqual(u,1)
        self.assertEqual(character(base,curve.p),-1)
        self.assertEqual(target,transformed.generator)


class PublicResidueTests(unittest.TestCase):
    def test_even_A_characters_match_unreduced_reference_indices(self):
        curve = SMALL[0]
        arithmetic = Arithmetic(curve)
        values = DivisionValues(curve,curve.generator)
        base = perfect_value(curve,curve.generator)
        rng = random.Random(73)
        checked = 0
        for _ in range(200):
            terms = [(rng.randrange(-3,4),rng.randrange(-2*curve.order,2*curve.order+1),rng.choice((-3,-2,-1,1,2,3)))
                     for _ in range(4)]
            if normalization_exponent(terms)[0] % 2:
                terms.append((1,0,1))
            terms = combine_terms(terms)
            scalar = rng.randrange(1,curve.order)
            exact = 1
            for a,b,e in terms:
                value = values.value(a*scalar+b)
                if not value:
                    break
                exact = exact*pow(value,e,curve.p) % curve.p
            else:
                result = public_product_character(curve,arithmetic.mul(scalar,curve.generator),terms,base)
                self.assertEqual(result['character'],character(exact,curve.p))
                self.assertEqual(result['A'] % 2,0)
                checked += 1
        self.assertGreater(checked,100)

    def test_odd_A_rejected_and_supplied_bit_recovers_parity(self):
        for curve in SMALL:
            arithmetic = Arithmetic(curve)
            values = DivisionValues(curve,curve.generator)
            base = perfect_value(curve,curve.generator)
            for k in range(1,curve.order):
                target = arithmetic.mul(k,curve.generator)
                with self.assertRaises(MissingResidueBit):
                    public_product_character(curve,target,[(1,0,1)],base)
                supplied = character(values.value(k),curve.p)
                self.assertEqual(parity_from_supplied_residue(curve,target,supplied,base),k % 2)
            # A=0 remains closed under products and powers; adjacent-character
            # ratios have A=0, B=2 and cannot become an odd-A query this way.
            adjacent = [(1,1,1),(1,0,-1)]
            doubled = [(2,0,1),(1,0,-4)]
            combined = adjacent+[(a,b,3*e) for a,b,e in doubled]
            self.assertEqual(normalization_exponent(combined),(0,2,1))
            with self.assertRaisesRegex(ValueError,'zero division-polynomial'):
                public_product_character(curve,curve.generator,[(0,0,1)],base)
            with self.assertRaises(ValueError):
                public_product_character(curve,curve.generator,[],0)
            with self.assertRaises(ValueError):
                parity_from_supplied_residue(curve,None,1,base)
        # If chi(phi(G))=+1, even the odd-A character is public, but it no
        # longer determines parity. Rescaling does not supply the new bit.
        curve = CURVES[-1]
        arithmetic = Arithmetic(curve)
        values = DivisionValues(curve,curve.generator)
        for k in (7,37):
            target = arithmetic.mul(k,curve.generator)
            result = public_product_character(curve,target,[(1,0,1)])
            self.assertEqual(result['character'],character(values.value(k),curve.p))
            with self.assertRaises(ValueError):
                parity_from_supplied_residue(curve,target,result['character'])
            changed,point,u,base = normalize_character(curve,target,random.Random(73))
            with self.assertRaises(MissingResidueBit):
                public_product_character(changed,point,[(1,0,1)],base)

    def test_halving_does_not_choose_a_scalar_bit(self):
        for curve in SMALL:
            arithmetic = Arithmetic(curve)
            inv2 = pow(2,-1,curve.order)
            for k in range(curve.order):
                target = arithmetic.mul(k,curve.generator)
                for bit in (0,1):
                    shifted = arithmetic.add(target,None if bit==0 else arithmetic.neg(curve.generator))
                    child = arithmetic.mul(inv2,shifted)
                    self.assertTrue(curve.contains(child))
                    self.assertEqual(arithmetic.add(child,child),shifted)
                    self.assertEqual(child,arithmetic.mul((k-bit)*inv2 % curve.order,curve.generator))


if __name__=='__main__':
    unittest.main()
