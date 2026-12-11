"""Local character evaluations and the precise scope of the support bound."""

import importlib.util
from math import isqrt
import unittest
from unittest.mock import patch

from compact_dual_residue import kernel_constants
from eds_public_audit import character
from frobenius_label_audit import SMALL
from miller_character_bound import (audit_product,error_floor,families,
                                    interpolation_control,miller_local,
                                    product_divisor,product_local,support_floor)
from relation_oracle import Curve
from toy_experiment import add,mul


CASES = SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)))


def linear_miller_in_x(curve,base,index,target):
    """Independent linear chain, using x-x(T) as the finite local parameter."""
    p,a = curve.p,curve.a
    current,valuation,unit = base,0,1
    for _ in range(1,index):
        endpoint = add(current,base,p,a)
        if current is None:
            v,u = 0,1
        elif target is None:
            v,u = (-2 if endpoint is None else -1),1
        else:
            x,y = target
            y1 = (3*x*x+a)*pow(2*y,-1,p) % p
            y2 = (3*x-y1*y1)*pow(2*y,-1,p) % p
            if endpoint is None:
                value = (x-current[0]) % p
                v,u = (0,value) if value else (1,1)
            else:
                slope = ((3*base[0]**2+a)*pow(2*base[1],-1,p) if current==base else
                         (base[1]-current[1])*pow(base[0]-current[0],-1,p)) % p
                coefficients = ((-y+current[1]+slope*(x-current[0])) % p,
                                (slope-y1) % p,-y2 % p)
                nv = next(i for i,c in enumerate(coefficients) if c)
                value = (x-endpoint[0]) % p
                dv,du = (0,value) if value else (1,1)
                v,u = nv-dv,coefficients[nv]*pow(du,-1,p) % p
            # The invariant parameter has dx/dt=2y; only the first derivative
            # affects a leading unit, even when the valuation is negative.
            u = u*pow(2*y,v,p) % p
        valuation += v
        unit = unit*u % p
        current = endpoint
    return valuation,unit


class MillerCharacterBoundTests(unittest.TestCase):
    def test_binary_local_values_against_linear_chain_in_different_coordinate(self):
        for curve in CASES:
            r = curve.order
            for j in (1,2,r-1):
                base = mul(j,curve.generator,curve.p,curve.a)
                for n in (1,2,3,r-1,r,r+1,2*r+1):
                    for k in range(r):
                        target = mul(k,curve.generator,curve.p,curve.a)
                        self.assertEqual(miller_local(curve,base,n,target)[:2],
                                         linear_miller_in_x(curve,base,n,target))

    def test_unreduced_indices_and_norm_constant(self):
        for curve in SMALL:
            product = 1
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                v,u,_ = miller_local(curve,curve.generator,curve.order,target)
                V,U,_ = miller_local(curve,curve.generator,curve.order**2+1,target)
                self.assertEqual((V,U),(curve.order*v,pow(u,curve.order,curve.p)))
                self.assertEqual(miller_local(curve,curve.generator,1,target)[:2],(0,1))
                product = product*u % curve.p
            self.assertEqual(product,pow(-kernel_constants(curve)['C'],curve.order,curve.p))

    def test_census_ramified_and_square_shift_products(self):
        for curve in CASES:
            for name,terms,constant in families(curve):
                result = audit_product(curve,terms,constant,name)
                s,b,e = (result[k] for k in ('geometric_support','shift_branch_degree',
                                             'errors_outside_support'))
                self.assertLessEqual(b,2*s)
                self.assertEqual(b % 2,0)
                self.assertGreaterEqual(e,error_floor(curve.p,curve.order,s,b))
                if b:
                    self.assertLessEqual(result['cover_character_sum']**2,b*b*curve.p)
                else:
                    self.assertEqual(result['cover_character_sum'],curve.order)
                    self.assertTrue(all(row['shift_character']==1 for row in result['rows']))
                if not e:
                    self.assertGreaterEqual(s,support_floor(curve.p,curve.order))

    def test_constant_twist_and_cancellation_do_not_fake_an_unramified_cover(self):
        curve = SMALL[2]
        eta = next(x for x in range(2,curve.p) if character(x,curve.p)==-1)
        term = dict(index=curve.order,exponent=1,base=curve.generator,shift=None)
        for terms,constant in (([],1),([],eta),([term,dict(term,exponent=-1)],eta)):
            result = audit_product(curve,terms,constant)
            self.assertEqual(result['geometric_support'],0)
            self.assertEqual(result['shift_branch_degree'],0)
            self.assertEqual(result['cover_character_sum'],curve.order)
            self.assertEqual(result['errors_outside_support'],
                             (curve.order-1)//2 if constant==1 else (curve.order+1)//2)
        # A generic nonsquare constant H has sum -r and a disconnected cover;
        # it is not a possible unramified H=F(T)F(T+G) here.
        self.assertEqual(sum(character(eta,curve.p) for _ in range(curve.order)),-curve.order)

    def test_support_rounding_is_exact_for_small_and_large_inputs(self):
        pairs = [(p,r) for p in (5,7,13,31,509) for r in range(5,200,2)]
        pairs += [(8388593,8386921),(2**256-189,2**256-357)]
        for p,r in pairs:
            s = support_floor(p,r)
            self.assertGreaterEqual(4*s+isqrt(4*s*s*p),r-2)
            self.assertLess(4*(s-1)+isqrt(4*(s-1)**2*p),r-2)
        for p,r in ((3,7),(13,2),(13,3),(13,6),(13,True),(13,7.0)):
            with self.assertRaises(ValueError):
                support_floor(p,r)

    @unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
    def test_exact_dense_control_has_nonrational_zeros(self):
        from flint import fmpz_mod_poly_ctx
        for curve in (SMALL[1],Curve(509,3,3,541,(2,148))):
            result = interpolation_control(curve)
            ctx = fmpz_mod_poly_ctx(curve.p)
            X = ctx([0,1])
            P,norm = ctx(result['coefficient_polynomial']),ctx(result['norm'])
            f = X**3+curve.a*X+curve.b
            self.assertEqual(norm,result['constant']**2-result['ordinate_scale']**2*f*P*P)
            self.assertEqual(norm.gcd(X**curve.p-X).degree(),0)
            self.assertEqual(result['rational_support'],1)
            self.assertGreaterEqual(result['geometric_support'],result['required_support'])
            self.assertEqual(result['geometric_branch_degree'] % 2,0)
            for k in range(1,curve.order):
                x,y = mul(k,curve.generator,curve.p,curve.a)
                value = (result['constant']+result['ordinate_scale']*y*int(P(x))) % curve.p
                self.assertEqual(value,1 if k % 2==0 else result['nonsquare'])
            if curve.order==541:
                self.assertGreater(result['required_support'],result['rational_support'])

    def test_evaluation_does_not_use_reference_labels_or_extension_fields(self):
        curve = SMALL[2]
        target = mul(23,curve.generator,curve.p,curve.a)
        terms = [dict(index=curve.order**2+1,exponent=-1,base=curve.generator,
                      shift=mul(7,curve.generator,curve.p,curve.a))]
        expected = product_local(curve,target,terms)
        with patch('miller_character_bound.mul',side_effect=AssertionError('enumeration')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm')), \
             patch('lang_fiber_oracle.LangFiber',side_effect=AssertionError('extension')):
            self.assertEqual(product_local(curve,target,terms),expected)

    def test_invalid_domains_and_factors(self):
        curve = SMALL[1]
        term = dict(index=curve.order,exponent=1,base=curve.generator)
        for update in (dict(index=0),dict(index=True),dict(index=1.5),dict(exponent=0.5),
                       dict(base=None),dict(base=(0,0)),dict(shift=(0,0))):
            with self.assertRaises(ValueError):
                product_divisor(curve,[dict(term,**update)])
        with self.assertRaises(ValueError):
            product_local(curve,curve.generator,[term],0)
        with self.assertRaises(ValueError):
            audit_product(Curve(13,0,1,3,(0,1)),[])


if __name__=='__main__':
    unittest.main()
