"""Parity extraction, global identities, and exceptional local pole cases."""

from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from alternating_section_oracle import (AlternatingSectionOracle,Jet2,polynomial_jet,
                                        recover_from_parity,regularized_value,solve)
from audit_alternating_section import evaluate_section
from compact_dual_residue import residue_circuit
from compact_interval_trace import CompactIntervalTrace,evaluate_recipe,interval_recipe
from frobenius_label_audit import SMALL
from lang_fiber_oracle import LangFiber,new_stats
from relation_oracle import Arithmetic,Curve
from residue_contraction_audit import evaluate_ratio,ratio_recipe
from toy_experiment import mul


CASES = SMALL+(Curve(19,2,10,17,(3,9)),)


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class AlternatingSectionTests(unittest.TestCase):
    def test_every_small_point_and_all_three_second_order_cases(self):
        for curve in CASES:
            engine = AlternatingSectionOracle(curve)
            B = mul(curve.p-1,curve.generator,curve.p,curve.a)
            exceptional = {B,(B[0],-B[1] % curve.p),mul(pow(2,-1,curve.order),B,curve.p,curve.a)}
            for k in range(curve.order):
                point = mul(k,curve.generator,curve.p,curve.a)
                record = engine.parity_record(point)
                self.assertEqual(record['bit'],k % 2)
                self.assertEqual(record['jet_order'],0 if point is None else 2 if point in exceptional else 1)
                result = engine.query(point)
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertLessEqual(result['parity_queries'],(curve.order-1).bit_length())
            self.assertEqual(engine.construction['labelled_points_enumerated'],curve.order)

    def test_global_plus_equation_on_a_different_fiber(self):
        for curve in CASES:
            engine = AlternatingSectionOracle(curve)
            other = replace(curve,generator=mul(2,curve.generator,curve.p,curve.a))
            field = LangFiber(other)
            value = evaluate_section(engine,field)
            point = field.translate(field.base,curve.generator,new_stats())
            ratio = evaluate_ratio(field,ratio_recipe(curve,curve.generator))
            self.assertEqual((ratio*evaluate_section(engine,field,point)+value) % field.modulus,1)

    def test_alternating_weight_and_all_base_field_parameters(self):
        for curve in SMALL:
            dense = CompactIntervalTrace(curve)
            field,L = dense.field,dense.field.modulus
            _,rho,_ = residue_circuit(field)
            orbit,current = [],rho
            for _ in range(curve.order):
                orbit.append(current)
                current = current.powmod(curve.p,L)
            engine = AlternatingSectionOracle(curve)
            weight = rho*evaluate_section(engine,field) % L
            self.assertEqual(weight,sum(((-1)**j*v for j,v in enumerate(orbit)),field.ctx(0))
                             *pow(2,-1,curve.p) % L)
            theta=[]
            for k in range(curve.order):
                point=mul(k,curve.generator,curve.p,curve.a)
                shifted=field.translate(field.base,Arithmetic(curve).neg(point),new_stats())
                theta.append(evaluate_recipe(field,interval_recipe(curve,1,dense.normalization,
                                              Arithmetic(curve)),shifted))
            for z in range(curve.p):
                parametric=sum((pow(z,j,curve.p)*v for j,v in enumerate(orbit)),field.ctx(0)) % L
                for k,seed in enumerate(theta):
                    expected=(pow(z,curve.order-1,curve.p)-1 if k==0 else
                              (1-z)*pow(z,curve.order-1-k,curve.p)) % curve.p
                    self.assertEqual(dense.trace(parametric*seed % L),expected)

    def test_character_values_do_not_fix_the_derivative_of_an_arbitrary_lift(self):
        from flint import fmpz_mod_poly_ctx
        for curve in SMALL:
            ctx=fmpz_mod_poly_ctx(curve.p);z=ctx([0,1]);modulus=z**curve.order-1
            canonical=1+2*z+z*z
            alternative=canonical+modulus*(3+z)
            self.assertEqual(alternative % modulus,canonical)
            self.assertEqual(int(alternative.derivative()(1)-canonical.derivative()(1)),
                             4*curve.order % curve.p)
            # Reducing to degree < r restores the canonical derivative.
            self.assertEqual((alternative % modulus).derivative(),canonical.derivative())

    def test_conditional_reducer_rejects_unavailable_invalid_and_noncanonical_bits(self):
        curve=SMALL[1]
        for answer,reason in ((None,'parity_unavailable'),(2,'invalid_parity_bit'),
                              ('0','invalid_parity_bit')):
            result=recover_from_parity(curve,curve.generator,lambda _:answer)
            self.assertEqual(result['status'],'unknown')
            self.assertEqual(result['reason'],reason)
            self.assertIsNone(result['certificate'])
        # Five false 1-bits give 31, congruent to 12 modulo 19, but not
        # the canonical representative; merely reaching O must not certify it.
        target=mul(12,curve.generator,curve.p,curve.a)
        result=recover_from_parity(curve,target,lambda _:1)
        self.assertEqual(result['reason'],'point_verification_failed')
        self.assertIsNone(result['certificate'])
        result=recover_from_parity(curve,None,lambda _:self.fail('identity queried'))
        self.assertEqual(result['certificate']['scalar'],0)
        self.assertEqual(result['parity_queries'],0)

    def test_public_recovery_constructs_no_extension_or_reference_log(self):
        curve=replace(SMALL[2],generator=(1,29))
        target=mul(37,curve.generator,curve.p,curve.a)
        with patch('lang_fiber_oracle.LangFiber',side_effect=AssertionError('extension')), \
             patch('compact_interval_trace.CompactIntervalTrace',side_effect=AssertionError('dual')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm')):
            result=solve(curve,target)
        self.assertEqual(result['certificate']['scalar'],37)
        self.assertEqual(result['extension_degree'],1)
        self.assertEqual(result['construction']['labelled_points_enumerated'],curve.order)

    def test_jets_and_removable_values_against_polynomial_composition(self):
        from flint import fmpz_mod_poly_ctx
        ctx=fmpz_mod_poly_ctx(13);t=ctx([0,1])
        coefficients=(3,8,2,5,1)
        for x in range(13):
            point=Jet2((x,x+1,2*x),13)
            actual=ctx(list(coefficients)).compose(ctx(list(point.c))) % (t**3)
            self.assertEqual(polynomial_jet(coefficients,point).c,
                             tuple(int(actual[i]) for i in range(3)))
        self.assertEqual(regularized_value(Jet2((0,0,6),13),Jet2((0,0,3),13)),(2,2))
        for numerator,denominator in (((1,0,0),(0,1,0)),((0,0,0),(0,0,0))):
            with self.assertRaises(ValueError):
                regularized_value(Jet2(numerator,13),Jet2(denominator,13))

    def test_invalid_inputs_and_order_caps(self):
        curve=SMALL[1]
        for limit in (True,0,-1,1.5):
            with self.assertRaises(ValueError):
                solve(curve,curve.generator,limit)
        result=solve(curve,curve.generator,curve.order-1)
        self.assertEqual(result['reason'],'explicit_section_limit')
        self.assertIsNone(result['certificate'])
        anomalous=Curve(7,0,5,7,(3,2))
        self.assertEqual(solve(anomalous,anomalous.generator)['reason'],'unsupported_section_domain')
        engine=AlternatingSectionOracle(curve)
        with self.assertRaises(ValueError):
            engine.bit((0,0))
        # Corrupt the stored numerator: its local value is no longer a sign.
        engine.polynomials=tuple(tuple(2*v % curve.p for v in P) if i<2 else P
                                 for i,P in enumerate(engine.polynomials))
        with self.assertRaises(AssertionError):
            engine.bit(curve.generator)


if __name__=='__main__':
    unittest.main()
