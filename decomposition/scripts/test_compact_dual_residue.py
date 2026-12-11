"""Independent products, dense duals, local expansions, and charged recovery."""

from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from compact_dual_residue import (LangDivisionValues,ResidueIntervalTrace,describe_kernel,
                                  integrate_residue,kernel_constants,residue_circuit,solve)
from compact_interval_trace import CompactIntervalTrace
from frobenius_label_audit import SMALL
from lang_fiber_oracle import LangFiber
from relation_oracle import Curve,verify_certificate
from toy_experiment import mul


NEGATIVE_GAP = Curve(19,2,10,17,(3,9))
CASES = SMALL+(NEGATIVE_GAP,)


def explicit_kernel(curve,ctx):
    X,H = ctx([0,1]),ctx(1)
    for i in range(1,(curve.order+1)//2):
        H *= X-mul(i,curve.generator,curve.p,curve.a)[0]
    return H


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class CompactDualResidueTests(unittest.TestCase):
    def test_kernel_derivative_constants_at_every_finite_point(self):
        from flint import fmpz_mod_poly_ctx
        for curve in CASES:
            H = explicit_kernel(curve,fmpz_mod_poly_ctx(curve.p))
            for k in range(1,curve.order):
                Q = mul(k,curve.generator,curve.p,curve.a)
                recipe = kernel_constants(replace(curve,generator=Q))
                actual = 2*Q[1]*int(H.derivative()(Q[0])) % curve.p
                self.assertEqual(recipe['C'],actual)
                self.assertEqual(recipe['bezout_r']*curve.order
                                 +recipe['bezout_p_minus_one']*(curve.p-1),1)
                self.assertLess(recipe['jet_recurrence_nodes'],10*curve.order.bit_length())

    def test_compact_kernel_and_residue_against_independent_constructions(self):
        for original in CASES:
            for sign in (1,-1):
                curve = replace(original,generator=(original.generator[0],
                                                      sign*original.generator[1] % original.p))
                dense = CompactIntervalTrace(curve)
                field,L = dense.field,dense.field.modulus
                H,rho,stats = residue_circuit(field)
                self.assertEqual(H,explicit_kernel(curve,field.ctx) % L)
                self.assertEqual(rho,dense.normalization['a']
                                 *(dense.dual.powmod(curve.p,L)-dense.dual) % L)
                psi = LangDivisionValues(field)
                self.assertEqual(H.powmod(curve.order,L)*stats['recipe']['dual_isogeny_value'] % L,
                                 psi.value(curve.order))
                dual,_ = integrate_residue(field,rho,dense.normalization['a'])
                self.assertEqual(dual,dense.dual)

    def test_all_interval_bits_and_dual_pairings(self):
        checks = 0
        for curve in CASES:
            engine = ResidueIntervalTrace(curve)
            dense = CompactIntervalTrace(curve)
            self.assertEqual(engine.dual,dense.dual)
            current = dense.seed
            for i in range(curve.order):
                self.assertEqual(engine.trace(engine.dual*current),int(i==0))
                self.assertEqual(engine.trace(engine.residue*current),(int(i==1)-int(i==0)) % curve.p)
                current = current.powmod(curve.p,engine.field.modulus)
            for m in range(curve.order+1):
                for k in range(curve.order):
                    Q = mul(k,curve.generator,curve.p,curve.a)
                    self.assertEqual(engine.bit(Q,m),int(k<m))
                    checks += 1
        self.assertEqual(checks,2634)

    def test_additive_integration_round_trip_and_invalid_trace(self):
        for curve in CASES:
            field = LangFiber(curve)
            L,X = field.modulus,field.base[0]
            value = field.ctx(1)
            for _ in range(curve.order):
                rho = (value.powmod(curve.p,L)-value) % L
                actual,_ = integrate_residue(field,3*rho % L,3)
                trace = int((value*L.derivative() % L)[curve.order-1])
                self.assertEqual(actual,(value+(1-trace)*pow(curve.order,-1,curve.p)) % L)
                value = value*X % L
            with self.assertRaises(ValueError):
                integrate_residue(field,field.ctx(1))
            with self.assertRaises(ValueError):
                integrate_residue(field,field.ctx(0),0)

    def test_local_miller_leading_coefficient_and_unreduced_division_indices(self):
        for curve in CASES:
            field = LangFiber(curve)
            L,X,Y = field.modulus,*field.base
            values = LangDivisionValues(field)
            def add(P,Q):
                x,y = P
                u,v = Q
                slope = ((3*x*x+curve.a)*(2*y).inverse_mod(L) if P==Q else
                         (v-y)*(u-x).inverse_mod(L)) % L
                z = (slope*slope-x-u) % L
                return z,(slope*(x-z)-y) % L
            current = add(field.base,field.base)
            leading = -2*Y % L
            for n in range(2,curve.order+1):
                psi = values.value(n)
                point = ((X-values.value(n-1)*values.value(n+1)*(psi*psi).inverse_mod(L)) % L,
                         values.value(2*n)*(2*psi.powmod(4,L)).inverse_mod(L) % L)
                self.assertEqual(point,current)
                self.assertEqual(leading,(-1)**(n+1)*psi*values.value(n-1).inverse_mod(L) % L)
                if n<curve.order:
                    slope = (Y-current[1])*(X-current[0]).inverse_mod(L) % L
                    following = add(current,field.base)
                    factor = (2*Y*slope-3*X*X-curve.a)*(X-following[0]).inverse_mod(L) % L
                    leading = leading*factor % L
                    current = following

    def test_every_small_recovery_without_a_matrix_or_reference_logarithm(self):
        with patch('flint.nmod_mat',side_effect=AssertionError('matrix allocated')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')), \
             patch('lang_fiber_oracle.LangFiber.query',side_effect=AssertionError('orbit search called')):
            for curve in CASES:
                engine = ResidueIntervalTrace(curve)
                for k in range(curve.order):
                    Q = mul(k,curve.generator,curve.p,curve.a)
                    result = engine.query(Q)
                    self.assertEqual(result['status'],'recovered')
                    self.assertEqual(result['certificate']['scalar'],k)
                    self.assertEqual(result['integration']['dense_matrix_entries'],0)
                    self.assertEqual(result['integration']['integration_conjugates'],curve.order)
                    self.assertLessEqual(result['trace_queries'],2*(curve.order-1).bit_length())
                    verify_certificate(curve,Q,result['certificate'])

    def test_descriptions_limits_and_unsupported_domain(self):
        curve = SMALL[0]
        with patch('compact_dual_residue.LangFiber',side_effect=AssertionError('field constructed')):
            self.assertEqual(describe_kernel(curve)['status'],'kernel_described')
            result = solve(curve,curve.generator,max_degree=curve.order-1)
            self.assertEqual(result['reason'],'explicit_representation_limit')
            anomalous = Curve(7,0,5,7,(3,2))
            self.assertEqual(solve(anomalous,anomalous.generator)['reason'],'unsupported_residue_domain')
        for bound in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                solve(curve,curve.generator,max_degree=bound)
        with self.assertRaises(ValueError):
            kernel_constants(anomalous)
        with self.assertRaises(ValueError):
            ResidueIntervalTrace(curve).bit((0,0))


if __name__=='__main__':
    unittest.main()
