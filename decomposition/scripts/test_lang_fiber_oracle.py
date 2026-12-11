"""Lang-fiber extraction, signed transfer, and charged recovery semantics."""

from dataclasses import replace
import importlib.util
import time
import unittest
from unittest.mock import patch

from lang_fiber_oracle import LangFiber,new_stats,solve_lang_fiber
from relation_oracle import Curve,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class LangFiberTests(unittest.TestCase):
    def test_extraction_is_squarefree_and_has_exact_irreducible_degree(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            field = LangFiber(curve)
            X = field.ctx([0,1])
            self.assertTrue(field.ready)
            self.assertEqual(field.raw.degree(),2*curve.p+2)
            self.assertEqual(field.raw,field.modulus*field.quadratic_part)
            self.assertEqual(field.raw.gcd(field.raw.derivative()),1)
            self.assertEqual(field.modulus.degree(),curve.order)
            self.assertTrue(field.modulus.is_irreducible())
            self.assertEqual(field.quadratic_part.degree(),2*curve.p+2-curve.order)
            self.assertEqual(X.powmod(curve.p**2,field.quadratic_part),X % field.quadratic_part)
            self.assertEqual(field.modulus.gcd(field.quadratic_part),1)
            self.assertEqual(field.metadata()['modulus_coefficient_slots'],curve.order+1)

    def test_every_target_matches_full_signed_frobenius_orbit_and_certificate(self):
        cases = 0
        for curve in SMALL:
            field = LangFiber(curve)
            current = field.base
            seen = set()
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                self.assertEqual(current,field.translate(field.base,target,new_stats()))
                seen.add(tuple(int(c) for c in current[0]))
                result = field.query(target)
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertEqual(result['frobenius_steps'],k)
                self.assertEqual(result['query_field_operations']['modular_powers'],2*k)
                verify_certificate(curve,target,result['certificate'])
                current = field.frobenius(current,new_stats())
                cases += 1
            self.assertEqual(current,field.base)
            self.assertEqual(len(seen),curve.order)
        self.assertEqual(cases,69)

    def test_generator_sign_is_carried_by_ordinate(self):
        curve = SMALL[1]
        other = replace(curve,generator=(curve.generator[0],-curve.generator[1] % curve.p))
        left,right = LangFiber(curve),LangFiber(other)
        self.assertEqual(left.modulus,right.modulus)
        self.assertEqual(left.base[0],right.base[0])
        self.assertEqual(left.base[1],-right.base[1])
        target = mul(2,curve.generator,curve.p,curve.a)
        self.assertEqual(left.query(target)['certificate']['scalar'],2)
        self.assertEqual(right.query(target)['certificate']['scalar'],curve.order-2)

    def test_trace_and_norm_are_identical_under_every_rational_translation(self):
        for curve in SMALL:
            field = LangFiber(curve)
            trace,norm = field.ctx(0),field.ctx(1)
            current = field.base
            for _ in range(curve.order):
                trace += current[0]
                norm = norm*current[0] % field.modulus
                current = field.frobenius(current,new_stats())
            self.assertEqual(trace,-field.modulus[curve.order-1])
            self.assertEqual(norm,-field.modulus[0])  # r is odd
            # Each translate is a different cyclic starting point in the same
            # orbit, so the complete trace and norm cannot label that start.
            for k in range(curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                current = field.translate(field.base,target,new_stats())
                translated_trace,translated_norm = field.ctx(0),field.ctx(1)
                for _ in range(curve.order):
                    translated_trace += current[0]
                    translated_norm = translated_norm*current[0] % field.modulus
                    current = field.frobenius(current,new_stats())
                self.assertEqual((translated_trace,translated_norm),(trace,norm))

    def test_public_recovery_does_not_call_a_reference_logarithm(self):
        curve = SMALL[2]
        target = (16,10)  # fixed public point, independent of the solver
        self.assertTrue(curve.contains(target))
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')):
            result = solve_lang_fiber(curve,target,max_seconds=None)
        self.assertEqual(result['status'],'recovered')
        verify_certificate(curve,target,result['certificate'])

    def test_limits_and_expired_budgets_remain_unknown(self):
        curve = SMALL[2]
        with patch('lang_fiber_oracle.LangFiber',side_effect=AssertionError('oversize field allocated')):
            result = solve_lang_fiber(curve,curve.generator,max_field_degree=42)
        self.assertEqual((result['status'],result['reason']),('unknown','field_degree_limit'))
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['modulus_coefficient_slots'],0)
        expired = LangFiber(curve,deadline=time.perf_counter()-1)
        result = expired.query(curve.generator)
        self.assertFalse(result['setup_complete'])
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['reason'],'budget_exhausted')
        field = LangFiber(curve)
        field.deadline = time.perf_counter()-1
        result = field.query(curve.generator)
        self.assertTrue(result['setup_complete'])
        self.assertEqual(result['status'],'unknown')
        self.assertIsNone(result['certificate'])

    def test_invalid_inputs(self):
        curve = SMALL[1]
        for budget in (0,-1,True,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                solve_lang_fiber(curve,curve.generator,max_seconds=budget)
        for limit in (0,-1,True,3.5):
            with self.assertRaises(ValueError):
                solve_lang_fiber(curve,curve.generator,max_field_degree=limit)
        with self.assertRaises(ValueError):
            LangFiber(Curve(13,0,1,3,(0,1)))  # valid subgroup, cofactor > 1
        with self.assertRaises(ValueError):
            LangFiber(curve).query((0,0))


if __name__=='__main__':
    unittest.main()
