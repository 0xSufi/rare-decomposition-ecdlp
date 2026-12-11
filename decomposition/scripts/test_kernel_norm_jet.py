"""Independent affine jets and root products for differentiated resultants."""

import importlib.util
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from interval_norm_oracle import BudgetExpired
from kernel_jet_audit import Dual,jet_add,lift_point,recover_from_supplied_jet
from kernel_norm_jet import KernelNormJet,resultant_jet,solve_kernel_norm_jet
from relation_oracle import Curve,read_instance,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


def direct_jet(curve,X):
    """Independent linear product using affine addition over dual numbers."""
    G = lift_point(curve,curve.generator)
    point = G
    xjet,gjet = Dual(1,0,curve.p),Dual(1,0,curve.p)
    for n in range(1,(curve.order+1)//2):
        xjet *= Dual(X,1,curve.p)-point[0].value
        gjet *= X-point[0]
        if n<(curve.order-1)//2:
            point = jet_add(curve,point,G)
    return xjet.value,xjet.linear,gjet.linear


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class KernelNormJetTests(unittest.TestCase):
    def test_resultant_differentials_against_independent_moving_root_products(self):
        from flint import fmpz_mod_poly_ctx
        rng = random.Random(20261207)
        for p in (13,31):
            ctx = fmpz_mod_poly_ctx(p)
            for m in range(1,5):
                roots = list(range(1,m+1))
                motions = [rng.randrange(p) for _ in roots]
                f,fe = ctx([1]),ctx([])
                for alpha,tangent in zip(roots,motions):
                    fe,f = fe*ctx([-alpha,1])-f*tangent,f*ctx([-alpha,1])
                for singular in (False,True):
                    for trial in range(12):
                        # Constant g with a higher-degree perturbation checks
                        # that specialization-induced degree drops lose no jet.
                        g = ctx([rng.randrange(1,p)])
                        if trial % 2:
                            g *= ctx([-m-2,1])
                        if singular:
                            g *= ctx([-roots[trial % m],1])
                        gx = ctx([rng.randrange(p) for _ in range(6)])
                        ge = ctx([rng.randrange(p) for _ in range(6)])
                        got = resultant_jet(f,fe,g,gx,ge,p)
                        expected = []
                        for perturbation in ('x','epsilon'):
                            product = Dual(1,0,p)
                            for alpha,tangent in zip(roots,motions):
                                root = Dual(alpha,tangent if perturbation=='epsilon' else 0,p)
                                derivative = ge if perturbation=='epsilon' else gx
                                value = Dual(0,0,p)
                                for i in reversed(range(max(g.degree(),derivative.degree())+1)):
                                    value = value*root+Dual(int(g[i]),int(derivative[i]),p)
                                product *= value
                            expected.append(product)
                        self.assertEqual(got,(expected[0].value,expected[0].linear,expected[1].linear))

    def test_all_field_abscissae_all_widths_against_affine_dual_products(self):
        degree_drop,tail_roots,denominator_moves = False,False,False
        for curve in SMALL:
            expected = [direct_jet(curve,X) for X in range(curve.p)]
            for width in range(1,((curve.order-1)//2)//2+1):
                engine = KernelNormJet(curve,width)
                labels = [i+s*j for i,_ in engine.giants for j,_ in engine.babies for s in (-1,1)]
                labels += [n for n,_ in engine.tail]
                self.assertEqual(sorted(labels),list(range(2,curve.order,2)))
                self.assertGreaterEqual(engine.metadata()['index_records']**2,curve.order-1)
                denominator_moves |= bool(engine.denominator_epsilon)
                for X in range(curve.p):
                    result = engine.evaluate(X)
                    got = tuple(result[key] for key in ('value','x_derivative','generator_derivative'))
                    self.assertEqual(got,expected[X],(curve.order,width,X))
                    degree_drop |= result['norm_degree']<2*engine.v
                    tail_roots |= result['value']==0 and result['query_polynomials']['common_root_degrees']==[0]
        self.assertTrue(degree_drop)
        self.assertTrue(tail_roots)
        self.assertTrue(denominator_moves)

    def test_all_small_public_recoveries_and_anomalous_control(self):
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            for k in range(1,curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                result = solve_kernel_norm_jet(curve,target)
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['certificate']['scalar'],k)
                self.assertTrue(verify_certificate(curve,target,result['certificate']))
                self.assertEqual(tuple(result['jet'][name] for name in ('value','x_derivative','generator_derivative')),
                                 direct_jet(curve,target[0]))

    def test_half_point_requires_half_tangent_in_characteristic_p(self):
        curve = SMALL[1]
        half = mul((curve.order+1)//2,curve.generator,curve.p,curve.a)
        correct = lift_point(curve,half,pow(2,-1,curve.p))
        wrong = lift_point(curve,half,(curve.order+1)//2)
        self.assertEqual(jet_add(curve,correct,correct),lift_point(curve,curve.generator))
        self.assertNotEqual(jet_add(curve,wrong,wrong),lift_point(curve,curve.generator))
        jet = KernelNormJet(curve).evaluate(2)
        self.assertEqual((jet['value'],jet['x_derivative'],jet['generator_derivative']),(0,2,9))
        with self.assertRaises(ValueError):
            recover_from_supplied_jet(curve,(2,7),dict(jet,generator_derivative=8))

    def test_public_input_path_uses_no_reference_log_or_linear_product(self):
        path = Path(__file__).resolve().parents[1]/'data/interval_norm_instances.json'
        instance = json.loads(path.read_text())[8]
        curve,target = read_instance(instance)
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference log called')), \
             patch('kernel_jet_audit.evaluate_kernel_jet',side_effect=AssertionError('linear product called')):
            result = solve_kernel_norm_jet(curve,target)
        self.assertEqual(result['status'],'recovered')
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        self.assertLess(result['index_records'],curve.order//100)
        self.assertGreaterEqual(result['index_records']**2,curve.order-1)

    def test_budget_exhaustion_remains_unknown(self):
        curve = SMALL[-1]
        result = solve_kernel_norm_jet(curve,curve.generator,max_seconds=1e-12)
        self.assertEqual(result['status'],'unknown')
        self.assertIsNone(result['certificate'])
        engine = KernelNormJet(curve)
        engine.deadline = 0
        with self.assertRaises(BudgetExpired):
            engine.evaluate(1)
        with patch.object(KernelNormJet,'evaluate',side_effect=BudgetExpired):
            result = solve_kernel_norm_jet(curve,curve.generator)
        self.assertEqual(result['status'],'unknown')
        self.assertIsNone(result['certificate'])

    def test_invalid_input(self):
        curve = SMALL[1]
        for target in (None,(0,0)):
            with self.assertRaises(ValueError):
                solve_kernel_norm_jet(curve,target)
        for width in (0,-1,True,2.5,100):
            with self.assertRaises(ValueError):
                KernelNormJet(curve,width)
        for budget in (0,-1,True,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                solve_kernel_norm_jet(curve,curve.generator,max_seconds=budget)
        engine = KernelNormJet(curve)
        with self.assertRaises(ValueError):
            engine.evaluate(True)
        f = engine.ctx([1,0,1])
        with self.assertRaises(ValueError):
            resultant_jet(f,engine.ctx([]),f,engine.ctx([]),engine.ctx([]),curve.p)


if __name__=='__main__':
    unittest.main()
