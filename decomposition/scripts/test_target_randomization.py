"""Affine transport preserves informative relations, including zero targets."""

from copy import deepcopy
import unittest

from relation_oracle import Curve, pullback_certificate, verify_certificate
from toy_experiment import mul

try:
    from audit_sat_coverage import shift_trials
except ImportError:
    shift_trials = None


class CertificatePullbackTests(unittest.TestCase):
    def test_every_affine_transport_on_small_group(self):
        curve = Curve(5,2,1,7,(0,1))
        for scalar in range(curve.order):
            target = mul(scalar,curve.generator,curve.p,curve.a)
            for u in range(curve.order):
                for v in range(1,curve.order):
                    shifted_scalar = (u+v*scalar) % curve.order
                    shifted = mul(shifted_scalar,curve.generator,curve.p,curve.a)
                    # Exercise arbitrary nonzero inner V, not only the SAT V=1 case.
                    weight = (u % (curve.order-1))+1
                    inner = dict(columns=[shifted],U=-weight*shifted_scalar % curve.order,
                                 V=weight,scalar=shifted_scalar,
                                 terms=[dict(weight=weight,u=0,v=1,row=[[0,1]]),
                                        dict(weight=-weight,u=shifted_scalar,v=0,row=[[0,1]])])
                    original = deepcopy(inner)
                    result = pullback_certificate(curve,target,u,v,inner)
                    self.assertEqual(result['scalar'],scalar)
                    self.assertEqual(result['V'],v*weight % curve.order)
                    self.assertTrue(verify_certificate(curve,target,result))
                    self.assertEqual(inner,original)

    def test_reject_uninformative_transformation_and_invalid_source(self):
        curve = Curve(5,2,1,7,(0,1))
        inner = dict(columns=[],U=6,V=1,scalar=1,terms=[dict(weight=1,u=6,v=1,row=[])])
        for u,v in ((0,0),(-1,1),(7,1),(0,7)):
            with self.assertRaises(ValueError):
                pullback_certificate(curve,curve.generator,u,v,inner)
        with self.assertRaises(ValueError):
            pullback_certificate(curve,curve.generator,1,1,inner)
        self.assertEqual(pullback_certificate(curve,curve.generator,0,1,inner)['scalar'],1)


@unittest.skipIf(shift_trials is None,'optional SAT dependencies are not installed')
class ShiftTrialTests(unittest.TestCase):
    def test_unknown_attempts_and_later_informative_recovery(self):
        class StubOracle:
            curve = Curve(5,2,1,7,(0,1))
            calls = 0
            def reset_search(self):
                return 0
            def query(self,point,timeout,budget):
                self.calls += 1
                result = dict(status='incomplete',reason='conflict_budget',certificate=None,
                              recovery_source=None,group_additions=0)
                if self.calls == 2:
                    h = next(i for i in range(self.curve.order)
                             if mul(i,self.curve.generator,self.curve.p,self.curve.a)==point)
                    certificate = dict(columns=[],U=-h % self.curve.order,V=1,scalar=h,
                                       terms=[dict(weight=1,u=-h % self.curve.order,v=1,row=[])])
                    result.update(status='recovered',reason='',certificate=certificate,
                                  recovery_source='stub_verified_relation')
                return result

        oracle = StubOracle()
        result = shift_trials(oracle,oracle.curve.generator,max_attempts=1)
        self.assertEqual(result['status'],'incomplete')
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['information_rank_gain'],0)
        oracle = StubOracle()
        result = shift_trials(oracle,oracle.curve.generator,max_attempts=3)
        self.assertEqual(len(result['queries']),2)
        self.assertEqual(result['certificate']['scalar'],1)
        self.assertEqual(result['certificate']['V'],1)
        self.assertTrue(verify_certificate(oracle.curve,oracle.curve.generator,result['certificate']))

    def test_identity_hit_is_distinguished_from_sat_discovery(self):
        import random
        from incremental_sat_oracle import IncrementalSATOracle
        curve = Curve(5,2,1,7,(0,1))
        u = random.Random(173).randrange(curve.order)
        target = mul(-u % curve.order,curve.generator,curve.p,curve.a)
        with IncrementalSATOracle(curve) as oracle:
            result = shift_trials(oracle,target,seed=173,max_attempts=1)
            self.assertEqual(result['recovery_source'],'identity_target')
            self.assertEqual(result['queries'][0]['result']['native_seconds'],0)
            self.assertEqual(result['certificate']['scalar'],-u % curve.order)
            self.assertTrue(verify_certificate(curve,target,result['certificate']))
            with self.assertRaises(ValueError):
                shift_trials(oracle,target,max_attempts=0)
            with self.assertRaisesRegex(ValueError,'invalid public target'):
                shift_trials(oracle,(0,0))


if __name__ == '__main__':
    unittest.main()
