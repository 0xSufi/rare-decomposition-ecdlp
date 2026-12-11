"""Reusable target assumptions, interrupted searches, and checked certificates."""

from unittest import TestCase, main, skipIf
from unittest.mock import patch

from relation_oracle import Curve, verify_certificate
from toy_experiment import mul

try:
    from incremental_sat_oracle import IncrementalSATOracle, solve_sat_powers
except ImportError:
    IncrementalSATOracle = None


@skipIf(IncrementalSATOracle is None, 'optional python-sat and z3-solver are not installed')
class IncrementalSATTests(TestCase):
    def test_all_small_targets_reuse_one_formula(self):
        for curve in (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4))):
            for shape in ('balanced','chain'):
                with IncrementalSATOracle(curve,shape) as oracle:
                    digest = oracle.metadata['cnf_sha256']
                    # Alternating signs uses the same x assumptions with different Q.
                    scalars = [k for i in range(1,(curve.order+1)//2) for k in (i,curve.order-i)]
                    for index,scalar in enumerate(scalars,1):
                        target = mul(scalar,curve.generator,curve.p,curve.a)
                        result = oracle.query(target)
                        self.assertEqual(result['status'],'recovered')
                        self.assertEqual(result['query_index'],index)
                        self.assertEqual(result['cnf_sha256'],digest)
                        self.assertEqual(result['model']['target_x'],target[0])
                        self.assertEqual(result['certificate']['scalar'],scalar)
                        self.assertEqual(result['certificate']['V'],1)
                        self.assertTrue(verify_certificate(curve,target,result['certificate']))
                        self.assertGreaterEqual(result['online_seconds'],result['native_seconds'])
                with self.assertRaisesRegex(RuntimeError,'closed'):
                    oracle.query(curve.generator)

    def test_conflict_exhaustion_retains_valid_state(self):
        curve = Curve(31,0,3,43,(1,2))
        target = mul(37,curve.generator,curve.p,curve.a)
        with IncrementalSATOracle(curve) as oracle:
            result = oracle.query(target,conflict_budget=1)
            self.assertEqual((result['status'],result['reason']),('incomplete','conflict_budget'))
            self.assertIsNone(result['certificate'])
            self.assertEqual(result['information_rank_gain'],0)
            for scalar in (21,37):
                result = oracle.query(mul(scalar,curve.generator,curve.p,curve.a))
                self.assertEqual(result['certificate']['scalar'],scalar)

    def test_reset_reproduces_fresh_conflict_budget_behavior(self):
        curve = Curve(31,0,3,43,(1,2))
        with IncrementalSATOracle(curve) as oracle:
            target = mul(7,curve.generator,curve.p,curve.a)
            first = oracle.query(target,conflict_budget=1000)
            self.assertEqual(first['status'],'recovered')
            oracle.query(mul(21,curve.generator,curve.p,curve.a))
            self.assertGreaterEqual(oracle.reset_search(),0)
            repeated = oracle.query(target,conflict_budget=1000)
            self.assertEqual(repeated['status'],first['status'])
            self.assertEqual(repeated['certificate'],first['certificate'])
            self.assertEqual(repeated['statistics'],first['statistics'])
            self.assertEqual(repeated['cnf_sha256'],first['cnf_sha256'])
            self.assertEqual(repeated['search_generation'],1)
        with self.assertRaisesRegex(RuntimeError,'closed'):
            oracle.reset_search()

    def test_wall_interrupt_is_cleared_before_reuse(self):
        class ImmediateTimer:
            def __init__(self, seconds, callback):
                self.callback = callback
            def start(self):
                self.callback()
            def cancel(self):
                pass
            def join(self):
                pass

        curve = Curve(31,0,3,43,(1,2))
        target = mul(37,curve.generator,curve.p,curve.a)
        with IncrementalSATOracle(curve) as oracle:
            with patch('incremental_sat_oracle.Timer',ImmediateTimer):
                result = oracle.query(target)
            self.assertEqual((result['status'],result['reason']),('incomplete','wall_interrupt'))
            self.assertTrue(result['interrupt_requested'])
            self.assertIsNone(result['certificate'])
            result = oracle.query(target)
            self.assertEqual(result['certificate']['scalar'],37)

    def test_false_exclusions_and_corrupted_models_are_rejected(self):
        curve = Curve(5,2,1,7,(0,1))
        with IncrementalSATOracle(curve) as oracle:
            with patch.object(oracle.solver,'solve_limited',return_value=False):
                with self.assertRaisesRegex(AssertionError,'complete signed-power coverage'):
                    oracle.query(curve.generator)
            with patch.object(oracle.solver,'get_model',return_value=[]):
                with self.assertRaisesRegex(AssertionError,'complete Boolean assignment'):
                    oracle.query(curve.generator)
            false_assignment = list(range(-1,-oracle.cnf.variables-1,-1))
            with patch.object(oracle.solver,'get_model',return_value=false_assignment):
                with self.assertRaisesRegex(AssertionError,'original CNF clause'):
                    oracle.query(curve.generator)
            target = mul(2,curve.generator,curve.p,curve.a)
            with patch.object(oracle.solver,'get_model',return_value=false_assignment):
                with self.assertRaisesRegex(AssertionError,'target assumptions'):
                    oracle.query(target)

    def test_identity_inputs_and_total_cost(self):
        curve = Curve(13,0,2,19,(1,4))
        with IncrementalSATOracle(curve) as oracle:
            with patch.object(oracle.solver,'solve_limited',side_effect=AssertionError('unnecessary SAT call')):
                result = oracle.query(None)
            self.assertTrue(verify_certificate(curve,None,result['certificate']))
            self.assertEqual(result['native_seconds'],0)
            for options in (dict(timeout_ms=0),dict(conflict_budget=0)):
                with self.assertRaises(ValueError):
                    oracle.query(curve.generator,**options)
            with self.assertRaisesRegex(ValueError,'invalid public target'):
                oracle.query((0,0))
            digest = oracle.metadata['cnf_sha256']
        result = solve_sat_powers(curve,curve.generator)
        self.assertEqual(result['cnf_sha256'],digest)
        self.assertTrue(result['setup_charged'])
        self.assertGreaterEqual(result['seconds'],result['setup_seconds']+result['online_seconds'])
        self.assertEqual(result['group_additions'],result['setup_group_additions']+
                         sum(v for k,v in result['counts'].items() if k.endswith('_group_additions')))
        for options in (dict(shape='bad'),dict(encoding='quotient')):
            with self.assertRaises(ValueError):
                IncrementalSATOracle(curve,**options)


if __name__ == '__main__':
    main()
