"""Exact cyclic labels, normality requirements, and charged trace extraction."""

from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from frobenius_label_audit import (FrobeniusLabels,SMALL,interval_rank_formula,label_rank_formula,
                                   recover_with_labels,small_audit)
from relation_oracle import Curve,verify_certificate
from toy_experiment import mul


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class FrobeniusLabelTests(unittest.TestCase):
    def test_circulant_rank_including_zero_row_sum_and_anomalous_cases(self):
        from flint import nmod_mat
        for p in (5,7,11,13,17,19,23,31):
            for r in (3,5,7,11,13,19,43):
                matrix = nmod_mat([[(j-i) % r % p for j in range(r)] for i in range(r)],p)
                self.assertEqual(matrix.rank(),label_rank_formula(p,r))
                labels = [(k if k<=(r-1)//2 else k-r) % p for k in range(r)]
                centered = nmod_mat([[labels[(j-i) % r] for j in range(r)] for i in range(r)],p)
                self.assertEqual(centered.rank(),label_rank_formula(p,r,centered=True))
                for length in sorted({1,(r-1)//2,r-1,min(p,r-1)}):
                    interval = nmod_mat([[int((j-i) % r<length) for j in range(r)] for i in range(r)],p)
                    self.assertEqual(interval.rank(),interval_rank_formula(p,r,length))
        self.assertEqual(label_rank_formula(5,11),10)
        self.assertEqual(label_rank_formula(7,7),2)
        self.assertEqual(interval_rank_formula(7,7,3),7)

    def test_all_small_targets_and_normal_trace_weights(self):
        cases = 0
        for curve in SMALL+(Curve(7,0,5,7,(3,2)),):
            audit = small_audit(curve)
            expected_rank = 2 if curve.p==curve.order else curve.order
            self.assertEqual(audit['label_matrix_rank'],expected_rank)
            self.assertEqual(audit['trace_weight_orbit_rank'],expected_rank)
            for row in audit['rows']:
                result = row['result']
                self.assertEqual(result['status'],'recovered')
                self.assertEqual(result['label_residue'],row['reference_scalar'] % curve.p)
                self.assertEqual(result['certificate']['scalar'],row['reference_scalar'])
                self.assertLessEqual(len(result['scalar_candidates']),2)
                self.assertEqual(result['query_frobenius_steps'],0)
                self.assertEqual(result['orbit_matrix_entries'],curve.order**2)
                self.assertEqual(result['setup_frobenius_steps'],curve.order)
                cases += 1
        self.assertEqual(cases,76)

    def test_trace_weight_against_explicit_trace_on_the_entire_power_basis(self):
        for curve in SMALL:
            engine = FrobeniusLabels(curve)
            field = engine.field
            power = field.ctx(1)
            for expected in engine.functional:
                value = engine.weight*power % field.modulus
                current,total = value,field.ctx(0)
                for _ in range(curve.order):
                    total += current
                    current = current.powmod(curve.p,field.modulus)
                self.assertEqual(total,expected)
                self.assertEqual(engine.trace(value),expected)
                power = power*field.base[0] % field.modulus

    def test_generator_sign_and_multiple_residue_candidates(self):
        curve = SMALL[1]
        opposite = replace(curve,generator=(curve.generator[0],-curve.generator[1] % curve.p))
        target = mul(2,curve.generator,curve.p,curve.a)
        self.assertEqual(FrobeniusLabels(opposite).query(target)['certificate']['scalar'],curve.order-2)
        curve = SMALL[0]
        target = mul(6,curve.generator,curve.p,curve.a)
        report = FrobeniusLabels(curve).query(target)
        self.assertEqual(report['label_residue'],1)
        self.assertEqual(report['scalar_candidates'],[1,6])
        self.assertEqual(report['certificate']['scalar'],6)

    def test_no_reference_log_or_old_orbit_scan_enters_recovery(self):
        curve,target = SMALL[2],(16,10)
        with patch('relation_oracle.bsgs',side_effect=AssertionError('reference logarithm called')), \
             patch('lang_fiber_oracle.LangFiber.query',side_effect=AssertionError('old query orbit scan called')):
            report = recover_with_labels(curve,target)
        self.assertEqual(report['status'],'recovered')
        verify_certificate(curve,target,report['certificate'])

    def test_limits_and_nonnormal_seed_remain_unknown(self):
        curve = SMALL[0]
        with patch('frobenius_label_audit.FrobeniusLabels',side_effect=AssertionError('oversize matrix allocated')):
            result = recover_with_labels(curve,curve.generator,max_degree=6)
        self.assertEqual((result['status'],result['reason']),('unknown','explicit_representation_limit'))
        self.assertIsNone(result['certificate'])
        engine = FrobeniusLabels(curve,offset=1)
        self.assertEqual(engine.orbit_rank,curve.order-1)
        result = engine.query(curve.generator)
        self.assertEqual((result['status'],result['reason']),('unknown','seed_not_normal'))
        self.assertIsNone(result['certificate'])
        for limit in (0,-1,True,3.5):
            with self.assertRaises(ValueError):
                recover_with_labels(curve,curve.generator,max_degree=limit)
        with self.assertRaises(ValueError):
            FrobeniusLabels(curve).query((0,0))


if __name__=='__main__':
    unittest.main()
