"""Exact prefix membership, decision self-reduction, and untrusted-output checks."""

from itertools import product
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from decision_power_oracle import decide_prefix,parse_leading_decision,solve_decision_powers
from elimination_oracle import find_msolve
from relation_oracle import Arithmetic,Curve,verify_certificate
from toy_experiment import mul

try:
    MSOLVE = find_msolve()
except FileNotFoundError:
    MSOLVE = None
try:
    import flint
except ImportError:
    flint = None


class LeadingIdealTests(unittest.TestCase):
    def test_strict_zero_or_one_model_format(self):
        header = ('#Leading ideal data\n#field characteristic: 13\n'
                  '#variable order: t1, t0\n#length of basis: ')
        positive = header+'2 elements\n[t0^1,t1^1]:\n'
        negative = header+'1 element\n[1]:\n'
        self.assertTrue(parse_leading_decision(positive,13,['t1','t0']))
        self.assertFalse(parse_leading_decision(negative,13,['t1','t0']))
        for damaged in (positive.replace('13','17'),positive.replace('t0^1','t1^1'),
                        positive.replace('t1^1','t1^2'),positive.replace('2 elements','1 element'),
                        positive+'garbage',positive.replace('[t0^1,t1^1]','[]')):
            with self.assertRaises(ValueError):
                parse_leading_decision(damaged,13,['t1','t0'])


@unittest.skipIf(MSOLVE is None,'optional msolve is not installed')
class DecisionPowerTests(unittest.TestCase):
    def test_every_prefix_and_target_matches_independent_enumeration(self):
        for curve in (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2))):
            points = [mul(1 << i,curve.generator,curve.p,curve.a)
                      for i in range((curve.order-1).bit_length())]
            arithmetic = Arithmetic(curve)
            for bits in range(1,len(points)):
                represented = {sum(sign*(1 << i) for i,sign in enumerate(signs)) % curve.order
                               for signs in product((-1,1),repeat=bits)}
                self.assertEqual(len(represented),1 << bits)
                for scalar in range(curve.order):
                    target = mul(scalar,curve.generator,curve.p,curve.a)
                    result = decide_prefix(arithmetic,points[:bits],target,binary=MSOLVE)
                    self.assertEqual(result['status'],'present' if scalar in represented else 'absent')
                    self.assertNotIn('model',result)
                    self.assertNotIn('signs',result)

    def test_decision_recovers_every_target_without_root_extraction(self):
        with patch('decision_power_oracle.rational_models',side_effect=AssertionError('model extraction forbidden')):
            for curve in (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2))):
                for scalar in range(curve.order):
                    target = mul(scalar,curve.generator,curve.p,curve.a)
                    result = solve_decision_powers(curve,target,binary=MSOLVE)
                    self.assertEqual(result['status'],'recovered')
                    self.assertEqual(result['certificate']['scalar'],scalar)
                    self.assertEqual(result['certificate']['V'],1)
                    self.assertTrue(verify_certificate(curve,target,result['certificate']))
                    if scalar:
                        self.assertEqual(len(result['queries']),(curve.order-1).bit_length()-1)

    @unittest.skipIf(flint is None,'witness control needs optional python-flint')
    def test_witness_control_every_finite_target(self):
        for curve in (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2))):
            for scalar in range(1,curve.order):
                target = mul(scalar,curve.generator,curve.p,curve.a)
                for mode in ('witness','hybrid'):
                    result = solve_decision_powers(curve,target,binary=MSOLVE,mode=mode)
                    self.assertEqual(result['status'],'recovered')
                    self.assertEqual(result['certificate']['scalar'],scalar)
                    self.assertTrue(verify_certificate(curve,target,result['certificate']))
                    bound = 2 if mode=='witness' else (curve.order-1).bit_length()-1
                    self.assertLessEqual(len(result['queries']),bound)

    def test_unknown_is_not_exclusion_and_second_branch_can_succeed(self):
        curve = Curve(13,0,2,19,(1,4))
        # -31 mod 19 is 7, so the negative top-bit branch is known to contain
        # a witness. This label is used only by the independent test fixture.
        target = mul(7,curve.generator,curve.p,curve.a)
        unknown = dict(status='unknown',reason='fixture_timeout',field_variables=0)
        first = True
        def interrupt_once(*args,**kwargs):
            nonlocal first
            if first:
                first = False
                return dict(unknown)
            return decide_prefix(*args,**kwargs)
        with patch('decision_power_oracle.decide_prefix',side_effect=interrupt_once):
            result = solve_decision_powers(curve,target,binary=MSOLVE)
        self.assertEqual(result['status'],'recovered')
        self.assertEqual(result['queries'][0]['status'],'unknown')
        self.assertEqual(result['queries'][1]['proposed_sign'],-1)
        self.assertTrue(verify_certificate(curve,target,result['certificate']))
        with patch('decision_power_oracle.decide_prefix',return_value=unknown):
            result = solve_decision_powers(curve,target,binary=MSOLVE)
        self.assertEqual(result['status'],'incomplete')
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['information_rank_gain'],0)

    def test_timeout_failure_and_false_decisions(self):
        curve = Curve(13,0,2,19,(1,4))
        target = mul(7,curve.generator,curve.p,curve.a)
        for failure in (subprocess.TimeoutExpired('msolve',.001,stderr=b''),
                        subprocess.CompletedProcess('msolve',-6,'','memory limit')):
            kwargs = {'side_effect':failure} if isinstance(failure,Exception) else {'return_value':failure}
            with patch('decision_power_oracle.subprocess.run',**kwargs):
                result = solve_decision_powers(curve,target,binary=MSOLVE)
            self.assertEqual(result['status'],'incomplete')
            self.assertIsNone(result['certificate'])
        with patch('decision_power_oracle.decide_prefix',return_value=dict(status='present',field_variables=0,reason='false')):
            with self.assertRaisesRegex(AssertionError,'final point'):
                solve_decision_powers(curve,target,binary=MSOLVE)
        with patch('decision_power_oracle.decide_prefix',return_value=dict(status='absent',field_variables=0,reason='false')):
            with self.assertRaisesRegex(AssertionError,'parent membership'):
                solve_decision_powers(curve,target,binary=MSOLVE,mode='witness')
        with self.assertRaises(ValueError):
            solve_decision_powers(curve,(0,0),binary=MSOLVE)

    def test_public_cli_success_and_incomplete_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = Path(__file__).with_name('decision_power_oracle.py')
            for curve,budget,code in ((Curve(13,0,2,19,(1,4)),2000,0),
                                      (Curve(509,3,3,541,(2,148)),1,2)):
                target = mul(7,curve.generator,curve.p,curve.a)
                instance,output = root/'instance.json',root/'output.json'
                instance.write_text(json.dumps(dict(curve=asdict(curve),target=target)))
                process = subprocess.run([sys.executable,str(script),str(instance),'--output',str(output),
                                          '--search-ms',str(budget),'--msolve',MSOLVE],
                                         capture_output=True,text=True,timeout=10)
                self.assertEqual(process.returncode,code,process.stderr)
                report = json.loads(output.read_text())
                if code==0:
                    certificate = report['certificate']
                    certificate['columns'] = [tuple(point) for point in certificate['columns']]
                    self.assertTrue(verify_certificate(curve,target,certificate))
                else:
                    self.assertEqual(report['status'],'incomplete')
                    self.assertIsNone(report['certificate'])


if __name__=='__main__':
    unittest.main()
