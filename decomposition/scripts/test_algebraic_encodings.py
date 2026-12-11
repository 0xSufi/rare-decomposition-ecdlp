"""Canonical input, exact model counts, group-law checks, and bounded failures."""

from itertools import product
import subprocess
import unittest
from unittest.mock import patch

from audit_algebraic_encodings import build_formula,polynomial_terms,run_profile
from elimination_oracle import find_msolve,rational_models
from relation_oracle import Curve,verify_certificate
from toy_experiment import add,mul

try:
    import flint
    MSOLVE = find_msolve()
except (ImportError,FileNotFoundError):
    MSOLVE = None


class PolynomialEncodingTests(unittest.TestCase):
    def test_collects_duplicates_and_reduces_coefficients(self):
        result = polynomial_terms([(1,('y',1)),(-2,('y',)),(-4,()),(7,('x',))],['x','y'],13)
        self.assertEqual(result,{(1,0):7,(0,1):12,(0,0):9})
        self.assertEqual(polynomial_terms([(1,('x','y')),(-1,('y','x'))],['x','y'],13),{})

    def test_quadratic_dimensions_and_exception_scope(self):
        curve = Curve(13,0,2,19,(1,4))
        target = mul(7,curve.generator,curve.p,curve.a)
        for direction in ('ascending','descending'):
            encoding = build_formula(curve,target,'quadratic-chain',direction=direction)
            m = (curve.order-1).bit_length()
            self.assertEqual(len(encoding['names']),4*m-5)
            self.assertEqual(len(encoding['polynomials']),4*m-4)
            self.assertEqual(encoding['metadata']['max_input_degree'],2)
            last = encoding['points'][encoding['indices'][-1]]
            for sign in (1,-1):
                doubled = mul((2*sign) % curve.order,last,curve.p,curve.a)
                with self.assertRaisesRegex(ValueError,'root doubling'):
                    build_formula(curve,doubled,'quadratic-chain',direction=direction)


@unittest.skipIf(MSOLVE is None,'optional msolve and python-flint are not installed')
class AlgebraicEncodingTests(unittest.TestCase):
    def test_every_nonexceptional_target_and_all_profiles(self):
        for curve in (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2))):
            m = (curve.order-1).bit_length()
            points = [mul(1 << i,curve.generator,curve.p,curve.a) for i in range(m)]
            for scalar in range(1,curve.order):
                target = mul(scalar,curve.generator,curve.p,curve.a)
                representatives = []
                for signs in product((-1,1),repeat=m):
                    if sum(sign*(1 << i) for i,sign in enumerate(signs)) % curve.order == scalar:
                        prefixes,point = [],None
                        for sign,leaf in zip(signs,points):
                            operand = leaf if sign==1 else (leaf[0],-leaf[1] % curve.p)
                            point = add(point,operand,curve.p,curve.a)
                            prefixes.append(point)
                        self.assertEqual(point,target)
                        representatives.append(prefixes)
                for profile in ('s3-chain','overlap-3','quadratic-chain'):
                    for direction in (('ascending','descending') if profile=='quadratic-chain' else ('descending',)):
                        exceptional = (1 << m) % curve.order if direction=='ascending' else 2
                        if profile=='quadratic-chain' and scalar in (exceptional,-exceptional % curve.order):
                            continue
                        expected = len(representatives)
                        if profile=='overlap-3':
                            expected = 0
                            for prefixes in representatives:
                                count = 1
                                for start in range(1,m-2):
                                    A,C = prefixes[start-1],prefixes[start+2]
                                    domain = {mul(coefficient*(1 << start),curve.generator,curve.p,curve.a)[0]
                                              for coefficient in (1,3,5,7)}
                                    candidates = {point[0] for point in
                                                  (add(C,A,curve.p,curve.a),
                                                   add(C,(A[0],-A[1] % curve.p),curve.p,curve.a))
                                                  if point is not None}
                                    count *= len(domain & candidates)
                                expected += count
                        result = run_profile(curve,target,profile,binary=MSOLVE,direction=direction)
                        self.assertEqual(result['status'],'recovered',result)
                        self.assertEqual(result['model_degree'],expected)
                        self.assertEqual(result['certificate']['scalar'],scalar)
                        self.assertEqual(result['certificate']['V'],1)
                        self.assertTrue(verify_certificate(curve,target,result['certificate']))

    def test_tampering_and_resource_failures(self):
        curve = Curve(13,0,2,19,(1,4))
        target = mul(7,curve.generator,curve.p,curve.a)
        def damage(parameter,p):
            models = rational_models(parameter,p)
            models[0]['s1'] = (models[0]['s1']+1) % p
            return models
        with patch('audit_algebraic_encodings.rational_models',side_effect=damage):
            with self.assertRaisesRegex(AssertionError,'original normalized polynomial'):
                run_profile(curve,target,'quadratic-chain',binary=MSOLVE)
        with patch('audit_algebraic_encodings.subprocess.run',
                   side_effect=subprocess.TimeoutExpired('msolve',.001,stderr=b'')):
            result = run_profile(curve,target,'s3-chain',binary=MSOLVE)
        self.assertEqual((result['status'],result['reason']),('incomplete','wall_timeout'))
        self.assertIsNone(result['certificate'])
        with patch('audit_algebraic_encodings.subprocess.run',
                   return_value=subprocess.CompletedProcess('msolve',-6,'','memory limit')):
            result = run_profile(curve,target,'s3-chain',binary=MSOLVE)
        self.assertEqual(result['reason'],'backend_failure')
        self.assertEqual(result['information_rank_gain'],0)
        self.assertIsNone(result['certificate'])


if __name__ == '__main__':
    unittest.main()
