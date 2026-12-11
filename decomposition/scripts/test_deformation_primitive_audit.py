"""Independent ring, scaling, torsion, and exact finite-family checks."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deformation_primitive_audit import (BiJet,audit_lang,describe_modular_jet,
    lifted_perfect_value,normalization_census,primitive_features,torsion_log_jet)
from compact_interval_trace import CompactIntervalTrace
from eds_public_audit import DivisionValues
from frobenius_label_audit import SMALL
from kernel_jet_audit import Dual
from relation_oracle import Arithmetic,read_instance
from torsion_lift_audit import TorsionLift
from toy_experiment import mul


@unittest.skipUnless(importlib.util.find_spec('flint'),'python-flint is optional')
class DeformationPrimitiveTests(unittest.TestCase):
    @staticmethod
    def base_field(curve,point):
        from flint import fmpz_mod_poly_ctx
        ctx = fmpz_mod_poly_ctx(curve.p)
        return SimpleNamespace(curve=curve,ctx=ctx,modulus=ctx([0,1]),
                               base=tuple(ctx(v) for v in point))

    def test_mixed_ring_inverse_and_nonunits(self):
        field = self.base_field(SMALL[1],SMALL[1].generator)
        for a in range(1,field.curve.p):
            value = BiJet(field,(a,a+1,2*a,a*a))
            self.assertEqual(value*value**-1,1)
            self.assertEqual((value+1)**3,value**3+3*value**2+3*value+1)
        e,d = BiJet(field,(0,1,0,0)),BiJet(field,(0,0,1,0))
        self.assertEqual(e*e,0)
        self.assertEqual(d*d,0)
        self.assertEqual(e*d,BiJet(field,(0,0,0,1)))
        with self.assertRaises(ZeroDivisionError):
            e**-1
        with self.assertRaises(ValueError):
            pow(d,3,field.ctx([1,1]))
        with self.assertRaises(ValueError):
            d+BiJet(self.base_field(SMALL[1],SMALL[1].generator),(1,0,0,0))

    def test_corrected_normalizer_and_naive_counterexamples(self):
        failures = 0
        for curve in SMALL:
            for direction in ((0,0),(1,0),(0,1),(4*curve.a,6*curve.b)):
                report = normalization_census(curve,direction)
                failures += report['naive_identity_failures']
                if direction==(0,0):
                    self.assertTrue(all(row['derivative']==0 for row in report['rows']))
                if direction==(4*curve.a,6*curve.b):
                    self.assertTrue(all(row['logarithmic_derivative']==curve.p-1
                                        for row in report['rows']))
        self.assertGreater(failures,0)
        unit = Dual(1,1,13)
        self.assertNotEqual(unit**12,1)
        self.assertEqual(unit**156,1)

    def test_mixed_formula_matches_independent_public_normalizer(self):
        for curve in SMALL:
            for a1,b1 in ((1,0),(0,1),(4*curve.a,6*curve.b)):
                engine = TorsionLift(curve,a1,b1)
                for k in range(1,curve.order):
                    point = mul(k,curve.generator,curve.p,curve.a)
                    lifted,stats = engine.lift(point)
                    phi,_ = lifted_perfect_value(engine,lifted)
                    field = self.base_field(curve,point)
                    h,v,_ = torsion_log_jet(field,curve.order,a1,b1)
                    self.assertEqual(int(h[0]),phi.linear*pow(phi.value,-1,curve.p) % curve.p)
                    self.assertEqual(int(v[0]),stats['tangent'])

    def test_lang_mixed_formula_against_full_unit_exponent(self):
        for curve in SMALL[:2]:
            field = CompactIntervalTrace(curve).field
            L = field.modulus
            X,Y = field.base
            n,M = curve.order**2,curve.p*(curve.p**curve.order-1)
            for a1,b1 in ((1,0),(0,1)):
                h,v,_ = torsion_log_jet(field,n,a1,b1)
                dx = 2*Y*v % L
                dy = ((3*X*X+curve.a)*v+(a1*X+b1)*(2*Y).inverse_mod(L)) % L
                point = BiJet(field,(X,dx,0,0)),BiJet(field,(Y,dy,0,0))
                a,b = BiJet(field,(curve.a,a1,0,0)),BiJet(field,(curve.b,b1,0,0))
                adapter = SimpleNamespace(p=L,a=a,b=b,
                    contains=lambda P:not(P[1]**2-P[0]**3-a*P[0]-b))
                values = DivisionValues(adapter,point)
                phi = (values.value(M)/values.value(M+n))**pow(n*n,-1,M)
                self.assertEqual(phi.c[1]*phi.c[0].inverse_mod(L) % L,h)
                self.assertEqual(values.value(n),0)

    def test_lang_primitive_scaling_and_linear_miller_chain(self):
        for curve in SMALL:
            engine = CompactIntervalTrace(curve)
            seeds,_ = primitive_features(engine)
            seeds = dict(seeds)
            field,L = engine.field,engine.field.modulus
            X,Y = field.base
            self.assertEqual((4*curve.a*seeds['a_phi_jet']+6*curve.b*seeds['b_phi_jet']) % L,
                             field.ctx(-1))
            self.assertEqual((4*curve.a*seeds['a_torsion_tangent']
                              +6*curve.b*seeds['b_torsion_tangent']) % L,X*Y.inverse_mod(L) % L)
            self.assertEqual((4*curve.a*seeds['a_primitive_jet']
                              +6*curve.b*seeds['b_primitive_jet']) % L,seeds['miller_primitive'])
            # Linear affine addition and slope accumulation, independent of
            # the binary Miller recurrence used by primitive_features.
            adapter = SimpleNamespace(p=L,a=BiJet(field,(curve.a,0,0,0)))
            ar = Arithmetic(adapter)
            R = BiJet(field,(X,0,0,0)),BiJet(field,(Y,0,0,0))
            Gminus = (BiJet(field,(curve.generator[0],0,0,0)),
                      BiJet(field,(-curve.generator[1],0,0,0)))
            P = ar.add(R,Gminus)
            current,coefficient = P,field.ctx(0)
            for _ in range(1,curve.order**2):
                if current is not None and current[0]!=P[0]:
                    coefficient += ((P[1]-current[1])/(P[0]-current[0])).c[0]
                elif current==P:
                    coefficient += ((3*P[0]*P[0]+adapter.a)/(2*P[1])).c[0]
                current = ar.add(current,P)
            self.assertIsNone(current)
            self.assertEqual(coefficient*pow(curve.order**2,-1,curve.p) % L,
                             seeds['miller_primitive'])

    def test_exact_exclusion_and_dimension_forced_control(self):
        large = audit_lang(SMALL[2],(1,))['fits'][0]
        self.assertEqual((large['status'],large['span_dimension'],large['quotient_matrix_rank']),
                         ('excluded',12,24))
        small = audit_lang(SMALL[0],(1,))['fits'][0]
        self.assertEqual(small['status'],'represented')
        self.assertTrue(small['dimension_forces_representation'])
        opposite = replace(SMALL[2],generator=(1,29))
        report = audit_lang(opposite,(1,))
        self.assertEqual(report['fits'][0]['status'],'excluded')

    def test_public_features_do_not_construct_field_or_use_a_scalar(self):
        rows = json.loads((Path(__file__).resolve().parents[1]/'data/interval_norm_instances.json').read_text())
        curve,target = read_instance(rows[-1])
        with patch('deformation_primitive_audit.CompactIntervalTrace',side_effect=AssertionError('field')), \
             patch('deformation_primitive_audit.known_multiple',side_effect=AssertionError('secret index')), \
             patch('relation_oracle.bsgs',side_effect=AssertionError('reference log')):
            result = describe_modular_jet(curve,target,1,0)
        self.assertIsNone(result['certificate'])
        self.assertEqual(result['status'],'modular_jet_evaluated')
        self.assertLess(result['normalization']['division_recurrence_nodes'],40*curve.p.bit_length())

    def test_reject_invalid_or_incompatible_lifts(self):
        curve = SMALL[1]
        engine = TorsionLift(curve,1,0)
        from kernel_jet_audit import lift_point
        with self.assertRaises(ValueError):
            lifted_perfect_value(engine,lift_point(curve,curve.generator))
        with self.assertRaises(ValueError):
            describe_modular_jet(curve,None,1,0)
        with self.assertRaises(ValueError):
            describe_modular_jet(curve,(0,0),1,0)
        field = self.base_field(curve,curve.generator)
        for n in (True,1,curve.p,1.5):
            with self.assertRaises(ValueError):
                torsion_log_jet(field,n,1,0)


if __name__=='__main__':
    unittest.main()
