"""Independent affine checks of torsion lifts and their nonadditive tangents."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from eds_public_audit import DivisionValues
from kernel_jet_audit import Dual,DualCurve,jet_add,lift_point
from relation_oracle import CURVES,Curve
from torsion_lift_audit import TorsionLift,known_multiple,lifted_product,scaling_counterexample
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


class TorsionLiftTests(unittest.TestCase):
    def test_every_small_point_against_affine_multiplication(self):
        for curve in SMALL+(Curve(13,0,1,3,(0,1)),):
            for a1,b1 in ((0,0),(1,0),(0,1),(4*curve.a,6*curve.b)):
                engine = TorsionLift(curve,a1,b1)
                G,_ = engine.lift(curve.generator)
                current = G
                for k in range(1,curve.order):
                    target = mul(k,curve.generator,curve.p,curve.a)
                    independent,info = engine.lift(target)
                    self.assertEqual(independent,current)
                    self.assertTrue(engine.deformed.contains(independent))
                    self.assertEqual(DivisionValues(engine.deformed,independent).value(curve.order),0)
                    self.assertNotEqual(info['root_slope'],0)
                    if k+1<curve.order:
                        current = jet_add(engine.deformed,current,G)

    def test_lift_preserves_addition_but_tangent_coordinates_need_not(self):
        defects = 0
        for curve in SMALL:
            for a1,b1 in ((1,0),(0,1),(4*curve.a,6*curve.b)):
                engine = TorsionLift(curve,a1,b1)
                lifted,info = {},{}
                for k in range(1,curve.order):
                    lifted[k],info[k] = engine.lift(mul(k,curve.generator,curve.p,curve.a))
                for i in range(1,curve.order):
                    for j in range(1,curve.order):
                        total = (i+j) % curve.order
                        if not total:
                            self.assertEqual(lifted[i],(lifted[j][0],-lifted[j][1]))
                            continue
                        self.assertEqual(jet_add(engine.deformed,lifted[i],lifted[j]),lifted[total])
                        defects += (info[total]['tangent']-info[i]['tangent']-info[j]['tangent']) % curve.p!=0
        self.assertGreater(defects,0)

    def test_kernel_family_conventions_agree_after_torsion_correction(self):
        curve = SMALL[1]
        for a1,b1 in ((0,0),(1,0),(0,1),(0,9)):
            engine = TorsionLift(curve,a1,b1)
            G,_ = engine.lift(curve.generator)
            products = []
            for labels in (range(1,10),range(1,19,2)):
                coefficients = [Dual(1,0,curve.p)]
                for n in labels:
                    x,_ = known_multiple(engine.deformed,G,n)
                    updated = [Dual(0,0,curve.p)]*(len(coefficients)+1)
                    for i,c in enumerate(coefficients):
                        updated[i] = updated[i]-x*c
                        updated[i+1] = updated[i+1]+c
                    coefficients = updated
                products.append(coefficients)
            self.assertEqual(products[0],products[1])
            for k in range(1,curve.order):
                target = mul(k,curve.generator,curve.p,curve.a)
                _,info = engine.lift(target)
                product = lifted_product(engine.deformed,G,target,curve.order)
                self.assertEqual(product['generator_derivative'],
                                 -2*target[1]*info['tangent']*product['x_derivative'] % curve.p)

    def test_normalized_scaling_counterexample_preserves_relation_and_rejects_ratio(self):
        row = scaling_counterexample()
        self.assertEqual(row['generator_tangent'],1)
        self.assertEqual(row['target_tangent'],3)
        self.assertEqual(row['reference_scalar'],2)
        self.assertEqual(row['tangent_addition_defect'],1)
        self.assertEqual(row['moving_curve_product']['generator_derivative'],7)
        self.assertEqual(row['fixed_curve_product']['generator_derivative'],9)
        self.assertTrue(row['incorrect_family_rejected'])
        curve = SMALL[1]
        fixed = lift_point(curve,curve.generator)
        self.assertNotEqual(DivisionValues(DualCurve(curve),fixed).value(curve.order),0)
        engine = TorsionLift(curve,0,9)
        corrected,_ = engine.lift(curve.generator)
        self.assertEqual(corrected[0],fixed[0])
        self.assertEqual(DivisionValues(engine.deformed,corrected).value(curve.order),0)

    def test_public_lift_uses_only_known_index_recurrences(self):
        curve = CURVES[-1]
        instances = json.loads((Path(__file__).resolve().parents[1]/'data/eds_parity_instances.json').read_text())
        target = tuple(next(row['target'] for row in instances if row['curve']['order']==curve.order))
        with patch('torsion_lift_audit.bsgs',side_effect=AssertionError('reference log used')):
            with patch('torsion_lift_audit.known_multiple',side_effect=AssertionError('hidden scalar used')):
                engine = TorsionLift(curve,1,1)
                point,info = engine.lift(target)
        self.assertTrue(engine.deformed.contains(point))
        self.assertEqual(DivisionValues(engine.deformed,point).value(curve.order),0)
        self.assertLess(info['division_recurrence_steps'],40*curve.order.bit_length())

    def test_invalid_inputs_identity_and_non_subgroup_point(self):
        for curve in (Curve(7,0,5,7,(3,2)),Curve(5,4,0,2,(0,0))):
            with self.assertRaises(ValueError):
                TorsionLift(curve,1,0)
        for direction in (1.5,True):
            with self.assertRaises(ValueError):
                TorsionLift(SMALL[1],direction,0)
        engine = TorsionLift(SMALL[1],1,0)
        with self.assertRaises(ValueError):
            engine.lift((0,0))
        self.assertIsNone(engine.lift(None)[0])
        subgroup = TorsionLift(Curve(13,0,1,3,(0,1)),1,0)
        with self.assertRaises(ValueError):
            subgroup.lift((2,3))


if __name__=='__main__':
    unittest.main()
