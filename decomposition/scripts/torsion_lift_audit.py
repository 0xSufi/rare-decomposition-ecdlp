#!/usr/bin/env python3
"""Cheap relation-preserving lifts do not give the fixed-curve generator jet.

For odd prime r != p, solve the simple division-polynomial root to lift each
public point uniquely to r-torsion on a prescribed first-order curve lift.
The relation Q=kG is preserved, but the resulting tangent coordinate has an
addition defect from the moving curve. Its ratio is not a discrete logarithm.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from eds_public_audit import DivisionValues
from kernel_jet_audit import (Dual,DualCurve,SOURCE_SHA256,evaluate_kernel_jet,
                              jet_add,recover_from_supplied_jet)
from relation_oracle import Arithmetic,CURVES,Curve,bsgs,read_instance


def encode_point(point):
    return None if point is None else [[x.value,x.linear] for x in point]


def known_multiple(deformed,point,index):
    """Reference/verification operation at a supplied integer, never a search."""
    W = DivisionValues(deformed,point)
    psi = W.value(index)
    if not isinstance(psi,Dual):
        psi = Dual(psi,0,deformed.p)
    if not psi.value:
        raise ValueError('finite multiple required')
    return (point[0]-W.value(index-1)*W.value(index+1)/(psi**2),
            W.value(2*index)/(2*psi**4))


class TorsionLift:
    def __init__(self,curve,a_linear,b_linear):
        started = time.perf_counter()
        arithmetic = Arithmetic(curve)
        curve.validate(arithmetic)
        if curve.order<=2 or curve.order==curve.p:
            raise ValueError('odd prime order different from the characteristic required')
        if type(a_linear) is not int or type(b_linear) is not int:
            raise ValueError('integer coefficient directions required')
        self.curve = curve
        self.a_linear,self.b_linear = a_linear % curve.p,b_linear % curve.p
        self.deformed = DualCurve(curve,self.a_linear,self.b_linear)
        self.setup_seconds = time.perf_counter()-started
        self.setup_group_additions = arithmetic.total_group_additions()

    def point_with_tangent(self,point,tangent):
        x,y = point
        forcing = (self.a_linear*x+self.b_linear)*pow(2*y,-1,self.curve.p)
        return (Dual(x,2*y*tangent,self.curve.p),
                Dual(y,(3*x*x+self.curve.a)*tangent+forcing,self.curve.p))

    def lift(self,point):
        started = time.perf_counter()
        curve,p = self.curve,self.curve.p
        arithmetic = Arithmetic(curve)
        if not curve.contains(point) or arithmetic.mul(curve.order,point) is not None:
            raise ValueError('point must be in the stated prime-order subgroup')
        if point is None:
            return None,dict(tangent=0,division_recurrence_steps=0,root_slope=None,
                             query_seconds=time.perf_counter()-started,
                             query_group_additions=arithmetic.total_group_additions())
        samples,steps = [],0
        for tangent in (0,1):
            values = DivisionValues(self.deformed,self.point_with_tangent(point,tangent))
            residual = values.value(curve.order)
            if not isinstance(residual,Dual) or residual.value:
                raise AssertionError('base point does not satisfy its division polynomial')
            samples.append(residual.linear)
            steps += values.steps
        slope = (samples[1]-samples[0]) % p
        if not slope:
            raise AssertionError('prime-to-characteristic torsion root must be simple')
        tangent = -samples[0]*pow(slope,-1,p) % p
        lifted = self.point_with_tangent(point,tangent)
        check = DivisionValues(self.deformed,lifted)
        if check.value(curve.order)!=0:
            raise AssertionError('corrected point is not r-torsion')
        steps += check.steps
        return lifted,dict(tangent=tangent,division_recurrence_steps=steps,root_slope=slope,
                           query_seconds=time.perf_counter()-started,
                           query_group_additions=arithmetic.total_group_additions())


def lifted_product(deformed,lifted_generator,target,order,labels='half'):
    """Small O(r log r) diagnostic; not used to construct a torsion lift."""
    if labels not in ('half','odd'):
        raise ValueError('unsupported labels')
    indices = range(1,(order+1)//2) if labels=='half' else range(1,order,2)
    value,dx,deformation = 1,0,0
    for n in indices:
        point = known_multiple(deformed,lifted_generator,n)
        a,b = target[0]-point[0].value,-point[0].linear
        value,dx,deformation = (value*a % deformed.p,(dx*a+value) % deformed.p,
                                (deformation*a+value*b) % deformed.p)
    return dict(value=value,x_derivative=dx,generator_derivative=deformation,labels=labels)


def scaling_counterexample():
    curve = Curve(13,0,2,19,(1,4))
    target = (2,7)
    # u=1+4*epsilon gives a'=u^4*a, b'=u^6*b; the generator's
    # x derivative is 2*y(G), matching the fixed-curve tangent-one input.
    scale = 4
    engine = TorsionLift(curve,4*scale*curve.a,6*scale*curve.b)
    G,g_info = engine.lift(curve.generator)
    Q,q_info = engine.lift(target)
    if known_multiple(engine.deformed,G,2)!=Q or jet_add(engine.deformed,G,G)!=Q:
        raise AssertionError('the actual lifted relation failed')
    half = lifted_product(engine.deformed,G,target,curve.order)
    odd = lifted_product(engine.deformed,G,target,curve.order,'odd')
    if [half[k] for k in ('value','x_derivative','generator_derivative')]!=[odd[k] for k in ('value','x_derivative','generator_derivative')]:
        raise AssertionError('r-torsion lift should preserve the two index conventions')
    fixed = evaluate_kernel_jet(curve,target)
    rejected = False
    try:
        recover_from_supplied_jet(curve,target,half)
    except ValueError:
        rejected = True
    if not rejected:
        raise AssertionError('the wrong derivative family should fail scalar verification')
    return dict(curve=asdict(curve),target=target,reference_scalar=2,scale=scale,
                coefficient_direction=[engine.a_linear,engine.b_linear],
                lifted_generator=encode_point(G),lifted_target=encode_point(Q),
                generator_tangent=g_info['tangent'],target_tangent=q_info['tangent'],
                tangent_addition_defect=(q_info['tangent']-2*g_info['tangent']) % curve.p,
                moving_curve_product=half,odd_moving_curve_product=odd,
                fixed_curve_product=fixed,incorrect_family_rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    small = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
    censuses = []
    for curve in small:
        arithmetic = Arithmetic(curve)
        for name,a1,b1 in (('constant',0,0),('a',1,0),('b',0,1),('scaling',4*curve.a,6*curve.b)):
            engine = TorsionLift(curve,a1,b1)
            G,g_info = engine.lift(curve.generator)
            rows = []
            for k in range(1,curve.order):
                target = arithmetic.mul(k,curve.generator)
                Q,info = engine.lift(target)
                if known_multiple(engine.deformed,G,k)!=Q:
                    raise AssertionError('unique torsion lifts did not preserve the scalar relation')
                naive = info['tangent']*pow(g_info['tangent'],-1,curve.p) % curve.p if g_info['tangent'] else None
                signed = k if k<=(curve.order-1)//2 else k-curve.order
                rows.append(dict(reference_scalar=k,target=target,lift=encode_point(Q),**info,
                                 naive_tangent_ratio=naive,signed_scalar_residue=signed % curve.p))
            censuses.append(dict(curve=asdict(curve),direction=name,a_linear=engine.a_linear,
                                  b_linear=engine.b_linear,generator_lift=encode_point(G),
                                  generator_tangent=g_info['tangent'],rows=rows))
    fixture_path = Path('data/eds_parity_instances.json')
    fixtures = [row for row in json.loads(fixture_path.read_text())
                if row['curve']['order'] in {c.order for c in CURVES} and row['trial'] in (0,1)]
    public = []
    for instance in fixtures:
        curve,target = read_instance(instance)
        cases = []
        for a1,b1 in ((1,0),(0,1)):
            started = time.perf_counter()
            engine = TorsionLift(curve,a1,b1)
            G,g_info = engine.lift(curve.generator)
            Q,q_info = engine.lift(target)
            seconds = time.perf_counter()-started
            cases.append(dict(coefficient_direction=[a1,b1],generator_lift=encode_point(G),
                              target_lift=encode_point(Q),generator_info=g_info,target_info=q_info,
                              setup_seconds=engine.setup_seconds,seconds=seconds))
        # This reference is computed after both public lifts and is not an input
        # to either lift. It checks compatibility with the actual unknown scalar.
        reference = bsgs(curve,target)
        for case in cases:
            engine = TorsionLift(curve,*case['coefficient_direction'])
            G = tuple(Dual(*coordinate,curve.p) for coordinate in case['generator_lift'])
            Q = tuple(Dual(*coordinate,curve.p) for coordinate in case['target_lift'])
            if known_multiple(engine.deformed,G,reference['scalar'])!=Q:
                raise AssertionError('public independently lifted points lose the true relation')
        public.append(dict(instance=instance,cases=cases,reference_scalar=reference['scalar']))
        print(f"r={curve.order}, trial={instance['trial']}: two public curve directions verified",flush=True)
    source = Path('build/sources/dual-number-weil-pairing-v1.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from pinned dual-number paper')
    report = dict(complete=True,status='relation_preserving_lift_not_scalar_linearization',
                  censuses=censuses,public_trials=public,counterexample=scaling_counterexample(),
                  source_sha256=SOURCE_SHA256,source_url='https://arxiv.org/pdf/math/0703906v1',
                  fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  cost_scope='Each public case charges curve validation and three known-index division '
                             'recurrences per point, including the final torsion check. Reference BSGS '
                             'and known-index relation checks are diagnostic and run afterwards. '
                             'The logarithmic arithmetic bound assumes validated inputs; the prototype '
                             'uses trial-division primality validation.',
                  conclusion='Prime-to-characteristic torsion lifts are cheap and preserve Q=kG. '
                             'Their coordinate tangents are not additive scalar labels. Changing the '
                             'curve changes the derivative family, so these values do not implement '
                             'the fixed-curve kernel-jet oracle.')
    (args.output_dir/'torsion_lift_audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
