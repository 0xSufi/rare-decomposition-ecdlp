#!/usr/bin/env python3
"""Audit the missing generator derivative of a kernel product.

An exact supplied derivative reveals a signed scalar modulo p. Evaluating it
here explicitly visits (r-1)/2 multiples, so this is a linear-cost diagnostic,
not a cheap oracle. Equal base-field kernel polynomials need not have equal
first-order deformations with respect to their labelled generator.
"""

import argparse
from dataclasses import asdict,dataclass
import hashlib
import json
from pathlib import Path
import time

from eds_public_audit import DivisionValues
from relation_oracle import Arithmetic,CURVES,Curve,read_instance,verify_certificate
from s3_common import validate_curve_domain


SOURCE_SHA256 = '108940066ea240d4d6bc0c6b8a8425bc8b0cd54a47a7c22f1bce906ecf04ad73'


@dataclass(frozen=True,eq=False)
class Dual:
    value: int
    linear: int
    p: int

    def __post_init__(self):
        object.__setattr__(self,'value',self.value % self.p)
        object.__setattr__(self,'linear',self.linear % self.p)

    def coerce(self,other):
        if isinstance(other,Dual):
            if other.p!=self.p:
                raise ValueError('different dual-number fields')
            return other
        if type(other) is not int:
            raise TypeError('dual arithmetic requires integers or dual numbers')
        return Dual(other,0,self.p)

    def __eq__(self,other):
        if isinstance(other,Dual):
            return (self.value,self.linear,self.p)==(other.value,other.linear,other.p)
        if type(other) is int:
            return self.linear==0 and self.value==other % self.p
        return NotImplemented

    def __bool__(self):
        return bool(self.value or self.linear)

    def __add__(self,other):
        other = self.coerce(other)
        return Dual(self.value+other.value,self.linear+other.linear,self.p)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.value,-self.linear,self.p)

    def __sub__(self,other):
        return self+-self.coerce(other)

    def __rsub__(self,other):
        return self.coerce(other)+-self

    def __mul__(self,other):
        other = self.coerce(other)
        return Dual(self.value*other.value,self.linear*other.value+self.value*other.linear,self.p)

    __rmul__ = __mul__

    def __pow__(self,n,modulus=None):
        if type(n) is not int or (modulus is not None and modulus!=self.p):
            raise ValueError('integer exponent and matching modulus required')
        if n==0:
            return Dual(1,0,self.p)
        if n<0 and self.value==0:
            raise ZeroDivisionError('a nilpotent dual number is not a unit')
        return Dual(pow(self.value,n,self.p),n*pow(self.value,n-1,self.p)*self.linear,self.p)

    def __truediv__(self,other):
        return self*self.coerce(other)**-1

    def __rtruediv__(self,other):
        return self.coerce(other)*self**-1

    def __mod__(self,modulus):
        if modulus!=self.p:
            raise ValueError('matching modulus required')
        return self


def lift_point(curve,point,tangent=1):
    if point is None or not curve.contains(point) or point[1]==0:
        raise ValueError('finite point with nonzero ordinate required')
    x,y = point
    return Dual(x,2*y*tangent,curve.p),Dual(y,(3*x*x+curve.a)*tangent,curve.p)


def jet_add(curve,left,right):
    """Affine dual-number group law where the base denominator is nonzero."""
    x,y = left
    X,Y = right
    if left==right:
        slope = (3*x*x+curve.a)/(2*y)
    else:
        if X.value==x.value:
            raise ValueError('affine jet addition cannot divide by a nonunit')
        slope = (Y-y)/(X-x)
    z = slope*slope-x-X
    return z,slope*(x-z)-y


class DualCurve:
    """Checked adapter to the existing known-index division recurrence."""
    def __init__(self,curve,a_linear=0,b_linear=0):
        self.curve = curve
        self.p = curve.p
        self.a = Dual(curve.a,a_linear,curve.p) if a_linear else curve.a
        self.b = Dual(curve.b,b_linear,curve.p) if b_linear else curve.b

    def contains(self,point):
        x,y = point
        return (x.p==self.p==y.p and self.curve.contains((x.value,y.value))
                and y*y-x**3-self.a*x-self.b==0)


def division_point_jet(curve,index,tangent=1):
    if type(index) is not int or index % curve.order==0:
        raise ValueError('known integer index must have a finite multiple')
    point = lift_point(curve,curve.generator,tangent)
    W = DivisionValues(DualCurve(curve),point)
    psi = W.value(index)
    x = point[0]-W.value(index-1)*W.value(index+1)/(psi**2)
    y = W.value(2*index)/(2*psi**4)
    return (x,y),W.steps


def evaluate_kernel_jet(curve,target,labels='half'):
    """Explicit O(r) evaluator; does not take the target's unknown scalar.

The generator is moved with invariant tangent one; X=x(target) is held fixed.
Return F(X), partial_X F(X), and the generator derivative partial_epsilon F(X).
"""
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if target is None or not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('finite subgroup target required')
    if labels not in ('half','odd'):
        raise ValueError('label convention must be half or odd')
    generator = lift_point(curve,curve.generator)
    point = generator
    step = generator if labels=='half' else jet_add(curve,generator,generator)
    value,dx,dg = 1,0,0
    count = (curve.order-1)//2
    for i in range(count):
        a,b = target[0]-point[0].value,-point[0].linear
        value,dx,dg = (value*a % curve.p,(dx*a+value) % curve.p,(dg*a+value*b) % curve.p)
        if i+1<count:
            point = jet_add(curve,point,step)
    return dict(value=value,x_derivative=dx,generator_derivative=dg,labels=labels,
                factors=count,dual_group_additions=count-1+(labels=='odd'),
                validation_group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started,
                cost_scope='Explicit linear product over labelled multiples; no cheap derivative oracle.')


def recover_from_supplied_jet(curve,target,jet):
    """Conditional reduction, requiring the HALF-label generator derivative."""
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if target is None or not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('finite subgroup target required')
    if jet.get('labels','half')!='half':
        raise ValueError('this reduction requires the half-label derivative')
    p,r = curve.p,curve.order
    if jet['value'] % p or not jet['x_derivative'] % p:
        raise ValueError('a simple kernel root and its derivatives are required')
    residue = -jet['generator_derivative']*pow(2*target[1]*jet['x_derivative'],-1,p) % p
    half = (r-1)//2
    lower = (-half-residue+p-1)//p
    upper = (half-residue)//p
    candidates = [residue+j*p for j in range(lower,upper+1)]
    if len(candidates)>2:
        raise AssertionError('Hasse bound should give at most two candidates')
    matches = [n % r for n in candidates if arithmetic.mul(n % r,curve.generator)==target]
    if len(matches)!=1:
        raise ValueError('supplied derivative gives no verified scalar')
    k = matches[0]
    certificate = dict(columns=[],U=-k % r,V=1,scalar=k,
                       terms=[dict(weight=1,u=-k % r,v=1,row=[])])
    verify_certificate(curve,target,certificate,arithmetic)
    return dict(certificate=certificate,residue_mod_p=residue,signed_candidates=candidates,
                verification_group_additions=arithmetic.total_group_additions(),
                conditional_on='Exact half-label generator derivative, whose cost is not omitted.')


def polynomial_at_generator(curve,labels):
    """Small diagnostic only: explicit coefficients of the base-field product."""
    arithmetic = Arithmetic(curve)
    coefficients = [1]
    for n in labels:
        x,_ = arithmetic.mul(n,curve.generator)
        result = [0]*(len(coefficients)+1)
        for i,c in enumerate(coefficients):
            result[i] = (result[i]-x*c) % curve.p
            result[i+1] = (result[i+1]+c) % curve.p
        coefficients = result
    return coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    small = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
    diagnostic = []
    for curve in small:
        arithmetic = Arithmetic(curve)
        rows = []
        for k in range(1,curve.order):
            target = arithmetic.mul(k,curve.generator)
            half = evaluate_kernel_jet(curve,target)
            odd = evaluate_kernel_jet(curve,target,'odd')
            recovered = recover_from_supplied_jet(curve,target,half)
            if recovered['certificate']['scalar']!=k:
                raise AssertionError('supplied-jet extraction failed')
            n = k if k<=(curve.order-1)//2 else k-curve.order
            if recovered['residue_mod_p']!=n % curve.p:
                raise AssertionError('incorrect signed residue')
            rows.append(dict(reference_scalar=k,target=target,half=half,odd=odd,recovered=recovered))
        h = polynomial_at_generator(curve,range(1,(curve.order+1)//2))
        o = polynomial_at_generator(curve,range(1,curve.order,2))
        if h!=o:
            raise AssertionError('the two base-field kernel polynomials should agree')
        diagnostic.append(dict(curve=asdict(curve),base_coefficients=h,rows=rows,
                               different_generator_derivatives=sum(row['half']['generator_derivative']!=row['odd']['generator_derivative'] for row in rows)))
    fixtures_path = Path('data/eds_parity_instances.json')
    fixtures = [row for row in json.loads(fixtures_path.read_text())
                if row['curve']['order'] in {c.order for c in CURVES} and row['trial'] in (0,1)]
    public = []
    for instance in fixtures:
        curve,target = read_instance(instance)
        jet = evaluate_kernel_jet(curve,target)
        recovered = recover_from_supplied_jet(curve,target,jet)
        public.append(dict(instance=instance,jet=jet,recovered=recovered))
        print(f"r={curve.order}, trial={instance['trial']}: {jet['factors']} explicit factors",flush=True)
    example = diagnostic[1]['rows'][1]
    source = Path('build/sources/dual-number-weil-pairing-v1.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('dual-number source differs from pinned version')
    report = dict(complete=True,status='conditional_derivative_reduction_with_linear_evaluator',
                  diagnostics=diagnostic,public_trials=public,counterexample=example,
                  public_fixture_sha256=hashlib.sha256(fixtures_path.read_bytes()).hexdigest(),
                  source=dict(url='https://arxiv.org/pdf/math/0703906v1',sha256=SOURCE_SHA256,
                              local_copy_verified=source.exists(),scope='Section 2.1 and Section 7; '
                              'constant-lift tangent splitting and the distinct anomalous-curve attack.'),
                  conclusion='The missing generator derivative suffices for recovery, but the implemented '
                             'evaluator uses (r-1)/2 explicit factors. Equal base-field kernel polynomials '
                             'have different generator derivatives. Differentiating a substituted base-field '
                             'identity is not an implementation of the required derivative oracle.')
    (args.output_dir/'kernel_jet_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified all supplied-jet certificates; no cheap derivative oracle established.',flush=True)


if __name__=='__main__':
    main()
