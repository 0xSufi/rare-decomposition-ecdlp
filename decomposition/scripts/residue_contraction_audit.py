#!/usr/bin/env python3
"""Direct residue contractions and an obstruction to global telescoping.

Boundary traces and normalized line recipes use base-field operations only.
The expanded section and actual trace comparisons are charged diagnostics.
No interval-membership or scalar-recovery oracle is asserted here.
"""

import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import time

from compact_dual_residue import kernel_constants,residue_circuit
from compact_interval_trace import CompactIntervalTrace,evaluate_recipe,interval_recipe
from frobenius_label_audit import SMALL
from lang_fiber_oracle import new_stats
from relation_oracle import Arithmetic,Curve,read_instance
from s3_common import validate_curve_domain
from toy_experiment import mul
from trace_weight_degree import pole_degree


def boundary_trace(curve,target,length,shift=0):
    """Tr(sigma^shift(rho) W_length(R-target)), for the seed with scale one."""
    if type(length) is not int or not 0<=length<=curve.order or type(shift) is not int:
        raise ValueError('an interval length in [0,r] and an integer shift are required')
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if curve.order==curve.p or not curve.contains(target):
        raise ValueError('a nonanomalous curve and a subgroup point are required')
    plus = arithmetic.mul((-shift-1) % curve.order,curve.generator)
    minus = arithmetic.mul((length-1-shift) % curve.order,curve.generator)
    value = (int(target==plus)-int(target==minus)) % curve.p
    return dict(status='boundary_trace_evaluated',certificate=None,value=value,
                plus_target=plus,minus_target=minus,length=length,shift=shift,
                group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started,
                scope='This is the difference of consecutive interval bits, not a bit. '
                      'For 0<m<r it is nonzero at exactly two subgroup targets.')


def normalized_line(curve,left,right,arithmetic):
    endpoint = arithmetic.add(left,right)
    if left is None or right is None:
        return dict(kind='identity',left=left,right=right,endpoint=endpoint,slope=0)
    if endpoint is None:
        return dict(kind='vertical',left=left,right=right,endpoint=None,slope=0)
    x,y = left
    u,v = right
    slope = ((3*x*x+curve.a)*pow(2*y,-1,curve.p) if left==right else
             (v-y)*pow(u-x,-1,curve.p)) % curve.p
    return dict(kind='tangent' if left==right else 'secant',left=left,right=right,
                endpoint=endpoint,slope=slope)


def ratio_recipe(curve,point,arithmetic=None,cache=None):
    """F_Q=c(B,-Q)/g_(B,-Q), B=(p-1)G, on an already validated curve."""
    arithmetic = Arithmetic(curve) if arithmetic is None else arithmetic
    cache = {} if cache is None else cache
    p,r = curve.p,curve.order
    if r==p or not curve.contains(point):
        raise ValueError('a nonanomalous curve and a subgroup point are required')
    B = arithmetic.mul(p-1,curve.generator)
    if B is None:
        raise ValueError('the Lang fiber must have nonzero point sum')
    opposite = arithmetic.neg(point)
    line = normalized_line(curve,B,opposite,arithmetic)
    def d(P):
        if P is None:
            return 1
        if P not in cache:
            C = kernel_constants(replace(curve,generator=P))['C']
            cache[P] = pow(-C % p,pow(r,-1,p-1),p)
        return cache[P]
    constant = d(B)*d(opposite)*pow(d(line['endpoint']),-1,p) % p
    return dict(point=point,B=B,constant=constant,line=line)


def describe_ratio(curve,point):
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    recipe = ratio_recipe(curve,point,arithmetic)
    return dict(status='residue_ratio_described',certificate=None,recipe=recipe,
                group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started,
                scope='Known-point division recurrences and one normalized line describe '
                      'rho(R+Q)/rho(R). No unknown scalar, extension, or interval bit is used.')


def evaluate_ratio(field,recipe,point=None):
    X,Y = field.base if point is None else point
    L,ctx = field.modulus,field.ctx
    line,c = recipe['line'],recipe['constant']
    if line['kind']=='identity':
        return ctx(c)
    x,y = line['left']
    if line['kind']=='vertical':
        return c*(X-x).inverse_mod(L) % L
    return -c*(X-line['endpoint'][0])*(Y-y-line['slope']*(X-x)).inverse_mod(L) % L


def expanded_section(curve,ctx):
    """Diagnostic O(r) sum S(T)=sum_Q F_Q(T) in a common denominator."""
    arithmetic,cache = Arithmetic(curve),{}
    X,H = ctx([0,1]),ctx(1)
    for j in range(1,(curve.order+1)//2):
        H *= X-mul(j,curve.generator,curve.p,curve.a)[0]
    B = arithmetic.mul(curve.p-1,curve.generator)
    denominator = (X-B[0])*H
    A,C = ctx(0),ctx(0)
    recipes = []
    for j in range(curve.order):
        Q = mul(j,curve.generator,curve.p,curve.a)
        recipe = ratio_recipe(curve,Q,arithmetic,cache)
        recipes.append(recipe)
        line,c = recipe['line'],recipe['constant']
        if line['kind']=='identity':
            A += c*denominator
            continue
        if line['kind']=='vertical':
            quotient,remainder = divmod(denominator,X-B[0])
            A += c*quotient
        else:
            P = line['right']
            quotient,remainder = divmod(denominator,(X-B[0])*(X-P[0]))
            A -= c*(B[1]+line['slope']*(X-B[0]))*quotient
            C -= c*quotient
        if remainder:
            raise AssertionError('the common denominator must contain every line denominator')
    if A.degree()!=denominator.degree() or A.leading_coefficient()!=denominator.leading_coefficient():
        raise AssertionError('the section must equal one at infinity')
    if 2*C.degree()+3>=2*denominator.degree():
        raise AssertionError('the ordinate term must vanish at infinity')
    return (A,C),denominator,recipes


def census(curve,all_lengths=True):
    started = time.perf_counter()
    dense = CompactIntervalTrace(curve)
    field,L = dense.field,dense.field.modulus
    r,p = curve.order,curve.p
    _,rho,_ = residue_circuit(field)
    if rho!=(dense.dual.powmod(p,L)-dense.dual) % L:
        raise AssertionError('incorrect independently constructed residue')
    (A,C),D,recipes = expanded_section(curve,field.ctx)
    X,Y = field.base
    if (A+Y*C) % L:
        raise AssertionError('the section must vanish on the Lang fiber')
    degree = pole_degree(curve,(A,C),(D,field.ctx(0)))[0]
    if degree!=r:
        raise AssertionError('the section must have pole degree r')
    derivative = (2*Y*A.derivative()+(3*X*X+curve.a)*C
                  +2*(X**3+curve.a*X+curve.b)*C.derivative())*D.inverse_mod(L) % L
    if rho*derivative % L!=-field.ctx(1):
        raise AssertionError('the residue must be minus the reciprocal section derivative')
    current,total = rho,field.ctx(0)
    ratios = []
    for j,recipe in enumerate(recipes):
        value = evaluate_ratio(field,recipe)
        if value*rho % L!=current:
            raise AssertionError('the normalized line gives an incorrect residue shift')
        total += value
        ratios.append(dict(shift=j,recipe=recipe))
        current = current.powmod(p,L)
    if total:
        raise AssertionError('the section value must also equal its explicit sum')
    lengths = range(r+1) if all_lengths else [(r-1)//2]
    shifts = sorted(set((0,1,(r-1)//2,r-1)))
    rows = []
    checks,weighted_checks = 0,0
    shifted_residues = {}
    current = rho
    for j in range(r):
        if j in shifts:
            shifted_residues[j] = current
        current = current.powmod(p,L)
    for length in lengths:
        recipe = interval_recipe(curve,length,dense.normalization,Arithmetic(curve))
        values = []
        for k in range(r):
            Q = mul(k,curve.generator,p,curve.a)
            shifted = field.translate(field.base,Arithmetic(curve).neg(Q),new_stats())
            weight = evaluate_recipe(field,recipe,shifted)
            for j in shifts:
                direct = boundary_trace(curve,Q,length,j)['value']
                if dense.trace(shifted_residues[j]*weight % L)!=direct:
                    raise AssertionError('direct boundary contraction is incorrect')
                checks += 1
            # Reference labels are used ONLY to verify the weighted identity.
            plus,minus = (-k-1) % r,(length-1-k) % r
            bit = (length+plus-minus)*pow(r,-1,p) % p
            if bit!=int(k<length) or dense.trace(dense.dual*weight % L)!=bit:
                raise AssertionError('the weighted residue identity must recover the interval bit')
            values.append(bit)
            weighted_checks += 1
        rows.append(dict(length=length,reference_bits=values))
    return dict(curve=asdict(curve),section_numerator=[[int(c) for c in A],[int(c) for c in C]],
                section_denominator=[int(c) for c in D],section_pole_degree=degree,
                section_at_infinity=1,section_at_lang=0,reciprocal_derivative_checked=True,
                ratios=ratios,ratio_checks=r,boundary_checks=checks,weighted_checks=weighted_checks,
                sampled_shifts=shifts,intervals=rows,seconds=time.perf_counter()-started,
                global_obstruction='A rational a with F_G(T)*a(T+G)-a(T)=1 would imply '
                                   'sum_j F_(jG)(T)=0 by telescoping. This section equals '
                                   'one at O, so no such global rational a exists. '
                                   'The obstruction does not apply to identities only on '
                                   'the Lang fiber, where the section vanishes.',
                cost_scope='Correctness diagnostic only: expanded r-term section, dense '
                           'reference dual, explicit field arithmetic, and known labels '
                           'for expected values. None is supplied to the public recipes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/residue_contraction_audit.json'))
    args = parser.parse_args()
    cases = SMALL+(Curve(19,2,10,17,(3,9)),)
    censuses = [census(curve) for curve in cases]
    fixtures = Path('data/interval_norm_instances.json')
    instances = json.loads(fixtures.read_text())
    larger,_ = read_instance(instances[0])
    larger_census = census(larger,False)
    public = []
    for instance in instances:
        curve,target = read_instance(instance)
        boundary = boundary_trace(curve,target,(curve.order-1)//2)
        ratio = describe_ratio(curve,target)
        public.append(dict(instance=instance,boundary=boundary,ratio=ratio))
    report = dict(audit_complete=True,censuses=censuses,larger_census=larger_census,
                  public_trials=public,
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                  conclusion='Direct residue contraction gives only two boundary tests. '
                             'Normalized line quotients give short residue-shift ratios, '
                             'but their sum is a degree-r Lang section, equal to one at '
                             'infinity. This excludes global rational telescoping of this '
                             'recurrence. Weighted contraction still requires unknown '
                             'cyclic positions. No cheap interval oracle is obtained.')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    total = censuses+[larger_census]
    print('Verified',sum(c['ratio_checks'] for c in total),'shift ratios,',
          sum(c['boundary_checks'] for c in total),'boundary traces, and',
          sum(c['weighted_checks'] for c in total),'weighted identities.',flush=True)


if __name__=='__main__':
    main()
