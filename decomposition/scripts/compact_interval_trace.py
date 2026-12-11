#!/usr/bin/env python3
"""Compact interval sums in an elliptic normal basis, with charged dual traces.

The interval weight has a two-kernel description. The implemented bit oracle
still constructs a degree-r extension and a dense trace-dual functional.
It is therefore not a below-square-root total-work recovery algorithm.
"""

import argparse
import json
from pathlib import Path
import time

from lang_fiber_oracle import LangFiber,new_stats
from miller_correlation import first_coefficient
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain


def seed_normalization(curve,arithmetic):
    """Choose a K_G+b with trace one; curve and order are already validated."""
    c,endpoint,kinds = first_coefficient(curve,curve.generator,curve.order,arithmetic)
    if endpoint is not None:
        raise AssertionError('the order-r Miller coefficient must end at infinity')
    if curve.order % curve.p:
        a,b = 1,(1+c)*pow(curve.order,-1,curve.p) % curve.p
    else:
        if not c:
            raise AssertionError('the characteristic-p simple-pole trace must be nonzero')
        a,b = -pow(c,-1,curve.p) % curve.p,0
    return dict(a=a,b=b,order_coefficient=c,miller_steps=sum(kinds.values()))


def interval_recipe(curve,length,normalization,arithmetic):
    """Describe sum_(0<=i<m) theta(T+iG), using only public known indices."""
    if type(length) is not int or not 0<=length<=curve.order:
        raise ValueError('the integer interval length must lie in [0,r]')
    if length==0:
        return dict(length=0,scale=normalization['a'],left=None,right=None,constant=0,
                    prefix_miller_steps=0,expected_pole_degree=0)
    if length==1:
        coefficient,endpoint,kinds = 0,None,{}
    else:
        coefficient,endpoint,kinds = first_coefficient(curve,curve.generator,length-1,arithmetic)
    a,b = normalization['a'],normalization['b']
    return dict(length=length,scale=a,left=curve.generator,right=arithmetic.neg(endpoint),
                constant=(-a*coefficient+length*b) % curve.p,
                prefix_miller_steps=sum(kinds.values()),
                expected_pole_degree=0 if length==curve.order else 2)


def describe_interval(curve,length):
    """Public, extension-free construction of the rational weight's recipe."""
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    normalization = seed_normalization(curve,arithmetic)
    recipe = interval_recipe(curve,length,normalization,arithmetic)
    return dict(status='weight_described',certificate=None,normalization=normalization,recipe=recipe,
                miller_steps=normalization['miller_steps']+recipe['prefix_miller_steps'],
                group_additions=arithmetic.total_group_additions(),seconds=time.perf_counter()-started,
                cost_scope='Curve validation and both binary coefficient recurrences are charged. '
                           'No extension, subgroup table, or target scalar is used. '
                           'A compact weight is not an evaluated membership bit.')


def evaluate_recipe(field,recipe,point=None):
    X,Y = field.base if point is None else point
    L,ctx = field.modulus,field.ctx
    def kernel(P):
        return ctx(0) if P is None else (Y+P[1])*(X-P[0]).inverse_mod(L) % L
    return (recipe['scale']*(kernel(recipe['left'])-kernel(recipe['right']))+recipe['constant']) % L


def recipe_polynomials(curve,recipe):
    """Diagnostic rational representation, for verifying the degree claim."""
    from flint import fmpz_mod_poly_ctx
    ctx = fmpz_mod_poly_ctx(curve.p)
    X,zero,one = ctx([0,1]),ctx(0),ctx(1)
    def kernel(P):
        return (zero,zero,one) if P is None else (ctx(P[1]),one,X-P[0])
    A0,A1,D = kernel(recipe['left'])
    B0,B1,E = kernel(recipe['right'])
    a,c = recipe['scale'],recipe['constant']
    return (a*(A0*E-B0*D)+c*D*E,a*(A1*E-B1*D)),(D*E,zero)


class BitUnavailable(Exception):
    pass


def recover_from_half_bits(curve,target,bit_oracle):
    """Conditional logarithmic-query reduction; every output is point-checked."""
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('the target must belong to the stated subgroup')
    r,h = curve.order,(curve.order-1)//2
    queries,comparisons = [],[]

    def ask(P):
        value = bit_oracle(P)
        queries.append(dict(target=P,bit=value))
        if value is None:
            raise BitUnavailable('membership_unknown')
        if type(value) not in (bool,int) or value not in (0,1):
            raise BitUnavailable('invalid_membership_bit')
        return bool(value)

    def small_prefix(P,m):
        if not 0<m<=h:
            raise AssertionError('the interval intersection requires 0<m<=h')
        if not ask(P):
            return False
        if m==h:
            return True
        shifted = arithmetic.add(P,arithmetic.mul(h-m,curve.generator))
        return ask(shifted)

    def prefix(m):
        if m<=h:
            return small_prefix(target,m)
        shifted = arithmetic.add(target,arithmetic.neg(arithmetic.mul(m,curve.generator)))
        return not small_prefix(shifted,r-m)

    report = dict(status='unknown',reason='',certificate=None)
    lower,upper = 0,r
    try:
        while upper-lower>1:
            middle = (lower+upper)//2
            answer = prefix(middle)
            comparisons.append(dict(lower=lower,upper=upper,middle=middle,less_than=answer))
            if answer:
                upper = middle
            else:
                lower = middle
        if arithmetic.mul(lower,curve.generator)!=target:
            report['reason'] = 'point_verification_failed'
        else:
            certificate = dict(columns=[],U=-lower % r,V=1,scalar=lower,
                               terms=[dict(weight=1,u=-lower % r,v=1,row=[])])
            verify_certificate(curve,target,certificate,arithmetic)
            report.update(status='recovered',certificate=certificate)
    except BitUnavailable as error:
        report['reason'] = str(error)
    report.update(half_bit_queries=len(queries),queries=queries,comparisons=comparisons,
                  remaining_interval=[lower,upper],group_additions=arithmetic.total_group_additions(),
                  seconds=time.perf_counter()-started,
                  conditional_cost='At most 2*ceil(log2(r)) bit queries plus polylogarithmic '
                                   'group work. The backend construction and bit-evaluation '
                                   'costs must also be charged.')
    return report


class CompactIntervalTrace:
    def __init__(self,curve,max_degree=541):
        if type(max_degree) is not int or max_degree<1:
            raise ValueError('a positive integer field-degree limit is required')
        if curve.order>max_degree or curve.p>=2**64:
            raise ValueError('explicit field or word-modulus backend limit exceeded')
        from flint import nmod_mat
        started = time.perf_counter()
        self.curve = curve
        self.field = LangFiber(curve,max_field_degree=max_degree)
        arithmetic = Arithmetic(curve)
        if arithmetic.mul(curve.p-1,curve.generator) is None:
            raise ValueError('the simple-pole normal-basis proof requires rR nonzero')
        self.normalization = seed_normalization(curve,arithmetic)
        self.half_recipe = interval_recipe(curve,(curve.order-1)//2,self.normalization,arithmetic)
        seed_recipe = interval_recipe(curve,1,self.normalization,arithmetic)
        self.seed = evaluate_recipe(self.field,seed_recipe)
        p,r,L,ctx = curve.p,curve.order,self.field.modulus,self.field.ctx
        rows,current,total = [],self.seed,ctx(0)
        for _ in range(r):
            rows.append([int(current[j]) for j in range(r)])
            total += current
            current = current.powmod(p,L)
        matrix = nmod_mat(rows,p)
        self.orbit_rank = matrix.rank()
        if self.orbit_rank!=r or current!=self.seed or total!=ctx(1):
            raise AssertionError('the normalized simple-pole orbit must be a normal basis')
        target = nmod_mat([[int(i==0)] for i in range(r)],p)
        solution = matrix.solve(target)
        if matrix*solution!=target:
            raise AssertionError('the trace-dual coordinate functional failed')
        self.functional = [int(solution[i,0]) for i in range(r)]
        product = ctx(list(reversed(self.functional)))*L
        numerator = ctx([int(product[r+j]) for j in range(r)])
        self.dual = numerator*L.derivative().inverse_mod(L) % L
        self.coefficient_visits = 0
        self.setup_seconds = time.perf_counter()-started

    def trace(self,value):
        L = self.field.modulus
        return int((value*L.derivative() % L)[self.curve.order-1])

    def bit(self,target,length=None):
        if not self.curve.contains(target):
            raise ValueError('invalid curve point')
        recipe = self.half_recipe
        if length is not None:
            recipe = interval_recipe(self.curve,length,self.normalization,Arithmetic(self.curve))
        opposite = None if target is None else (target[0],-target[1] % self.curve.p)
        shifted = self.field.translate(self.field.base,opposite,new_stats())
        value = evaluate_recipe(self.field,recipe,shifted)
        bit = self.trace(self.dual*value % self.field.modulus)
        coordinate = sum(c*int(value[j]) for j,c in enumerate(self.functional)) % self.curve.p
        self.coefficient_visits += self.curve.order
        if bit!=coordinate or bit not in (0,1):
            raise AssertionError('trace-dual coordinate extraction failed')
        return bit

    def metadata(self):
        r = self.curve.order
        return dict(extension_degree=r,orbit_rank=self.orbit_rank,orbit_matrix_entries=r*r,
                    setup_frobenius_steps=r,modulus_coefficient_slots=r+1,
                    dual_weight_slots=self.dual.degree()+1,normalization=self.normalization,
                    half_recipe=self.half_recipe,setup_seconds=self.setup_seconds,
                    cost_scope='Fresh Lang field, r conjugates, a dense r by r dual-basis solve, '
                               'trace-weight conversion, each degree-r field operation, and '
                               'the explicit coordinate checks are charged. The interval recipe '
                               'alone has logarithmic construction cost on validated input.')

    def query(self,target):
        before = self.coefficient_visits
        result = recover_from_half_bits(self.curve,target,self.bit)
        result.update(self.metadata(),query_seconds=result['seconds'],
                      query_coefficient_visits=self.coefficient_visits-before)
        return result


def solve(curve,target,max_degree=541):
    if type(max_degree) is not int or max_degree<1:
        raise ValueError('a positive integer field-degree limit is required')
    started = time.perf_counter()
    if curve.order>max_degree or curve.p>=2**64:
        return dict(status='unknown',reason='explicit_representation_limit',certificate=None,
                    required_extension_degree=curve.order,required_matrix_entries=curve.order**2,
                    max_degree=max_degree,seconds=time.perf_counter()-started)
    result = CompactIntervalTrace(curve,max_degree).query(target)
    result.update(seconds=time.perf_counter()-started,max_degree=max_degree)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--max-degree',type=int,default=541)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = solve(curve,target,args.max_degree)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
