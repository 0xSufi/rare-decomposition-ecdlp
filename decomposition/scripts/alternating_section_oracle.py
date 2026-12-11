#!/usr/bin/env python3
"""Parity from a global alternating section, with all labelled setup charged.

The explicit implementation enumerates r subgroup points and constructs dense
polynomials. Its public queries use only base-field jets of order at most two,
but that does not make the full oracle cheap. A short evaluator for the same
regularized section would suffice for logarithmic-query scalar recovery.
"""

import argparse
from dataclasses import dataclass
import json
from math import gcd
from pathlib import Path
import time

from relation_oracle import Arithmetic,read_instance,verify_certificate
from residue_contraction_audit import ratio_recipe
from s3_common import validate_curve_domain


@dataclass(frozen=True)
class Jet2:
    """Three Taylor coefficients over F_p; no nonunit division is performed."""
    c: tuple
    p: int

    def __post_init__(self):
        if len(self.c)!=3:
            raise ValueError('three coefficients required')
        object.__setattr__(self,'c',tuple(int(v) % self.p for v in self.c))

    def coerce(self,value):
        if isinstance(value,Jet2):
            if value.p!=self.p:
                raise ValueError('different coefficient fields')
            return value
        return Jet2((value,0,0),self.p)

    def __add__(self,value):
        value = self.coerce(value)
        return Jet2(tuple(a+b for a,b in zip(self.c,value.c)),self.p)

    __radd__ = __add__

    def __neg__(self):
        return Jet2(tuple(-v for v in self.c),self.p)

    def __sub__(self,value):
        return self+-self.coerce(value)

    def __rsub__(self,value):
        return self.coerce(value)+-self

    def __mul__(self,value):
        value = self.coerce(value)
        a,b,c = self.c
        A,B,C = value.c
        return Jet2((a*A,a*B+b*A,a*C+b*B+c*A),self.p)

    __rmul__ = __mul__


def polynomial_jet(coefficients,point):
    x0,x1,x2 = point.c
    v0,v1,v2 = 0,0,0
    p = point.p
    for coefficient in reversed(coefficients):
        v0,v1,v2 = ((v0*x0+int(coefficient)) % p,
                    (v1*x0+v0*x1) % p,(v2*x0+v1*x1+v0*x2) % p)
    return Jet2((v0,v1,v2),p)


def regularized_value(numerator,denominator):
    """Value of a quotient whose denominator has order at most two."""
    if numerator.p!=denominator.p:
        raise ValueError('matching coefficient fields required')
    order = next((i for i,v in enumerate(denominator.c) if v),None)
    if order is None:
        raise ValueError('denominator order exceeds the supplied jet')
    if any(numerator.c[:order]):
        raise ValueError('the quotient is not regular at the point')
    return numerator.c[order]*pow(denominator.c[order],-1,numerator.p) % numerator.p,order


def expanded_alternating_section(curve,ctx):
    """a(T)=sum_j (-1)^j F_(jG)(T)/2, with explicit r-point enumeration."""
    started = time.perf_counter()
    arithmetic,cache = Arithmetic(curve),{}
    points,current = [],None
    for _ in range(curve.order):
        points.append(current)
        current = arithmetic.add(current,curve.generator)
    if current is not None or len(set(points))!=curve.order:
        raise ValueError('the generator must have the stated order')
    X,H = ctx([0,1]),ctx(1)
    for point in points[1:(curve.order+1)//2]:
        H *= X-point[0]
    B = arithmetic.mul(curve.p-1,curve.generator)
    if B is None:
        raise ValueError('the Lang point sum must be nonzero')
    denominator = (X-B[0])*H
    A,C = ctx(0),ctx(0)
    half = pow(2,-1,curve.p)
    for j,Q in enumerate(points):
        recipe = ratio_recipe(curve,Q,arithmetic,cache)
        line = recipe['line']
        c = recipe['constant']*half*(-1 if j % 2 else 1) % curve.p
        if line['kind']=='identity':
            A += c*denominator
            continue
        if line['kind']=='vertical':
            quotient,remainder = divmod(denominator,X-B[0])
            A += c*quotient
        else:
            quotient,remainder = divmod(denominator,(X-B[0])*(X-line['right'][0]))
            A -= c*(B[1]+line['slope']*(X-B[0]))*quotient
            C -= c*quotient
        if remainder:
            raise AssertionError('incorrect common denominator')
    if A.leading_coefficient()!=half*denominator.leading_coefficient():
        raise AssertionError('the alternating section must equal one half at infinity')
    if 2*C.degree()+3>=2*denominator.degree():
        raise AssertionError('the ordinate term must vanish at infinity')
    return (A,C),denominator,dict(labelled_points_enumerated=curve.order,
        kernel_constants_computed=len(cache),coefficient_slots=len(A)+len(C)+len(denominator),
        construction_group_additions=arithmetic.total_group_additions(),
        construction_seconds=time.perf_counter()-started,
        construction_scope='Explicit labelled subgroup enumeration, kernel product, and '
                           'dense polynomial summation. Storage is linear in r; no '
                           'below-square-root setup bound is claimed.')


def recover_from_parity(curve,target,oracle):
    """At most bit_length(r-1) canonical parity calls; reject false final points."""
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('the target must belong to the subgroup')
    point,scalar,queries = target,0,[]
    r = curve.order
    result = dict(status='unknown',reason='parity_did_not_terminate',certificate=None)
    for index in range((r-1).bit_length()):
        if point is None:
            break
        bit = oracle(point)
        queries.append(dict(target=point,bit=bit))
        if bit is None or type(bit) not in (bool,int) or bit not in (0,1):
            result['reason'] = 'parity_unavailable' if bit is None else 'invalid_parity_bit'
            break
        scalar += int(bit) << index
        point = arithmetic.mul(pow(2,-1,r),arithmetic.add(
            point,arithmetic.neg(curve.generator) if bit else None))
    if point is None:
        if scalar>=r or arithmetic.mul(scalar,curve.generator)!=target:
            result['reason'] = 'point_verification_failed'
        else:
            certificate = dict(columns=[],U=-scalar % r,V=1,scalar=scalar,
                terms=[dict(weight=1,u=-scalar % r,v=1,row=[])])
            verify_certificate(curve,target,certificate,arithmetic)
            result.update(status='recovered',reason='',certificate=certificate)
    result.update(parity_queries=len(queries),queries=queries,seconds=time.perf_counter()-started,
                  group_additions=arithmetic.total_group_additions(),
                  conditional_cost='At most bit_length(r-1) supplied canonical parity bits, '
                                   'known scalar halvings, and final point verification. '
                                   'The parity backend and its setup are additional charged work.')
    return result


class AlternatingSectionOracle:
    def __init__(self,curve,max_order=2113):
        if type(max_order) is not int or max_order<1:
            raise ValueError('positive integer order limit required')
        if curve.order>max_order:
            raise ValueError('explicit section order limit exceeded')
        started = time.perf_counter()
        arithmetic = Arithmetic(curve)
        validate_curve_domain(curve,arithmetic)
        if curve.order<5 or curve.order==curve.p or gcd(curve.order,curve.p-1)!=1:
            raise ValueError('unsupported section domain')
        from flint import fmpz_mod_poly_ctx
        self.curve,self.ctx = curve,fmpz_mod_poly_ctx(curve.p)
        self.numerator,self.denominator,self.construction = expanded_alternating_section(curve,self.ctx)
        self.polynomials = tuple(tuple(int(c) for c in P)
                                 for P in (*self.numerator,self.denominator))
        self.setup_seconds = time.perf_counter()-started
        self.query_count = 0
        self.coefficient_visits = 0

    def parity_record(self,target):
        started = time.perf_counter()
        c,p = self.curve,self.curve.p
        if not c.contains(target):
            raise ValueError('invalid curve point')
        if target is None:
            return dict(bit=0,sign=1,jet_order=0,coefficient_visits=0,seconds=0.0)
        recipe = ratio_recipe(c,target)
        x,y = target[0],-target[1] % p
        X,Y = Jet2((x,2*y,3*x*x+c.a),p),Jet2((y,3*x*x+c.a,6*x*y),p)
        A,C,D = (polynomial_jet(P,X) for P in self.polynomials)
        numerator,denominator = A+Y*C,D
        line,constant = recipe['line'],recipe['constant']
        B = recipe['B']
        if line['kind']=='vertical':
            numerator = numerator*(X-B[0])
            denominator = constant*denominator
        else:
            numerator = -numerator*(Y-B[1]-line['slope']*(X-B[0]))
            denominator = constant*denominator*(X-line['endpoint'][0])
        value,order = regularized_value(numerator,denominator)
        sign = 2*value % p
        if sign not in (1,p-1):
            raise AssertionError('the regularized section must give a parity sign')
        count = sum(map(len,self.polynomials))
        self.query_count += 1
        self.coefficient_visits += count
        return dict(bit=int(sign==p-1),sign=sign,jet_order=order,
                    coefficient_visits=count,seconds=time.perf_counter()-started)

    def bit(self,target):
        return self.parity_record(target)['bit']

    def metadata(self):
        return dict(setup_seconds=self.setup_seconds,construction=self.construction,
                    extension_degree=1,
                    cost_scope='Full labelled r-point enumeration and dense section construction '
                               'are charged. Each query visits every polynomial coefficient. '
                               'Only base-field jets of order at most two are used, but total '
                               'work remains above the below-square-root goal.')

    def query(self,target):
        before = self.coefficient_visits
        result = recover_from_parity(self.curve,target,self.bit)
        result.update(self.metadata(),query_coefficient_visits=self.coefficient_visits-before)
        return result


def solve(curve,target,max_order=2113):
    if type(max_order) is not int or max_order<1:
        raise ValueError('positive integer order limit required')
    started = time.perf_counter()
    if curve.order>max_order:
        return dict(status='unknown',reason='explicit_section_limit',certificate=None,
                    required_order=curve.order,max_order=max_order,seconds=time.perf_counter()-started)
    if curve.order<5 or curve.order==curve.p or gcd(curve.order,curve.p-1)!=1:
        return dict(status='unknown',reason='unsupported_section_domain',certificate=None,
                    seconds=time.perf_counter()-started)
    result = AlternatingSectionOracle(curve,max_order).query(target)
    result.update(seconds=time.perf_counter()-started,max_order=max_order)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--max-order',type=int,default=2113)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = solve(curve,target,args.max_order)
    result.update(curve=instance['curve'],target=target)
    encoded = json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.write_text(encoded)
    print(encoded,end='')
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
