#!/usr/bin/env python3
"""Audit exact EDS products and the free normalizations in public net identities.

This is not a scalar solver. An array satisfying the net recurrence is not an
oracle for the ordinary sequence at the unknown index. Reference scalar labels
are used only by the diagnostic in main(). All affine indices remain integers.
"""

import argparse
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import time

from eds_public_audit import (DivisionValues,SOURCE_SHA256,combine_terms,
                              normalization_exponent,perfect_value)
from relation_oracle import Arithmetic,CURVES,Curve
from s3_common import validate_curve_domain


class MissingNormalizationPhase(ValueError):
    pass


def constant_quadratic_phase(base,A,B,p):
    """Whether base^(A*n^2+B*n) is identically one for all integer n.

Use n^2 = 2*binom(n,2)+n. This needs no factorization or multiplicative order.
"""
    if not base % p:
        raise ValueError('normalization base must be nonzero')
    return pow(base,2*A,p)==1 and pow(base,A+B,p)==1


class PublicNet:
    """Point-function pullback with a known base row and two free gauge factors.

F(A,B;a,b) = A^(a^2) B^(a*b) c^(-b^2) Phi(aQ+bG).
The parameters A and B are not inferred from public point data. The ordinary
sequence pullback requires A=c^(-k^2), B=c^(-2k), for the unknown k.
"""
    def __init__(self,curve,target):
        self.curve = curve
        self.arithmetic = Arithmetic(curve)
        validate_curve_domain(curve,self.arithmetic)
        if not curve.contains(target) or self.arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid target')
        self.target = target
        self.c = perfect_value(curve,curve.generator)
        self.points = {}
        self.phis = {None:0,curve.generator:self.c}
        self.phi_calls = 1

    def point(self,a,b):
        if type(a) is not int or type(b) is not int:
            raise ValueError('net labels must be integers')
        key = (a % self.curve.order,b % self.curve.order)
        if key not in self.points:
            self.points[key] = self.arithmetic.add(self.arithmetic.mul(key[0],self.target),
                                                  self.arithmetic.mul(key[1],self.curve.generator))
        return self.points[key]

    def phi(self,a,b):
        point = self.point(a,b)
        if point not in self.phis:
            self.phis[point] = perfect_value(self.curve,point)
            self.phi_calls += 1
        return self.phis[point]

    def value(self,A,B,a,b):
        p = self.curve.p
        if not A % p or not B % p:
            raise ValueError('gauge factors must be nonzero')
        # Only point lookup reduces the labels; powers use their integer values.
        return pow(A,a*a,p)*pow(B,a*b,p)*pow(self.c,-b*b,p)*self.phi(a,b) % p

    def unit_gauge(self):
        """Public unit normalization, distinct from the unknown ordinary gauge."""
        p = self.curve.p
        if not self.phi(1,0) or not self.phi(1,1):
            raise ValueError('unit normalization requires Q and Q+G nonzero')
        A = pow(self.phi(1,0),-1,p)
        B = self.c*pow(A*self.phi(1,1),-1,p) % p
        return A,B

    def product_value(self,terms):
        """Evaluate an ordinary product only when its normalization is constant."""
        terms = combine_terms(terms)
        A,B,C = normalization_exponent(terms)
        if not constant_quadratic_phase(self.c,A,B,self.curve.p):
            raise MissingNormalizationPhase('the full value retains an unknown scalar-dependent phase')
        value = pow(self.c,-C,self.curve.p)
        for a,b,e in terms:
            factor = self.phi(a,b)
            if factor==0:
                raise ValueError('zero affine factor is a separate tagged-point collision')
            value = value*pow(factor,e,self.curve.p) % self.curve.p
        return dict(value=value,A=A,B=B,C=C)


def vector_add(*vectors):
    return tuple(sum(v[i] for v in vectors) for i in (0,1))


def vector_sub(left,right):
    return tuple(left[i]-right[i] for i in (0,1))


def recurrence_terms(P,Q,R,S):
    return [(vector_add(P,Q,S),vector_sub(P,Q),vector_add(R,S),R),
            (vector_add(Q,R,S),vector_sub(Q,R),vector_add(P,S),P),
            (vector_add(R,P,S),vector_sub(R,P),vector_add(Q,S),Q)]


def recurrence_residual(net,A,B,vectors):
    total = 0
    for row in recurrence_terms(*vectors):
        term = 1
        for a,b in row:
            term = term*net.value(A,B,a,b) % net.curve.p
        total += term
    return total % net.curve.p


def coordinates_from_block(net,A,B,a,b):
    p = net.curve.p
    W = lambda j: net.value(A,B,a,b+j)
    center = W(0)
    if not center:
        return None
    x,y = net.curve.generator
    return ((x-W(-1)*W(1)*pow(center,-2,p)) % p,
            (W(2)*W(-1)**2-W(-2)*W(1)**2)*pow(4*y*center**3,-1,p) % p)


def audit_curve(curve):
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    reference = DivisionValues(curve,curve.generator)
    rng = random.Random(20261206+curve.order)
    # Known labels belong only to this diagnostic. PublicNet receives a point.
    scalar = rng.randrange(2,curve.order-1)
    target = arithmetic.mul(scalar,curve.generator)
    net = PublicNet(curve,target)
    p,r,c = curve.p,curve.order,net.c
    actual = (pow(c,-scalar*scalar,p),pow(c,-2*scalar,p))
    compatible = {(pow(c,-t*t,p),pow(c,-2*t,p)) for t in (0,1,2,3,7,r//2,r-1,scalar)}
    gauges = list(product(range(1,p),repeat=2)) if r<=43 else sorted(compatible)
    cases = [tuple(tuple(rng.randrange(-3,4) for _ in range(2)) for _ in range(4))
             for _ in range(24)]
    active_cases = sum(any(all(net.phi(a,b)!=0 for a,b in row)
                           for row in recurrence_terms(*vectors)) for vectors in cases)
    if not active_cases:
        raise AssertionError('recurrence cases are all vacuous zero identities')
    # The last zero label is supplied only by this reference diagnostic.
    labels = [(0,1),(0,2),(1,0),(1,1),(1,-1),(2,1),(-1,2),(0,0),(r,0),(1,-scalar)]
    recurrences,coordinate_checks,composition_checks,zero_checks = 0,0,0,0
    for A,B in gauges:
        for vectors in cases:
            if recurrence_residual(net,A,B,vectors):
                raise AssertionError('quadratic gauge failed the net recurrence')
            recurrences += 1
        for a,b in labels:
            point = net.point(a,b)
            if coordinates_from_block(net,A,B,a,b)!=point:
                raise AssertionError('gauge changed a reconstructed public point')
            coordinate_checks += 1
            value = net.value(A,B,a,b)
            if (value==0)!=(point is None):
                raise AssertionError('gauge changed the zero locus')
            zero_checks += 1
            if point is not None:
                local = DivisionValues(curve,point)
                for n in (-3,2,5):
                    observed = net.value(A,B,n*a,n*b)*pow(value,-n*n,p) % p
                    if observed!=local.value(n):
                        raise AssertionError('gauge changed a multiplication identity')
                    composition_checks += 1
    # The correct gauge recovers actual ordinary terms; a compatible but wrong
    # candidate phase generally does not, despite satisfying the same identities.
    wrong = None
    for a in range(-2,3):
        for b in range(-3,4):
            ordinary = reference.value(a*scalar+b)
            if net.value(*actual,a,b)!=ordinary:
                raise AssertionError('true scalar phase does not recover ordinary terms')
            if a==0 and net.value(2,3,a,b)!=ordinary:
                raise AssertionError('the known base row changed')
    ordinary_ratio = reference.value(scalar+1)*pow(reference.value(scalar),-1,p) % p
    ratios = {net.value(1,B,1,1)*pow(net.value(1,B,1,0),-1,p) % p for B in range(1,p)}
    if len(ratios)!=p-1:
        raise AssertionError('an unexpected relation restricted the missing adjacent ratio')
    for A,B in sorted(compatible):
        ratio = net.value(A,B,1,1)*pow(net.value(A,B,1,0),-1,p) % p
        if ratio!=ordinary_ratio and wrong is None:
            wrong = dict(A=A,B=B,predicted_ratio=ratio,ordinary_ratio=ordinary_ratio)
    # The shifted second difference has A=B=0 and a full public value. The
    # adjacent ratio normally has even character exponent but nonconstant value.
    verified_products = 0
    for terms in ([(1,1,1),(1,-1,1),(1,0,-2)],
                  [(2,0,1),(1,0,-4)],
                  [(1,2,1),(1,-2,1),(1,0,-2)]):
        factors = [reference.value(a*scalar+b) for a,b,e in terms]
        if any(factor==0 for factor in factors):
            continue
        expected = 1
        for value,(_,_,e) in zip(factors,terms):
            expected = expected*pow(value,e,p) % p
        if net.product_value(terms)['value']!=expected:
            raise AssertionError('constant-phase public product is incorrect')
        verified_products += 1
    adjacent_public = constant_quadratic_phase(c,0,2,p)
    if adjacent_public:
        if net.product_value([(1,1,1),(1,0,-1)])['value']!=ordinary_ratio:
            raise AssertionError('exceptional constant-phase adjacent ratio failed')
    else:
        try:
            net.product_value([(1,1,1),(1,0,-1)])
        except MissingNormalizationPhase:
            pass
        else:
            raise AssertionError('missing adjacent ratio was silently supplied')
    units = net.unit_gauge()
    if any(net.value(*units,a,b)!=1 for a,b in ((1,0),(0,1),(1,1))):
        raise AssertionError('public unit normalization failed')
    return dict(curve=asdict(curve),reference_scalar=scalar,target=target,c=c,
                actual_gauge=dict(A=actual[0],B=actual[1]),gauges_checked=len(gauges),
                public_unit_gauge=dict(A=units[0],B=units[1]),
                all_gauges_checked=r<=43,compatible_gauges_checked=len(compatible),
                recurrence_checks=recurrences,coordinate_checks=coordinate_checks,
                nontrivial_recurrence_checks=len(gauges)*active_cases,
                composition_checks=composition_checks,zero_checks=zero_checks,
                distinct_adjacent_ratios=len(ratios),wrong_compatible_gauge=wrong,
                constant_products_checked=verified_products,adjacent_ratio_is_public=adjacent_public,
                public_phi_evaluations=net.phi_calls,seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/eds_gauge_audit.json'))
    args = parser.parse_args()
    curves = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))+CURVES
    rows = []
    for curve in curves:
        rows.append(audit_curve(curve))
        print(f'r={curve.order}: full-value products and gauge identities verified',flush=True)
    source = Path('build/sources/lauter-stange-0803.0728.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('local source differs from the pinned PDF')
    report = dict(complete=True,status='diagnostic_only',records=rows,
                  source=dict(url='https://arxiv.org/pdf/0803.0728v2',sha256=SOURCE_SHA256,
                              local_copy_verified=source.exists(),scope='Net recurrence and '
                              'quadratic scaling, using the independently checked raw Phi normalization.'),
                  cost_scope='Enumerating gauge factors or ordinary indices is diagnostic work. '
                             'PublicNet uses public points and chosen gauge factors; it does not '
                             'derive the unknown ordinary-sequence normalization.',
                  conclusion='The quartic net recurrence, the known G row, coordinate formulas, '
                             'and multiplication composition hold for arbitrary nonzero gauges. '
                             'These equations alone cannot select the ordinary adjacent ratio. '
                             'This is not a lower bound for other coordinate algorithms.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
