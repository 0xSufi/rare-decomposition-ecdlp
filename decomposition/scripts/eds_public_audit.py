#!/usr/bin/env python3
"""Audit public EDS characters without treating an unknown-index residue as given.

This is a diagnostic, not a scalar-recovery oracle. Curves used by the arithmetic
helpers must have a certified prime-order group, r >= 5, and gcd(r,p-1)=1.
Known division-polynomial indices are integers, never reduced modulo r.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from math import gcd
from pathlib import Path
import random
import time

from relation_oracle import Arithmetic,CURVES,Curve
from s3_common import validate_curve_domain

SOURCE_SHA256 = '1558b3075c7c58de774403aaf149a45feec1b1464605c20443c796bf1d97df69'


def character(value,p):
    value %= p
    if value==0:
        return 0
    symbol = pow(value,(p-1)//2,p)
    if symbol not in (1,p-1):
        raise ValueError('the modulus is not a supported odd prime')
    return 1 if symbol==1 else -1


class DivisionValues:
    """Memoized division-polynomial values using only nonzero psi_2 division."""
    def __init__(self,curve,point):
        if point is None or not curve.contains(point) or point[1]==0:
            raise ValueError('need a finite point with nonzero y-coordinate')
        p,a,b = curve.p,curve.a,curve.b
        x,y = point
        self.p = p
        self.steps = 0
        self.initial = (0,1,2*y % p,
                        (3*x**4+6*a*x*x+12*b*x-a*a) % p,
                        4*y*(x**6+5*a*x**4+20*b*x**3-5*a*a*x*x-4*a*b*x-8*b*b-a**3) % p)
        self.inverse_two_y = pow(2*y,-1,p)
        # A per-instance cache avoids retaining old point objects globally.
        self.value = lru_cache(maxsize=None)(self._value)

    def _value(self,n):
        if type(n) is not int:
            raise ValueError('division-polynomial indices must be integers')
        if n<0:
            return -self.value(-n) % self.p
        if n<=4:
            return self.initial[n]
        self.steps += 1
        j,p = n//2,self.p
        if n % 2:
            return (self.value(j+2)*pow(self.value(j),3,p)
                    -self.value(j-1)*pow(self.value(j+1),3,p)) % p
        return (self.value(j)*self.inverse_two_y
                *(self.value(j+2)*pow(self.value(j-1),2,p)
                  -self.value(j-2)*pow(self.value(j+1),2,p))) % p


def perfect_value(curve,point):
    """Compute phi(point) at known indices p-1 and p-1+r, not at a secret index."""
    if curve.order<5 or gcd(curve.order,curve.p-1)!=1:
        raise ValueError('normalization requires r >= 5 and gcd(r,p-1)=1')
    if point is None:
        return 0
    values = DivisionValues(curve,point)
    numerator,denominator = values.value(curve.p-1),values.value(curve.p-1+curve.order)
    if not numerator or not denominator:
        raise ValueError('point does not satisfy the normalization domain')
    exponent = pow(curve.order**2,-1,curve.p-1)
    return pow(numerator*pow(denominator,-1,curve.p) % curve.p,exponent,curve.p)


def rescale(curve,point,u):
    u %= curve.p
    if not u:
        raise ValueError('coordinate scale must be nonzero')
    def point_map(P):
        return None if P is None else (P[0]*u*u % curve.p,P[1]*u**3 % curve.p)
    return (Curve(curve.p,curve.a*pow(u,4,curve.p) % curve.p,
                  curve.b*pow(u,6,curve.p) % curve.p,curve.order,point_map(curve.generator)),
            point_map(point))


def normalize_character(curve,point,rng=None):
    """Public coordinate isomorphism making chi(phi(G))=-1, when needed."""
    base = perfect_value(curve,curve.generator)
    u = 1
    if character(base,curve.p)==1:
        rng = rng or random.SystemRandom()
        while True:
            u = rng.randrange(1,curve.p)
            if character(u,curve.p)==-1:
                break
    transformed,target = rescale(curve,point,u)
    normalized = perfect_value(transformed,transformed.generator)
    if normalized!=base*pow(u,-1,curve.p) % curve.p or character(normalized,curve.p)!=-1:
        raise AssertionError('normalization scaling law failed')
    return transformed,target,u,normalized


def combine_terms(terms):
    """A term (a,b,e) denotes psi_(a*k+b)(G)^e with unreduced integer labels."""
    merged = Counter()
    for a,b,e in terms:
        if any(type(value) is not int for value in (a,b,e)):
            raise ValueError('affine labels and exponents must be integers')
        merged[a,b] += e
    return [(a,b,e) for (a,b),e in sorted(merged.items()) if e]


def normalization_exponent(terms):
    terms = combine_terms(terms)
    return (sum(e*a*a for a,b,e in terms),
            sum(2*e*a*b for a,b,e in terms),
            sum(e*b*b for a,b,e in terms))


class MissingResidueBit(ValueError):
    pass


def public_product_character(curve,target,terms,base_phi=None):
    """Evaluate only the residue products whose normalization loses k's parity.

    Terms must be nonzero; this helper deliberately rejects zero factors. A
    rejected odd-A request is a missing primitive, not a hard-instance verdict.
    """
    terms = combine_terms(terms)
    A,B,C = normalization_exponent(terms)
    base_phi = perfect_value(curve,curve.generator) if base_phi is None else base_phi
    base_character = character(base_phi,curve.p)
    if base_character==0:
        raise ValueError('normalization must be nonzero')
    if base_character==-1 and A % 2:
        raise MissingResidueBit('odd quadratic coefficient requires the unknown residue/parity bit')
    arithmetic = Arithmetic(curve)
    result = pow(base_character,C % 2)
    for a,b,e in terms:
        point = arithmetic.add(arithmetic.mul(a % curve.order,target),
                               arithmetic.mul(b % curve.order,curve.generator))
        if point is None:
            raise ValueError('product has a zero division-polynomial factor')
        result *= pow(character(perfect_value(curve,point),curve.p),e % 2)
    return dict(character=result,A=A,B=B,C=C,group_additions=arithmetic.total_group_additions())


def parity_from_supplied_residue(curve,target,residue,base_phi=None):
    """Conditional reduction: chi(psi_k(G)), for canonical 0<k<r, is supplied."""
    base_phi = perfect_value(curve,curve.generator) if base_phi is None else base_phi
    if target is None or character(base_phi,curve.p)!=-1 or residue not in (-1,1):
        raise ValueError('need a nonsquare normalization and a supplied nonzero residue')
    return (1-character(perfect_value(curve,target),curve.p)*residue)//2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/eds_public_audit.json'))
    args = parser.parse_args()
    started = time.perf_counter()
    records = []
    curves = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))+CURVES
    for original in curves:
        validate_curve_domain(original,Arithmetic(original))
        curve,_,scale,base = normalize_character(original,original.generator,
                                               random.Random(20261206+1000*original.order))
        arithmetic = Arithmetic(curve)
        values = DivisionValues(curve,curve.generator)
        exhaustive = curve.order<=541
        scalars = range(1,curve.order) if exhaustive else (7,37,curve.order//2,curve.order-2)
        rows = []
        products,zero_products = 0,0
        # These contain no reference logarithms: adjacent ratios, multiplication
        # ratios, squares, and a shifted second difference all have even A.
        families = [[(1,1,1),(1,0,-1)],[(2,0,1),(1,0,-4)],[(1,0,2)],
                    [(1,2,1),(1,-2,1),(1,0,-2)]]
        counterexample = None
        for scalar in scalars:
            target = arithmetic.mul(scalar,curve.generator)
            phi = perfect_value(curve,target)
            ordinary = values.value(scalar)
            if phi!=pow(base,scalar*scalar,curve.p)*ordinary % curve.p:
                raise AssertionError('ordinary/perfectly periodic identity failed')
            residue = character(ordinary,curve.p)
            if parity_from_supplied_residue(curve,target,residue,base)!=scalar % 2:
                raise AssertionError('conditional parity reduction failed')
            naive = (1-character(phi,curve.p))//2
            if counterexample is None and naive!=scalar % 2:
                counterexample = dict(scalar=scalar,target=target,perfect_value=phi,
                                      ordinary_value=ordinary,ordinary_character=residue,
                                      guessed_parity=naive,true_parity=scalar % 2)
            for terms in families:
                factors = [values.value(a*scalar+b) for a,b,e in terms]
                if any(factor==0 for factor in factors):
                    for (a,b,e),factor in zip(terms,factors):
                        if not factor and arithmetic.add(arithmetic.mul(a % curve.order,target),
                                                         arithmetic.mul(b % curve.order,curve.generator)) is not None:
                            raise AssertionError('zero factor is not an explicit tagged point collision')
                    zero_products += 1
                    continue
                public = public_product_character(curve,target,terms,base)
                exact = 1
                for value,(_,_,exponent) in zip(factors,terms):
                    exact = exact*pow(value,exponent,curve.p) % curve.p
                if public['character']!=character(exact,curve.p):
                    raise AssertionError('public residue product disagrees with integer-index reference')
                products += 1
            inverse_two = pow(2,-1,curve.order)
            children = [arithmetic.mul(inverse_two,arithmetic.add(target,None if bit==0 else arithmetic.neg(curve.generator)))
                        for bit in (0,1)]
            for bit,child in enumerate(children):
                if arithmetic.add(arithmetic.add(child,child),None if bit==0 else curve.generator)!=target:
                    raise AssertionError('rational halving branch failed')
            rows.append(dict(reference_scalar=scalar,target=target,perfect_value=phi,
                             ordinary_character=residue,naive_parity=naive,
                             both_halving_branches_rational=True))
        records.append(dict(original_curve=asdict(original),normalized_curve=asdict(curve),scale=scale,
                            base_phi=base,exhaustive=exhaustive,targets=len(rows),
                            public_products_verified=products,zero_products_excluded=zero_products,
                            normalization_counterexample=dict(n=1,psi_n=1,phi_nP=base,
                                                               printed_n_squared_minus_one_rhs=1,
                                                               corrected_n_squared_rhs=base),
                            naive_parity_correct=sum(row['naive_parity']==row['reference_scalar'] % 2 for row in rows),
                            first_counterexample=counterexample,rows=rows))
    source = Path('build/sources/lauter-stange-0803.0728.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('local source differs from the pinned arXiv v2 PDF')
    report = dict(complete=True,status='diagnostic_only',records=records,
                  seconds=time.perf_counter()-started,
                  source=dict(url='https://arxiv.org/pdf/0803.0728v2',
                              sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Definition (3), known-index evaluation, and Section 7; affine index arguments only.',
                              normalization_note='For phi defined by (3), the correct identity is '
                              'phi(nP)=phi(P)^(n^2)*psi_n(P). The exponent n^2-1 printed in v2 (4) '
                              'belongs to phi(nP)/phi(P), and fails already at n=1 for phi(P)!=1. '
                              'The audit uses the composition-derived n^2 identity.'),
                  cost_scope='Reference scalar enumeration and ordinary-index evaluation are diagnostic work; '
                             'neither is an unknown-scalar recovery procedure. Public phi and product '
                             'functions receive only public points and known integer indices.',
                  conclusion='Halving rationality accepts both bit choices. Public even-A characters '
                             'do not supply the odd-A character needed for parity. No cheap scalar oracle established.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"Verified {sum(r['targets'] for r in records)} targets and "
          f"{sum(r['public_products_verified'] for r in records)} public residue products.")


if __name__=='__main__':
    main()
