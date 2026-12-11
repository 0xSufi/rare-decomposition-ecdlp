#!/usr/bin/env python3
"""Audit the parity obstruction for characters of fixed Miller products.

Each factor is f_(n,P)(T+S)^e, with n,P,S,e fixed before the target query.
Local leading terms handle intermediate 0/0 cancellations. Divisor support,
not arithmetic-circuit degree, controls the relative Weil bound. This does
not cover target-dependent bases, additions inside a character, or arbitrary
combinations of several character bits.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from math import isqrt
from pathlib import Path
import random

from eds_public_audit import character
from frobenius_label_audit import SMALL
from relation_oracle import Arithmetic,Curve,read_instance
from s3_common import validate_curve_domain
from toy_experiment import mul


SOURCE_URL = 'https://www.numdam.org/item/10.5802/jtnb.1155.pdf'
SOURCE_SHA256 = 'c80d1ac3f593f676d9be753a4cdb871256f140cb2e7c8b6accd41c9fdb27f795'


def line_local(curve,left,right,target,arithmetic):
    """Endpoint, valuation, leading unit of normalized g_(left,right) at T."""
    endpoint = arithmetic.add(left,right)
    if left is None or right is None:
        return endpoint,0,1
    p = curve.p
    if target is None:
        return endpoint,-2 if endpoint is None else -1,1
    x,y = target
    dx,dy = 2*y % p,(3*x*x+curve.a) % p
    if endpoint is None:
        value = (x-left[0]) % p
        return endpoint,0 if value else 1,value if value else dx
    slope = ((3*left[0]**2+curve.a)*pow(2*left[1],-1,p) if left==right else
             (right[1]-left[1])*pow(right[0]-left[0],-1,p)) % p
    numerator = ((-y+left[1]+slope*(x-left[0])) % p,
                 (-dy+slope*dx) % p,(-6*x*y+slope*dy) % p)
    nv = next((i for i,v in enumerate(numerator) if v),None)
    if nv is None:
        raise ValueError('a flex would require a third-order jet; r >= 5 excludes it here')
    denominator = (x-endpoint[0]) % p
    dv,unit = (0,denominator) if denominator else (1,dx)
    if not unit:
        raise ValueError('the odd-order group contains no finite zero-ordinate point')
    return endpoint,nv-dv,numerator[nv]*pow(unit,-1,p) % p


def miller_local(curve,base,index,target):
    """Binary Miller valuation and leading unit; known index is unreduced."""
    if type(index) is not int or index<1 or base is None:
        raise ValueError('positive integer index and finite base required')
    arithmetic = Arithmetic(curve)
    current,valuation,unit,steps = base,0,1,0
    for bit in bin(index)[3:]:
        current,v,u = line_local(curve,current,current,target,arithmetic)
        valuation,unit = 2*valuation+v,unit*unit*u % curve.p
        steps += 1
        if bit=='1':
            current,v,u = line_local(curve,current,base,target,arithmetic)
            valuation,unit = valuation+v,unit*u % curve.p
            steps += 1
    expected = arithmetic.mul(index % curve.order,base)
    if current!=expected:
        raise AssertionError('incorrect Miller endpoint')
    return valuation,unit,steps


def product_divisor(curve,terms):
    """Exact integer valuations for the fixed, translated Miller factors."""
    arithmetic = Arithmetic(curve)
    divisor = defaultdict(int)
    for term in terms:
        n,e = term['index'],term['exponent']
        P,S = term['base'],term.get('shift')
        if type(n) is not int or n<1 or type(e) is not int or P is None:
            raise ValueError('known positive indices, integer exponents, and finite bases required')
        if not curve.contains(P) or not curve.contains(S):
            raise ValueError('fixed factor points must lie on the curve')
        minus_S = arithmetic.neg(S)
        divisor[arithmetic.add(P,minus_S)] += e*n
        divisor[arithmetic.add(arithmetic.mul(n % curve.order,P),minus_S)] -= e
        divisor[minus_S] -= e*(n-1)
    result = {P:v for P,v in divisor.items() if v}
    if sum(result.values()):
        raise AssertionError('a principal divisor must have degree zero')
    return result


def product_local(curve,target,terms,constant=1):
    """Already validated inputs; no subgroup enumeration or logarithm."""
    constant %= curve.p
    if not constant:
        raise ValueError('nonzero multiplicative constant required')
    arithmetic = Arithmetic(curve)
    valuation,unit,steps = 0,constant,0
    for term in terms:
        point = arithmetic.add(target,term.get('shift'))
        v,u,count = miller_local(curve,term['base'],term['index'],point)
        valuation += term['exponent']*v
        unit = unit*pow(u,term['exponent'],curve.p) % curve.p
        steps += count
    return valuation,unit,steps


def support_floor(p,r):
    """Smallest integer s with r-2 <= 4*s+2*s*sqrt(p), exactly rounded."""
    if any(type(v) is not int for v in (p,r)) or p<=3 or r<5 or r % 2==0:
        raise ValueError('p > 3 and odd r >= 5 required')
    lower,upper = 0,r
    while lower<upper:
        middle = (lower+upper)//2
        if 4*middle+isqrt(4*middle*middle*p)>=r-2:
            upper = middle
        else:
            lower = middle+1
    return lower


def error_floor(p,r,rational_support,shift_branches):
    """Errors outside divisor support; support points may be corrected freely."""
    if shift_branches==0:
        return max(0,(r-1)//2-rational_support)
    numerator = r-2-4*rational_support-isqrt(shift_branches*shift_branches*p)
    return max(0,(numerator+3)//4)


def audit_product(curve,terms,constant=1,name='product'):
    validate_curve_domain(curve,Arithmetic(curve))
    if curve.order<5:
        raise ValueError('the local-line audit requires order at least five')
    divisor = product_divisor(curve,terms)
    arithmetic = Arithmetic(curve)
    shifted_divisor = defaultdict(int,divisor)
    for P,v in divisor.items():
        shifted_divisor[arithmetic.add(P,arithmetic.neg(curve.generator))] += v
    shifted_divisor = {P:v for P,v in shifted_divisor.items() if v}
    branches = sum(v % 2 for v in shifted_divisor.values())
    if branches % 2 or branches>2*len(divisor):
        raise AssertionError('the branch degree must be even and at most twice the support')
    points = [mul(j,curve.generator,curve.p,curve.a) for j in range(curve.order)]
    states = [product_local(curve,P,terms,constant) for P in points]
    rows,errors,cover_sum = [],0,0
    for j,(P,state) in enumerate(zip(points,states)):
        v,u,_ = state
        if v!=divisor.get(P,0):
            raise AssertionError('local recurrence and independent divisor disagree')
        actual = None if v else character(u,curve.p)
        mismatch = actual is not None and actual!=(-1 if j % 2 else 1)
        errors += mismatch
        V,U,_ = states[(j+1) % curve.order]
        h_value = 0 if (v+V) % 2 else character(u*U % curve.p,curve.p)
        cover_sum += h_value
        rows.append(dict(reference_scalar=j,target=P,valuation=v,leading_unit=u,
                         character=actual,error=mismatch,shift_character=h_value))
    if branches:
        if cover_sum*cover_sum>branches*branches*curve.p:
            raise AssertionError('the relative Weil bound failed')
    elif cover_sum!=curve.order:
        raise AssertionError('the unramified shift product must be a rational square')
    lower = error_floor(curve.p,curve.order,len(divisor),branches)
    if cover_sum>-curve.order+2+4*(len(divisor)+errors):
        raise AssertionError('the number of correctly alternating edges is inconsistent')
    if errors<lower:
        raise AssertionError('the exact error census violates the derived bound')
    return dict(name=name,terms=terms,constant=constant % curve.p,
                divisor=[dict(point=P,valuation=v) for P,v in divisor.items()],
                geometric_support=len(divisor),rational_support=len(divisor),
                shift_branch_degree=branches,cover_character_sum=cover_sum,
                errors_outside_support=errors,error_lower_bound=lower,
                no_errors_outside_support=errors==0,rows=rows,
                scope='Only this fixed product and its character are tested. Values at its '
                      'zeros and poles may be corrected for free; actual errors are elsewhere.')


def families(curve):
    ar = Arithmetic(curve)
    G,r = curve.generator,curve.order
    term = lambda n,e=1,P=G,S=None:dict(index=n,exponent=e,base=P,shift=S)
    eta = next(a for a in range(2,curve.p) if character(a,curve.p)==-1)
    cases = [('constant',[],1),('nonsquare_constant',[],eta)]
    for index in (2,3,r-1,r,r+1,r*r+1):
        cases.append((f'index_{index}',[term(index)],1))
    cases.extend([
        ('square',[term(r,2)],eta),
        ('exact_cancellation',[term(r),term(r,-1)],1),
        ('translated',[term(r,S=ar.mul(2,G))],1),
        ('two_bases',[term(r),term(r,P=ar.mul(2,G))],1),
        ('quotient',[term(r+1),term(r-1,-1,P=ar.mul(2,G))],1)])
    rng = random.Random(20261207+r)
    for i in range(8):
        terms = [term(rng.choice((2,3,r-1,r,r+1,2*r+1)),rng.choice((-2,-1,1,2)),
                      ar.mul(rng.randrange(1,r),G),ar.mul(rng.randrange(r),G))
                 for _ in range(1+i % 4)]
        cases.append((f'seeded_{i}',terms,1))
    return cases


def interpolation_control(curve):
    """Dense exact predictor: nonrational zeros must count in the support bound."""
    from flint import fmpz_mod_poly_ctx
    validate_curve_domain(curve,Arithmetic(curve))
    if curve.order<5:
        raise ValueError('the control requires order at least five')
    ctx = fmpz_mod_poly_ctx(curve.p)
    X,H = ctx([0,1]),ctx(1)
    points = [mul(j,curve.generator,curve.p,curve.a) for j in range(1,(curve.order+1)//2)]
    for x,y in points:
        H *= X-x
    derivative = H.derivative()
    P = ctx(0)
    for j,(x,y) in enumerate(points,1):
        quotient,remainder = divmod(H,X-x)
        if remainder:
            raise AssertionError('interpolation factor must divide the kernel')
        P += ((-1 if j % 2 else 1)*pow(y*int(derivative(x)) % curve.p,-1,curve.p))*quotient
    eta = next(a for a in range(2,curve.p) if a!=curve.p-1 and character(a,curve.p)==-1)
    c0,c1 = (1+eta)*pow(2,-1,curve.p) % curve.p,(1-eta)*pow(2,-1,curve.p) % curve.p
    norm = c0*c0-c1*c1*(X**3+curve.a*X+curve.b)*P*P
    _,factors = norm.factor_squarefree()
    support = 1+sum(f.degree() for f,m in factors)
    branches = 1+sum(f.degree() for f,m in factors if m % 2)
    if norm.gcd(P).degree() or norm.gcd(X**3+curve.a*X+curve.b).degree():
        raise AssertionError('the norm roots must give unramified x-coordinates and nonzero denominators')
    for j in range(1,curve.order):
        x,y = mul(j,curve.generator,curve.p,curve.a)
        value = (c0+c1*y*int(P(x))) % curve.p
        if character(value,curve.p)!=(-1 if j % 2 else 1):
            raise AssertionError('the dense interpolation control failed')
    return dict(curve=asdict(curve),coefficient_polynomial=[int(c) for c in P],
                constant=c0,ordinate_scale=c1,nonsquare=eta,norm=[int(c) for c in norm],
                geometric_support=support,geometric_branch_degree=branches,
                rational_support=1,finite_parities_checked=curve.order-1,
                required_support=support_floor(curve.p,curve.order),
                warning='This exact predictor was built by labelled interpolation. Its finite '
                        'zeros are nonrational; counting only rational zeros would give a false '
                        'support bound. No short construction is asserted.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/miller_character_bound.json'))
    args = parser.parse_args()
    fixture = Path('data/interval_norm_instances.json')
    instances = json.loads(fixture.read_text())
    larger,_ = read_instance(instances[0])
    cases = SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)),larger)
    censuses = []
    for curve in cases:
        validate_curve_domain(curve,Arithmetic(curve))
        rows = [audit_product(curve,terms,c,name) for name,terms,c in families(curve)]
        censuses.append(dict(curve=asdict(curve),products=rows))
        print(f'r={curve.order}, p={curve.p}: {len(rows)} products, '
              f'{sum(len(v["rows"]) for v in rows)} local checks',flush=True)
    bounds = []
    for instance in instances[::2]:
        curve,_ = read_instance(instance)
        validate_curve_domain(curve,Arithmetic(curve))
        s = support_floor(curve.p,curve.order)
        bounds.append(dict(curve=asdict(curve),minimum_geometric_support=s,
                           minimum_explicit_translated_miller_factors=(s+2)//3,
                           certificate_lhs=curve.order-2,
                           certificate_rhs=4*s+isqrt(4*s*s*curve.p),
                           previous_rhs=4*(s-1)+isqrt(4*(s-1)**2*curve.p)))
    controls = [interpolation_control(c) for c in (SMALL[1],larger)]
    source = Path('build/sources/hallouin-perret-relative-weil.pdf')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('relative Weil source differs from the pinned version')
    report = dict(audit_complete=True,censuses=censuses,bounds=bounds,controls=controls,
        source_url=SOURCE_URL,source_sha256=SOURCE_SHA256,source_result='Proposition 3.1',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),certificate=None,
        conclusion='Exact parity from one quadratic character requires geometric divisor '
                   'support at least (r-2)/(2*sqrt(p)+4), even with free corrections on '
                   'rational zeros and poles. This excludes products of too few fixed '
                   'translated Miller factors. It is not a bound on general circuits, '
                   'target-dependent bases, or arbitrary combinations of character bits.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
