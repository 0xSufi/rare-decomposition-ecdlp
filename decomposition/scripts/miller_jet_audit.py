#!/usr/bin/env python3
"""Test a compact Miller-function substitute for the scalar-bearing jet.

The normalized generator logarithmic derivative is an endpoint expression
of pole degree at most two. For index r+1 it vanishes, although the Miller
function has divisor r(G)-r(O). This is a diagnostic, not a relation oracle.
Local series cancel intermediate 0/0 factors without a subgroup scan.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from kernel_jet_audit import Dual,jet_add,lift_point
from relation_oracle import Arithmetic,Curve,read_instance


SOURCE_SHA256 = 'c06cf2df9b8003e19694a4ebfe298a1557d61169f87ec01542258438ceac015e'
DEGREE_SOURCE_SHA256 = 'c5b9a25eeb00c280f9e723b7290533d3f62ecfcc0995731e9e30e29503a6b942'


def y_series(curve,target,degree=4):
    """y(x(Q)+t) on the branch through Q, using only inversion of 2y(Q)."""
    x,y = target
    rhs = [y*y,3*x*x+curve.a,3*x,1]+[0]*max(0,degree-3)
    result = [y]
    inverse = pow(2*y,-1,curve.p)
    for n in range(1,degree+1):
        result.append((rhs[n]-sum(result[i]*result[n-i] for i in range(1,n)))*inverse % curve.p)
    return result


def local_factor(base,linear,p):
    """Valuation, leading coefficient, and degrees -2..0 of f_epsilon/f.

    Lines have vanishing order at most two here, and verticals at most one.
    Four target-series coefficients suffice even at an intermediate tangent.
    The generator perturbation and target local parameter are independent.
    """
    base = [value % p for value in base]
    linear = [value % p for value in linear]
    valuation = next((i for i,value in enumerate(base) if value),None)
    if valuation is None or valuation>2 or len(base)<2*valuation+1:
        raise ValueError('unsupported or insufficient local expansion')
    inverse = pow(base[valuation],-1,p)
    quotient = []
    for n in range(valuation+1):
        value = linear[n] if n<len(linear) else 0
        value -= sum(base[valuation+i]*quotient[n-i] for i in range(1,n+1))
        quotient.append(value*inverse % p)
    jet = {i-valuation:value for i,value in enumerate(quotient)}
    return valuation,base[valuation],{i:jet.get(i,0) for i in (-2,-1,0)}


def endpoint_kernel(curve,point,target):
    """(y(Q)+y(T))/(x(Q)-x(T)), regularized at Q=-T."""
    if point==target:
        raise ValueError('the endpoint kernel has a pole at Q=T')
    x,y = point
    X,Y = target
    if X==x:
        if (Y+y) % curve.p:
            raise ValueError('invalid equal-abscissa case')
        return -(3*x*x+curve.a)*pow(2*y,-1,curve.p) % curve.p
    return (Y+y)*pow(X-x,-1,curve.p) % curve.p


def predicted_log_derivative(curve,index,target):
    endpoint = Arithmetic(curve).mul(index,curve.generator)
    if endpoint is None:
        raise ValueError('this formula uses a finite endpoint')
    if endpoint==curve.generator:
        return 0
    return index*(endpoint_kernel(curve,endpoint,target)-
                  endpoint_kernel(curve,curve.generator,target)) % curve.p


def miller_jet(curve,target,index=None):
    """Evaluate f_(n,G)(Q) and its actual fixed-curve generator derivative.

    Miller's binary line/vertical recurrence has O(log n) steps. Supported
    n<=r+1, n!=r, keep all moving intermediate points finite. Targets must
    avoid the final divisor support; intermediate singular factors are
    explicitly regularized. No scalar of Q is accepted or computed.
    """
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    curve.validate(arithmetic)
    if curve.order<=3:
        raise ValueError('odd prime order greater than three required')
    n = curve.order+1 if index is None else index
    if type(n) is not int or not 1<=n<=curve.order+1 or n==curve.order:
        raise ValueError('index must lie in [1,r+1] and differ from r')
    if target is None or not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('a finite subgroup target is required')
    endpoint = arithmetic.mul(n,curve.generator)
    if n>1 and target in (curve.generator,endpoint):
        raise ValueError('target lies on the final divisor support')
    p = curve.p
    ys = y_series(curve,target)
    G = lift_point(curve,curve.generator)
    current = G
    value,valuation = 1,0
    logarithmic = {-2:0,-1:0,0:0}
    steps,singular,tangent_singular = 0,0,0

    def line_step(left,right):
        if left==right:
            slope = (3*left[0]**2+curve.a)/(2*left[1])
        else:
            slope = (right[1]-left[1])/(right[0]-left[0])
        result = jet_add(curve,left,right)
        constant = target[1]-left[1]-slope*(target[0]-left[0])
        line = [constant.value,ys[1]-slope.value]+ys[2:]
        line_epsilon = [constant.linear,-slope.linear,0,0,0]
        vertical = [target[0]-result[0].value,1,0,0,0]
        vertical_epsilon = [-result[0].linear,0,0,0,0]
        lv,lc,ld = local_factor(line,line_epsilon,p)
        vv,vc,vd = local_factor(vertical,vertical_epsilon,p)
        return result,lv-vv,lc*pow(vc,-1,p) % p,{i:(ld[i]-vd[i]) % p for i in logarithmic},int(lv>0)+int(vv>0),int(lv==2)

    for bit in bin(n)[3:]:
        current,extra,leading,derivative,bad,tangent = line_step(current,current)
        value = value*value*leading % p
        valuation = 2*valuation+extra
        logarithmic = {i:(2*logarithmic[i]+derivative[i]) % p for i in logarithmic}
        steps += 1
        singular += bad
        tangent_singular += tangent
        if bit=='1':
            current,extra,leading,derivative,bad,tangent = line_step(current,G)
            value = value*leading % p
            valuation += extra
            logarithmic = {i:(logarithmic[i]+derivative[i]) % p for i in logarithmic}
            steps += 1
            singular += bad
            tangent_singular += tangent
    if valuation or logarithmic[-2] or logarithmic[-1] or not value:
        raise AssertionError('a regular final function retained a local pole or zero')
    if (current[0].value,current[1].value)!=endpoint:
        raise AssertionError('Miller recurrence reached the wrong endpoint')
    return dict(index=n,value=value,generator_derivative=value*logarithmic[0] % p,
                logarithmic_derivative=logarithmic[0],local_valuation=valuation,
                negative_log_coefficients=[logarithmic[-2],logarithmic[-1]],
                miller_steps=steps,regularized_factors=singular,
                tangent_factors_regularized=tangent_singular,
                endpoint=endpoint,endpoint_jet=[[a.value,a.linear] for a in current],
                validation_group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started,
                cost_scope='Known-index Miller steps and constant-length local series; no target logarithm.')


def scalar_label_polynomials(curve):
    """Explicit small diagnostic; never called by the Miller evaluator.

    Build the full half-kernel and generator derivative from independent
    affine dual addition, then audit the pole degree of -H_e/(2y H_X).
    """
    from flint import fmpz_mod_poly_ctx
    curve.validate()
    if curve.order<=3:
        raise ValueError('odd prime order greater than three required')
    ctx = fmpz_mod_poly_ctx(curve.p)
    H,He = ctx([1]),ctx([])
    G = lift_point(curve,curve.generator)
    point = G
    h = (curve.order-1)//2
    for n in range(1,h+1):
        factor = ctx([-point[0].value,1])
        He,H = He*factor-H*point[0].linear,H*factor
        if n<h:
            point = jet_add(curve,point,G)
    A,B = -He,2*H.derivative()
    common = A.gcd(B)
    A,ar = divmod(A,common)
    B,br = divmod(B,common)
    if ar or br:
        raise AssertionError('inexact rational-function cancellation')
    cubic = ctx([curve.b,curve.a,0,1])
    two_torsion_cancelled = A.gcd(cubic).degree()
    pole_at_infinity = max(0,2*A.degree()-2*B.degree()-3)
    pole_degree = 2*B.degree()+3-two_torsion_cancelled+pole_at_infinity
    if pole_degree<h or 2*A.degree()-2*B.degree()-3>=0:
        raise AssertionError('pole bound or zero extension at O failed')
    arithmetic = Arithmetic(curve)
    values,points = [0],[None]
    for k in range(1,curve.order):
        Q = arithmetic.mul(k,curve.generator)
        denominator = Q[1]*int(B(Q[0])) % curve.p
        if not denominator:
            raise AssertionError('label function has a pole on the subgroup')
        value = int(A(Q[0]))*pow(denominator,-1,curve.p) % curve.p
        expected = (k if k<=h else k-curve.order) % curve.p
        if value!=expected:
            raise AssertionError('rational function does not represent signed scalar labels')
        points.append(Q)
        values.append(value)
    defects = [(values[(k+1) % curve.order]-values[k]-1) % curve.p for k in range(curve.order)]
    expected_defects = [(-curve.order % curve.p if k==h else 0) for k in range(curve.order)]
    if defects!=expected_defects:
        raise AssertionError('incorrect wraparound defect')
    return dict(curve=asdict(curve),kernel_degree=H.degree(),
                numerator=[int(c) for c in A],denominator_without_y=[int(c) for c in B],
                cancelled_polynomial_degree=common.degree(),cancelled_two_torsion_points=two_torsion_cancelled,
                pole_degree=pole_degree,proved_lower_bound=h if curve.order!=curve.p else None,
                values=values,translation_defects=defects,
                scope='Explicit labelled product and scalar enumeration for this audit only; not a cheap evaluator.')


def symbolic_miller_identity(curve,index):
    """Small, degree-growing reference over F_p(X,Y), Y^2=X^3+aX+b.

    Retain two generator orders in the unreduced Miller numerator and
    denominator. Check the first logarithmic derivative as a polynomial
    identity, and at n=r+1 check the second normalized derivative too.
    This diagnostic is NOT used by the logarithmic-cost numeric evaluator.
    """
    from flint import fmpz_mod_poly_ctx
    curve.validate()
    if curve.order<=3 or type(index) is not int or not 1<=index<=curve.order+1 or index==curve.order:
        raise ValueError('unsupported curve order or symbolic index')
    ctx = fmpz_mod_poly_ctx(curve.p)
    X,zero,one = ctx([0,1]),ctx([]),ctx([1])
    cubic = X**3+curve.a*X+curve.b
    p = curve.p

    def add(left,right):
        return tuple(a+b for a,b in zip(left,right))

    def neg(value):
        return tuple(-a for a in value)

    def product(left,right):
        return tuple(sum((left[j]*right[i-j] for j in range(i+1)),zero) for i in range(3))

    def inverse(value):
        if value[0].degree()!=0:
            raise ValueError('only scalar jet inverses occur in this reference')
        u = pow(int(value[0][0]),-1,p)
        return ctx([u]),-value[1]*u*u,value[1]*value[1]*u**3-value[2]*u*u

    def scalar(value):
        return ctx([value]),zero,zero

    arithmetic = Arithmetic(curve)

    def point(n):
        x,y = arithmetic.mul(n,curve.generator)
        return ((ctx([x]),ctx([2*n*y]),ctx([n*n*(3*x*x+curve.a)])),
                (ctx([y]),ctx([n*(3*x*x+curve.a)]),ctx([6*n*n*x*y])))

    def line(left,right):
        x,y = point(left)
        xx,yy = point(right)
        if left==right:
            slope = product(add(product(scalar(3),product(x,x)),scalar(curve.a)),
                            inverse(product(scalar(2),y)))
        else:
            slope = product(add(yy,neg(y)),inverse(add(xx,neg(x))))
        out,_ = point(left+right)
        line_a = add(neg(y),neg(product(slope,add((X,zero,zero),neg(x)))))
        vertical = add((X,zero,zero),neg(out))
        return line_a,vertical

    a,b,d = (one,zero,zero),(zero,zero,zero),(one,zero,zero)
    current = 1
    for bit in bin(index)[3:]:
        a,b = add(product(a,a),product((cubic,zero,zero),product(b,b))),product(scalar(2),product(a,b))
        d = product(d,d)
        la,vertical = line(current,current)
        a,b = add(product(a,la),product((cubic,zero,zero),b)),add(a,product(b,la))
        d = product(d,vertical)
        current *= 2
        if bit=='1':
            la,vertical = line(current,1)
            a,b = add(product(a,la),product((cubic,zero,zero),b)),add(a,product(b,la))
            d = product(d,vertical)
            current += 1
    G = curve.generator
    endpoint = arithmetic.mul(index,G)
    if endpoint is None:
        raise ValueError('reference requires a finite endpoint')
    denominator = (X-G[0])*(X-endpoint[0])
    ea = index*(endpoint[1]*(X-G[0])-G[1]*(X-endpoint[0]))
    eb = ctx([index*(endpoint[0]-G[0])])
    first = ((a[1]*d[0]-a[0]*d[1])*denominator==d[0]*(a[0]*ea+cubic*b[0]*eb)
             and (b[1]*d[0]-b[0]*d[1])*denominator==d[0]*(a[0]*eb+b[0]*ea))
    second = None
    if index==curve.order+1:
        # First derivative is zero, so the second Hasse coefficient has
        # numerator a2*d0-a0*d2 (and the corresponding Y coefficient).
        scale = index*(index-1)*pow(2,-1,p) % p
        denominator = (X-G[0])**2
        ea = scale*(cubic+G[1]**2-(X+2*G[0])*denominator)
        eb = ctx([2*scale*G[1]])
        second = ((a[2]*d[0]-a[0]*d[2])*denominator==d[0]*(a[0]*ea+cubic*b[0]*eb)
                  and (b[2]*d[0]-b[0]*d[2])*denominator==d[0]*(a[0]*eb+b[0]*ea))
    if not first or second is False:
        raise AssertionError('symbolic Miller derivative identity failed')
    return dict(index=index,first_derivative_identity=first,second_derivative_identity=second,
                max_polynomial_degree=max(q.degree() for family in (a,b,d) for q in family),
                scope='Explicit polynomial diagnostic of growing degree; excluded from public evaluator cost.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/miller_jet_audit.json'))
    args = parser.parse_args()
    small = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
    censuses = []
    for curve in small:
        arithmetic = Arithmetic(curve)
        rows = []
        for n in list(range(2,curve.order))+[curve.order+1]:
            endpoint = arithmetic.mul(n,curve.generator)
            for k in range(1,curve.order):
                target = arithmetic.mul(k,curve.generator)
                if target in (curve.generator,endpoint):
                    continue
                result = miller_jet(curve,target,n)
                expected = predicted_log_derivative(curve,n,target)
                if result['logarithmic_derivative']!=expected:
                    raise AssertionError('endpoint derivative formula failed')
                rows.append(dict(reference_scalar=k,target=target,result=result,endpoint_formula=expected))
        censuses.append(dict(curve=asdict(curve),rows=rows))
        print(f"r={curve.order}: {len(rows)} finite regular Miller jets",flush=True)
    fixtures_path = Path('data/interval_norm_instances.json')
    fixtures = json.loads(fixtures_path.read_text())
    public = []
    for instance in fixtures:
        curve,target = read_instance(instance)
        result = miller_jet(curve,target)
        if result['generator_derivative'] or result['logarithmic_derivative']:
            raise AssertionError('r+1 derivative should vanish identically')
        public.append(dict(instance=instance,result=result))
    source = Path('build/sources/galbraith-ch26.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('Miller-function source differs from the inspected copy')
    degree_source = Path('build/sources/galbraith-ch7.pdf')
    if degree_source.exists() and hashlib.sha256(degree_source.read_bytes()).hexdigest()!=DEGREE_SOURCE_SHA256:
        raise AssertionError('divisor-degree source differs from the inspected copy')
    report = dict(complete=True,status='compact_miller_derivative_collapses',
                  censuses=censuses,public_trials=public,
                  label_functions=[scalar_label_polynomials(c) for c in small],
                  symbolic_identities=[dict(curve=asdict(c),checks=[symbolic_miller_identity(c,n)
                                        for n in (2,3,c.order-1,c.order+1)]) for c in small],
                  source=dict(url='https://www.math.auckland.ac.nz/~sgal018/crypto-book/ch26.pdf',
                              sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Section 26.3.1: Miller functions and their binary recurrence; '
                                    'the generator-derivative formula is derived and audited here.'),
                  degree_source=dict(url='https://www.math.auckland.ac.nz/~sgal018/crypto-book/ch7.pdf',
                                     sha256=DEGREE_SOURCE_SHA256,local_copy_verified=degree_source.exists(),
                                     scope='Section 7.7: equality of zero and pole degrees; '
                                           'the signed-label bound is derived here.'),
                  fixtures_sha256=hashlib.sha256(fixtures_path.read_bytes()).hexdigest(),
                  conclusion='Compact Miller evaluation does not supply the labelled kernel derivative. '
                             'Its normalized generator logarithmic derivative has pole degree at most two '
                             'and vanishes at index r+1. Its second normalized derivative is '
                             'n(n-1)(x(Q-G)-x(G)), also a degree-two coordinate expression. '
                             'A rational function regular on the order-r '
                             'subgroup and returning all centered scalar labels has pole degree at least '
                             '(r-1)/2 when r differs from p. This is a degree restriction, not an '
                             'arithmetic-circuit or general ECDLP lower bound.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"Verified {sum(len(c['rows']) for c in censuses)} small jets and {len(public)} public zero derivatives.",flush=True)


if __name__=='__main__':
    main()
