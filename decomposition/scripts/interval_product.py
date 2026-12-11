#!/usr/bin/env python3
"""Fast regularized interval products, not interval-membership decisions.

For d_j(Q)=x(G)-x(Q+jG), a long product has only a boundary divisor.
Zeros and poles in its interior cancel. A nonzero product must never be used
to rule out an interior relation. The direct scanner below retains those hits.
"""

from collections import Counter
import time

from eds_public_audit import DivisionValues
from relation_oracle import Arithmetic,verify_certificate
from s3_common import validate_curve_domain


def line_coefficients(curve,left,right):
    """x/y/constant coefficients; nonvertical lines have y coefficient one."""
    if left is None or right is None:
        raise ValueError('finite endpoints required')
    p = curve.p
    x,y = left
    X,Y = right
    if x==X and (y+Y) % p==0:
        return 1,0,-x % p
    slope = ((3*x*x+curve.a)*pow(2*y,-1,p) if left==right else
             (Y-y)*pow(X-x,-1,p)) % p
    return -slope % p,1,(slope*x-y) % p


def line_value(line,point,p):
    a,b,c = line
    return (a*point[0]+b*point[1]+c) % p


def product_divisor(lower,upper,order):
    """Diagnostic integer multiplicities at known group labels, without a log."""
    result = Counter()
    for j in range(lower,upper+1):
        result[(1-j) % order] += 1
        result[(-1-j) % order] += 1
        result[-j % order] -= 2
    return {label:value for label,value in sorted(result.items()) if value}


class IntervalProduct:
    """Evaluate the rational product using two lines and known-index EDS values.

Intervals may start at any integer, but length must be at most r-3. Translate
the target so the interval is [2,m+1]; this keeps the calibration at O finite
and nonzero. No target-dependent scan or logarithm enters setup or evaluate().
"""
    def __init__(self,curve,lower,upper):
        start = time.perf_counter()
        if any(type(v) is not int for v in (lower,upper)):
            raise ValueError('integer interval endpoints required')
        m = upper-lower+1
        if curve.order<5 or not 1<=m<=curve.order-3:
            raise ValueError('interval length must lie in [1,r-3]')
        arithmetic = Arithmetic(curve)
        validate_curve_domain(curve,arithmetic)
        self.curve,self.lower,self.upper,self.length = curve,lower,upper,m
        G = curve.generator
        A = arithmetic.neg(G)
        C = arithmetic.neg(arithmetic.add(G,G))
        D = arithmetic.neg(arithmetic.mul(m+1,G))
        B = arithmetic.add(D,A)
        self.numerator_line = line_coefficients(curve,A,B)
        self.denominator_line = line_coefficients(curve,C,D)
        self.shift = arithmetic.mul((lower-2) % curve.order,G)
        self.zeros = {A:-1,B:-m-2}
        self.poles = {C:-2,D:-m-1}
        W = DivisionValues(curve,G)
        self.constant = W.value(m+2)*pow(W.value(2)*W.value(m+1),-1,curve.p) % curve.p
        self.recurrence_steps = W.steps
        self.setup_group_additions = arithmetic.total_group_additions()
        self.setup_seconds = time.perf_counter()-start

    def evaluate(self,target):
        start = time.perf_counter()
        curve,p = self.curve,self.curve.p
        arithmetic = Arithmetic(curve)
        if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid target')
        shifted = arithmetic.add(target,self.shift)
        status,value,scalar,removable = 'regular',None,None,False
        if shifted in self.zeros:
            status,value = 'zero',0
            scalar = (self.zeros[shifted]-self.lower+2) % curve.order
        elif shifted in self.poles:
            status = 'pole'
            scalar = (self.poles[shifted]-self.lower+2) % curve.order
        elif shifted is None:
            value = self.constant
        else:
            numerator = line_value(self.numerator_line,shifted,p)
            denominator = line_value(self.denominator_line,shifted,p)
            if denominator==0:
                if numerator!=0:
                    raise AssertionError('unaccounted pole in the compact product')
                # Cancel the shared third line intersection. At a finite point
                # of this odd-order group x-x(R) is a uniformizer, since y != 0.
                x,y = shifted
                dy_dx = (3*x*x+curve.a)*pow(2*y,-1,p) % p
                numerator = (self.numerator_line[0]+self.numerator_line[1]*dy_dx) % p
                denominator = (self.denominator_line[0]+self.denominator_line[1]*dy_dx) % p
                removable = True
            value = self.constant*numerator*pow(denominator,-1,p) % p
            if value==0:
                raise AssertionError('unaccounted zero in the compact product')
        certificate = None
        if scalar is not None:
            certificate = dict(columns=[],U=-scalar % curve.order,V=1,scalar=scalar,
                               terms=[dict(weight=1,u=-scalar % curve.order,v=1,row=[])])
            verify_certificate(curve,target,certificate,arithmetic)
        return dict(status=status,value=value,boundary_certificate=certificate,
                    interval_membership=True if certificate else None,
                    removable_line_intersection=removable,
                    query_seconds=time.perf_counter()-start,setup_seconds=self.setup_seconds,
                    setup_group_additions=self.setup_group_additions,
                    query_group_additions=arithmetic.total_group_additions(),
                    division_recurrence_steps=self.recurrence_steps,
                    interpretation='A regular/nonzero value does not exclude an interior relation.')


def scan_regularized_product(curve,target,lower,upper):
    """Independent O(length) reference, retaining zeros/poles before cancellation.

Use t=x-x(Q) at finite Q, and t=-x/y at O. Translation preserves dx/(2y).
At Q+jG=+/-G the leading coefficient is -y(Q+jG)/y(Q), or -2y(Q+jG)
when Q=O. At Q+jG=O it is -4y(Q)^2, or -1 when Q=O, with order -2.
Multiplying the leading coefficients gives the regularized value at order zero.
"""
    started = time.perf_counter()
    if type(lower) is not int or type(upper) is not int or upper<lower:
        raise ValueError('nonempty integer interval required')
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('invalid target')
    point = arithmetic.add(target,arithmetic.mul(lower % curve.order,curve.generator))
    p = curve.p
    product_value,valuation,witnesses = 1,0,[]
    for j in range(lower,upper+1):
        if point is None:
            leading = -1 if target is None else -4*target[1]*target[1]
            valuation -= 2
            witnesses.append(dict(offset=j,multiple=0,scalar=-j % curve.order))
        elif point[0]==curve.generator[0]:
            leading = -2*point[1] if target is None else -point[1]*pow(target[1],-1,p)
            valuation += 1
            sign = 1 if point==curve.generator else -1
            witnesses.append(dict(offset=j,multiple=sign,scalar=(sign-j) % curve.order))
        else:
            leading = curve.generator[0]-point[0]
        product_value = product_value*leading % p
        if j<upper:
            point = arithmetic.add(point,curve.generator)
    status = 'zero' if valuation>0 else 'pole' if valuation<0 else 'regular'
    return dict(status=status,value=0 if valuation>0 else None if valuation<0 else product_value,
                valuation=valuation,witnesses=witnesses,interval_membership=bool(witnesses),
                factor_evaluations=upper-lower+1,group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started)
