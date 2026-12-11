#!/usr/bin/env python3
"""Evaluate a centered Lang-fiber correlation without constructing the field.

The first Laurent coefficient of a normalized Miller function is computed
with a binary recurrence. It gives an exact two-point trace in O(log r)
field operations on validated input, but obeys a slope-corrected addition
law, not the scalar-label law. This evaluator does not recover a logarithm.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from relation_oracle import Arithmetic,read_instance
from s3_common import validate_curve_domain


def line_step(curve,left,right,arithmetic,kinds):
    """Sum and first Laurent coefficient of its normalized Miller factor."""
    arithmetic.tick('group_additions')
    if left is None or right is None:
        kinds['identity'] += 1
        return (right if left is None else left),0
    x,y = left
    X,Y = right
    p = curve.p
    if x==X and (y+Y) % p==0:
        kinds['vertical'] += 1
        return None,0
    if left==right:
        slope = (3*x*x+curve.a)*pow(2*y,-1,p) % p
        kinds['tangent'] += 1
    else:
        slope = (Y-y)*pow(X-x,-1,p) % p
        kinds['secant'] += 1
    xx = (slope*slope-x-X) % p
    return (xx,(slope*(x-xx)-y) % p),slope


def first_coefficient(curve,point,index,arithmetic):
    """Internal binary recurrence; inputs are validated by the public wrapper."""
    coefficient,current = 0,point
    kinds = Counter()
    for bit in bin(index)[3:]:
        current,slope = line_step(curve,current,current,arithmetic,kinds)
        coefficient = (2*coefficient+slope) % curve.p
        if bit=='1':
            current,slope = line_step(curve,current,point,arithmetic,kinds)
            coefficient = (coefficient+slope) % curve.p
    return coefficient,current,dict(kinds)


def evaluate_correlation(curve,target):
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('validation'):
        validate_curve_domain(curve,arithmetic)
        if target is None or not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('a finite subgroup target is required')
    with arithmetic.phase('miller'):
        coefficient,endpoint,kinds = first_coefficient(curve,target,curve.order,arithmetic)
    if endpoint is not None:
        raise AssertionError('the order-r Miller recurrence did not end at infinity')
    x,y = target
    value = (-2*y*coefficient+curve.order*(2*x*x+curve.a)) % curve.p
    return dict(status='feature_evaluated',certificate=None,first_laurent_coefficient=coefficient,
                centered_correlation=value,miller_steps=sum(kinds.values()),line_kinds=kinds,
                group_additions=arithmetic.total_group_additions(),operation_counts=dict(arithmetic.counts),
                seconds=time.perf_counter()-started,
                cost_scope='Fresh curve and target validation, binary Miller coefficient, and centered '
                           'correlation formula. No extension field, subgroup scan, or target logarithm. '
                           'O(log r) field operations assumes validated input; prototype primality '
                           'checks use trial division and are included in time.',
                limitation='The coefficient obeys c(P+Q)=c(P)+c(Q)-r*slope(P,Q). '
                           'It is not a general scalar-label homomorphism.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = evaluate_correlation(curve,target)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
