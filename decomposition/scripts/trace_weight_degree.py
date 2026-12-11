#!/usr/bin/env python3
"""Certify rational-function degree needed to represent a particular trace weight.

The certificate concerns pole degree over F_p, not arithmetic-circuit cost.
All extension-field construction and linear algebra are explicit diagnostics.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from frobenius_label_audit import FrobeniusLabels,SMALL
from relation_oracle import Arithmetic,Curve,read_instance

SOURCE_URL = 'https://www.math.auckland.ac.nz/~sgal018/crypto-book/ch8.pdf'
SOURCE_SHA256 = '9580b1eda23b976137861405ac545559f75051dadcc0db657d564f98ba9ff8a4'


def rr_basis(ctx,bound):
    if type(bound) is not int or bound<0:
        raise ValueError('a nonnegative integer pole bound is required')
    X,zero,one = ctx([0,1]),ctx(0),ctx(1)
    return [(one,zero)]+[(X**(n//2),zero) if n%2==0 else (zero,X**((n-3)//2))
                       for n in range(2,bound+1)]


def at_lang(field,pair):
    # alpha is X modulo L, so the polynomial part needs no composition.
    return (pair[0]+field.base[1]*pair[1]) % field.modulus


def quotient_system(field,weight,bound):
    from flint import nmod_mat
    if not 0<=bound<field.curve.order:
        raise ValueError('the injectivity argument requires pole bound below the field degree')
    basis = rr_basis(field.ctx,bound)
    values = [at_lang(field,h) for h in basis]
    columns = values+[-weight*h % field.modulus for h in values]
    matrix = nmod_mat([[int(v[j]) for v in columns] for j in range(field.curve.order)],field.curve.p)
    kernel,nullity = matrix.nullspace()
    if matrix*kernel!=nmod_mat(matrix.nrows(),kernel.ncols(),field.curve.p):
        raise AssertionError('the reported nullspace does not satisfy the system')
    return basis,kernel,nullity,matrix.nrows()*matrix.ncols()


def kernel_quotient(field,basis,kernel):
    length = len(basis)
    numerator,denominator = [field.ctx(0),field.ctx(0)],[field.ctx(0),field.ctx(0)]
    for i,pair in enumerate(basis):
        for j in range(2):
            numerator[j] += int(kernel[i,0])*pair[j]
            denominator[j] += int(kernel[i+length,0])*pair[j]
    if not at_lang(field,denominator):
        raise AssertionError('injectivity failed: denominator vanishes at the degree-r point')
    return tuple(numerator),tuple(denominator)


def pole_degree(curve,numerator,denominator):
    """Generic-fiber degree after removing finite common zeros of A and B."""
    a,b = numerator
    u,v = denominator
    if not u and not v:
        raise ValueError('a nonzero denominator is required')
    from flint import fmpz_mod_poly_ctx
    ctx = fmpz_mod_poly_ctx(curve.p)
    X = ctx([0,1])
    cubic = X**3+curve.a*X+curve.b
    # Norm(A-t B) has these three coefficients in the independent variable t.
    norms = (a*a-cubic*b*b,-2*(a*u-cubic*b*v),u*u-cubic*v*v)
    common = norms[0].gcd(norms[1]).gcd(norms[2])
    degree = max(q.degree() for q in norms)-common.degree()
    return degree,norms,common


def serialize_pair(pair):
    return [[int(c) for c in poly] for poly in pair]


def certify_weight(field,weight):
    started = time.perf_counter()
    r = field.curve.order
    bound = (r+1)//2
    basis,kernel,nullity,entries = quotient_system(field,weight,bound)
    if nullity<1:
        raise AssertionError('dimension count guarantees a quotient representation')
    numerator,denominator = kernel_quotient(field,basis,kernel)
    if at_lang(field,numerator)!=weight*at_lang(field,denominator) % field.modulus:
        raise AssertionError('the reconstructed quotient represents a different field element')
    degree,norms,common = pole_degree(field.curve,numerator,denominator)
    checks = []
    certified = degree==0
    if degree:
        # Any representative with pole degree <= degree-1 can be written
        # A/B with A,B in L(degree*O), by genus-one Riemann--Roch.
        lower_basis,lower_kernel,lower_nullity,lower_entries = quotient_system(field,weight,degree)
        checks.append(dict(bound=degree,nullity=lower_nullity,matrix_entries=lower_entries))
        if lower_nullity==0:
            certified = True
        elif lower_nullity==1:
            A,B = kernel_quotient(field,lower_basis,lower_kernel)
            unique_degree,_,_ = pole_degree(field.curve,A,B)
            if unique_degree==degree:
                certified = True
    return dict(representative_pole_degree=degree,
                certified_minimum_degree=degree if certified else None,
                status='minimum_certified' if certified else 'upper_bound_only',
                initial_bound=bound,initial_nullity=nullity,initial_matrix_entries=entries,
                minimum_checks=checks,numerator=serialize_pair(numerator),
                denominator=serialize_pair(denominator),
                norm_coefficients=[[int(c) for c in poly] for poly in norms],
                common_norm_factor=[int(c) for c in common],
                seconds=time.perf_counter()-started,
                scope='Minimum among F_p-rational functions on E representing this particular '
                      'field element at the Lang point. This is not a circuit-size lower bound.')


def miller_control(field):
    """A known short rational-function circuit with large divisor degree."""
    curve = field.curve
    arithmetic = Arithmetic(curve)
    X,Y = field.base
    L = field.modulus
    point = curve.generator
    current,value,steps = point,field.ctx(1),0

    def factor(P,Q):
        S = arithmetic.add(P,Q)
        if P is None or Q is None:
            return S,field.ctx(1)
        if S is None:
            return S,X-P[0]
        slope = ((3*P[0]**2+curve.a)*pow(2*P[1],-1,curve.p) if P==Q else
                 (Q[1]-P[1])*pow(Q[0]-P[0],-1,curve.p)) % curve.p
        # The minus sign normalizes the leading Laurent coefficient at O.
        return S,(-(Y-P[1]-slope*(X-P[0]))*(X-S[0]).inverse_mod(L)) % L

    for bit in bin(curve.order)[3:]:
        current,g = factor(current,current)
        value = value*value*g % L
        steps += 1
        if bit=='1':
            current,g = factor(current,point)
            value = value*g % L
            steps += 1
    if current is not None:
        raise AssertionError('Miller control did not end at infinity')
    return value,steps


def audit_curve(curve):
    from flint import nmod_mat
    started = time.perf_counter()
    engine = FrobeniusLabels(curve)
    if not engine.ready:
        raise ValueError('this diagnostic requires a normal abscissa seed')
    result = certify_weight(engine.field,engine.weight)
    control,steps = miller_control(engine.field)
    control_result = certify_weight(engine.field,control)
    columns = [engine.field.ctx(1),control]
    matrix = nmod_mat([[int(v[j]) for v in columns] for j in range(curve.order)],curve.p)
    augmented = nmod_mat([[int(v[j]) for v in columns]+[int(engine.weight[j])]
                          for j in range(curve.order)],curve.p)
    return dict(curve=asdict(curve),weight=[int(c) for c in engine.weight],
                label_weight=result,miller_control=dict(value=[int(c) for c in control],
                    rational_function_pole_degree=curve.order,miller_steps=steps,
                    affine_weight_fit=matrix.rank()==augmented.rank(),
                    minimum_representation=control_result),
                seconds=time.perf_counter()-started,
                cost_scope='Includes the prior dense trace-weight construction and all diagnostic linear algebra.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/trace_weight_degree_audit.json'))
    args = parser.parse_args()
    fixture_path = Path('data/interval_norm_instances.json')
    larger,_ = read_instance(json.loads(fixture_path.read_text())[0])
    records = []
    for curve in SMALL+(Curve(7,0,5,7,(3,2)),larger):
        record = audit_curve(curve)
        records.append(record)
        print(f"p={curve.p}, r={curve.order}: weight minimum "
              f"{record['label_weight']['certified_minimum_degree']}; Miller control minimum "
              f"{record['miller_control']['minimum_representation']['certified_minimum_degree']} "
              f"with {record['miller_control']['miller_steps']} circuit steps",flush=True)
    source = Path('build/sources/galbraith-ch8.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from the inspected chapter')
    report = dict(audit_complete=True,records=records,
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Sections 8.1 and 8.3: degree of a rational map and its pole divisor; '
                                    'Theorem 8.7.2: Riemann--Roch. The finite linear-system minimum '
                                    'certificate is derived here.'),
                  conclusion='Exact linear systems certify the minimum pole degrees of rational '
                             'representatives of the constructed trace weights. Low-degree formulas '
                             'are excluded for those weights. The Miller control explicitly shows '
                             'why high minimum degree does not exclude a short evaluation circuit. '
                             'No new general cheap relation oracle is obtained.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
