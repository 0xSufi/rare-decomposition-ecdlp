#!/usr/bin/env python3
"""Test a specified family of short Miller circuits for an exact trace weight.

This is an exhaustive linear-algebra test of the stated numerator/denominator
spaces, not a search over all arithmetic circuits or a recovery algorithm.
The existing dense trace-weight construction is charged in every fresh audit.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from frobenius_label_audit import FrobeniusLabels,SMALL
from lang_fiber_oracle import new_stats
from relation_oracle import Arithmetic,Curve,read_instance
from trace_weight_degree import at_lang,rr_basis


def normalized_miller(field,index,base=None):
    """Evaluate f_(index,G) at a Lang-fiber point, retaining integer indices."""
    if type(index) is not int or index<1:
        raise ValueError('a positive integer Miller index is required')
    curve,L,ctx = field.curve,field.modulus,field.ctx
    X,Y = field.base if base is None else base
    arithmetic = Arithmetic(curve)
    current,value,steps = curve.generator,ctx(1),0

    def factor(P,Q):
        S = arithmetic.add(P,Q)
        if P is None or Q is None:
            return S,ctx(1)
        if S is None:
            return S,X-P[0]
        slope = ((3*P[0]**2+curve.a)*pow(2*P[1],-1,curve.p) if P==Q else
                 (Q[1]-P[1])*pow(Q[0]-P[0],-1,curve.p)) % curve.p
        return S,(-(Y-P[1]-slope*(X-P[0]))*(X-S[0]).inverse_mod(L)) % L

    for bit in bin(index)[3:]:
        current,g = factor(current,current)
        value = value*value*g % L
        steps += 1
        if bit=='1':
            current,g = factor(current,curve.generator)
            value = value*g % L
            steps += 1
    if current!=arithmetic.mul(index,curve.generator):
        raise AssertionError('Miller endpoint disagrees with the unreduced index')
    if not value:
        raise AssertionError('the Lang point cannot lie in the rational divisor support')
    return value,steps


def circuit_features(field,bound):
    """The exact feature grammar: coordinate monomials times listed seeds."""
    if type(bound) is not int or not 1<=bound<=8:
        raise ValueError('the audited coordinate pole bound must lie in [1,8]')
    curve,L,ctx = field.curve,field.modulus,field.ctx
    r,p = curve.order,curve.p
    seeds = [('one',ctx(1))]
    recipes,steps = [],0
    requests = [('order',r,0),('order_shift_plus',r,1),('order_shift_minus',r,-1),
                ('characteristic',p,0),('half_order',(r-1)//2,0)]
    if r!=p:
        requests.append(('order_gap',abs(r-p),0))
    for name,index,shift in requests:
        base = field.base
        if shift:
            g,y = curve.generator
            point = (g,y if shift==1 else -y % p)
            base = field.translate(base,point,new_stats())
        value,count = normalized_miller(field,index,base)
        seeds.extend([(name,value),(name+'_inverse',value.inverse_mod(L))])
        steps += count
        recipes.append(dict(name=name,index=index,shift=shift,miller_steps=count))
    coordinates = rr_basis(ctx,bound)
    features = []
    for name,value in seeds:
        for i,pair in enumerate(coordinates):
            features.append((name+':'+str(i),value*at_lang(field,pair) % L))
    return features,dict(coordinate_pole_bound=bound,coordinate_monomials=len(coordinates),
                         seed_count=len(seeds),seed_recipes=recipes,
                         evaluated_miller_steps=steps,
                         grammar='F_p-linear span of v*f where v runs through 1,x,y,x^2,xy,... '
                                 'of pole order at most the specified bound and f runs through '
                                 'one and each named Miller seed or its reciprocal. '
                                 'Both numerator and denominator use this same span.')


def rational_fit(field,weight,features):
    """Decide weight in W/W exactly, removing feature dependencies first."""
    from flint import nmod_mat
    r,p,L = field.curve.order,field.curve.p,field.modulus
    weight %= L
    values = [value % L for _,value in features]
    if not values:
        raise ValueError('at least one feature is required')
    matrix = nmod_mat([[int(v[j]) for v in values] for j in range(r)],p)
    reduced,rank = matrix.rref()
    pivots = [next(j for j in range(matrix.ncols()) if reduced[i,j]) for i in range(rank)]
    selected = [values[j] for j in pivots]
    if not selected:
        return dict(status='excluded',span_dimension=0,raw_feature_count=len(values),
                    basis_indices=[],quotient_matrix_rank=0,quotient_nullity=0,witness=None)
    columns = selected+[-weight*v % L for v in selected]
    rows = [[int(v[j]) for v in columns] for j in range(r)]
    quotient = nmod_mat(rows,p)
    kernel,nullity = quotient.nullspace()
    if quotient*kernel!=nmod_mat(r,kernel.ncols(),p):
        raise AssertionError('invalid nullspace returned by the backend')
    witness = None
    if nullity:
        numerator = [int(kernel[i,0]) for i in range(rank)]
        denominator = [int(kernel[i+rank,0]) for i in range(rank)]
        A = sum((c*v for c,v in zip(numerator,selected)),field.ctx(0)) % L
        B = sum((c*v for c,v in zip(denominator,selected)),field.ctx(0)) % L
        if not B or A!=weight*B % L:
            raise AssertionError('the reconstructed rational circuit has a zero denominator or wrong value')
        witness = dict(numerator_coefficients=numerator,denominator_coefficients=denominator,
                       numerator_value=[int(c) for c in A],denominator_value=[int(c) for c in B])
    return dict(status='represented' if nullity else 'excluded',span_dimension=rank,
                raw_feature_count=len(values),basis_indices=pivots,
                quotient_matrix_rows=r,quotient_matrix_columns=2*rank,
                quotient_matrix_entries=2*r*rank,quotient_matrix_rank=2*rank-nullity,
                quotient_matrix_sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),
                quotient_nullity=nullity,witness=witness,
                dimension_forces_representation=2*rank>r,
                scope='Exact decision only for the stated W/W at this Lang point. '
                      'Coefficients are in F_p; redundant features have been removed. '
                      'No claim about other circuits, construction cost, or cheap trace evaluation.')


def audit_curve(curve,max_degree=2113,bounds=(1,2,4,8)):
    started = time.perf_counter()
    engine = FrobeniusLabels(curve,max_degree=max_degree)
    if not engine.ready:
        return dict(curve=asdict(curve),status='unknown',reason='seed_not_normal',
                    setup=engine.metadata(),seconds=time.perf_counter()-started)
    p,r,L = curve.p,curve.order,engine.field.modulus
    difference = (engine.weight.powmod(p,L)-engine.weight) % L
    tau = engine.trace(engine.field.base[0])
    dual,half_weight = None,None
    half = (r-1)//2
    if r!=p:
        dual = (difference+pow(tau,-1,p))*pow(r,-1,p) % L
        shifted = engine.weight
        for _ in range(half):
            shifted = shifted.powmod(p,L)
        half_difference = (shifted-engine.weight) % L
        half_weight = (half_difference+half*pow(tau,-1,p))*pow(r,-1,p) % L
    records = []
    for bound in bounds:
        features,grammar = circuit_features(engine.field,bound)
        result = rational_fit(engine.field,engine.weight,features)
        records.append(dict(grammar=grammar,result=result,
                            trace_dual_result=None if dual is None else rational_fit(engine.field,dual,features),
                            half_interval_result=None if half_weight is None else rational_fit(engine.field,half_weight,features)))
    features = [('one',engine.field.ctx(1)),('miller_order',normalized_miller(engine.field,curve.order)[0])]
    control = rational_fit(engine.field,features[1][1],features)
    if control['status']!='represented' or control['dimension_forces_representation']:
        raise AssertionError('the short-circuit positive control failed')
    if r!=p:
        current = engine.field.base[0]
        for j in range(r):
            if engine.trace(dual*current % L)!=int(j==0):
                raise AssertionError('Frobenius difference is not the predicted trace-dual seed')
            if engine.trace(half_weight*current % L)!=int(j<half):
                raise AssertionError('the normalized Frobenius difference is not an interval bit')
            current = current.powmod(p,L)
    else:
        if difference!=engine.field.ctx(-pow(tau,-1,p)):
            raise AssertionError('the anomalous additive difference has the wrong constant')
    return dict(curve=asdict(curve),status='audited',setup=engine.metadata(),
                weight=[int(c) for c in engine.weight],families=records,positive_control=control,
                frobenius_difference=[int(c) for c in difference],
                trace_dual_seed=None if dual is None else [int(c) for c in dual],
                half_interval_weight=None if half_weight is None else [int(c) for c in half_weight],
                half_interval_length=half,half_interval_applicable=r!=p,
                interval_weight_frobenius_steps=half if r!=p else 0,
                seed_trace=tau,dual_pairing_checks=r if dual is not None else 0,
                half_interval_checks=r if half_weight is not None else 0,
                seconds=time.perf_counter()-started,
                cost_scope='Fresh dense trace-weight construction, explicit extension arithmetic, '
                           'feature evaluation, all exact linear systems, and dual-pairing checks. '
                           'A represented weight alone is not a below-square-root recovery method.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/trace_weight_circuit_audit.json'))
    args = parser.parse_args()
    fixtures = Path('data/interval_norm_instances.json')
    instances = json.loads(fixtures.read_text())
    curves = SMALL+(Curve(7,0,5,7,(3,2)),)+tuple(read_instance(instances[i])[0] for i in (0,2))
    records = []
    for curve in curves:
        record = audit_curve(curve)
        records.append(record)
        summary = [(x['grammar']['coordinate_pole_bound'],x['result']['span_dimension'],
                    x['result']['status'],None if x['half_interval_result'] is None else x['half_interval_result']['status'])
                   for x in record.get('families',[])]
        print(f'p={curve.p}, r={curve.order}: {summary}, {record["seconds"]:.3f}s',flush=True)
    report = dict(audit_complete=True,records=records,
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                  conclusion='The specified rational spans test high-degree short Miller circuits '
                             'directly for the scalar-label, identity-indicator, and half-interval '
                             'trace weights. Exact rank exclusions apply only to these spaces. '
                             'In particular, the identity-indicator trace is cheaply known even '
                             'when its weight is excluded, so the exclusions do not bound the '
                             'cost of evaluating a fused trace. Small '
                             'representations may be forced by dimension and are not cheap recovery '
                             'algorithms. The general relation-oracle goal remains unresolved.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
