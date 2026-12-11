#!/usr/bin/env python3
"""Global alternating sections, regularized parity, and specified circuit fits."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from alternating_section_oracle import AlternatingSectionOracle,solve
from compact_dual_residue import LangDivisionValues,residue_circuit
from frobenius_label_audit import SMALL
from lang_fiber_oracle import LangFiber,new_stats
from relation_oracle import Arithmetic,Curve,read_instance
from residue_contraction_audit import evaluate_ratio,ratio_recipe
from toy_experiment import mul
from trace_weight_circuit_audit import rational_fit
from trace_weight_degree import at_lang,pole_degree,rr_basis


def division_features(field,bound):
    """Exactly the stated seven nearby indices and three half-order products."""
    curve,L,ctx = field.curve,field.modulus,field.ctx
    r,h = curve.order,(curve.order-1)//2
    _,rho,_ = residue_circuit(field)
    values = LangDivisionValues(field)
    seeds = [('one',ctx(1)),('rho',rho)]
    indices = sorted(set((h-1,h,h+1,h+2,r-1,r,r+1)))
    for index in indices:
        if index<1:
            continue
        value = values.value(index)
        if not value:
            raise AssertionError('the requested known-index value must be nonzero')
        seeds.extend([(f'psi_{index}',value),(f'psi_{index}_inverse',value.inverse_mod(L))])
    for name,value in (
        ('half_ratio',values.value(h+1)*values.value(h).inverse_mod(L) % L),
        ('half_product',values.value(h+1)*values.value(h) % L),
        ('half_over_r',values.value(h+1)*values.value(h)*values.value(r).inverse_mod(L) % L)):
        seeds.extend([(name,value),(name+'_inverse',value.inverse_mod(L))])
    features = [(name+':'+str(i),value*at_lang(field,pair) % L)
                for name,value in seeds for i,pair in enumerate(rr_basis(ctx,bound))]
    return features,dict(indices=indices,seed_count=len(seeds),coordinate_pole_bound=bound,
        recurrence_nodes=values.steps,
        seeds=[dict(name=name,value=[int(c) for c in value]) for name,value in seeds],
        scope='Numerator and denominator lie in the F_p span of the named seeds '
              'times the coordinate basis of L(d O). Exact exclusion only for this family.')


def evaluate_section(engine,field,point=None):
    X,Y = field.base if point is None else point
    A,C = engine.numerator
    D = engine.denominator
    L = field.modulus
    def evaluate(P):
        if X==field.base[0]:
            return P % L
        value = field.ctx(0)
        for coefficient in reversed(list(P)):
            value = (value*X+int(coefficient)) % L
        return value
    # Modular Horner evaluation avoids constructing a degree-r^2 composition.
    return (evaluate(A)+Y*evaluate(C))*evaluate(D).inverse_mod(L) % L


def census(curve,recover_all=True,fit=False):
    started = time.perf_counter()
    engine = AlternatingSectionOracle(curve)
    r,p = curve.order,curve.p
    degree = pole_degree(curve,engine.numerator,(engine.denominator,engine.ctx(0)))[0]
    if degree!=r:
        raise AssertionError('the alternating section must have pole degree r')
    rows = []
    for k in range(r):
        point = mul(k,curve.generator,p,curve.a)
        record = engine.parity_record(point)
        if record['bit']!=k % 2:
            raise AssertionError('incorrect regularized parity')
        row = dict(reference_scalar=k,target=point,parity=record)
        if recover_all:
            result = engine.query(point)
            if result['status']!='recovered' or result['certificate']['scalar']!=k:
                raise AssertionError('incorrect conditional halving recovery')
            row['recovery'] = result
        rows.append(row)
    field = LangFiber(curve,max_field_degree=2113)
    _,rho,_ = residue_circuit(field)
    section = evaluate_section(engine,field)
    weight = rho*section % field.modulus
    if (weight+weight.powmod(p,field.modulus)) % field.modulus!=rho:
        raise AssertionError('the alternating primitive equation failed')
    recipe = ratio_recipe(curve,curve.generator)
    shifted = field.translate(field.base,curve.generator,new_stats())
    if (evaluate_ratio(field,recipe)*evaluate_section(engine,field,shifted)+section) % field.modulus!=1:
        raise AssertionError('the global plus equation failed on the Lang fiber')
    fits = []
    if fit:
        for bound in (1,2,4,8):
            features,grammar = division_features(field,bound)
            fits.append(dict(grammar=grammar,result=rational_fit(field,weight,features)))
    return dict(curve=asdict(curve),metadata=engine.metadata(),pole_degree=degree,
                section_at_infinity=pow(2,-1,p),
                numerator=[[int(c) for c in P] for P in engine.numerator],
                denominator=[int(c) for c in engine.denominator],
                modulus=[int(c) for c in field.modulus],
                residue=[int(c) for c in rho],alternating_weight=[int(c) for c in weight],
                primitive_equation_checked=True,global_plus_equation_checked=True,
                rows=rows,parity_checks=len(rows),recovery_checks=len(rows) if recover_all else 0,
                second_order_queries=sum(row['parity']['jet_order']==2 for row in rows),
                fits=fits,seconds=time.perf_counter()-started,
                scope='Enumeration is charged. Lang fields and circuit-fit linear algebra '
                      'are separate diagnostics; the public regularized parity path constructs '
                      'no extension. Recoveries reuse setup only in this census.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/alternating_section_audit.json'))
    args = parser.parse_args()
    fixtures = Path('data/interval_norm_instances.json')
    instances = json.loads(fixtures.read_text())
    cases = SMALL+(Curve(19,2,10,17,(3,9)),)
    censuses = [census(curve) for curve in cases]
    for index in (0,2):
        curve,_ = read_instance(instances[index])
        result = census(curve,recover_all=False,fit=True)
        censuses.append(result)
        print(f'r={curve.order}: {result["parity_checks"]} parity checks, '
              f'{[(v["result"]["status"],v["result"]["quotient_matrix_rank"]) for v in result["fits"]]}',
              flush=True)
    public,last = [],None
    for instance in instances:
        curve,target = read_instance(instance)
        result = solve(curve,target)
        public.append(dict(instance=instance,result=result))
        if result['status']=='recovered':
            last = dict(result,curve=instance['curve'],target=target)
        print(f'r={curve.order}: {result["status"]}, {result["seconds"]:.4f}s',flush=True)
    script_names = ('alternating_section_oracle.py','audit_alternating_section.py',
                    'residue_contraction_audit.py','compact_dual_residue.py',
                    'trace_weight_circuit_audit.py')
    report = dict(audit_complete=True,censuses=censuses,public_trials=public,
        fixture_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
        script_sha256={name:hashlib.sha256((Path('scripts')/name).read_bytes()).hexdigest()
                       for name in script_names},
        conclusion='A unique global rational plus-equation solution gives canonical parity '
                   'by regularization at a public point, including all double-zero cases. '
                   'Its explicit construction enumerates r labelled points and all dense '
                   'query work is charged. The tested division-polynomial circuits are '
                   'excluded on the larger fields. A cheap global evaluator is still missing.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if last is not None:
        (args.output.parent/'alternating_section_certificate.json').write_text(json.dumps(last,indent=2)+'\n')


if __name__=='__main__':
    main()
