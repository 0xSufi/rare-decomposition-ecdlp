#!/usr/bin/env python3
"""Compare original S3, quadratic point addition, and overlapping short windows.

These are bounded encoding experiments. No profile has a proved cheap search
bound. Polynomials are normalized before serialization; every returned model
and informative relation is checked independently of the native solver.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import resource
import statistics
import subprocess
import tempfile
import time

from benchmark_signed_powers import write_csv
from elimination_oracle import (find_msolve,format_polynomial,parse_parametrization,
                                rational_models,s3_terms,solver_statistics)
from relation_oracle import Arithmetic,CURVES,Curve,bsgs,verify_certificate
from s3_common import validate_curve_domain
from signed_power_oracle import build_tree,lift_tree,signed_certificate
from split_elimination_oracle import roots_polynomial
from toy_experiment import mul


PROFILES = ('s3-chain','quadratic-chain','overlap-3')


def polynomial_terms(products,names,p):
    """Collect repeated monomials, constants, and zero coefficients exactly."""
    terms = {}
    for coefficient,factors in products:
        powers = [0]*len(names)
        for factor in factors:
            if isinstance(factor,str):
                powers[names.index(factor)] += 1
            else:
                coefficient *= factor
        key = tuple(powers)
        terms[key] = (terms.get(key,0)+coefficient) % p
    return {powers:coefficient for powers,coefficient in terms.items() if coefficient}


def build_formula(curve,target,profile,arithmetic=None,direction='descending'):
    if profile not in PROFILES or direction not in ('ascending','descending') or target is None:
        raise ValueError('a supported profile, direction, and finite target are required')
    arithmetic = arithmetic or Arithmetic(curve)
    points = [curve.generator]
    with arithmetic.phase('power_setup'):
        for _ in range((curve.order-1).bit_length()-1):
            points.append(arithmetic.add(points[-1],points[-1]))
    m,p = len(points),curve.p
    windows,tree,indices = [],None,None
    if profile == 'quadratic-chain':
        indices = list(range(m))
        if direction == 'descending':
            indices.reverse()
        ordered = [points[i] for i in indices]
        with arithmetic.phase('exception_check'):
            doubled = arithmetic.add(ordered[-1],ordered[-1])
        if target[0] == doubled[0]:
            raise ValueError('root doubling target is outside the quadratic diagnostic profile')
        signs,slopes = [f's{i}' for i in range(1,m)],[f'l{i}' for i in range(1,m)]
        coords = [name for i in range(1,m-1) for name in (f'x{i}',f'y{i}')]
        names = signs+slopes+coords+['inv']
        polynomials = []
        for i,(xi,yi) in enumerate(ordered[1:],1):
            s,l = f's{i}',f'l{i}'
            X,Y = ordered[0] if i==1 else (f'x{i-1}',f'y{i-1}')
            Z = target[0] if i==m-1 else f'x{i}'
            products = [[(1,(s,s)),(-1,())],
                        [(1,(l,X)),(-xi,(l,)),(-1,(Y,)),(yi,(s,))],
                        [(1,(Z,)),(-1,(l,l)),(1,(X,)),(xi,())]]
            if i<m-1:
                products.append([(1,(f'y{i}',)),(-1,(l,X)),(1,(l,Z)),(1,(Y,))])
            polynomials.extend(polynomial_terms(terms,names,p) for terms in products)
        polynomials.append(polynomial_terms([(1,('inv',f'x{m-2}')),
                                             (-ordered[-1][0],('inv',)),(-1,())],names,p))
        model_bound = 2
    else:
        tree,names,equations = build_tree(points,target,'chain')
        if profile == 'overlap-3':
            width = 3
            if m<=width:
                raise ValueError('overlapping three-bit windows must be proper blocks')
            def prefix(j):
                return points[0][0] if j==1 else target[0] if j==m else f't{j-2}'
            with arithmetic.phase('window_setup'):
                for start in range(1,m-width+1):
                    value = f'w{start}'
                    names.append(value)
                    point,step,roots = points[start],points[start+1],[]
                    for i in range(1 << (width-1)):
                        roots.append(point[0])
                        if i+1 < 1 << (width-1):
                            point = arithmetic.add(point,step)
                    args = (prefix(start),value,prefix(start+width))
                    windows.append(dict(start=start,value=value,roots=roots,args=args))
                    equations.append(args)
        names.reverse()
        polynomials = [s3_terms(curve,args,names) for args in equations]
        for window in windows:
            terms = {}
            for exponent,coefficient in enumerate(roots_polynomial(window['roots'],p)):
                powers = [0]*len(names)
                powers[names.index(window['value'])] = exponent
                terms[tuple(powers)] = int(coefficient)
            polynomials.append(terms)
        model_bound = 4 if windows else 2
    source = ','.join(names)+'\n'+str(p)+'\n'+',\n'.join(
        format_polynomial(terms,p,names) for terms in polynomials)+'\n'
    return dict(profile=profile,names=names,polynomials=polynomials,source=source,
                points=points,tree=tree,indices=indices,windows=windows,model_bound=model_bound,
                metadata=dict(profile=profile,field_variables=len(names),equations=len(polynomials),
                              max_input_degree=max(sum(power) for poly in polynomials for power,c in poly.items() if c),
                              window_records=sum(len(w['roots']) for w in windows),
                              formula_sha256=hashlib.sha256(source.encode()).hexdigest(),
                              formula_bytes=len(source.encode())))


def check_model(curve,target,encoding,model,arithmetic=None):
    arithmetic = arithmetic or Arithmetic(curve)
    names,points = encoding['names'],encoding['points']
    if any(name not in model or not 0<=model[name]<curve.p for name in names):
        raise AssertionError('missing or noncanonical model coordinate')
    for poly in encoding['polynomials']:
        total = 0
        for powers,coefficient in poly.items():
            value = coefficient
            for name,exponent in zip(names,powers):
                if exponent:
                    value = value*pow(model[name],exponent,curve.p) % curve.p
            total += value
        if total % curve.p:
            raise AssertionError('model violates an original normalized polynomial')
    if encoding['profile'] != 'quadratic-chain':
        signs,scalar = lift_tree(arithmetic,encoding['tree'],points,target,model)
        return signs,scalar
    indices = encoding['indices']
    signs = [0]*len(points)
    signs[indices[0]] = 1
    previous = points[indices[0]]
    for i,index in enumerate(indices[1:],1):
        sign = model[f's{i}']
        if sign not in (1,curve.p-1):
            raise AssertionError('invalid sign variable')
        sign = 1 if sign==1 else -1
        signs[index] = sign
        operand = points[index] if sign==1 else arithmetic.neg(points[index])
        denominator = (previous[0]-operand[0]) % curve.p
        if not denominator:
            raise AssertionError('quadratic model has a forbidden zero denominator')
        slope = (previous[1]-operand[1])*pow(denominator,-1,curve.p) % curve.p
        if model[f'l{i}'] != slope:
            raise AssertionError('quadratic model has an incorrect slope')
        previous = arithmetic.add(previous,operand)
        if previous is None:
            raise AssertionError('quadratic chain reached the identity')
        if i<len(points)-1:
            if previous != (model[f'x{i}'],model[f'y{i}']):
                raise AssertionError('quadratic intermediate disagrees with the group law')
        elif model['inv'] != pow(denominator,-1,curve.p):
            raise AssertionError('incorrect root denominator inverse')
    if previous == arithmetic.neg(target):
        signs = [-sign for sign in signs]
    elif previous != target:
        raise AssertionError('quadratic chain does not match the full target')
    scalar = sum(sign*(1 << i) for i,sign in enumerate(signs)) % curve.order
    if arithmetic.mul(scalar,curve.generator) != target:
        raise AssertionError('quadratic signs do not recover the scalar')
    return signs,scalar


def run_profile(curve,target,profile,timeout_ms=2000,memory_mb=2048,binary=None,direction='descending'):
    start = time.perf_counter()
    if not 3<curve.p<2**31 or timeout_ms<1 or memory_mb<128:
        raise ValueError('unsupported field or native resource budget')
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('input_validation'):
        validate_curve_domain(curve,arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid public target')
    encoding = build_formula(curve,target,profile,arithmetic,direction)
    executable = find_msolve(binary)
    report = dict(encoding['metadata'],status='incomplete',reason='',certificate=None,
                  information_rank_gain=0,models=[],statistics={},query_ms_budget=timeout_ms,
                  address_space_mb=memory_mb,direction=direction)
    def finish():
        report.update(seconds=time.perf_counter()-start,counts=dict(arithmetic.counts),
                      group_additions=arithmetic.total_group_additions())
        return report
    def limit_memory():
        resource.setrlimit(resource.RLIMIT_AS,(memory_mb*1024**2,memory_mb*1024**2))
    with tempfile.TemporaryDirectory(prefix='ecdlp-encoding-') as directory:
        path = Path(directory)
        (path/'input.ms').write_text(encoding['source'])
        report['setup_seconds'] = time.perf_counter()-start
        query_start = time.perf_counter()
        try:
            process = subprocess.run([executable,'-f',str(path/'input.ms'),'-o',str(path/'output.ms'),
                                      '-P','2','-l','2','-t','1','-v','2','--random-seed','73'],
                                     capture_output=True,text=True,timeout=timeout_ms/1000,
                                     preexec_fn=limit_memory)
        except subprocess.TimeoutExpired as error:
            stderr = error.stderr or ''
            if isinstance(stderr,bytes):
                stderr = stderr.decode(errors='replace')
            report.update(reason='wall_timeout',statistics=solver_statistics(stderr),
                          query_seconds=time.perf_counter()-query_start)
            return finish()
        report.update(query_seconds=time.perf_counter()-query_start,statistics=solver_statistics(process.stderr))
        if process.returncode or not (path/'output.ms').is_file():
            report.update(reason='backend_failure',backend_exit_code=process.returncode,
                          backend_diagnostic=process.stderr[-1500:])
            return finish()
        parameter = parse_parametrization((path/'output.ms').read_text(),curve.p,encoding['names'])
    if parameter is None or not 1<=parameter['degree']<=encoding['model_bound']:
        raise AssertionError('native result violates the encoding model bound')
    models = rational_models(parameter,curve.p)
    if len(models)!=parameter['degree']:
        raise AssertionError('native result is not reduced and rational')
    candidates = []
    with arithmetic.phase('model_verification'):
        for model in models:
            candidates.append(check_model(curve,target,encoding,model,arithmetic))
    if len({scalar for signs,scalar in candidates}) != 1:
        raise AssertionError('native models disagree on the scalar')
    certificate = signed_certificate(curve,encoding['points'],candidates[0][0])
    with arithmetic.phase('certificate_verification'):
        verify_certificate(curve,target,certificate,arithmetic)
    report.update(status='recovered',certificate=certificate,information_rank_gain=1,
                  models=models,model_degree=parameter['degree'])
    return finish()


def write_table(rows,path):
    lines = [r'\begin{tabular}{rllll}',r'\toprule',
             r'$r$ & Original S3 & Quadratic & Overlap 3 & BSGS \\',r'\midrule']
    for order in sorted({r['order'] for r in rows}):
        cells = []
        for profile in (*PROFILES,'bsgs'):
            selected = [r for r in rows if r['order']==order and r['profile']==profile]
            solved = [r for r in selected if r['status']=='recovered']
            cells.append(f"{statistics.median(r['seconds'] for r in solved):.3g}" if len(solved)==len(selected)
                         else f'{len(solved)}/{len(selected)} solved')
        lines.append(f'{order:,} & '+' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-ms',type=int,default=2000)
    parser.add_argument('--memory-mb',type=int,default=2048)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--msolve')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    rows,records = [],[]
    manifest = dict(complete=False,query_ms=args.query_ms,memory_mb=args.memory_mb,seed=20261206,
                    records=records,solver_provenance='data/elimination_solver.json',
                    profiles='S3 chain in reversed variable order; quadratic descending chain '
                             'with signs first; S3 chain with overlapping width-three windows '
                             'including one ending at the root, in reversed variable order.',
                    target_selection='7 and a seeded random scalar, excluding equal abscissae '
                                     'and the quadratic diagnostic exceptions Q=+/-2G.',
                    timing='Full independent solve, including validation, setup, native query, '
                           'model checking and certificate verification. Target generation and '
                           'repeated benchmark verification excluded. Each native process has '
                           'external time and address-space limits. Unknown is not exclusion.')
    def save():
        (out/'algebraic_encoding_audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
        write_csv(rows,out/'algebraic_encoding_audit.csv')
    for curve in (Curve(13,0,2,19,(1,4)),)+CURVES:
        rng = random.Random(20261206+1000*curve.order)
        other = rng.randrange(1,curve.order)
        while other in (2,curve.order-2,7,curve.order-7):
            other = rng.randrange(1,curve.order)
        for trial,scalar in enumerate((7,other)):
            target = mul(scalar,curve.generator,curve.p,curve.a)
            start = time.perf_counter()
            baseline = bsgs(curve,target)
            elapsed = time.perf_counter()-start
            if baseline['scalar'] != scalar:
                raise AssertionError('baseline recovered an incorrect scalar')
            row = dict(order=curve.order,trial=trial,profile='bsgs',status='recovered',seconds=elapsed)
            rows.append(row)
            records.append(dict(curve=asdict(curve),target=target,measurement=row,result=baseline))
            for profile in PROFILES:
                result = run_profile(curve,target,profile,args.query_ms,args.memory_mb,args.msolve)
                if result['status']=='recovered':
                    if result['certificate']['scalar']!=scalar:
                        raise AssertionError('encoding recovered an incorrect scalar')
                    verify_certificate(curve,target,result['certificate'])
                row = dict(order=curve.order,trial=trial,profile=profile,
                           **{key:result.get(key) for key in ('status','reason','seconds','setup_seconds',
                              'query_seconds','field_variables','equations','max_input_degree',
                              'window_records','model_degree')},**result['statistics'])
                rows.append(row)
                records.append(dict(curve=asdict(curve),target=target,measurement=row,result=result))
                save()
            print(f'r={curve.order}, trial={trial}: all encodings measured',flush=True)
    manifest['complete'] = True
    save()
    write_table(rows,out/'algebraic_encoding_audit_table.tex')


if __name__ == '__main__':
    main()
