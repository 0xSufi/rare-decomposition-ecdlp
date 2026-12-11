#!/usr/bin/env python3
"""Recover a signed-power relation using only proper-prefix membership decisions.

Decision mode emits leading monomials, never a coordinate model. Witness and
hybrid controls also request coordinate models. All native work is charged;
no inexpensive decision bound is assumed. Success requires an independently
verified full-point relation and certificate.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import time

from elimination_oracle import (find_msolve,format_polynomial,parse_parametrization,
                                rational_models,s3_terms,solver_statistics)
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain
from signed_power_oracle import build_tree,lift_tree,signed_certificate


def parse_leading_decision(source,p,names):
    """Accept only the zero- or one-model leading ideals proved for this input."""
    field = re.search(r'^#field characteristic:\s*(\d+)\s*$',source,re.M)
    variables = re.search(r'^#variable order:\s*([^\n]+)$',source,re.M)
    length = re.search(r'^#length of basis:\s*(\d+) elements?',source,re.M)
    body = '\n'.join(line for line in source.splitlines() if not line.startswith('#')).strip()
    if (not source.startswith('#Leading ideal data') or field is None or int(field[1])!=p
            or variables is None or [s.strip() for s in variables[1].split(',')]!=names
            or length is None or not body.startswith('[') or not body.endswith(']:')):
        raise ValueError('invalid native leading-ideal metadata')
    monomials = [s.strip() for s in body[1:-2].split(',')]
    if len(monomials)!=int(length[1]):
        raise ValueError('invalid leading-ideal length')
    if monomials==['1']:
        return False
    if len(monomials)!=len(names) or set(monomials)!={name+'^1' for name in names}:
        raise ValueError('native leading ideal violates the zero-or-one-model bound')
    return True


def decide_prefix(arithmetic,points,target,timeout_seconds=2,memory_mb=2048,binary=None,mode='decision'):
    """Decide membership in the sign-closed sum of a proper low-bit prefix.

    The caller supplies the public powers it has already charged. Standalone
    callers must validate the curve and this prefix, as solve_decision_powers does.
    Native yes/no answers are not independently certified exclusions. The outer
    solver independently verifies its recovered relation before accepting it.
    """
    curve = arithmetic.curve
    if not 1<=len(points)<(curve.order-1).bit_length():
        raise ValueError('membership requires a nonempty proper prefix')
    if mode not in ('decision','witness'):
        raise ValueError('unsupported prefix mode')
    if memory_mb<128:
        raise ValueError('native address-space budget must be at least 128 MiB')
    start = time.perf_counter()
    result = dict(status='unknown',reason='',prefix_bits=len(points),target=target,
                  field_variables=0,equations=0,statistics={},mode=mode)
    def finish(status,reason):
        result.update(status=status,reason=reason,seconds=time.perf_counter()-start)
        return result
    if target is None:
        return finish('absent','proper_prefix_nonzero')
    if len(points)<=2:
        with arithmetic.phase('constant_membership'):
            if len(points)==1:
                present = target[0]==points[0][0]
            else:
                candidates = (arithmetic.add(points[0],points[1]),
                              arithmetic.add(points[0],arithmetic.neg(points[1])))
                present = any(candidate[0]==target[0] for candidate in candidates)
            if present and mode=='witness':
                if len(points)==1:
                    signs = [1 if target==points[0] else -1]
                else:
                    signs = [1,1] if candidates[0][0]==target[0] else [1,-1]
                    candidate = candidates[0] if signs[1]==1 else candidates[1]
                    if candidate!=target:
                        signs = [-sign for sign in signs]
                result['signs'] = signs
        return finish('present' if present else 'absent','constant_membership')
    tree,names,equations = build_tree(points,target,'chain')
    names.reverse()
    source = ','.join(names)+'\n'+str(curve.p)+'\n'+',\n'.join(
        format_polynomial(s3_terms(curve,args,names),curve.p,names) for args in equations)+'\n'
    result.update(field_variables=len(names),equations=len(equations),
                  formula_bytes=len(source.encode()),formula_sha256=hashlib.sha256(source.encode()).hexdigest())
    executable = find_msolve(binary)
    def limit_memory():
        resource.setrlimit(resource.RLIMIT_AS,(memory_mb*1024**2,memory_mb*1024**2))
    with tempfile.TemporaryDirectory(prefix='ecdlp-prefix-decision-') as directory:
        path = Path(directory)
        (path/'input.ms').write_text(source)
        remaining = timeout_seconds-(time.perf_counter()-start)
        if remaining<=0:
            return finish('unknown','search_budget')
        try:
            output_mode = ['-g','1'] if mode=='decision' else ['-P','2']
            process = subprocess.run([executable,'-f',str(path/'input.ms'),'-o',str(path/'output.ms'),
                                      *output_mode,'-l','2','-t','1','-v','2','--random-seed','73'],
                                     capture_output=True,text=True,timeout=remaining,preexec_fn=limit_memory)
        except subprocess.TimeoutExpired as error:
            stderr = error.stderr or ''
            if isinstance(stderr,bytes):
                stderr = stderr.decode(errors='replace')
            result['statistics'] = solver_statistics(stderr)
            return finish('unknown','wall_timeout')
        result['statistics'] = solver_statistics(process.stderr)
        if process.returncode or not (path/'output.ms').is_file():
            result.update(backend_exit_code=process.returncode,backend_diagnostic=process.stderr[-1500:])
            return finish('unknown','backend_failure')
        output = (path/'output.ms').read_text()
    result['output_bytes'] = len(output.encode())
    if mode=='decision':
        present = parse_leading_decision(output,curve.p,names)
        result['leading_ideal'] = output
    else:
        parameter = parse_parametrization(output,curve.p,names)
        present = parameter is not None
        if present:
            if parameter['degree']!=1:
                raise AssertionError('prefix parametrization violates the one-model bound')
            models = rational_models(parameter,curve.p)
            if len(models)!=1:
                raise AssertionError('prefix model is not rational')
            signs,_ = lift_tree(arithmetic,tree,points,target,models[0])
            result.update(model=models[0],signs=signs)
    return finish('present' if present else 'absent','native_'+mode)


def solve_decision_powers(curve,target,search_ms=2000,memory_mb=2048,binary=None,mode='decision'):
    start = time.perf_counter()
    if (not 3<curve.p<2**31 or curve.order<5 or search_ms<1 or memory_mb<128
            or mode not in ('decision','witness','hybrid')):
        raise ValueError('unsupported curve or native resource budget')
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('input_validation'):
        validate_curve_domain(curve,arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid public target')
    report = dict(status='incomplete',reason='',certificate=None,information_rank_gain=0,
                  search_ms_budget=search_ms,address_space_mb=memory_mb,queries=[],choices=[],
                  signs=[],native_queries=0,mode=mode)
    def finish():
        report.update(seconds=time.perf_counter()-start,counts=dict(arithmetic.counts),
                      group_additions=arithmetic.total_group_additions())
        return report
    if target is None:
        certificate = dict(columns=[],U=0,V=1,scalar=0,terms=[dict(weight=1,u=0,v=1,row=[])])
        verify_certificate(curve,target,certificate,arithmetic)
        report.update(status='recovered',certificate=certificate,information_rank_gain=1)
        return finish()
    points = [curve.generator]
    with arithmetic.phase('power_setup'):
        for _ in range((curve.order-1).bit_length()-1):
            points.append(arithmetic.add(points[-1],points[-1]))
    report.update(points=points,setup_seconds=time.perf_counter()-start)
    deadline = time.perf_counter()+search_ms/1000
    residual,signs,has_prefix_witness = target,[0]*len(points),False
    for index in range(len(points)-1,0,-1):
        selected = None
        for sign in (1,-1):
            if time.perf_counter()>=deadline:
                report['reason'] = 'search_budget'
                return finish()
            with arithmetic.phase('target_shift'):
                shifted = arithmetic.add(residual,arithmetic.neg(points[index]) if sign==1 else points[index])
            answer = decide_prefix(arithmetic,points[:index],shifted,
                                   deadline-time.perf_counter(),memory_mb,binary,
                                   'decision' if mode=='decision' else 'witness')
            query = dict(answer,chosen_bit=index,proposed_sign=sign)
            report['queries'].append(query)
            report['native_queries'] += int(answer['field_variables']>0 and answer['reason']!='search_budget')
            if answer['status']=='present':
                selected = (sign,shifted,'positive_decision')
                break
            if answer['status']=='absent' and sign==1 and mode!='witness':
                # Parent membership is an invariant. A native first-branch
                # exclusion selects the other branch without another query.
                with arithmetic.phase('target_shift'):
                    selected = (-1,arithmetic.add(residual,points[index]),'complement_of_exclusion')
                break
        if selected is None:
            if all(query['status']=='absent' for query in report['queries'][-2:]):
                raise AssertionError('native decisions contradict parent membership')
            report['reason'] = 'unresolved_membership'
            return finish()
        signs[index],residual,reason = selected
        report['choices'].append(dict(bit=index,sign=signs[index],residual=residual,reason=reason))
        if mode!='decision' and answer['status']=='present':
            signs[:index] = answer['signs']
            has_prefix_witness = True
            break
    if not has_prefix_witness:
        if residual==points[0]:
            signs[0] = 1
        elif residual==arithmetic.neg(points[0]):
            signs[0] = -1
        else:
            raise AssertionError('native membership decisions contradict the final point')
    with arithmetic.phase('path_verification'):
        prefixes,total = [],None
        for sign,point in zip(signs,points):
            total = arithmetic.add(total,point if sign==1 else arithmetic.neg(point))
            prefixes.append(total)
        if total!=target or any(prefixes[c['bit']-1]!=c['residual'] for c in report['choices']):
            raise AssertionError('native decisions yielded an invalid full signed sum')
        for query in report['queries']:
            if query['status']=='present' and query['target']!=prefixes[query['prefix_bits']-1]:
                raise AssertionError('positive native decision lacks the final prefix witness')
    certificate = signed_certificate(curve,points,signs)
    verify_certificate(curve,target,certificate,arithmetic)
    report.update(status='recovered',certificate=certificate,information_rank_gain=1,signs=signs)
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--search-ms',type=int,default=2000)
    parser.add_argument('--memory-mb',type=int,default=2048)
    parser.add_argument('--msolve')
    parser.add_argument('--mode',choices=('decision','witness','hybrid'),default='decision')
    args = parser.parse_args()
    curve,target = read_instance(json.loads(args.instance.read_text()))
    report = solve_decision_powers(curve,target,args.search_ms,args.memory_mb,args.msolve,args.mode)
    report.update(curve=asdict(curve),target=target)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['status']}; {len(report['queries'])} membership queries; {report['seconds']:.6f}s")
    if report['status']!='recovered':
        raise SystemExit(2)


if __name__=='__main__':
    main()
