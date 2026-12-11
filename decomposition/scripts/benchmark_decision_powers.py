#!/usr/bin/env python3
"""Compare decision self-reduction, the same prefix with a witness, and whole S3."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

from audit_algebraic_encodings import run_profile
from benchmark_signed_powers import write_csv
from decision_power_oracle import solve_decision_powers
from relation_oracle import Curve,bsgs,verify_certificate
from toy_experiment import mul


def verify_query_labels(curve,target_scalar,result):
    """Benchmark-only check: exact scalar membership; never supplied to search."""
    for query in result['queries']:
        bits = query['chosen_bit']
        fixed = sum(c['sign']*(1 << c['bit']) for c in result['choices'] if c['bit']>bits)
        scalar = (target_scalar-fixed-query['proposed_sign']*(1 << bits)) % curve.order
        point = mul(scalar,curve.generator,curve.p,curve.a)
        observed = None if query['target'] is None else tuple(query['target'])
        if observed!=point:
            raise AssertionError('query transcript has the wrong public residual')
        digit = (scalar+(1 << bits)-1)*pow(2,-1,curve.order) % curve.order
        expected = 'present' if digit<(1 << bits) else 'absent'
        if query['status'] not in (expected,'unknown'):
            raise AssertionError('native decision contradicts independent scalar membership')


def write_table(rows,path):
    lines = [r'\begin{tabular}{rlllll}',r'\toprule',
             r'$r$ & Whole S3 & Decisions & Prefix witness & Hybrid & BSGS \\',r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        cells = []
        for method in ('whole','decision','witness','hybrid','bsgs'):
            selected = [r for r in rows if r['order']==order and r['method']==method]
            solved = [r for r in selected if r['status']=='recovered']
            cells.append(f"{statistics.median(r['seconds'] for r in solved):.3g}" if len(solved)==len(selected)
                         else f'{len(solved)}/{len(selected)} solved')
        lines.append(f'{order:,} & '+' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances',type=Path,default=Path('data/decision_power_instances.json'))
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--search-ms',type=int,default=2000)
    parser.add_argument('--memory-mb',type=int,default=2048)
    parser.add_argument('--msolve')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    records,rows,example = [],[],None
    manifest = dict(complete=False,records=records,search_ms=args.search_ms,memory_mb=args.memory_mb,
                    instances_sha256=hashlib.sha256(args.instances.read_bytes()).hexdigest(),
                    solver_provenance='data/elimination_solver.json',
                    timing='Full independent solve including validation, setup, native searches, '
                           'model or decision processing, and certificate verification. Prefix modes '
                           'share a search-phase deadline; whole S3 has one native query limit. '
                           'Setup and final verification are outside those limits but timed. '
                           'Target construction and benchmark-only reference checks excluded.',
                    verification='Every decisive prefix answer is checked against exact scalar '
                                 'membership using the independent BSGS result, after the solve. '
                                 'No scalar or reference table enters either algebraic search.')
    def save():
        (out/'decision_power_benchmark.json').write_text(json.dumps(manifest,indent=2)+'\n')
        write_csv(rows,out/'decision_power_benchmark.csv')
    for instance in json.loads(args.instances.read_text()):
        values = dict(instance['curve']);values['generator'] = tuple(values['generator'])
        curve = Curve(**values)
        target = tuple(instance['target'])
        trial = instance['trial']
        start = time.perf_counter()
        baseline = bsgs(curve,target)
        row = dict(order=curve.order,trial=trial,method='bsgs',status='recovered',seconds=time.perf_counter()-start)
        rows.append(row)
        records.append(dict(curve=asdict(curve),target=target,measurement=row,result=baseline))
        for method in ('whole','decision','witness','hybrid'):
            if method=='whole':
                result = run_profile(curve,target,'s3-chain',args.search_ms,args.memory_mb,args.msolve)
            else:
                result = solve_decision_powers(curve,target,args.search_ms,args.memory_mb,args.msolve,method)
                verify_query_labels(curve,baseline['scalar'],result)
            if result['status']=='recovered':
                if result['certificate']['scalar']!=baseline['scalar']:
                    raise AssertionError('algebraic result disagrees with the reference')
                verify_certificate(curve,target,result['certificate'])
                if method=='hybrid' and trial==1:
                    example = dict(result,curve=asdict(curve),target=target)
            row = dict(order=curve.order,trial=trial,method=method,status=result['status'],
                       seconds=result['seconds'],setup_seconds=result['setup_seconds'],
                       native_queries=result.get('native_queries',1),
                       membership_queries=len(result.get('queries',[])),
                       group_additions=result['group_additions'])
            rows.append(row)
            records.append(dict(curve=asdict(curve),target=target,measurement=row,result=result))
            save()
        print(f'r={curve.order}, trial={trial}: all methods measured',flush=True)
    if example is None:
        raise AssertionError('no verified random-target decision recovery')
    manifest['complete'] = True
    save()
    write_table(rows,out/'decision_power_benchmark_table.tex')
    (out/'decision_power_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    (out/'decision_power_instance.json').write_text(json.dumps({key:example[key] for key in ('curve','target')},indent=2)+'\n')


if __name__=='__main__':
    main()
