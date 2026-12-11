#!/usr/bin/env python3
"""Compare fresh SAT, shared SAT, full compilation, and paired generic baselines."""

import argparse
from dataclasses import asdict
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from benchmark_signed_powers import write_csv
from collision_oracle import solve_collision
from counted_power_oracle import solve_counted_powers
from incremental_sat_oracle import IncrementalSATOracle, solve_sat_powers
from relation_oracle import CURVES, Curve, bsgs, verify_certificate
from toy_experiment import mul


def write_table(rows,path):
    lines = [r'\begin{tabular}{rrllllll}',r'\toprule',
             r'$r$ & Solved & Fresh SAT & Shared online & Shared total/2 & d4 & BSGS & Rho \\',
             r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        selected = [row for row in rows if row['order'] == order]
        search = [row for row in selected if row['method'] in ('sat-fresh','sat-shared','d4')]
        cells = []
        for method,key in (('sat-fresh','seconds'),('sat-shared','online_seconds'),
                           ('sat-shared','seconds'),('d4','seconds'),('bsgs','seconds'),('rho','seconds')):
            cells.append(f"{statistics.median(row[key] for row in selected if row['method'] == method):.3g}")
        solved = sum(row['status']=='recovered' for row in search)
        lines.append(f'{order:,} & {solved}/{len(search)} & '+' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-ms',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261206)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--d4')
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error('positive native query budget required')
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    records,rows,setups,example = [],[],[],None
    manifest = dict(complete=False,seed=args.seed,query_ms=args.query_ms,shape='balanced',
                    records=records,shared_setups=setups,
                    target_selection='37 mod r and one seeded random nonzero scalar per curve',
                    timing='Fresh SAT and d4 charge each independent setup and full solve. '
                           'Shared SAT retains its formula and learned clauses across two targets; '
                           'each row charges half that setup plus its own online query. '
                           'Shared online time alone excludes setup and is labeled explicitly. '
                           'All attempts, including unknowns, count in timing medians. '
                           'Target generation and repeated benchmark verification excluded. '
                           'SAT uses cooperative native interruption, while d4 is killed and reaped '
                           'at its wall deadline. Setup and verification lie outside native limits.')

    def save():
        (out/'incremental_sat_benchmark.json').write_text(json.dumps(manifest,indent=2)+'\n')
        write_csv(rows,out/'incremental_sat_benchmark.csv')

    def record(curve,target,scalar,trial,method,result,setup_id=None):
        verified = result['status']=='recovered'
        if verified:
            if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                raise AssertionError('incorrect or uninformative SAT/counting recovery')
            verify_certificate(curve,target,result['certificate'])
        row = dict(order=curve.order,p=curve.p,trial=trial,method=method,status=result['status'],
                   verified=int(verified),reason=result['reason'],setup_id=setup_id)
        for key in ('seconds','setup_seconds','online_seconds','native_seconds','query_seconds',
                    'setup_share_seconds','cnf_variables','cnf_clauses','group_additions'):
            row[key] = result.get(key)
        rows.append(row)
        records.append(dict(curve=asdict(curve),target=target,measurement=row,result=result))
        save()

    curves = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))+CURVES[:3]
    for curve in curves:
        seed = args.seed+curve.order*1000
        scalars = (37 % curve.order,random.Random(seed).randrange(1,curve.order))
        targets = [mul(scalar,curve.generator,curve.p,curve.a) for scalar in scalars]
        for trial,(scalar,target) in enumerate(zip(scalars,targets)):
            for method in ('bsgs','rho'):
                start = time.perf_counter()
                result = (bsgs(curve,target) if method=='bsgs' else
                          solve_collision(curve,target,seed=seed+trial,
                                          max_steps=100*isqrt(curve.order)+1000))
                elapsed = time.perf_counter()-start
                recovered = result['scalar'] if method=='bsgs' else result['certificate']['scalar']
                if recovered != scalar:
                    raise AssertionError('baseline recovered the wrong scalar')
                row = dict(order=curve.order,p=curve.p,trial=trial,method=method,
                           status='recovered',verified=1,seconds=elapsed,group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve),target=target,measurement=row,result=result))
            result = solve_sat_powers(curve,target,timeout_ms=args.query_ms)
            record(curve,target,scalar,trial,'sat-fresh',result)
            result = solve_counted_powers(curve,target,timeout_ms=args.query_ms,binary=args.d4)
            record(curve,target,scalar,trial,'d4',result)
        with IncrementalSATOracle(curve) as oracle:
            fresh_hashes = {entry['result']['cnf_sha256'] for entry in records
                            if entry['measurement']['order']==curve.order
                            and entry['measurement']['method']=='sat-fresh'}
            if fresh_hashes != {oracle.metadata['cnf_sha256']}:
                raise AssertionError('fresh and shared SAT did not use the same CNF')
            setup_id = len(setups)
            setups.append(dict(curve=asdict(curve),metadata=oracle.metadata,queries=len(targets),
                               same_target=targets[0]==targets[1],
                               same_abscissa=targets[0][0]==targets[1][0]))
            for trial,(scalar,target) in enumerate(zip(scalars,targets)):
                result = oracle.query(target,args.query_ms)
                result.update(oracle.metadata)
                result.update(setup_charged=False,setup_share_seconds=result['setup_seconds']/len(targets))
                result['seconds'] = result['online_seconds']+result['setup_share_seconds']
                record(curve,target,scalar,trial,'sat-shared',result,setup_id)
                if trial==1 and result['status']=='recovered':
                    example = dict(result,curve=asdict(curve),target=target)
        print(f'r={curve.order}: fresh SAT, shared SAT, and compilation measured',flush=True)
    if example is None:
        raise AssertionError('no informative random-target SAT certificate')
    manifest['complete'] = True
    save()
    (out/'incremental_sat_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    (out/'incremental_sat_instance.json').write_text(json.dumps(
        {key:example[key] for key in ('curve','target')},indent=2)+'\n')
    write_table(rows,out/'incremental_sat_benchmark_table.tex')


if __name__ == '__main__':
    main()
