#!/usr/bin/env python3
"""Exhaustive bounded-SAT coverage and public-target random-shift diagnostics.

Reference scalar labels belong only to the census verifier. The SAT backend
receives public points. The census is research work, not free preprocessing
for an oracle; every shifted query records its work and information source.
"""

import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import random
import time

from benchmark_signed_powers import write_csv
from incremental_sat_oracle import IncrementalSATOracle
from relation_oracle import Arithmetic, CURVES, Curve, pullback_certificate, read_instance, verify_certificate


def shift_trials(oracle,target,seed=173,max_attempts=64,conflict_budget=1000,timeout_ms=5000):
    """Search public R=Q+uG and transport a successful relation back to Q."""
    start = time.perf_counter()
    if max_attempts < 1:
        raise ValueError('positive attempt limit required')
    curve = oracle.curve
    arithmetic = Arithmetic(curve)
    if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
        raise ValueError('invalid public target')
    reset_seconds = oracle.reset_search()
    rng,queries,certificate = random.Random(seed),[],None
    source = None
    for attempt in range(1,max_attempts+1):
        shift_start = time.perf_counter()
        u = rng.randrange(curve.order)
        with arithmetic.phase('target_shifts'):
            shifted = arithmetic.add(arithmetic.mul(u,curve.generator),target)
        shift_seconds = time.perf_counter()-shift_start
        result = oracle.query(shifted,timeout_ms,conflict_budget)
        queries.append(dict(attempt=attempt,u=u,v=1,target=shifted,
                            shift_seconds=shift_seconds,result=result))
        if result['status']=='recovered':
            certificate = pullback_certificate(curve,target,u,1,result['certificate'],arithmetic)
            source = result['recovery_source']
            break
    return dict(status='recovered' if certificate is not None else 'incomplete',
                reason='' if certificate is not None else 'attempt_limit',certificate=certificate,
                information_rank_gain=int(certificate is not None),recovery_source=source,
                seed=seed,conflict_budget=conflict_budget,max_attempts=max_attempts,
                seconds_excluding_formula_setup=time.perf_counter()-start,
                reset_seconds=reset_seconds,queries=queries,
                wrapper_counts=dict(arithmetic.counts),
                group_additions=arithmetic.total_group_additions()+
                                sum(q['result']['group_additions'] for q in queries))


def write_table(censuses,path):
    lines = [r'\begin{tabular}{rrrlll}',r'\toprule',
             r'$r$ & Budget & Solved $x$ & SAT fraction & $\E[T]$ incl. $\mathcal O$ & $\E[\text{SAT conflicts}]$ \\',
             r'\midrule']
    for census in censuses:
        r,e,n = census['curve']['order'],census['solved_abscissae'],len(census['queries'])
        count = sum(q['result']['statistics']['conflicts'] for q in census['queries'])
        lines.append(f'{r:,} & {census["conflict_budget"]:,} & {e}/{n} & '
                     f'{2*e}/{r} & {r/(1+2*e):.3g} & {2*count/(1+2*e):.3g}'+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--query-ms',type=int,default=5000)
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error('positive wall-interrupt budget required')
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    censuses,warm_runs,rows,setups = [],[],[],[]
    manifest = dict(complete=False,censuses=censuses,shift_trials=warm_runs,setups=setups,
                    query_ms=args.query_ms,conflict_budgets=[100,1000,10000],
                    scope='Each census visits every nonzero abscissa with fresh native state and '
                          'one fixed CNF. Scalar labels and enumeration are reference-only. '
                          'No census table is supplied to shifted queries. Shift trials retain '
                          'learned clauses within each seed and reset them between seeds. '
                          'Identity hits are distinguished from SAT recovery.',
                    extrapolation='If e abscissae succeed, fixed-state uniform shifts have '
                                  'q=(1+2e)/r including the directly detected identity. '
                                  'Expected trials are r/(1+2e), and expected native conflicts '
                                  'are twice the sum over abscissae divided by 1+2e. '
                                  'These counts exclude setup, resets, shifts, and verification; '
                                  'the geometric formulas do not apply to learned-state trials.')

    def save():
        (out/'sat_coverage_audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
        write_csv(rows,out/'sat_coverage_audit.csv')

    for curve in (Curve(31,0,3,43,(1,2)),CURVES[0]):
        with IncrementalSATOracle(curve) as oracle:
            setup_id = len(setups)
            setups.append(dict(curve=asdict(curve),metadata=oracle.metadata,purpose='fresh-state census'))
            for budget in manifest['conflict_budgets']:
                census_start = time.perf_counter()
                queries,seen = [],set()
                arithmetic,point = Arithmetic(curve),None
                census = dict(curve=asdict(curve),setup_id=setup_id,conflict_budget=budget,
                              queries=queries,complete=False)
                censuses.append(census)
                for scalar in range(1,(curve.order+1)//2):
                    with arithmetic.phase('reference_enumeration'):
                        point = arithmetic.add(point,curve.generator)
                    if point is None or point[0] in seen:
                        raise AssertionError('reference abscissae do not cover the group quotient')
                    seen.add(point[0])
                    reset = oracle.reset_search()
                    result = oracle.query(point,args.query_ms,budget)
                    if result['reason']=='wall_interrupt':
                        save()
                        raise RuntimeError('wall interruption confounded the conflict-only census; increase --query-ms')
                    if result['status']=='recovered' and result['certificate']['scalar']!=scalar:
                        raise AssertionError('census recovered an incorrect scalar')
                    queries.append(dict(reference_scalar=scalar,target=point,reset_seconds=reset,result=result))
                    rows.append(dict(order=curve.order,conflict_budget=budget,reference_scalar=scalar,
                                     status=result['status'],reason=result['reason'],reset_seconds=reset,
                                     online_seconds=result['online_seconds'],**result['statistics']))
                    if scalar % 45 == 0:
                        save()
                        print(f'r={curve.order}, budget={budget}, {scalar} abscissae checked',flush=True)
                e = sum(q['result']['status']=='recovered' for q in queries)
                conflicts = sum(q['result']['statistics']['conflicts'] for q in queries)
                census.update(complete=True,solved_abscissae=e,
                              expected_trials=str(Fraction(curve.order,1+2*e)),
                              expected_native_conflicts=str(Fraction(2*conflicts,1+2*e)),
                              seconds=time.perf_counter()-census_start,
                              reference_counts=dict(arithmetic.counts))
                save()
                print(f'r={curve.order}, budget={budget}: {e}/{len(queries)} solved',flush=True)
    example = None
    for instance_path in ('data/incremental_sat_instance.json','data/oracle_instance.json'):
        curve,target = read_instance(json.loads(Path(instance_path).read_text()))
        with IncrementalSATOracle(curve) as oracle:
            setup_id = len(setups)
            setups.append(dict(curve=asdict(curve),metadata=oracle.metadata,purpose='shift trials'))
            for seed in (173,321,551):
                result = shift_trials(oracle,target,seed,timeout_ms=args.query_ms)
                warm_runs.append(dict(curve=asdict(curve),target=target,setup_id=setup_id,result=result))
                if result['status']=='recovered':
                    verify_certificate(curve,target,result['certificate'])
                    if result['recovery_source']!='identity_target':
                        example = dict(result,curve=asdict(curve),target=target,
                                       setup_metadata=oracle.metadata)
                save()
                print(f'r={curve.order}, seed={seed}: {result["status"]}, '
                      f'{len(result["queries"])} shifts, {result["recovery_source"]}',flush=True)
    if example is None:
        raise AssertionError('no verified shifted SAT example')
    manifest['complete'] = True
    save()
    write_table(censuses,out/'sat_coverage_audit_table.tex')
    (out/'randomized_sat_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    (out/'randomized_sat_instance.json').write_text(json.dumps(
        {key:example[key] for key in ('curve','target')},indent=2)+'\n')


if __name__ == '__main__':
    main()
