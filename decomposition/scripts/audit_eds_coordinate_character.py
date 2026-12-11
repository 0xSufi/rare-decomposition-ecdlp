#!/usr/bin/env python3
"""Coordinate-character identities and paired, fully charged halving searches.

The labelled census is diagnostic. Recovery receives only the frozen public
instances, and the independent reference logarithm is computed after recovery.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import isqrt
from pathlib import Path
import statistics
import time

from eds_coordinate_character import coordinate_character,division_character,phi_character
from eds_parity_search import solve_parity_search
from eds_public_audit import DivisionValues,SOURCE_SHA256,character,perfect_value
from frobenius_label_audit import SMALL
from relation_oracle import Arithmetic,Curve,bsgs,read_instance,verify_certificate
from s3_common import validate_curve_domain
from toy_experiment import mul


def census(curve,coprime=True):
    if coprime:
        validate_curve_domain(curve,Arithmetic(curve))
    else:
        curve.validate()
    rows=[]
    r,p=curve.order,curve.p
    indices=(-r-1,-2,-1,0,1,2,3,r-1,r,r+1,r*r+1,2**256+37)
    for k in range(1,r):
        point=mul(k,curve.generator,p,curve.a)
        half=mul(pow(2,-1,r),point,p,curve.a)
        symbol=coordinate_character(curve,point)
        normalizer=perfect_value(curve,point) if coprime else None
        if coprime and symbol!=character(normalizer,p):
            raise AssertionError('the coordinate character differs from the full normalizer')
        reference=DivisionValues(curve,point)
        values=[]
        for n in indices:
            actual=division_character(curve,point,n)
            if actual!=character(reference.value(n),p):
                raise AssertionError('known-index coordinate and recurrence characters disagree')
            values.append(dict(index=n,character=actual))
        rows.append(dict(reference_scalar=k,target=point,half=half,coordinate_character=symbol,
                         full_normalizer=normalizer,division_characters=values))
    if coprime and phi_character(curve,None)!=0:
        raise AssertionError('the character convention at the identity must be zero')
    return dict(curve=asdict(curve),normalizer_available=coprime,rows=rows,
                normalizer_checks=len(rows) if coprime else 0,
                known_index_checks=len(rows)*len(indices))


def paired_trials(instances,repeats):
    records=[];example=None
    keys=('status','certificate','nodes','cached_points','peak_frontier','frontier_remaining',
          'group_additions','counts','character_calls','decision_sha256')
    for position,instance in enumerate(instances):
        curve,target=read_instance(instance)
        cap=isqrt(curve.order-1)+1
        runs=[]
        for repeat in range(repeats):
            # Alternate the first backend, without sharing caches or setup.
            order=('coordinate','division') if (position+repeat)%2 else ('division','coordinate')
            pair={backend:solve_parity_search(curve,target,cap,'eds',backend) for backend in order}
            for key in keys:
                if pair['coordinate'][key]!=pair['division'][key]:
                    raise AssertionError(f'backend search mismatch: {key}')
            if pair['coordinate']['phi_calls'] or pair['division']['phi_calls']!=pair['division']['character_calls']:
                raise AssertionError('incorrect normalizer evaluation count')
            runs.append(dict(repeat=repeat,first_backend=order[0],results=pair))
        started=time.perf_counter()
        baseline=bsgs(curve,target)
        baseline['seconds']=time.perf_counter()-started
        for run in runs:
            for backend,result in run['results'].items():
                if result['status']=='recovered':
                    verify_certificate(curve,target,result['certificate'])
                    if result['certificate']['scalar']!=baseline['scalar']:
                        raise AssertionError('recovery differs from the independent reference')
                    if backend=='coordinate':
                        example=dict(result,curve=asdict(curve),target=target)
        records.append(dict(instance=instance,max_nodes=cap,runs=runs,baseline=baseline))
        if position+1==len(instances) or instances[position+1]['curve']['order']!=curve.order:
            print(f'r={curve.order}: paired public searches completed',flush=True)
    return records,example


def summarize(records):
    summaries=[]
    for r in dict.fromkeys(row['instance']['curve']['order'] for row in records):
        group=[row for row in records if row['instance']['curve']['order']==r]
        times={backend:[run['results'][backend]['seconds'] for row in group for run in row['runs']]
               for backend in ('coordinate','division')}
        medians={name:statistics.median(values) for name,values in times.items()}
        summaries.append(dict(order=r,targets=len(group),recovered=sum(
            row['runs'][0]['results']['coordinate']['status']=='recovered' for row in group),
            median_seconds=medians,ratio_of_medians=medians['division']/medians['coordinate'],
            bsgs_median_seconds=statistics.median(row['baseline']['seconds'] for row in group),
            normalizer_calls_removed=sum(row['runs'][0]['results']['division']['phi_calls'] for row in group)))
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output',type=Path,default=Path('data/eds_coordinate_character_audit.json'))
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('repeats must be positive')
    fixture=Path('data/eds_parity_instances.json')
    instances=json.loads(fixture.read_text())
    # Timed searches run before all labelled diagnostics.
    records,example=paired_trials(instances,args.repeats)
    larger=[read_instance(next(i for i in instances if i['curve']['order']==r))[0] for r in (541,2113)]
    curves=CASES=SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)))+tuple(larger)
    censuses=[census(curve) for curve in curves]
    control=census(Curve(11,1,7,5,(1,3)),coprime=False)
    source=Path('build/sources/lauter-stange-0803.0728.pdf')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('the pinned composition/normalization source differs')
    paths=('scripts/eds_coordinate_character.py','scripts/eds_parity_search.py',__file__)
    report=dict(audit_complete=True,repeats=args.repeats,censuses=censuses,
        noncoprime_subgroup_control=control,trials=records,summaries=summarize(records),
        source=dict(url='https://arxiv.org/abs/0803.0728v2',sha256=SOURCE_SHA256,
                    scope='Multiplication composition and Theorem 6; the raw Phi normalization '
                          'uses exponent n^2, as independently checked in the existing audit.'),
        implementation_sha256={str(Path(path)):hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths},
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        cost_scope='All validation, setup, halving, preferences, failed branches, decision hashes, '
                   'and relation verification are timed. Each backend constructs fresh state. '
                   'Reference logarithms run only afterward. Labelled censuses are separate diagnostics.',
        conclusion='The coordinate backend removes every full-normalizer evaluation while preserving '
                   'the complete bounded search decisions. It does not improve the accuracy of the '
                   'character guess or prove below-square-root total recovery work.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if example:
        Path('data/eds_coordinate_character_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    for row in report['summaries']:
        print(f"r={row['order']}: {row['recovered']}/{row['targets']} recovered, "
              f"division/coordinate median ratio {row['ratio_of_medians']:.3f}",flush=True)


if __name__=='__main__':
    main()
