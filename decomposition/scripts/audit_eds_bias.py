#!/usr/bin/env python3
"""Exact toy-curve parity census, wrap audit, and public bounded recovery trials.

The O(r) labelled census is diagnostic work and never enters a recovery call.
Generator labels and target counts are fixed before measuring the character.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from eds_parity_search import solve_parity_search
from eds_public_audit import DivisionValues,character,normalize_character,perfect_value
from relation_oracle import Arithmetic,CURVES,Curve,bsgs,verify_certificate
from s3_common import validate_curve_domain


LABELS = (1,2,3,5,7,11,13,17,19,23)
CURVE_SET = (Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))+CURVES
SOURCE_SHA256 = '942dcdc70369829788a996197dd666ce4e98c469d0cf755f9f32f19900617b96'


def census(original):
    started = time.perf_counter()
    validate_curve_domain(original,Arithmetic(original))
    curve,_,scale,base = normalize_character(original,original.generator,random.Random(73))
    r,p = curve.order,curve.p
    values = DivisionValues(curve,curve.generator)
    C = [0]+[character(values.value(n),p) for n in range(1,r)]
    f = [(-1 if n % 2 else 1)*C[n] for n in range(r)]
    second_sum = 0
    for n in range(r):
        shifted = character(values.value(n+r),p)
        second_sum += shifted
        if shifted!=-C[n]:
            raise AssertionError('ordinary character is not anti-periodic')
    if character(values.value(2*r),p)!=0:
        raise AssertionError('period endpoint is not zero')
    reference_seconds = time.perf_counter()-started
    rng = random.Random(20261206+r)
    samples = sorted(rng.sample(range(1,r),min(32,r-1)))
    rows = []
    arithmetic = Arithmetic(curve)
    public_checks,public_seconds,wrap_checks = 0,0.0,0
    wrap_example = None
    for a in dict.fromkeys(label % r for label in LABELS if label % r):
        correlation = sum((-1 if k % 2 else 1)*(-f[a])*f[a*k % r] for k in range(1,r))
        generator = arithmetic.mul(a,curve.generator)
        alternate = Curve(p,curve.a,curve.b,r,generator)
        normalized,_,u,_ = normalize_character(alternate,generator,random.Random(73+a))
        independent = DivisionValues(normalized,normalized.generator)
        for k in samples:
            expected = (-1 if k % 2 else 1)*(-f[a])*f[a*k % r]
            if character(independent.value(k),p)!=expected:
                raise AssertionError('alternate-generator reference does not match census')
        rows.append(dict(generator_label=a,correlation_numerator=correlation,
                         nonzero_targets=r-1,parity_correct=(r-1+correlation)//2,
                         mean_residue=correlation/(r-1)))
    for k in samples:
        target = arithmetic.mul(k,curve.generator)
        timer = time.perf_counter()
        observed = character(perfect_value(curve,target),p)
        public_seconds += time.perf_counter()-timer
        public_checks += 1
        if observed!=f[k]:
            raise AssertionError('labelled census disagrees with public point evaluation')
        for j in (-r-3,-r,-1,0,1,3,r-1,r,r+1,2*r+5):
            n = k+j
            residue = n % r
            if not residue:
                continue
            public_relative = (-1 if j % 2 else 1)*f[residue]*f[k]
            integer_relative = character(values.value(n),p)*C[k]
            canonical_relative = C[residue]*C[k]
            wrap_sign = -1 if (n//r) % 2 else 1
            if public_relative!=integer_relative or integer_relative!=wrap_sign*canonical_relative:
                raise AssertionError('unreduced-index/wrap relation failed')
            wrap_checks += 1
            if wrap_example is None and n>=r and wrap_sign==-1:
                wrap_example = dict(k=k,j=j,unreduced_index=n,canonical_index=residue,
                                    public_relative=public_relative,canonical_relative=canonical_relative)
    prefix,canonical_sum,window_sums = 0,sum(C),[]
    for k in range(1,r):
        window_sums.append(canonical_sum-2*prefix)
        prefix += C[k]
    return dict(original_curve=asdict(original),normalized_curve=asdict(curve),scale=scale,
                base_phi=base,generators=rows,canonical_sum=canonical_sum,
                full_period_sum=canonical_sum+second_sum,
                one_period_window_sum_min=min(window_sums),one_period_window_sum_max=max(window_sums),
                anti_period_checks=r,public_checks=public_checks,wrap_checks=wrap_checks,
                wrap_example=wrap_example,public_evaluation_seconds=public_seconds,
                reference_construction_seconds=reference_seconds,seconds=time.perf_counter()-started,
                reference_steps=values.steps,
                character_table_sha256=hashlib.sha256(bytes(v+1 for v in C)).hexdigest())


def write_table(report,path):
    lines = [r'\begin{tabular}{rrccrr}',r'\toprule',
             r'$r$ & $S_P(r-1)$ & EDS solved & Zero solved & EDS seconds & BSGS seconds \\',
             r'\midrule']
    for item in report['censuses']:
        r = item['original_curve']['order']
        trials = [row for row in report['recovery_trials'] if row['instance']['curve']['order']==r]
        cells = [f'{r:,}',str(item['canonical_sum'])]
        for mode in ('eds','zero'):
            rows = [result for row in trials for result in row['results'] if result['preference']==mode]
            cells.append(f"{sum(row['status']=='recovered' for row in rows)}/{len(rows)}")
        cells += [f"{statistics.median(row['results'][0]['seconds'] for row in trials):.3g}",
                  f"{statistics.median(row['baseline']['seconds'] for row in trials):.3g}"]
        lines.append(' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def public_instances():
    """Coordinate-sampled targets; no scalar is used to construct the fixtures."""
    from relation_oracle import square_root
    instances = []
    for curve in CURVE_SET:
        rng = random.Random(20261206+curve.order)
        seen = set()
        while len(seen)<min(16,curve.order-1):
            x = rng.randrange(curve.p)
            y = square_root((x**3+curve.a*x+curve.b) % curve.p,curve.p)
            if y is None:
                continue
            if rng.randrange(2):
                y = -y % curve.p
            target = (x,y)
            if target in seen:
                continue
            seen.add(target)
            instances.append(dict(curve=asdict(curve),target=target,trial=len(seen)-1))
    return instances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    # Freeze public fixtures before computing any labelled census or recovery.
    instances = public_instances()
    instance_path = out/'eds_parity_instances.json'
    instance_path.write_text(json.dumps(instances,indent=2)+'\n')
    records = []
    example = None
    for instance in instances:
        fields = dict(instance['curve']);fields['generator'] = tuple(fields['generator'])
        curve = Curve(**fields)
        target = tuple(instance['target'])
        cap = isqrt(curve.order-1)+1
        # Independent solves; neither consumes a baseline/census answer or cache.
        # Retain the original division-polynomial backend for this historical
        # audit; the coordinate backend has a separate paired benchmark.
        results = [solve_parity_search(curve,target,cap,mode,'division') for mode in ('eds','zero')]
        start = time.perf_counter()
        baseline = bsgs(curve,target)
        baseline['seconds'] = time.perf_counter()-start
        for result in results:
            if result['status']=='recovered':
                verify_certificate(curve,target,result['certificate'])
                if result['certificate']['scalar']!=baseline['scalar']:
                    raise AssertionError('verified recovery differs from BSGS')
                if result['preference']=='eds':
                    example = dict(result,curve=asdict(curve),target=target)
        records.append(dict(instance=instance,max_nodes=cap,results=results,baseline=baseline))
        if instance['trial']==15:
            print(f'r={curve.order}: public recovery trials finished',flush=True)
    if example:
        (out/'eds_parity_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
        (out/'eds_parity_instance.json').write_text(json.dumps({k:example[k] for k in ('curve','target')},indent=2)+'\n')
    censuses = []
    for curve in CURVE_SET:
        censuses.append(census(curve))
        print(f'r={curve.order}: canonical character census finished',flush=True)
    source = Path('build/sources/shparlinski-stange-0912.5246.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('local character-sum source differs from pinned PDF')
    report = dict(complete=True,status='diagnostic_and_bounded_heuristic',censuses=censuses,
                  recovery_trials=records,instances_sha256=hashlib.sha256(instance_path.read_bytes()).hexdigest(),
                  source=dict(url='https://arxiv.org/pdf/0912.5246v4',sha256=SOURCE_SHA256,
                              local_copy_verified=source.exists(),scope='Lemma 3 and Corollary 7; '
                              'an upper bound on incomplete sums, not a positive-bias guarantee.'),
                  cost_scope='Full O(r) reference enumeration and alternate-generator census are '
                             'diagnostics, excluded from and unavailable to recovery. Public query '
                             'timings in the census exclude target construction. Recovery timings '
                             'include validation, setup, failed branches, and verification. '
                             'The sqrt(r) cap counts popped nodes, not total operations.',
                  conclusion='No cheap parity oracle or below-square-root recovery established; '
                             'canonical bias does not automatically persist under unknown shifts.')
    (out/'eds_bias_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    write_table(report,out/'eds_bias_audit_table.tex')


if __name__=='__main__':
    main()
