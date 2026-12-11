#!/usr/bin/env python3
"""Audit fast rational products and the interior relation events they erase.

The exhaustive labelled census is a diagnostic. Timings use frozen public
coordinate fixtures and fresh evaluators; they are not scalar-recovery times.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

from interval_product import IntervalProduct,product_divisor,scan_regularized_product
from relation_oracle import CURVES,Curve,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))


def census(curve):
    started = time.perf_counter()
    rows = []
    for length in range(1,curve.order-2):
        engine = IntervalProduct(curve,2,length+1)
        hits,boundaries,cancelled,removable = 0,0,0,0
        for k in range(curve.order):
            target = mul(k,curve.generator,curve.p,curve.a)
            compact = engine.evaluate(target)
            direct = scan_regularized_product(curve,target,2,length+1)
            if (compact['status'],compact['value'])!=(direct['status'],direct['value']):
                raise AssertionError('compact product differs from independent local expansion')
            hits += direct['interval_membership']
            removable += compact['removable_line_intersection']
            if compact['boundary_certificate']:
                boundaries += 1
                verify_certificate(curve,target,compact['boundary_certificate'])
                if compact['boundary_certificate']['scalar']!=k:
                    raise AssertionError('boundary certificate has wrong diagnostic label')
            else:
                if compact['interval_membership'] is not None:
                    raise AssertionError('non-boundary result must leave membership unresolved')
                cancelled += direct['interval_membership']
            if any(witness['scalar']!=k for witness in direct['witnesses']):
                raise AssertionError('scan witness has wrong diagnostic label')
        if (hits,boundaries,cancelled)!=(length+2,3 if length==1 else 4,max(length-2,0)):
            raise AssertionError('exact support counts failed')
        rows.append(dict(length=length,comparisons=curve.order,relation_targets=hits,
                         boundary_targets=boundaries,interior_targets_with_nonzero_value=cancelled,
                         removable_line_intersections=removable,
                         divisor=product_divisor(2,length+1,curve.order)))
    return dict(curve=asdict(curve),rows=rows,seconds=time.perf_counter()-started)


def measured_trial(instance,length,repeats):
    fields = dict(instance['curve'])
    fields['generator'] = tuple(fields['generator'])
    curve,target = Curve(**fields),tuple(instance['target'])
    runs = []
    for _ in range(repeats):
        # Compact evaluation runs first; no scan answer or diagnostic label is
        # available to it. Both paths repeat their own input validation/setup.
        started = time.perf_counter()
        compact = IntervalProduct(curve,2,length+1).evaluate(target)
        compact['total_seconds'] = time.perf_counter()-started
        started = time.perf_counter()
        direct = scan_regularized_product(curve,target,2,length+1)
        direct['total_seconds'] = time.perf_counter()-started
        if (compact['status'],compact['value'])!=(direct['status'],direct['value']):
            raise AssertionError('public-fixture products differ')
        if compact['boundary_certificate']:
            verify_certificate(curve,target,compact['boundary_certificate'])
        runs.append(dict(compact=compact,scan=direct))
    return dict(instance=instance,lower=2,upper=length+1,length=length,runs=runs,
                compact_median_seconds=statistics.median(row['compact']['total_seconds'] for row in runs),
                scan_median_seconds=statistics.median(row['scan']['total_seconds'] for row in runs))


def write_table(report,path):
    lines = [r'\begin{tabular}{rrrrrr}',r'\toprule',
             r'$r$ & $m$ & Recurrences & Factors & Compact ms & Scan ms \\',r'\midrule']
    for curve in CURVES:
        rows = [row for row in report['public_trials']
                if row['instance']['curve']['order']==curve.order and row['length']==(curve.order-1)//2]
        runs = [run for row in rows for run in row['runs']]
        recurrences = {run['compact']['division_recurrence_steps'] for run in runs}
        if len(recurrences)!=1:
            raise AssertionError('same-length setup recurrence counts differ')
        cells = [f'{curve.order:,}',f'{(curve.order-1)//2:,}',str(recurrences.pop()),
                 f'{(curve.order-1)//2:,}',
                 f"{1000*statistics.median(run['compact']['total_seconds'] for run in runs):.3g}",
                 f"{1000*statistics.median(run['scan']['total_seconds'] for run in runs):.3g}"]
        lines.append(' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances',type=Path,default=Path('data/eds_parity_instances.json'))
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    if args.repeats<1:
        parser.error('--repeats must be positive')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    public_instances = json.loads(args.instances.read_text())
    records = []
    for curve in CURVES:
        instances = [row for row in public_instances
                     if row['curve']['order']==curve.order and row['trial'] in (0,1)]
        if len(instances)!=2:
            raise AssertionError('expected two frozen public fixtures per curve')
        limit = (curve.order-1)//2
        lengths = sorted({1<<j for j in range(limit.bit_length())}|{limit})
        for instance in instances:
            for length in lengths:
                records.append(measured_trial(instance,length,args.repeats))
        print(f'r={curve.order}: {len(instances)*len(lengths)*args.repeats} paired product evaluations',flush=True)
    diagnostic = [census(curve) for curve in SMALL]
    curve = SMALL[1]
    target = mul(16,curve.generator,curve.p,curve.a)
    counterexample = dict(curve=asdict(curve),target=target,diagnostic_scalar=16,lower=2,upper=4,
                          compact=IntervalProduct(curve,2,4).evaluate(target),
                          scan=scan_regularized_product(curve,target,2,4))
    report = dict(complete=True,status='product_evaluation_diagnostic_not_membership_oracle',
                  instances_sha256=hashlib.sha256(args.instances.read_bytes()).hexdigest(),
                  repeats=args.repeats,public_trials=records,censuses=diagnostic,
                  exhaustive_comparisons=sum(row['comparisons'] for item in diagnostic for row in item['rows']),
                  counterexample=counterexample,
                  cost_scope='Each compact timing includes fresh input validation, setup, known-index '
                             'division recurrences, public target evaluation, and any boundary-certificate '
                             'verification. Each independent direct scan includes its own validation and '
                             'setup. Fixture construction is excluded from both. The labelled exhaustive '
                             'census and direct scan never enter compact evaluation. Prototype primality '
                             'validation uses trial division; only the arithmetic evaluator on a validated '
                             'curve has the stated logarithmic bound. Timings are product evaluations, '
                             'not scalar recovery. Recurrences/factors are selected work counters, not '
                             'comparable totals of field operations.',
                  conclusion='The regularized product is cheap to evaluate but erases m-2 interior '
                             'relation targets for m>=2. A regular nonzero result leaves membership '
                             'unresolved. No below-square-root relation search is established.')
    (args.output_dir/'interval_product_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    write_table(report,args.output_dir/'interval_product_audit_table.tex')
    print(f"{report['exhaustive_comparisons']} exhaustive comparisons; all exact counts and values agree",flush=True)


if __name__=='__main__':
    main()
