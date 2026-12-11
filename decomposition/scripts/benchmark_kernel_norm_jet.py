#!/usr/bin/env python3
"""Charge the complete exact generator-jet evaluator and scalar recovery."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from benchmark_interval_norm import SOURCE_SHA256
from kernel_norm_jet import solve_kernel_norm_jet
from relation_oracle import bsgs,read_instance,verify_certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--search-ms',type=int,default=2000)
    args = parser.parse_args()
    if args.repeats<1 or args.search_ms<1:
        parser.error('positive repetition count and budget required')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    fixture_path = Path('data/interval_norm_instances.json')
    linear_path = Path('data/kernel_jet_audit.json')
    fixtures = json.loads(fixture_path.read_text())
    linear = json.loads(linear_path.read_text())['public_trials']
    references = {(row['instance']['curve']['order'],tuple(row['instance']['target'])):row['jet'] for row in linear}
    trials,example,comparisons = [],None,0
    for instance in fixtures:
        curve,target = read_instance(instance)
        # Baseline scalar recovery and saved linear jets are consulted only
        # after every independent public-input evaluation for this target.
        runs = [solve_kernel_norm_jet(curve,target,max_seconds=args.search_ms/1000)
                for _ in range(args.repeats)]
        baselines = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            baseline = bsgs(curve,target)
            baseline['seconds'] = time.perf_counter()-started
            baselines.append(baseline)
        if len({row['scalar'] for row in baselines})!=1:
            raise AssertionError('reference logarithms disagree')
        scalar = baselines[0]['scalar']
        reference = references.get((curve.order,target))
        for run in runs:
            if run['status']=='unknown':
                continue
            verify_certificate(curve,target,run['certificate'])
            if run['certificate']['scalar']!=scalar:
                raise AssertionError('recovery disagrees with independently computed baseline')
            jet = run['jet']
            signed = scalar if scalar<=(curve.order-1)//2 else scalar-curve.order
            if (jet['value'] or not jet['x_derivative'] or
                    (jet['generator_derivative']+2*signed*target[1]*jet['x_derivative']) % curve.p):
                raise AssertionError('the derivative does not encode the verified signed scalar')
            if reference is not None:
                for key in ('value','x_derivative','generator_derivative'):
                    if jet[key]!=reference[key]:
                        raise AssertionError('exact jet disagrees with independent saved linear evaluator')
                comparisons += 1
            if run['index_records']**2<curve.order-1:
                raise AssertionError('explicit index-record floor violated')
            example = dict(run,curve=instance['curve'],target=target)
        trials.append(dict(instance=instance,runs=runs,baseline=baselines,
                           linear_reference_available=reference is not None))
        print(f"r={curve.order}, trial={instance['trial']}: {runs[0]['status']}, "
              f"{runs[0]['index_records']} index records",flush=True)
    source = Path('build/sources/velusqrt-20200616.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('local square-root Velu source differs from pinned version')
    import flint
    runs = [run for row in trials for run in row['runs']]
    report = dict(complete=True,status='exact_half_label_jet_with_square_root_setup',trials=trials,
                  repeats=args.repeats,search_ms=args.search_ms,python_flint_version=flint.__version__,
                  recovered=sum(run['status']=='recovered' for run in runs),
                  unknown=sum(run['status']=='unknown' for run in runs),
                  exact_linear_jet_comparisons=comparisons,
                  instances_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  linear_audit_sha256=hashlib.sha256(linear_path.read_bytes()).hexdigest(),
                  source=dict(url='https://velusqrt.isogeny.org/velusqrt-20200616.pdf',
                              sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Lemma 4.9 resultant identity, Theorem 4.11 cost, Example 4.13 target jets; '
                                    'the fixed-curve generator lift and shifted index sets are checked here.'),
                  cost_scope='Every run includes fresh curve/target validation, point construction, '
                             'all polynomial jets and denominator setup, derivative evaluation, '
                             'candidate extraction, and full relation verification. Independently '
                             'run BSGS includes its own setup and verification. Fixture preparation '
                             'and post-run audit comparisons are excluded from both. Point counts '
                             'exclude public points, polynomial coefficients, and native workspace. '
                             'Trial-division primality validation is included in timings; the '
                             'quasi-square-root arithmetic claim assumes validated inputs. '
                             'The cooperative deadline cannot interrupt a native operation.',
                  conclusion='The exact half-label generator derivative is now implemented with '
                             'quasi-square-root arithmetic rather than a linear product. Its explicit '
                             'index records still number at least sqrt(r-1). This does not satisfy '
                             'the below-square-root total-work objective.')
    (args.output_dir/'kernel_norm_jet_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    lines = [r'\begin{tabular}{rrrrr}',r'\toprule',
             r'$r$ & Kernel degree & Index records & Jet recovery ms & BSGS ms \\',r'\midrule']
    for order in sorted({row['instance']['curve']['order'] for row in trials}):
        selected = [row for row in trials if row['instance']['curve']['order']==order]
        group = [run for row in selected for run in row['runs']]
        baseline = [run for row in selected for run in row['baseline']]
        cells = [f'{order:,}',f'{(order-1)//2:,}',f"{group[0]['index_records']:,}",
                 f"{1000*statistics.median(run['seconds'] for run in group):.3g}",
                 f"{1000*statistics.median(run['seconds'] for run in baseline):.3g}"]
        lines.append(' & '.join(cells)+r' \\')
    (args.output_dir/'kernel_norm_jet_benchmark_table.tex').write_text(
        '\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
    if example is not None:
        (args.output_dir/'kernel_norm_jet_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    print(f"{report['recovered']} recovered, {report['unknown']} unknown; "
          f"{comparisons} exact comparisons with saved linear jets",flush=True)


if __name__=='__main__':
    main()
