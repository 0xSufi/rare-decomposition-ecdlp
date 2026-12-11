#!/usr/bin/env python3
"""Public interval recovery and absence checks with every setup cost charged."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from benchmark_collision import LARGER_CURVES
from interval_norm_oracle import solve_interval_norm
from relation_oracle import CURVES,bsgs,read_instance,square_root,verify_certificate


SOURCE_SHA256 = 'd18c20ebca34b14e51055f7367ff5577435191c245dc98ae0c1443dfcb73490a'


def instances():
    original = json.loads(Path('data/eds_parity_instances.json').read_text())
    rows = [row for row in original if row['curve']['order'] in {c.order for c in CURVES}
            and row['trial'] in (0,1)]
    for curve in LARGER_CURVES:
        rng = random.Random(20261207+curve.order)
        seen = set()
        while len(seen)<2:
            x = rng.randrange(curve.p)
            y = square_root((x**3+curve.a*x+curve.b) % curve.p,curve.p)
            if y is None:
                continue
            if rng.randrange(2):
                y = -y % curve.p
            target = (x,y)
            if target not in seen:
                seen.add(target)
                rows.append(dict(curve=asdict(curve),target=target,trial=len(seen)-1))
    return rows


def write_table(report,path):
    lines = [r'\begin{tabular}{rrrrrr}',r'\toprule',
             r'$r$ & Index records & $\deg h_I$ & $\deg N\le$ & Norm ms & BSGS ms \\',r'\midrule']
    for curve in CURVES+LARGER_CURVES:
        rows = [row for row in report['trials'] if row['instance']['curve']['order']==curve.order]
        full = [run for row in rows for case in row['intervals'] if case['kind']=='full'
                for run in case['runs']]
        sample = full[0]
        baseline = [run for row in rows for run in row['baseline']]
        cells = [f'{curve.order:,}',f"{sample['index_records']:,}",str(sample['membership_degree']),
                 str(2*sample['baby_records']),
                 f"{1000*statistics.median(run['seconds'] for run in full):.3g}",
                 f"{1000*statistics.median(run['seconds'] for run in baseline):.3g}"]
        lines.append(' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--search-ms',type=int,default=2000)
    args = parser.parse_args()
    if args.repeats<1 or args.search_ms<1:
        parser.error('positive repetition count and time budget required')
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    fixtures = instances()
    fixture_path = out/'interval_norm_instances.json'
    fixture_path.write_text(json.dumps(fixtures,indent=2)+'\n')
    records,example = [],None
    for instance in fixtures:
        curve,target = read_instance(instance)
        r = curve.order
        cases = []
        for kind,lower,upper in (('full',0,r-1),('first_half',0,(r-1)//2-1),('last_third',2*r//3,r-1)):
            runs = [solve_interval_norm(curve,target,lower,upper,max_seconds=args.search_ms/1000)
                    for _ in range(args.repeats)]
            cases.append(dict(kind=kind,lower=lower,upper=upper,runs=runs))
        # Baselines run only after all independent norm queries. Their scalar
        # answers validate outcomes; no reference label enters the norm solver.
        baseline = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            result = bsgs(curve,target)
            result['seconds'] = time.perf_counter()-started
            baseline.append(result)
        if len({row['scalar'] for row in baseline})!=1:
            raise AssertionError('baseline disagreement')
        scalar = baseline[0]['scalar']
        for case in cases:
            expected = case['lower']<=scalar<=case['upper']
            for result in case['runs']:
                if result['status']=='unknown':
                    continue
                if result['interval_membership']!=expected:
                    raise AssertionError('interval decision disagrees with independent reference')
                if expected:
                    verify_certificate(curve,target,result['certificate'])
                    if result['certificate']['scalar']!=scalar:
                        raise AssertionError('incorrect scalar certificate')
                if result['polynomial_roots']>=2 and result['index_records']**2<2*result['polynomial_roots']:
                    raise AssertionError('explicit record floor failed')
        full = cases[0]['runs'][0]
        if full['status']=='recovered':
            example = dict(full,curve=asdict(curve),target=target)
        records.append(dict(instance=instance,intervals=cases,baseline=baseline))
        print(f"r={r}, trial={instance['trial']}: "+', '.join(f"{case['kind']}={case['runs'][0]['status']}" for case in cases),flush=True)
    source = Path('build/sources/velusqrt-20200616.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from pinned square-root Velu paper')
    import flint
    runs = [run for row in records for case in row['intervals'] for run in case['runs']]
    report = dict(complete=True,status='square_root_interval_relation_baseline',trials=records,
                  instances_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  source=dict(url='https://velusqrt.isogeny.org/velusqrt-20200616.pdf',sha256=SOURCE_SHA256,
                              local_copy_verified=source.exists(),scope='Lemma 4.9 and Theorem 4.11'),
                  python_flint_version=flint.__version__,repeats=args.repeats,search_ms=args.search_ms,
                  recovered=sum(row['status']=='recovered' for row in runs),
                  absent=sum(row['status']=='absent' for row in runs),unknown=sum(row['status']=='unknown' for row in runs),
                  cost_scope='All norm timings include fresh curve/target validation, point records, '
                             'membership polynomial, target-dependent S3 product, gcd, lifting, and '
                             'certificate verification. BSGS independently includes its own setup and '
                             'verification. Fixture sampling and audit/reference checks are excluded '
                             'from both. Counts of stored index points exclude public points, polynomial '
                             'coefficients, and native workspace. Primality validation uses trial division '
                             'in this prototype; the arithmetic complexity statement assumes validated input. '
                             'The time limit is cooperative and cannot interrupt a native operation.',
                  conclusion='Zeros and witnesses are preserved, but the explicit I,J,K records already '
                             'cost at least sqrt(2m) for m polynomial roots (m>=2). Full coverage therefore '
                             'has square-root setup before polynomial work. No below-square-root result.')
    (out/'interval_norm_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    write_table(report,out/'interval_norm_benchmark_table.tex')
    if example:
        (out/'interval_norm_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
        (out/'interval_norm_instance.json').write_text(json.dumps({k:example[k] for k in ('curve','target')},indent=2)+'\n')
    print(f"{report['recovered']} recovered, {report['absent']} absent, {report['unknown']} unresolved runs",flush=True)


if __name__=='__main__':
    main()
