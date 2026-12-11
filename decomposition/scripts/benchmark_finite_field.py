#!/usr/bin/env python3
"""Compare native-field S3 solving on the frozen bit-vector benchmark queries."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

from collision_oracle import solve_collision
from finite_field_oracle import FiniteFieldOracle, PROFILES, solve_finite_field
from relation_oracle import Arithmetic, CURVES, FourSumOracle, bsgs, read_instance
from s3_common import IntervalBase
from toy_experiment import mul


def write_csv(rows, path):
    if not rows:
        return
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(rows, path):
    lines = [r'\begin{tabular}{rrrrr}', r'\toprule',
             r'$p$ & Width & GB polynomial & Split polynomial & GB branching \\', r'\midrule']
    for p, width in sorted({(r['p'], r['width']) for r in rows}):
        cells = []
        for profile in PROFILES:
            selected = [r for r in rows if (r['p'], r['width'], r['profile']) == (p, width, profile)]
            cells.append(f"{sum(r['status'] != 'unknown' for r in selected)}/{len(selected)}")
        lines.append(f'{p:,} & {width} & '+' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/s3_benchmark.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--query-ms', type=int, default=1500)
    parser.add_argument('--cvc5')
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error('positive timeout required')
    data = json.loads(args.source.read_text())
    if not data.get('complete'):
        parser.error('frozen source benchmark is incomplete')
    source = [r for r in data['records'] if r['encoding'] == 'fold']
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    destination = out/'finite_field_benchmark.json'
    destination.write_text(json.dumps(dict(complete=False, records=[]))+'\n')
    rows, details, references = [], [], {}
    for record in source:
        curve, target = read_instance(record)
        bases = tuple(IntervalBase(**b) for b in record['intervals'])
        key = (curve.p, tuple(bases))
        if key not in references:
            expanded = [base.representatives(curve) for base in bases]
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            references[key] = FourSumOracle(Arithmetic(curve), signed, 'table')
        reference = references[key]
        truth = 'sat' if reference.decompose(target) is not None else 'unsat'
        if truth != record['truth']:
            raise AssertionError('frozen target does not match current independent reference')
        for profile in PROFILES:
            oracle = FiniteFieldOracle(curve, bases, profile, args.query_ms, record['seed'], args.cvc5)
            result = oracle.decompose(target)
            if result['status'] != 'unknown' and result['status'] != truth:
                raise AssertionError('native solver contradicts exhaustive signed sums')
            row = dict(p=curve.p, order=curve.order, width=record['width'], seed=record['seed'],
                       profile=profile, target_kind=record['target_kind'], truth=truth, status=result['status'],
                       verified=int(result['status'] == truth), query_ms_budget=args.query_ms,
                       wall_timeout_seconds=oracle.wall_timeout_seconds, query_seconds=result['seconds'],
                       build_seconds=oracle.metadata['build_seconds'], leaf_bits=oracle.metadata['leaf_bits'],
                       formula_bytes=result['formula_bytes'], field_conflicts=result['field_conflicts'],
                       exact_coverage=len(reference.table)/curve.order, previous_fold_status=record['status'],
                       previous_fold_seconds=record['query_seconds'], cvc5_version=oracle.metadata['cvc5_version'])
            rows.append(row)
            details.append(dict(row, curve=asdict(curve), target=target,
                                intervals=record['intervals'], result=result))
            write_csv(rows, out/'finite_field_benchmark.csv')
            print(f"p={curve.p} width={record['width']} {record['target_kind']} {profile}: "
                  f"{result['status']}, {result['seconds']:.3f}s", flush=True)
    destination.write_text(json.dumps(dict(complete=True, records=details), indent=2)+'\n')
    write_table(rows, out/'finite_field_benchmark_table.tex')
    recoveries, example = [], None
    for curve in CURVES[:3]:
        target = mul(37, curve.generator, curve.p, curve.a)
        report = solve_finite_field(curve, target, width=int(curve.order**.2), timeout_ms=args.query_ms,
                                    max_attempts=150, binary=args.cvc5)
        if report['status'] == 'recovered' and report['certificate']['scalar'] != 37:
            raise AssertionError('wrong recovered scalar')
        report.update(curve=asdict(curve), target=target)
        start = time.perf_counter()
        baby = bsgs(curve, target)
        baby['seconds'] = time.perf_counter()-start
        rho = solve_collision(curve, target)
        if baby['scalar'] != 37 or rho['certificate']['scalar'] != 37:
            raise AssertionError('generic baseline failed')
        recoveries.append(dict(curve=asdict(curve), target=target, finite_field=report, bsgs=baby, rho=rho))
        if curve.p == 2039 and report['status'] == 'recovered' and report['recovery_source'] == 's3_dependency':
            example = report
        print(f"recovery p={curve.p}: {report['status']}, {report['s3_hits']} hits, {report['seconds']:.3f}s", flush=True)
    (out/'finite_field_recovery.json').write_text(json.dumps(recoveries, indent=2)+'\n')
    if example is None:
        raise AssertionError('no S3-derived certificate for the recorded order-2113 example')
    (out/'finite_field_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'finite_field_instance.json').write_text(json.dumps({k:example[k] for k in ('curve','target')}, indent=2)+'\n')
    print(f"decisive {sum(r['verified'] for r in rows)}/{len(rows)}; verified public-input k=37")


if __name__ == '__main__':
    main()
