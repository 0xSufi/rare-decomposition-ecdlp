#!/usr/bin/env python3
"""Compare F4 search with frozen S3 queries and measure full public-input recovery."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from collision_oracle import solve_collision
from elimination_oracle import EliminationOracle, solve_elimination
from relation_oracle import Arithmetic, CURVES, FourSumOracle, bsgs, read_instance
from s3_common import random_intervals, IntervalBase
from toy_experiment import mul


def write_csv(rows, destination):
    with destination.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(rows, destination):
    lines = [r'\begin{tabular}{rrrrrr}', r'\toprule',
             r'$p$ & $W$ & Decided & Positive (s) & Absent (s) & Max. pairs \\', r'\midrule']
    for p, width in sorted({(r['p'], r['width']) for r in rows}):
        selected = [r for r in rows if (r['p'], r['width']) == (p, width)]
        cells = []
        for kind in ('positive', 'absent'):
            item = next((r for r in selected if r['target_kind'] == kind), None)
            cells.append('--' if item is None else (f"$>{item['query_ms_budget']/1000:g}$"
                          if item['status'] == 'unknown' else f"{item['query_seconds']:.3f}"))
        pairs = [r['pairs_reduced'] for r in selected if r['pairs_reduced'] is not None]
        pair_text = f'{max(pairs):,}' if pairs else '--'
        lines.append(f"{p:,} & {width} & {sum(r['verified'] for r in selected)}/{len(selected)} & "
                     +' & '.join(cells)+f" & {pair_text}"+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    destination.write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/s3_benchmark.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--msolve')
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error('positive query budget required')
    data = json.loads(args.source.read_text())
    if not data.get('complete'):
        parser.error('frozen source benchmark is incomplete')
    records = [dict(r, cohort='frozen') for r in data['records'] if r['encoding'] == 'fold']
    # Independent references are constructed outside all measured search calls.
    for curve, width in [(CURVES[2], 8), (CURVES[2], 10), (CURVES[2], 12),
                         (CURVES[3], 7), (CURVES[4], 10)]:
        rng = random.Random(73)
        for _ in range(128):
            bases = random_intervals(curve, width, rng)
            expanded = [b.representatives(curve) for b in bases]
            if all(expanded):
                break
        else:
            raise RuntimeError('no nonempty seed found')
        signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
        reference = FourSumOracle(Arithmetic(curve), signed, 'table')
        positive = next(P for P in reference.table if P is not None)
        absent = next((mul(i, curve.generator, curve.p, curve.a) for i in range(1, curve.order)
                       if mul(i, curve.generator, curve.p, curve.a) not in reference.table), None)
        for kind, target in [('positive', positive)]+([] if absent is None else [('absent', absent)]):
            records.append(dict(cohort='extended', curve=asdict(curve), target=target,
                                intervals=[asdict(b) for b in bases], width=width, seed=73,
                                target_kind=kind, truth='sat' if kind == 'positive' else 'unsat'))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, details, references = [], [], {}
    path = out/'elimination_benchmark.json'
    path.write_text(json.dumps(dict(complete=False, records=[]))+'\n')
    for record in records:
        curve, target = read_instance(record)
        bases = tuple(IntervalBase(**b) for b in record['intervals'])
        key = (curve.p, bases)
        if key not in references:
            expanded = [b.representatives(curve) for b in bases]
            signed = [tuple(Q for P in base for Q in (P, (P[0], -P[1] % curve.p))) for base in expanded]
            references[key] = FourSumOracle(Arithmetic(curve), signed, 'table')
        reference = references[key]
        truth = 'sat' if reference.decompose(target) is not None else 'unsat'
        if truth != record['truth']:
            raise AssertionError('reference disagrees with source')
        oracle = EliminationOracle(curve, bases, args.query_ms, record['seed'], args.msolve)
        result = oracle.decompose(target)
        if result['status'] != 'unknown' and result['status'] != truth:
            raise AssertionError('F4 contradicts exhaustive signed sums')
        row = dict(cohort=record['cohort'], p=curve.p, order=curve.order, width=record['width'],
                   seed=record['seed'], target_kind=record['target_kind'], truth=truth,
                   status=result['status'], verified=int(result['status'] == truth),
                   query_ms_budget=args.query_ms, query_seconds=result['seconds'],
                   build_seconds=oracle.metadata['build_seconds'], formula_bytes=result['formula_bytes'],
                   algebraic_degree=result.get('algebraic_degree'), rational_roots=result.get('rational_roots'),
                   pairs_reduced=result['statistics'].get('pairs_reduced'),
                   rows_reduced=result['statistics'].get('rows_reduced'),
                   max_pair_degree=result['statistics'].get('max_pair_degree'),
                   max_matrix_entries=result['statistics'].get('max_matrix_entries'),
                   exact_coverage=len(reference.table)/curve.order)
        rows.append(row)
        details.append(dict(row, curve=asdict(curve), target=target, intervals=record['intervals'],
                            metadata=oracle.metadata, result=result))
        write_csv(rows, out/'elimination_benchmark.csv')
        print(f"p={curve.p} width={record['width']} {record['target_kind']}: {result['status']}, "
              f"{result['seconds']:.3f}s", flush=True)
    path.write_text(json.dumps(dict(complete=True, records=details), indent=2)+'\n')
    write_table(rows, out/'elimination_benchmark_table.tex')
    recoveries, example = [], None
    for curve in CURVES:
        target = mul(37, curve.generator, curve.p, curve.a)
        report = solve_elimination(curve, target, width=int(curve.order**.2),
                                   timeout_ms=args.query_ms, max_attempts=100, binary=args.msolve)
        if report['status'] == 'recovered' and report['certificate']['scalar'] != 37:
            raise AssertionError('incorrect logarithm')
        report.update(curve=asdict(curve), target=target)
        start = time.perf_counter()
        baby = bsgs(curve, target)
        baby['seconds'] = time.perf_counter()-start
        rho = solve_collision(curve, target)
        if baby['scalar'] != 37 or rho['certificate']['scalar'] != 37:
            raise AssertionError('generic baseline failed')
        recoveries.append(dict(curve=asdict(curve), target=target, elimination=report, bsgs=baby, rho=rho))
        (out/'elimination_recovery.json').write_text(json.dumps(recoveries, indent=2)+'\n')
        if curve.p == 8191 and report['recovery_source'] == 's3_dependency':
            example = report
        print(f"recovery p={curve.p}: {report['status']}, {report['s3_hits']} hits, "
              f"{len(report['queries'])} queries, {report['seconds']:.3f}s", flush=True)
    if example is None:
        raise AssertionError('no S3-derived certificate for the order-8011 example')
    (out/'elimination_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'elimination_instance.json').write_text(json.dumps({k:example[k] for k in ('curve','target')}, indent=2)+'\n')
    print(f"decisive {sum(r['verified'] for r in rows)}/{len(rows)}; verified public-input k=37")


if __name__ == '__main__':
    main()
