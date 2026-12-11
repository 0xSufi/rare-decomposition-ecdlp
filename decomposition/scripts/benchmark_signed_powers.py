#!/usr/bin/env python3
"""Public-input signed-power S3 recovery against paired generic baselines."""

import argparse
import csv
from dataclasses import asdict
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from benchmark_collision import LARGER_CURVES
from collision_oracle import solve_collision
from relation_oracle import CURVES, Curve, bsgs, verify_certificate
from signed_power_oracle import solve_signed_powers
from toy_experiment import mul


def write_csv(rows, path):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_table(rows, path):
    lines = [r'\begin{tabular}{rrrlll}', r'\toprule',
             r'$r$ & $m$ & Solved & S3 seconds & BSGS seconds & Rho seconds \\', r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        selected = [row for row in rows if row['order'] == order]
        algebraic = [row for row in selected if row['method'].startswith('s3-')]
        solved = [row for row in algebraic if row['status'] == 'recovered']
        span = (f"{min(row['seconds'] for row in solved):.3g}--"
                f"{max(row['seconds'] for row in solved):.3g}") if solved else 'unresolved'
        baseline = [statistics.median(row['seconds'] for row in selected if row['method'] == method)
                    for method in ('bsgs', 'rho')]
        lines.append(f'{order:,} & {(order-1).bit_length()} & {len(solved)}/{len(algebraic)} & '
                     +span+' & '+' & '.join(f'{seconds:.3g}' for seconds in baseline)+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--msolve')
    args = parser.parse_args()
    if args.query_ms < 1:
        parser.error('positive query budget required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    records, rows, example = [], [], None
    manifest = dict(complete=False, seed=args.seed, query_ms=args.query_ms, records=records,
                    target_selection='37 mod r and one seeded random nonzero scalar per curve',
                    timing='Full solve, including domain validation, setup, process startup, '
                           'root extraction, signed lifting, and certificate verification; '
                           'target construction and repeated benchmark verification excluded.')
    curves = (Curve(13, 0, 2, 19, (1, 4)),)+CURVES+LARGER_CURVES[:1]
    for curve in curves:
        seed = args.seed+curve.order*1000
        scalars = (37 % curve.order, random.Random(seed).randrange(1, curve.order))
        for trial, scalar in enumerate(scalars):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            for method in ('bsgs', 'rho'):
                start = time.perf_counter()
                result = (bsgs(curve, target) if method == 'bsgs' else
                          solve_collision(curve, target, seed=seed+trial,
                                          max_steps=100*isqrt(curve.order)+1000))
                seconds = time.perf_counter()-start
                recovered = result['scalar'] if method == 'bsgs' else result['certificate']['scalar']
                if recovered != scalar:
                    raise AssertionError('generic baseline disagrees with benchmark scalar')
                row = dict(order=curve.order, p=curve.p, trial=trial, method=method,
                           status='recovered', verified=1, seconds=seconds,
                           group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
            for shape in ('balanced', 'chain'):
                for reverse in (False, True):
                    result = solve_signed_powers(curve, target, shape, reverse,
                                                 args.query_ms, args.msolve)
                    verified = result['status'] == 'recovered'
                    if verified:
                        if (result['certificate']['scalar'] != scalar
                                or result['certificate']['V'] != 1
                                or result['recovery_source'] != 'signed_power_tree'):
                            raise AssertionError('incorrect informative signed-power result')
                        verify_certificate(curve, target, result['certificate'])
                        if trial == 1 and shape == 'balanced' and not reverse:
                            example = dict(result, curve=asdict(curve), target=target)
                    row = dict(order=curve.order, p=curve.p, trial=trial,
                               method=f"s3-{shape}-{'reverse' if reverse else 'forward'}",
                               status=result['status'], verified=int(verified), seconds=result['seconds'],
                               group_additions=result['group_additions'],
                               field_variables=result['field_variables'], s3_equations=result['s3_equations'],
                               formula_bytes=result['formula_bytes'], formula_sha256=result['formula_sha256'],
                               setup_seconds=result['setup_seconds'],
                               query_seconds=result['query']['seconds'], models=len(result['models']))
                    row.update(result['counts'])
                    rows.append(row)
                    records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                    (out/'signed_power_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
                    write_csv(rows, out/'signed_power_benchmark.csv')
        selected = [row for row in rows if row['order'] == curve.order and row['method'].startswith('s3-')]
        print(f"r={curve.order}: {sum(row['verified'] for row in selected)}/{len(selected)} S3 solves", flush=True)
    if example is None:
        raise AssertionError('no default-profile certificate for a random target')
    manifest['complete'] = True
    (out/'signed_power_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'signed_power_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'signed_power_instance.json').write_text(json.dumps({key: example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'signed_power_benchmark_table.tex')
    print(f"saved verified V=1 certificate on group order {example['curve']['order']}", flush=True)


if __name__ == '__main__':
    main()
