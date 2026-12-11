#!/usr/bin/env python3
"""Measure short-block contraction without eliminating the two full halves."""

import argparse
from dataclasses import asdict
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from benchmark_collision import LARGER_CURVES
from benchmark_signed_powers import write_csv
from collision_oracle import solve_collision
from relation_oracle import CURVES, bsgs, verify_certificate
from signed_power_oracle import solve_signed_powers
from toy_experiment import mul


WIDTHS = (1, 3, 4, 5, 6)


def write_table(rows, path):
    lines = [r'\begin{tabular}{rlllll}', r'\toprule',
             r'$r$ & $w=1$ & $w=3$ & $w=4$ & $w=5$ & $w=6$ \\', r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        cells = []
        for width in WIDTHS:
            selected = [row for row in rows if row['order'] == order and row.get('window_bits') == width]
            solved = [row for row in selected if row['status'] == 'recovered']
            cells.append(f"{statistics.median(row['seconds'] for row in solved):.3g}"
                         if len(solved) == len(selected) else f'{len(solved)}/{len(selected)} solved')
        lines.append(f'{order:,} & '+' & '.join(cells)+r' \\')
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
    manifest = dict(complete=False, seed=args.seed, query_ms=args.query_ms, widths=WIDTHS,
                    shape='balanced', reverse=False, records=records,
                    timing='Full solve including validation, all window construction, process startup, '
                           'root extraction, coherent signed lifting, and certificate checks. '
                           'Target construction and repeated benchmark verification are excluded.')
    for curve in CURVES+LARGER_CURVES[:1]:
        seed = args.seed+curve.order*1000
        for trial, scalar in enumerate((37, random.Random(seed).randrange(1, curve.order))):
            target = mul(scalar, curve.generator, curve.p, curve.a)
            for method in ('bsgs', 'rho'):
                start = time.perf_counter()
                result = (bsgs(curve, target) if method == 'bsgs' else
                          solve_collision(curve, target, seed=seed+trial,
                                          max_steps=100*isqrt(curve.order)+1000))
                seconds = time.perf_counter()-start
                recovered = result['scalar'] if method == 'bsgs' else result['certificate']['scalar']
                if recovered != scalar:
                    raise AssertionError('baseline disagrees with the benchmark scalar')
                row = dict(p=curve.p, order=curve.order, trial=trial, method=method,
                           status='recovered', verified=1, seconds=seconds,
                           group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
            for width in WIDTHS:
                result = solve_signed_powers(curve, target, timeout_ms=args.query_ms,
                                             binary=args.msolve, window_bits=width)
                verified = result['status'] == 'recovered'
                if verified:
                    if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                        raise AssertionError('wrong informative windowed recovery')
                    verify_certificate(curve, target, result['certificate'])
                    if width == 6 and trial == 1:
                        example = dict(result, curve=asdict(curve), target=target)
                row = dict(p=curve.p, order=curve.order, trial=trial, method='s3-window',
                           window_bits=width, status=result['status'], verified=int(verified),
                           seconds=result['seconds'], setup_seconds=result['setup_seconds'],
                           query_seconds=result['query']['seconds'],
                           group_additions=result['group_additions'],
                           window_records=result['window_records'], field_variables=result['field_variables'],
                           s3_equations=result['s3_equations'], formula_bytes=result['formula_bytes'],
                           formula_sha256=result['formula_sha256'], models=len(result['models']))
                row.update(result['counts'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                (out/'signed_window_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
                write_csv(rows, out/'signed_window_benchmark.csv')
        selected = [row for row in rows if row['order'] == curve.order and row['method'] == 's3-window']
        print(f"r={curve.order}: {sum(row['verified'] for row in selected)}/{len(selected)} recovered", flush=True)
    if example is None:
        raise AssertionError('no verified six-bit-window certificate for a random target')
    manifest['complete'] = True
    (out/'signed_window_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'signed_window_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'signed_window_instance.json').write_text(json.dumps({key: example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'signed_window_benchmark_table.tex')
    print(f"saved V=1 certificate at order {example['curve']['order']}", flush=True)


if __name__ == '__main__':
    main()
