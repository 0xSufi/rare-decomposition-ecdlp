#!/usr/bin/env python3
"""Paired three-block recovery with F4, norm/gcd, point scanning, BSGS, and rho."""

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
from signed_branch_oracle import solve_signed_branches
from toy_experiment import mul


def write_table(rows, path):
    lines = [r'\begin{tabular}{rllllll}', r'\toprule',
             r'$r$ & Tree & F4 & Norm/gcd & Point scan & BSGS & Rho \\', r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        for shape in ('balanced', 'chain'):
            cells = []
            for method in ('f4', 'norm', 'scan', 'bsgs', 'rho'):
                selected = [row for row in rows if row['order'] == order and row['method'] == method
                            and row.get('shape', shape) == shape]
                solved = [row for row in selected if row['status'] == 'recovered']
                cells.append(f"{statistics.median(row['seconds'] for row in solved):.3g}"
                             if len(solved) == len(selected) else f'{len(solved)}/{len(selected)} solved')
            lines.append(f'{order:,} & {shape} & '+' & '.join(cells)+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search-ms', type=int, default=2000)
    parser.add_argument('--query-ms', type=int, default=250)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--msolve')
    args = parser.parse_args()
    if args.search_ms < 1 or args.query_ms < 1:
        parser.error('positive search and query budgets required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, records, example = [], [], None
    manifest = dict(complete=False, seed=args.seed, search_ms=args.search_ms, query_ms=args.query_ms,
                    window_bits=8, branch='root', reverse=False, records=records,
                    timing='Full independent solve, including public-input validation, block tables, '
                           'polynomial setup, all signed branches, search, and certificate checks. '
                           'Target generation and repeated benchmark verification excluded. '
                           'F4 query limits kill/reap their process; norm and scan use cooperative '
                           'checkpoints, including a check after the native gcd. '
                           'BSGS and rho are measured once per target and repeated in the two table rows.')

    def save():
        (out/'norm_search_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
        write_csv(rows, out/'norm_search_benchmark.csv')

    for curve in CURVES[-1:]+LARGER_CURVES:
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
                    raise AssertionError('baseline recovered the wrong scalar')
                row = dict(order=curve.order, p=curve.p, trial=trial, method=method,
                           status='recovered', verified=1, seconds=seconds,
                           group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
            for shape in ('balanced', 'chain'):
                for backend in ('f4', 'norm', 'scan'):
                    result = solve_signed_branches(curve, target, 8, 'root', args.search_ms,
                                                   args.query_ms, shape=shape, binary=args.msolve,
                                                   backend=backend)
                    verified = result['status'] == 'recovered'
                    if verified:
                        if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                            raise AssertionError('wrong scalar or uninformative dependency')
                        verify_certificate(curve, target, result['certificate'])
                        if backend == 'norm' and shape == 'balanced' and trial == 1:
                            example = dict(result, curve=asdict(curve), target=target)
                    row = dict(order=curve.order, p=curve.p, trial=trial, method=backend, shape=shape,
                               status=result['status'], verified=int(verified))
                    for key in ('seconds', 'setup_seconds', 'search_seconds', 'window_records',
                                'field_variables', 's3_equations', 'group_additions', 'branches_tried',
                                'excluded_branches', 'unknown_branches'):
                        row[key] = result[key]
                    for key in ('quadratic_factors', 'product_multiplications', 'gcd_calls', 'point_trials'):
                        row[key] = sum(query.get(key, 0) for query in result['queries'])
                    rows.append(row)
                    records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                    save()
            print(f'r={curve.order}, trial={trial}: three pair-search backends complete', flush=True)
    if example is None:
        raise AssertionError('no verified norm certificate for a random target')
    manifest['complete'] = True
    save()
    (out/'norm_search_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'norm_search_instance.json').write_text(json.dumps({key: example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'norm_search_benchmark_table.tex')
    print(f"saved norm V=1 certificate at order {example['curve']['order']}", flush=True)


if __name__ == '__main__':
    main()
