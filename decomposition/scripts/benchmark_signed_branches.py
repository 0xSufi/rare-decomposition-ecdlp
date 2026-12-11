#!/usr/bin/env python3
"""Compare charged branch specialization with joint F4 and generic baselines."""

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
from signed_power_oracle import solve_signed_powers
from toy_experiment import mul


WIDTHS = (6, 8)


def write_table(rows, path):
    lines = [r'\begin{tabular}{rrlll}', r'\toprule',
             r'$r$ & $w$ & Joint F4 & Smallest block & Largest block \\', r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        for width in WIDTHS:
            cells = []
            for method in ('s3-joint', 's3-branch-smallest', 's3-branch-largest'):
                selected = [row for row in rows if row['order'] == order
                            and row.get('window_bits') == width and row['method'] == method]
                solved = [row for row in selected if row['status'] == 'recovered']
                cells.append(f"{statistics.median(row['seconds'] for row in solved):.3g}"
                             if len(solved) == len(selected) else f'{len(solved)}/{len(selected)} solved')
            lines.append(f'{order:,} & {width} & '+' & '.join(cells)+r' \\')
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
        parser.error('positive search and per-query budgets required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    records, rows, example = [], [], None
    manifest = dict(complete=False, seed=args.seed, search_ms=args.search_ms, query_ms=args.query_ms,
                    widths=WIDTHS, shape='balanced', reverse=False, records=records,
                    timing='Full independent solve, including validation, window construction, '
                           'all attempted branches, process startup, root extraction, lifting, '
                           'and certificate checks. Target construction and repeated benchmark '
                           'verification are excluded. Joint F4 gets the full search budget '
                           'for its one process. Branches share that search-phase budget, '
                           'with an additional per-process cap. Initial setup is outside both '
                           'search budgets but included in reported full solve seconds.')

    def save():
        (out/'signed_branch_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
        write_csv(rows, out/'signed_branch_benchmark.csv')

    for curve in CURVES[2:]+LARGER_CURVES:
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
                row = dict(p=curve.p, order=curve.order, trial=trial, method=method, status='recovered',
                           verified=1, seconds=seconds, group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
            for width in WIDTHS:
                for branch in (None, 'smallest', 'largest'):
                    method = 's3-joint' if branch is None else 's3-branch-'+branch
                    result = (solve_signed_powers(curve, target, window_bits=width,
                                                  timeout_ms=args.search_ms, binary=args.msolve)
                              if branch is None else
                              solve_signed_branches(curve, target, width, branch, args.search_ms,
                                                    args.query_ms, binary=args.msolve))
                    verified = result['status'] == 'recovered'
                    if verified:
                        if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                            raise AssertionError('wrong informative branch recovery')
                        verify_certificate(curve, target, result['certificate'])
                        if branch is not None and trial == 1:
                            example = dict(result, curve=asdict(curve), target=target)
                    row = dict(p=curve.p, order=curve.order, trial=trial, method=method,
                               window_bits=width, status=result['status'], verified=int(verified),
                               seconds=result['seconds'], setup_seconds=result['setup_seconds'],
                               group_additions=result['group_additions'], window_records=result['window_records'],
                               field_variables=result['field_variables'], s3_equations=result['s3_equations'],
                               models=len(result['models']))
                    if branch is not None:
                        for key in ('search_seconds', 'branch_variable', 'branch_bits', 'branches_total',
                                    'branches_tried', 'excluded_branches', 'unknown_branches'):
                            row[key] = result[key]
                    rows.append(row)
                    records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                    save()
            print(f'r={curve.order}, trial={trial}: completed six algebraic profiles', flush=True)
    if example is None:
        raise AssertionError('no verified branch certificate for a random target')
    manifest['complete'] = True
    save()
    (out/'signed_branch_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'signed_branch_instance.json').write_text(json.dumps({key: example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'signed_branch_benchmark_table.tex')
    print(f"saved V=1 certificate at order {example['curve']['order']}, "
          f"width={example['window_bits']}, branch={example['branch']}", flush=True)


if __name__ == '__main__':
    main()
