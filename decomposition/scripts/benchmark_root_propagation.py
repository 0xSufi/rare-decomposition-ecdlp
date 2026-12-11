#!/usr/bin/env python3
"""Compare the same root-adjacent block with and without full-point propagation."""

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


PROFILES = tuple((shape, mode) for shape in ('balanced', 'chain') for mode in ('root-x', 'root'))


def write_table(rows, path):
    lines = [r'\begin{tabular}{rrllll}', r'\toprule',
             r'$r$ & $w$ & Balanced $x$ & Balanced $Q\pm A$ & Chain $x$ & Chain $Q\pm A$ \\', r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        for width in (6, 8):
            cells = []
            for shape, mode in PROFILES:
                selected = [row for row in rows if row['order'] == order and row.get('window_bits') == width
                            and row.get('shape') == shape and row.get('branch') == mode]
                if all(row['status'] == 'unsupported' for row in selected):
                    cells.append('--')
                    continue
                solved = [row for row in selected if row['status'] == 'recovered']
                cell = (f"{statistics.median(row['seconds'] for row in solved):.3g}"
                        if len(solved) == len(selected) else f'{len(solved)}/{len(selected)} solved')
                if mode == 'root' and all(row['blocks'] == 2 for row in selected):
                    cell += r'$^{\dagger}$'
                cells.append(cell)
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
        parser.error('positive search and query budgets required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, records, example = [], [], None
    manifest = dict(complete=False, seed=args.seed, search_ms=args.search_ms, query_ms=args.query_ms,
                    widths=[6, 8], profiles=PROFILES, reverse=False, records=records,
                    timing='Full independent solve including validation, setup, all signed or unsigned '
                           'branches, residual-point construction, root extraction, and certificate checks. '
                           'Each method shares a search-phase budget across its branches, with a per-process '
                           'cap. Setup is outside that budget but included in full solve seconds. '
                           'Target construction and repeated benchmark verification are excluded.')

    def save():
        (out/'root_propagation_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
        write_csv(rows, out/'root_propagation_benchmark.csv')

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
                    raise AssertionError('wrong generic baseline scalar')
                row = dict(order=curve.order, p=curve.p, trial=trial, method=method,
                           status='recovered', verified=1, seconds=seconds,
                           group_additions=result['group_additions'])
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
            for width in (6, 8):
                blocks = ((curve.order-1).bit_length()+width-1)//width
                for shape, mode in PROFILES:
                    row = dict(order=curve.order, p=curve.p, trial=trial, method='s3-'+mode,
                               window_bits=width, shape=shape, branch=mode, blocks=blocks)
                    if shape == 'balanced' and blocks > 3:
                        result = dict(status='unsupported', reason='no root-adjacent block')
                        row.update(status='unsupported', verified=0)
                    else:
                        result = solve_signed_branches(curve, target, width, mode, args.search_ms,
                                                       args.query_ms, shape=shape, binary=args.msolve)
                        verified = result['status'] == 'recovered'
                        if verified:
                            if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                                raise AssertionError('wrong propagated scalar or informative coefficient')
                            verify_certificate(curve, target, result['certificate'])
                            if mode == 'root' and shape == 'balanced' and width == 8 and trial == 1:
                                example = dict(result, curve=asdict(curve), target=target)
                        row.update(status=result['status'], verified=int(verified),
                                   solver_queries=sum(q.get('engine') != 'constant' for q in result['queries']),
                                   constant_queries=sum(q.get('engine') == 'constant' for q in result['queries']),
                                   models=len(result['models']))
                        for key in ('seconds', 'setup_seconds', 'search_seconds', 'group_additions',
                                    'window_records', 'field_variables', 's3_equations', 'branch_lower',
                                    'branch_bits', 'branches_total', 'branches_tried',
                                    'excluded_branches', 'unknown_branches'):
                            row[key] = result[key]
                    rows.append(row)
                    records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                    save()
            print(f'r={curve.order}, trial={trial}: root profiles complete', flush=True)
    if example is None:
        raise AssertionError('no verified propagated random-target example')
    manifest['complete'] = True
    save()
    (out/'root_propagation_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'root_propagation_instance.json').write_text(json.dumps({key: example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'root_propagation_benchmark_table.tex')
    print(f"saved propagated V=1 certificate at order {example['curve']['order']}", flush=True)


if __name__ == '__main__':
    main()
