#!/usr/bin/env python3
"""Charge Boolean encoding, native compilation, and verified scalar recovery."""

import argparse
from dataclasses import asdict
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from benchmark_signed_powers import write_csv
from collision_oracle import solve_collision
from counted_power_oracle import solve_counted_powers
from relation_oracle import CURVES, Curve, bsgs, verify_certificate
from toy_experiment import mul


def write_table(rows, path):
    lines = [r'\begin{tabular}{rrlllll}', r'\toprule',
             r'$r$ & Solved & Full seconds & Setup seconds & DAG nodes & BSGS & Rho \\',
             r'\midrule']
    for order in sorted({row['order'] for row in rows}):
        selected = [row for row in rows if row['order'] == order]
        counted = [row for row in selected if row['method'] == 'd4']
        solved = [row for row in counted if row['status'] == 'recovered']
        nodes = sorted({row['dnnf_nodes'] for row in solved})
        baseline = [statistics.median(row['seconds'] for row in selected if row['method'] == method)
                    for method in ('bsgs', 'rho')]
        lines.append(f'{order:,} & {len(solved)}/{len(counted)} & '
                     f"{statistics.median(row['seconds'] for row in counted):.3g} & "
                     f"{statistics.median(row['setup_seconds'] for row in counted):.3g} & "
                     + (','.join(map(str, nodes)) if nodes else '--') + ' & '
                     + ' & '.join(f'{seconds:.3g}' for seconds in baseline) + r' \\')
    path.write_text('\n'.join(lines + [r'\bottomrule', r'\end{tabular}'])+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--d4')
    args = parser.parse_args()
    if args.query_ms < 1 or args.memory_mb < 128:
        parser.error('positive native time budget and at least 128 MiB required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, records, example = [], [], None
    manifest = dict(complete=False, seed=args.seed, query_ms=args.query_ms,
                    memory_mb=args.memory_mb, records=records,
                    target_selection='37 mod r and one seeded random nonzero scalar per curve',
                    timing='Full independent solve including validation, Boolean circuit and CNF '
                           'construction, native compilation, DAG parsing, and certificate checks. '
                           'Native wall and address-space budgets do not cap Python setup, which '
                           'is measured separately and included in total time. Target generation '
                           'and repeated benchmark verification excluded. BSGS and rho measured '
                           'once per target; d4 uses both balanced and chain trees.')

    def save():
        (out/'counted_power_benchmark.json').write_text(json.dumps(manifest, indent=2)+'\n')
        write_csv(rows, out/'counted_power_benchmark.csv')

    curves = (Curve(5, 2, 1, 7, (0, 1)), Curve(13, 0, 2, 19, (1, 4)),
              Curve(31, 0, 3, 43, (1, 2))) + CURVES[:3]
    for curve in curves:
        seed = args.seed+curve.order*1000
        for trial, scalar in enumerate((37 % curve.order, random.Random(seed).randrange(1, curve.order))):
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
                result = solve_counted_powers(curve, target, shape, args.query_ms,
                                             args.memory_mb, binary=args.d4)
                verified = result['status'] == 'recovered'
                if verified:
                    if result['certificate']['scalar'] != scalar or result['certificate']['V'] != 1:
                        raise AssertionError('wrong scalar or uninformative dependency')
                    verify_certificate(curve, target, result['certificate'])
                    if trial == 1 and shape == 'balanced':
                        example = dict(result, curve=asdict(curve), target=target)
                row = dict(order=curve.order, p=curve.p, trial=trial, method='d4', shape=shape,
                           status=result['status'], verified=int(verified), reason=result['reason'])
                for key in ('seconds', 'setup_seconds', 'query_seconds', 'decode_seconds',
                            'input_bits', 'cnf_variables', 'cnf_clauses', 'cnf_bytes',
                            'model_count', 'dnnf_nodes', 'dnnf_bytes', 'group_additions'):
                    row[key] = result.get(key)
                rows.append(row)
                records.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
                save()
            print(f'r={curve.order}, trial={trial}: counted-tree profiles complete', flush=True)
    if example is None:
        raise AssertionError('no verified counted-tree certificate for a random target')
    manifest['complete'] = True
    save()
    (out/'counted_power_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'counted_power_instance.json').write_text(json.dumps(
        {key:example[key] for key in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'counted_power_benchmark_table.tex')
    print(f"saved counted-tree V=1 certificate at order {example['curve']['order']}", flush=True)


if __name__ == '__main__':
    main()
