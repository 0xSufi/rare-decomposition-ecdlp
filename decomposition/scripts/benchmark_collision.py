#!/usr/bin/env python3
"""Paired public-input relation-walk and BSGS benchmarks, with full setup costs."""

import argparse
import csv
from dataclasses import asdict
import json
from math import isqrt
from pathlib import Path
import random
import statistics
import time

from collision_oracle import solve_collision
from relation_oracle import Curve, CURVES, bsgs
from toy_experiment import mul


# These additional cofactor-one curves were found by counting square roots.
# Their prime group orders are independently certified by rG=O and Hasse's
# interval containing only one multiple of r; no point-counting package is
# needed to reproduce or validate the benchmark.
LARGER_CURVES = (
    Curve(1048573, 1, 14, 1048193, (1, 1048569)),
    Curve(8388593, 1, 11, 8386921, (0, 5427114)),
)


def write_table(rows, path):
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$r$ & Rho calls & BSGS calls & Rho records & BSGS records \\", r"\midrule"]
    for order in sorted({r['order'] for r in rows}):
        selected = [r for r in rows if r['order'] == order]
        values = [statistics.median(r[field] for r in selected if r['method'] == method)
                  for field in ('group_additions', 'search_state_point_records')
                  for method in ('rho', 'bsgs')]
        lines.append(f"{order:,} & "+" & ".join(f"{v:,.0f}" for v in values)+r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--partitions', type=int, default=16)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    if args.trials < 1 or args.partitions < 2:
        parser.error('positive trials and at least two partitions required')
    rows, details, example = [], [], None
    for curve in CURVES+LARGER_CURVES:
        radius = isqrt(4*curve.p)
        assert ((curve.p+1-radius+curve.order-1)//curve.order
                == (curve.p+1+radius)//curve.order == 1)
        for trial in range(args.trials):
            seed = args.seed+curve.order*1000+trial
            secret = random.Random(seed).randrange(curve.order)
            target = mul(secret, curve.generator, curve.p, curve.a)
            for method in ('rho', 'bsgs'):
                start = time.perf_counter()
                result = (solve_collision(curve, target, seed=seed, partitions=args.partitions,
                                          max_steps=100*isqrt(curve.order)+1000)
                          if method == 'rho' else bsgs(curve, target))
                seconds = time.perf_counter()-start
                if method == 'rho':
                    if result['status'] != 'recovered':
                        raise AssertionError(f"incomplete benchmark: {curve.order}, {trial}, {result['reason']}")
                    scalar = result['certificate']['scalar']
                    records = result['search_state_point_records']
                    if curve == LARGER_CURVES[-1] and example is None and result['recovery_source'] == 'walk_collision':
                        example = dict(result, curve=asdict(curve), target=target)
                else:
                    scalar = result['scalar']
                    # Baby table plus current giant-step point and stride.
                    records = result['oracle_peak_point_records']+2
                if scalar != secret:
                    raise AssertionError('scalar recovery failed')
                row = dict(p=curve.p, order=curve.order, trial=trial, seed=seed, method=method,
                           verified=1, seconds=seconds, group_additions=result['group_additions'],
                           search_state_point_records=records, walk_steps=result.get('walk_steps', 0),
                           walks_started=result.get('walks_started', 0),
                           zero_denominators=result.get('zero_denominators', 0),
                           recovery_source=result.get('recovery_source', 'bsgs'))
                row.update(result['counts'])
                rows.append(row)
                details.append(dict(curve=asdict(curve), target=target, measurement=row, result=result))
        selected = [r for r in rows if r['order'] == curve.order]
        print(f"r={curve.order}: "+", ".join(
            f"{method} {statistics.median(r['group_additions'] for r in selected if r['method']==method):g} calls"
            for method in ('rho', 'bsgs')), flush=True)
    if example is None:
        raise AssertionError('no walk-collision example on the largest curve')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out/'collision_benchmark.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out/'collision_benchmark.json').write_text(json.dumps(dict(complete=True, records=details), indent=2)+'\n')
    (out/'collision_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'collision_instance.json').write_text(json.dumps({k: example[k] for k in ('curve', 'target')}, indent=2)+'\n')
    write_table(rows, out/'collision_benchmark_table.tex')
    print(f"verified {len(rows)//2} public-input targets with both methods")


if __name__ == '__main__':
    main()
