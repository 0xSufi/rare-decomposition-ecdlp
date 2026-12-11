#!/usr/bin/env python3
"""Charge pair preprocessing, check frozen queries, and compare full recoveries."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from benchmark_collision import LARGER_CURVES
from benchmark_elimination import write_csv
from collision_oracle import solve_collision
from relation_oracle import Arithmetic, CURVES, FourSumOracle, bsgs, read_instance, verify_certificate
from s3_common import IntervalBase, collect_s3_relations, lift_s3
from split_elimination_oracle import SplitEliminationOracle, solve_split_elimination
from toy_experiment import mul


class GroupPairComparison:
    """Ordinary full-point MITM, with identical interval sampling and collector."""
    def __init__(self, curve, bases, timeout_ms, seed):
        start = time.perf_counter()
        self.curve, self.bases, self.arithmetic = curve, bases, Arithmetic(curve)
        self.signed = [tuple(Q for P in base.representatives(curve)
                             for Q in (P, (P[0], -P[1] % curve.p))) for base in bases]
        self.oracle = FourSumOracle(self.arithmetic, self.signed, 'mitm')
        self.metadata = dict(engine='group-pair-scan', build_seconds=time.perf_counter()-start,
                             oracle_peak_point_records=self.oracle.peak_point_records)

    def decompose(self, target):
        start = time.perf_counter()
        indices = self.oracle.decompose(target)
        if indices is None:
            return dict(status='unsat', points=None, seconds=time.perf_counter()-start)
        points = [self.signed[i][j] for i, j in enumerate(indices)]
        middle = [self.arithmetic.add(*points[i:i+2])[0] for i in (0, 2)]
        abscissae = [P[0] for P in points]
        witness = lift_s3(self.curve, self.bases, abscissae, middle, target)
        return dict(witness, status='sat', abscissae=abscissae, middle=middle,
                    seconds=time.perf_counter()-start)


def verify_report(curve, target, report):
    if report['status'] == 'recovered':
        certificate = report['certificate']
        certificate['columns'] = [tuple(P) if P is not None else None for P in certificate['columns']]
        verify_certificate(curve, target, certificate)
        if certificate['scalar'] != 37:
            raise AssertionError('wrong benchmark logarithm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/elimination_benchmark.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--setup-ms', type=int, default=2000)
    parser.add_argument('--max-attempts', type=int, default=2000)
    parser.add_argument('--msolve')
    parser.add_argument('--reuse-recovery-dir', type=Path,
                        help='reverify saved split-recovery-P.json reports and preserve their measured times')
    args = parser.parse_args()
    if min(args.query_ms, args.setup_ms, args.max_attempts) < 1:
        parser.error('positive budgets required')
    source = json.loads(args.source.read_text())
    if not source.get('complete'):
        parser.error('incomplete source benchmark')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, details, cache = [], [], {}
    destination = out/'split_elimination_benchmark.json'
    destination.write_text(json.dumps(dict(complete=False, records=[]))+'\n')
    for record in source['records']:
        curve, target = read_instance(record)
        bases = tuple(IntervalBase(**b) for b in record['intervals'])
        key = (curve.p, bases)
        if key not in cache:
            oracle = SplitEliminationOracle(curve, bases, args.query_ms, record['seed'],
                                             args.msolve, args.setup_ms)
            arithmetic = Arithmetic(curve)
            signed = [tuple(Q for P in b.representatives(curve)
                            for Q in (P, (P[0], -P[1] % curve.p))) for b in bases]
            reference = FourSumOracle(arithmetic, signed, 'table')
            if oracle.ready:
                for side in range(2):
                    expected = {arithmetic.add(P, Q)[0]
                                for P in signed[2*side] for Q in signed[2*side+1]}
                    if expected != set(oracle.parts[side]):
                        raise AssertionError('pair preprocessing is incomplete or incorrect')
            cache[key] = (oracle, reference)
        oracle, reference = cache[key]
        truth = 'sat' if reference.decompose(target) is not None else 'unsat'
        if truth != record['truth']:
            raise AssertionError('frozen reference mismatch')
        result = oracle.decompose(target)
        if result['status'] != 'unknown' and result['status'] != truth:
            raise AssertionError('split solver contradicts exhaustive sums')
        row = dict(p=curve.p, order=curve.order, width=record['width'], seed=record['seed'],
                   target_kind=record['target_kind'], truth=truth, status=result['status'],
                   verified=int(result['status'] == truth), build_seconds=oracle.metadata['build_seconds'],
                   query_seconds=result['seconds'], pair_records=oracle.metadata['pair_records'],
                   formula_bytes=result['formula_bytes'], previous_status=record['status'],
                   previous_query_seconds=record['query_seconds'])
        rows.append(row)
        details.append(dict(row, curve=asdict(curve), target=target, intervals=record['intervals'],
                            metadata=oracle.metadata, result=result,
                            pair_tables=[sorted(part.items()) for part in oracle.parts]))
        write_csv(rows, out/'split_elimination_benchmark.csv')
        print(f"p={curve.p} width={record['width']} {record['target_kind']}: "
              f"{result['status']}, setup {row['build_seconds']:.3f}s, query {result['seconds']:.4f}s", flush=True)
    destination.write_text(json.dumps(dict(complete=True, records=details), indent=2)+'\n')
    recoveries, example = [], None
    for curve in CURVES+LARGER_CURVES:
        target = mul(37, curve.generator, curve.p, curve.a)
        if args.reuse_recovery_dir:
            report = json.loads((args.reuse_recovery_dir/f'split-recovery-{curve.p}.json').read_text())
        else:
            report = solve_split_elimination(curve, target, width=int(curve.order**.2),
                                             timeout_ms=args.query_ms, setup_ms=args.setup_ms,
                                             max_attempts=args.max_attempts, binary=args.msolve)
        verify_report(curve, target, report)
        report.update(curve=asdict(curve), target=target)
        group = collect_s3_relations(curve, target, GroupPairComparison,
                                     width=int(curve.order**.2), max_attempts=args.max_attempts)
        verify_report(curve, target, group)
        start = time.perf_counter()
        baby = bsgs(curve, target)
        baby['seconds'] = time.perf_counter()-start
        rho = solve_collision(curve, target)
        verify_report(curve, target, rho)
        if baby['scalar'] != 37:
            raise AssertionError('BSGS returned the wrong scalar')
        entry = dict(curve=asdict(curve), target=target, split=report, group_mitm=group,
                     bsgs=baby, rho=rho, reused_split_timing=bool(args.reuse_recovery_dir))
        recoveries.append(entry)
        (out/'split_elimination_recovery.json').write_text(json.dumps(recoveries, indent=2)+'\n')
        if curve == LARGER_CURVES[-1] and report['status'] == 'recovered':
            example = report
        print(f"recovery r={curve.order}: {report['status']}, {report['seconds']:.3f}s split, "
              f"{group['seconds']:.3f}s MITM, {baby['seconds']:.4f}s BSGS", flush=True)
    if example is None or example['identity_relations'] or example['recovery_source'] != 's3_dependency':
        raise AssertionError('no S3-derived certificate on the largest benchmark curve')
    (out/'split_elimination_certificate.json').write_text(json.dumps(example, indent=2)+'\n')
    (out/'split_elimination_instance.json').write_text(json.dumps({k:example[k] for k in ('curve','target')}, indent=2)+'\n')
    table = [r'\begin{tabular}{rrrrrr}', r'\toprule',
             r'$r$ & Split (s) & MITM (s) & BSGS (s) & Queries & Pair records \\', r'\midrule']
    for entry in recoveries:
        r = entry['split']
        table.append(f"{entry['curve']['order']:,} & {r['seconds']:.3f} & "
                     f"{entry['group_mitm']['seconds']:.3f} & {entry['bsgs']['seconds']:.4f} & "
                     f"{len(r['queries']):,} & {r['pair_records']:,}"+r' \\')
    table += [r'\bottomrule', r'\end{tabular}']
    (out/'split_elimination_benchmark_table.tex').write_text('\n'.join(table)+'\n')
    print(f"decisive {sum(r['verified'] for r in rows)}/{len(rows)}; "
          f"recovered {sum(r['split']['status']=='recovered' for r in recoveries)}/{len(recoveries)}")


if __name__ == '__main__':
    main()
