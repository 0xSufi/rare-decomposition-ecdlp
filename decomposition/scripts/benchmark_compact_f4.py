#!/usr/bin/env python3
"""Test whether Boolean interval variables reduce target-anchored F4 search cost.

This is a measured encoding experiment, not a replacement scalar solver.
The independent MITM reference is never supplied to the polynomial engine.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import resource
import subprocess
import tempfile
import time

from benchmark_collision import LARGER_CURVES
from benchmark_elimination import write_csv
from elimination_oracle import (EliminationOracle, VARIABLES, format_polynomial,
                                parse_parametrization, rational_models, s3_terms, solver_statistics)
from relation_oracle import Arithmetic, FourSumOracle
from s3_common import lift_s3, random_intervals
from toy_experiment import mul


MODES = ('field-first', 'bits-first', 'interleaved', 'expanded')


def compact_formula(oracle, target, mode):
    curve, bases = oracle.curve, oracle.bases
    widths = [b.upper-b.lower for b in bases]
    if mode not in MODES or len(set(widths)) != 1 or widths[0] & (widths[0]-1):
        raise ValueError('one power-of-two width and a supported variable order required')
    if mode == 'expanded':
        return oracle.formula(target), []
    height = widths[0].bit_length()-1
    bits = [[f'b{i}{j}' for j in range(height)] for i in range(4)]
    all_bits = sum(bits, [])
    if mode == 'field-first':
        names = list(VARIABLES)+all_bits
    elif mode == 'bits-first':
        names = all_bits+list(VARIABLES)
    else:
        names = sum(([f'x{i}']+bits[i] for i in range(4)), [])+['t0', 't1']
    equations = []
    for i, base in enumerate(bases):
        equations += [f'{bit}^2+{curve.p-1}*{bit}' for bit in bits[i]]
        linear = [f'x{i}']
        if base.lower:
            linear.append(str(-base.lower % curve.p))
        linear += [f'{(-2**j) % curve.p}*{bit}' for j, bit in enumerate(bits[i])]
        equations.append('+'.join(linear))
    equations += [format_polynomial(s3_terms(curve, arguments), curve.p) for arguments in
                  (('x0', 'x1', 't0'), ('x2', 'x3', 't1'), ('t0', 't1', target[0]))]
    return ','.join(names)+'\n'+str(curve.p)+'\n'+',\n'.join(equations)+'\n', bits


def run_query(oracle, target, mode, memory_mb):
    start = time.perf_counter()
    source, bits = compact_formula(oracle, target, mode)
    result = dict(status='unknown', reason='', formula_bytes=len(source.encode()),
                  formula_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  variables=len(source.splitlines()[0].split(',')), statistics={}, models=[], witnesses=[])

    def limit_memory():
        budget = memory_mb*1024**2
        resource.setrlimit(resource.RLIMIT_AS, (budget, budget))

    with tempfile.TemporaryDirectory(prefix='ecdlp-compact-f4-') as directory:
        input_path, output_path = Path(directory)/'input.ms', Path(directory)/'output.ms'
        input_path.write_text(source)
        try:
            process = subprocess.run([oracle.binary, '-f', str(input_path), '-o', str(output_path),
                                      '-P', '2', '-l', '2', '-t', '1', '-v', '2', '--random-seed', str(oracle.seed)],
                                     capture_output=True, text=True, timeout=oracle.timeout_seconds,
                                     preexec_fn=limit_memory)
        except subprocess.TimeoutExpired as error:
            result.update(reason='wall_timeout', seconds=time.perf_counter()-start,
                          statistics=solver_statistics((error.stderr or b'').decode()))
            return result
        result['statistics'] = solver_statistics(process.stderr)
        if process.returncode or not output_path.is_file():
            result.update(reason='solver_error', returncode=process.returncode,
                          stderr_tail=process.stderr[-1000:], seconds=time.perf_counter()-start)
            return result
        parametrization = parse_parametrization(output_path.read_text(), oracle.curve.p)
    models = rational_models(parametrization, oracle.curve.p)
    for model in models:
        for i, leaf_bits in enumerate(bits):
            if any(model[bit] not in (0, 1) for bit in leaf_bits):
                raise AssertionError('invalid Boolean field variable')
            expected = oracle.bases[i].lower+sum((1 << j)*model[bit] for j, bit in enumerate(leaf_bits))
            if model[f'x{i}'] != expected:
                raise AssertionError('invalid interval-bit reconstruction')
        witness = lift_s3(oracle.curve, oracle.bases, [model[f'x{i}'] for i in range(4)],
                         [model[f't{i}'] for i in range(2)], target)
        result['witnesses'].append(witness)
    result.update(status='sat' if models else 'unsat', parametrization=parametrization,
                  models=models, seconds=time.perf_counter()-start)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', type=int, nargs='+', default=[2, 4, 8, 16, 32])
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    parser.add_argument('--msolve')
    args = parser.parse_args()
    if (min(args.query_ms, args.memory_mb, *args.widths) < 1 or args.seed < 0
            or any(width & (width-1) for width in args.widths)):
        parser.error('positive budgets, power-of-two widths and a nonnegative seed required')
    curve = LARGER_CURVES[0]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out/'compact_f4_benchmark.json'
    path.write_text(json.dumps(dict(complete=False, records=[]))+'\n')
    rows, records = [], []
    for width in args.widths:
        rng = random.Random(args.seed)
        for _ in range(128):
            bases = random_intervals(curve, width, rng)
            expanded = [base.representatives(curve) for base in bases]
            if all(expanded):
                break
        else:
            raise RuntimeError('could not find a nonempty seed')
        arithmetic = Arithmetic(curve)
        signed = [tuple(Q for P in part for Q in (P, (P[0], -P[1] % curve.p))) for part in expanded]
        reference = FourSumOracle(arithmetic, signed, 'mitm')
        positive = None
        for part in expanded:
            positive = arithmetic.add(positive, part[0])
        if positive is None:
            raise RuntimeError('selected positive target is the identity')
        absent = None
        for i in range(1, min(129, curve.order)):
            candidate = mul(i, curve.generator, curve.p, curve.a)
            if reference.decompose(candidate) is None:
                absent = candidate
                break
        oracle = EliminationOracle(curve, bases, args.query_ms, args.seed, args.msolve)
        for kind, target in [('positive', positive)]+([] if absent is None else [('absent', absent)]):
            truth = 'sat' if reference.decompose(target) is not None else 'unsat'
            for mode in MODES:
                result = run_query(oracle, target, mode, args.memory_mb)
                if result['status'] != 'unknown' and result['status'] != truth:
                    raise AssertionError('compact F4 disagrees with independent group sums')
                row = dict(p=curve.p, order=curve.order, width=width, seed=args.seed,
                           target_kind=kind, mode=mode, truth=truth, status=result['status'],
                           reason=result['reason'], query_seconds=result['seconds'],
                           query_ms_budget=args.query_ms, process_memory_mb_budget=args.memory_mb,
                           formula_bytes=result['formula_bytes'], variables=result['variables'],
                           max_pair_degree=result['statistics'].get('max_pair_degree'))
                rows.append(row)
                records.append(dict(row, curve=asdict(curve), target=target, intervals=[asdict(b) for b in bases],
                                    result=result, msolve_version=oracle.metadata['msolve_version'],
                                    flint_version=oracle.metadata['flint_version']))
                write_csv(rows, out/'compact_f4_benchmark.csv')
                print(f"width={width} {kind} {mode}: {result['status']}, {result['seconds']:.3f}s", flush=True)
    path.write_text(json.dumps(dict(complete=True, records=records), indent=2)+'\n')
    print(f"decisive {sum(row['status']!='unknown' for row in rows)}/{len(rows)}")


if __name__ == '__main__':
    main()
