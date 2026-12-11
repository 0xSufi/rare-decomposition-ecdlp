#!/usr/bin/env python3
"""Reuse verified algebraic pair tables, then solve the target's two-variable S3.

Preprocessing and O(W**2) pair records are explicit. This is an experimental
coordinate oracle, not a sub-square-root ECDLP algorithm or a succinct oracle.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

if __package__:
    from .elimination_oracle import (EliminationOracle, format_polynomial, interval_polynomial,
                                     rational_models, run_msolve, s3_terms)
    from .relation_oracle import Arithmetic, read_instance, s3, square_root
    from .s3_common import collect_s3_relations, lift_s3
else:
    from elimination_oracle import (EliminationOracle, format_polynomial, interval_polynomial,
                                    rational_models, run_msolve, s3_terms)
    from relation_oracle import Arithmetic, read_instance, s3, square_root
    from s3_common import collect_s3_relations, lift_s3


def roots_polynomial(roots, p):
    """Balanced product tree; no loop over the field or a four-leaf tuple space."""
    from flint import nmod_poly
    polynomials = [nmod_poly([-root, 1], p) for root in sorted(roots)]
    while len(polynomials) > 1:
        polynomials = [polynomials[i]*polynomials[i+1] if i+1 < len(polynomials)
                       else polynomials[i] for i in range(0, len(polynomials), 2)]
    return polynomials[0] if polynomials else nmod_poly([1], p)


def pair_witness(curve, bases, model, arithmetic):
    """Reject twist pairs and independently validate every retained rational pair."""
    x, y, t = model['x0'], model['x1'], model['t0']
    if not bases[0].contains_x(x) or not bases[1].contains_x(y):
        raise AssertionError('pair model violates leaf membership')
    if s3(curve, x, y, t) != 0:
        raise AssertionError('pair model violates S3')
    arithmetic.tick('sqrt_calls')
    middle_y = square_root(t**3+curve.a*t+curve.b, curve.p)
    if middle_y is None:
        return None
    if middle_y == 0:
        raise AssertionError('unexpected rational two-torsion')
    points = []
    for leaf in (x, y):
        arithmetic.tick('sqrt_calls')
        ordinate = square_root(leaf**3+curve.a*leaf+curve.b, curve.p)
        if ordinate is None or ordinate == 0:
            raise AssertionError('pair violates rational-anchor implication')
        points.append((leaf, ordinate))
    for right in (points[1], arithmetic.neg(points[1])):
        total = arithmetic.add(points[0], right)
        if total is not None and total[0] == t:
            return (x, y)
    raise AssertionError('pair does not lift to the recorded middle coordinate')


class SplitEliminationOracle(EliminationOracle):
    def __init__(self, curve, bases, timeout_ms=2000, seed=73, binary=None, setup_ms=2000):
        start = time.perf_counter()
        if setup_ms < 1:
            raise ValueError('positive per-half preprocessing budget required')
        super().__init__(curve, bases, timeout_ms, seed, binary)
        self.parts, self.middle_equations, self.ready = [], [], False
        self.metadata.update(engine='msolve-f4-split', preprocessing=[], pair_records=0,
                             setup_ms_per_half=setup_ms, setup_status='incomplete',
                             preprocessing_s3_equations=2, query_s3_equations=1,
                             pair_membership_setup='balanced polynomial products')
        for side in range(2):
            part_start = time.perf_counter()
            leaf_bases = self.bases[2*side:2*side+2]
            equations = [interval_polynomial(base, i, curve.p) for i, base in enumerate(leaf_bases)]
            equations.append(format_polynomial(s3_terms(curve, ('x0', 'x1', 't0')), curve.p))
            source = 'x0,x1,t0\n'+str(curve.p)+'\n'+',\n'.join(equations)+'\n'
            result = run_msolve(self.binary, source, curve.p, ('x0', 'x1', 't0'), setup_ms/1000, seed)
            detail = {key:result[key] for key in ('status', 'reason', 'formula_bytes', 'statistics')}
            detail.update(side=side, seconds=time.perf_counter()-part_start)
            self.metadata['preprocessing'].append(detail)
            if result['status'] == 'unknown':
                self.metadata.update(setup_status='unknown', build_seconds=time.perf_counter()-start)
                return
            param = result['parametrization']
            models = rational_models(param, curve.p)
            arithmetic, pairs, twist_pairs = Arithmetic(curve), {}, 0
            for model in models:
                witness = pair_witness(curve, leaf_bases, model, arithmetic)
                if witness is None:
                    twist_pairs += 1
                else:
                    t = model['t0']
                    pairs[t] = min(pairs.get(t, witness), witness)
            self.parts.append(pairs)
            polynomial = roots_polynomial(pairs, curve.p)
            terms = {}
            for exponent, coefficient in enumerate(polynomial):
                powers = [0]*6
                powers[4+side] = exponent
                terms[tuple(powers)] = int(coefficient)
            self.middle_equations.append(format_polynomial(terms, curve.p))
            detail.update(status='complete', algebraic_degree=param['degree'] if param else 0,
                          rational_models=len(models), twist_models=twist_pairs, pair_records=len(pairs),
                          validation_counts=dict(arithmetic.counts), seconds=time.perf_counter()-part_start)
            self.metadata['pair_records'] += len(pairs)
        self.ready = True
        self.metadata.update(setup_status='complete', build_seconds=time.perf_counter()-start,
                             middle_degrees=list(map(len, self.parts)))

    def formula(self, target):
        if target is None:
            raise ValueError('identity targets belong in the relation collector')
        if not self.curve.contains(target):
            raise ValueError('target is off curve')
        if not self.ready:
            raise RuntimeError('pair preprocessing is incomplete')
        top = format_polynomial(s3_terms(self.curve, ('t0', 't1', target[0])), self.curve.p)
        return 't0,t1\n'+str(self.curve.p)+'\n'+',\n'.join(self.middle_equations+[top])+'\n'

    def decompose(self, target):
        start = time.perf_counter()
        if not self.ready:
            return dict(status='unknown', reason='preprocessing_timeout', points=None, abscissae=None,
                        middle=None, seconds=time.perf_counter()-start, statistics={}, formula_bytes=0,
                        parametrization=None)
        source = self.formula(target)
        result = run_msolve(self.binary, source, self.curve.p, ('t0', 't1'), self.timeout_seconds, self.seed)
        result.update(points=None, abscissae=None, middle=None)
        if result['status'] == 'unknown':
            result['seconds'] = time.perf_counter()-start
            return result
        param = result['parametrization']
        models = rational_models(param, self.curve.p)
        witnesses = []
        for model in models:
            middle = [model['t0'], model['t1']]
            if any(t not in self.parts[i] for i, t in enumerate(middle)):
                raise AssertionError('target model violates pair membership')
            abscissae = list(self.parts[0][middle[0]])+list(self.parts[1][middle[1]])
            witness = lift_s3(self.curve, self.bases, abscissae, middle, target)
            witnesses.append(dict(witness, abscissae=abscissae, middle=middle, model=model))
        result.update(status='sat' if models else 'unsat', rational_roots=len(models),
                      algebraic_degree=param['degree'] if param else 0)
        if witnesses:
            result.update(witnesses[0])
            result['verification_group_additions'] = sum(w['lift_group_additions'] for w in witnesses)
            result['verification_sqrt_calls'] = sum(w['sqrt_calls'] for w in witnesses)
        result['seconds'] = time.perf_counter()-start
        return result


def solve_split_elimination(curve, target, width=3, seed=73, timeout_ms=2000, max_attempts=5000,
                            max_unknowns=1, max_seeds=128, binary=None, setup_ms=2000):
    def factory(curve, bases, timeout_ms, seed):
        return SplitEliminationOracle(curve, bases, timeout_ms, seed, binary, setup_ms)
    return collect_s3_relations(curve, target, factory, width, seed, timeout_ms,
                                max_attempts, max_unknowns, max_seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=3)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--setup-ms', type=int, default=2000)
    parser.add_argument('--max-attempts', type=int, default=5000)
    parser.add_argument('--max-unknowns', type=int, default=1)
    parser.add_argument('--msolve')
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_split_elimination(curve, target, args.width, args.seed, args.query_ms,
                                     args.max_attempts, args.max_unknowns, binary=args.msolve,
                                     setup_ms=args.setup_ms)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:report.get(key) for key in ('status', 'reason', 's3_hits', 'rank', 'seconds')}))


if __name__ == '__main__':
    main()
