#!/usr/bin/env python3
"""Find a direct V=1 relation using a signed-power S3 tree over public points.

All scalars are covered; no factor-base search or relation-matrix collection
is needed. Discovering the signs is exactly a DLP search problem, and the F4
backend has no proved below-square-root bound. Its current field limit is 2**31.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import time

if __package__:
    from .elimination_oracle import (find_msolve, format_polynomial, rational_models, run_msolve, s3_terms)
    from .relation_oracle import Arithmetic, read_instance, s3, square_root, verify_certificate
    from .s3_common import validate_curve_domain
    from .split_elimination_oracle import roots_polynomial
else:
    from elimination_oracle import (find_msolve, format_polynomial, rational_models, run_msolve, s3_terms)
    from relation_oracle import Arithmetic, read_instance, s3, square_root, verify_certificate
    from s3_common import validate_curve_domain
    from split_elimination_oracle import roots_polynomial


@dataclass(frozen=True)
class Node:
    value: object
    lower: int
    upper: int
    left: object = None
    right: object = None

    @property
    def leaf(self):
        return self.left is None and self.right is None


def build_tree(points, target, shape='balanced'):
    if shape not in ('balanced', 'chain'):
        raise ValueError('unsupported tree shape')
    names, equations = [], []

    def build(lower, upper, root=False):
        if upper-lower == 1:
            return Node(points[lower][0], lower, upper)
        middle = (lower+upper)//2 if shape == 'balanced' else upper-1
        left, right = build(lower, middle), build(middle, upper)
        value = target[0] if root else f't{len(names)}'
        if not root:
            names.append(value)
        equations.append((left.value, right.value, value))
        return Node(value, lower, upper, left, right)

    tree = build(0, len(points), True)
    return tree, names, equations


def build_window_tree(arithmetic, points, target, width, shape='balanced'):
    """Contract only short contiguous blocks, charging each retained odd multiple."""
    if shape not in ('balanced', 'chain'):
        raise ValueError('unsupported tree shape')
    if not 1 < width < len(points):
        raise ValueError('window bits must lie between two and digits minus one')
    names, equations, windows, leaves = [], [], [], []
    for lower in range(0, len(points), width):
        upper = min(lower+width, len(points))
        length = upper-lower
        point, records = points[lower], {}
        step = arithmetic.add(point, point) if length > 1 else None
        for coefficient in range(1, 1 << length, 2):
            if point is None or point[0] in records:
                raise AssertionError('proper window has a zero or duplicate abscissa')
            records[point[0]] = (point, coefficient)
            if coefficient+2 < 1 << length:
                point = arithmetic.add(point, step)
        value = points[lower][0] if length == 1 else f'w{len(windows)}'
        if isinstance(value, str):
            names.append(value)
        windows.append(dict(lower=lower, upper=upper, value=value, records=records))
        leaves.append(Node(value, lower, upper))

    def build(lower, upper, root=False):
        if upper-lower == 1:
            return leaves[lower]
        middle = (lower+upper)//2 if shape == 'balanced' else upper-1
        left, right = build(lower, middle), build(middle, upper)
        value = target[0] if root else f't{len(names)}'
        if not root:
            names.append(value)
        equations.append((left.value, right.value, value))
        return Node(value, left.lower, right.upper, left, right)

    tree = build(0, len(leaves), True)
    return tree, names, equations, windows


def lift_tree(arithmetic, tree, points, target, model, windows=()):
    curve = arithmetic.curve
    signs = [0]*len(points)
    window_map = {window['lower']: window for window in windows}

    def abscissa(node):
        return node.value if isinstance(node.value, int) else model[node.value]

    def representative(node):
        if node.leaf:
            if node.lower in window_map:
                record = window_map[node.lower]['records'].get(abscissa(node))
                if record is None:
                    raise AssertionError('model violates signed-window membership')
                return record[0]
            return points[node.lower]
        x = abscissa(node)
        arithmetic.tick('sqrt_calls')
        y = square_root(x**3+curve.a*x+curve.b, curve.p)
        if y is None or y == 0:
            raise AssertionError('internal coordinate has no nonzero rational lift')
        return (x, min(y, -y % curve.p))

    def visit(node, prescribed):
        if prescribed is None or prescribed[0] != abscissa(node):
            raise AssertionError('tree model disagrees with its prescribed point')
        if node.leaf:
            point = representative(node)
            if node.lower in window_map:
                coefficient = window_map[node.lower]['records'][point[0]][1]
                if prescribed == arithmetic.neg(point):
                    coefficient = -coefficient
                elif prescribed != point:
                    raise AssertionError('invalid signed window point')
                length = node.upper-node.lower
                digit_string = (coefficient+(1 << length)-1)//2
                total = None
                for i in range(length):
                    sign = 1 if digit_string >> i & 1 else -1
                    signs[node.lower+i] = sign
                    power = points[node.lower+i]
                    total = arithmetic.add(total, power if sign == 1 else arithmetic.neg(power))
                if total != prescribed:
                    raise AssertionError('window signs disagree with their full point sum')
                return
            if prescribed == point:
                signs[node.lower] = 1
            elif prescribed == arithmetic.neg(point):
                signs[node.lower] = -1
            else:
                raise AssertionError('invalid signed power leaf')
            return
        if s3(curve, abscissa(node.left), abscissa(node.right), abscissa(node)):
            raise AssertionError('model violates an original S3 equation')
        left, right = representative(node.left), representative(node.right)
        for P in (left, arithmetic.neg(left)):
            for Q in (right, arithmetic.neg(right)):
                if arithmetic.add(P, Q) == prescribed:
                    visit(node.left, P)
                    visit(node.right, Q)
                    return
        raise AssertionError('S3 model cannot be coherently lifted to the target')

    visit(tree, target)
    scalar = sum(sign*(1 << i) for i, sign in enumerate(signs)) % curve.order
    if arithmetic.mul(scalar, curve.generator) != target:
        raise AssertionError('signed scalar does not reproduce the public target')
    return signs, scalar


def signed_certificate(curve, points, signs):
    scalar = sum(sign*(1 << i) for i, sign in enumerate(signs)) % curve.order
    # First row: Q = sum(sign_i P_i). Other rows: P_i = 2**i G.
    terms = [dict(weight=1, u=0, v=1, row=list(enumerate(signs)))]
    terms += [dict(weight=-sign % curve.order, u=(1 << i) % curve.order, v=0, row=[(i, 1)])
              for i, sign in enumerate(signs)]
    return dict(columns=points, U=-scalar % curve.order, V=1, scalar=scalar, terms=terms)


def solve_signed_powers(curve, target, shape='balanced', reverse=False, timeout_ms=2000, binary=None,
                        window_bits=1):
    start = time.perf_counter()
    if not 3 < curve.p < 2**31 or curve.order < 5 or timeout_ms < 1:
        raise ValueError('need 3 < p < 2**31, prime order at least 5, and a positive query budget')
    digits = (curve.order-1).bit_length()
    if not 1 <= window_bits < digits:
        raise ValueError('window bits must be positive and smaller than the scalar bit length')
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('input_validation'):
        validate_curve_domain(curve, arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError('invalid public target')
    report = dict(status='incomplete', reason='', certificate=None, information_rank_gain=0,
                  recovery_source=None, shape=shape, reverse=reverse, query_ms_budget=timeout_ms,
                  window_bits=window_bits, window_records=0, window_degrees=[],
                  points=[], models=[], signs=[], query=None)

    def finish():
        report.update(seconds=time.perf_counter()-start, group_additions=arithmetic.total_group_additions(),
                      counts=dict(arithmetic.counts))
        return report

    if target is None:
        certificate = dict(columns=[], U=0, V=1, scalar=0,
                           terms=[dict(weight=1, u=0, v=1, row=[])])
        verify_certificate(curve, target, certificate, arithmetic)
        report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                      recovery_source='identity_target')
        return finish()
    import flint
    executable = find_msolve(binary)
    version = subprocess.run([executable, '--version'], check=True, capture_output=True, text=True, timeout=5)
    points = [curve.generator]
    with arithmetic.phase('power_setup'):
        for _ in range(digits-1):
            points.append(arithmetic.add(points[-1], points[-1]))
    windows = []
    with arithmetic.phase('window_setup'):
        if window_bits == 1:
            tree, names, equations = build_tree(points, target, shape)
        else:
            tree, names, equations, windows = build_window_tree(arithmetic, points, target, window_bits, shape)
    if reverse:
        names.reverse()
    polynomials = []
    for window in windows:
        if isinstance(window['value'], str):
            terms = {}
            index = names.index(window['value'])
            for exponent, coefficient in enumerate(roots_polynomial(window['records'], curve.p)):
                powers = [0]*len(names)
                powers[index] = exponent
                terms[tuple(powers)] = int(coefficient)
            polynomials.append(format_polynomial(terms, curve.p, names))
    polynomials.extend(format_polynomial(s3_terms(curve, arguments, names), curve.p, names)
                       for arguments in equations)
    source = ','.join(names)+'\n'+str(curve.p)+'\n'+',\n'.join(polynomials)+'\n'
    report.update(points=points, digits=digits, field_variables=len(names), s3_equations=len(equations),
                  window_records=sum(len(window['records']) for window in windows),
                  window_degrees=[len(window['records']) for window in windows],
                  formula_bytes=len(source.encode()), formula_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  msolve_version=version.stdout.strip(),
                  flint_version=flint.__version__, setup_seconds=time.perf_counter()-start)
    query = run_msolve(executable, source, curve.p, names, timeout_ms/1000, 73)
    report['query'] = query
    if query['status'] == 'unknown':
        report['reason'] = query['reason']
        return finish()
    models = rational_models(query['parametrization'], curve.p)
    if (len(models) not in (1, 2) or query['parametrization'] is None
            or query['parametrization']['degree'] != len(models)):
        raise AssertionError('solver contradicts complete signed-power coverage or its model bound')
    candidates = []
    with arithmetic.phase('model_verification'):
        for model in models:
            candidates.append(lift_tree(arithmetic, tree, points, target, model, windows))
    if len({scalar for signs, scalar in candidates}) != 1:
        raise AssertionError('models disagree on the unique logarithm')
    certificate = signed_certificate(curve, points, candidates[0][0])
    with arithmetic.phase('certificate_verification'):
        verify_certificate(curve, target, certificate, arithmetic)
    report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                  recovery_source='signed_power_tree', models=models, signs=[signs for signs, _ in candidates])
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shape', choices=('balanced', 'chain'), default='balanced')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--window-bits', type=int, default=1,
                        help='contract blocks of this many binary leaves; setup grows exponentially in this width')
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--msolve')
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_signed_powers(curve, target, args.shape, args.reverse, args.query_ms, args.msolve,
                                 args.window_bits)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:report.get(key) for key in ('status', 'reason', 'digits', 'seconds')}))


if __name__ == '__main__':
    main()
