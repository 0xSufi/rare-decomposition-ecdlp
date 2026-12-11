#!/usr/bin/env python3
"""Target-anchored S3 search by exact F4 elimination and prime-field root extraction.

This is an experimental oracle, not a below-square-root ECDLP algorithm.
It requires msolve and python-flint, and msolve restricts p to less than 2**31.
Interval membership uses an expanded vanishing polynomial: O(W**2) setup
arithmetic and O(W) coefficients, with no table of curve points in the search.
"""

import argparse
import ast
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

if __package__:
    from .relation_oracle import read_instance
    from .s3_common import collect_s3_relations, lift_s3, validate_domain
else:
    from relation_oracle import read_instance
    from s3_common import collect_s3_relations, lift_s3, validate_domain


VARIABLES = ('x0', 'x1', 'x2', 'x3', 't0', 't1')


def find_msolve(explicit=None):
    requested = explicit or os.environ.get('MSOLVE_BIN')
    if requested:
        path = shutil.which(str(requested))
        if path:
            return str(Path(path).resolve())
        raise FileNotFoundError(f'msolve executable not found: {requested}')
    path = shutil.which('msolve')
    local = Path(__file__).resolve().parents[1]/'build/tools/msolve-0.11.0/msolve'
    if path:
        return str(Path(path).resolve())
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    raise FileNotFoundError('install msolve and set MSOLVE_BIN to its executable')


def interval_coefficients(base, p):
    """Coefficients in ascending order of product(x-a), reduced at each step."""
    coefficients = [1]
    for root in range(base.lower, base.upper):
        result = [0]*(len(coefficients)+1)
        for i, coefficient in enumerate(coefficients):
            result[i] = (result[i]-root*coefficient) % p
            result[i+1] = (result[i+1]+coefficient) % p
        coefficients = result
    return coefficients


def format_polynomial(terms, p, variables=VARIABLES):
    """msolve's prime-field input gets canonical coefficients, never huge integers."""
    output = []
    for powers, coefficient in sorted(terms.items(), reverse=True):
        coefficient %= p
        if not coefficient:
            continue
        factors = [str(coefficient)]
        factors.extend(name if exponent == 1 else f'{name}^{exponent}'
                       for name, exponent in zip(variables, powers) if exponent)
        output.append('*'.join(factors))
    return '+'.join(output) or '0'


def s3_terms(curve, arguments, variables=VARIABLES):
    a, b, p = curve.a, curve.b, curve.p
    terms = {}
    template = (((2, 2, 0), 1), ((2, 0, 2), 1), ((0, 2, 2), 1),
                ((2, 1, 1), -2), ((1, 2, 1), -2), ((1, 1, 2), -2),
                ((1, 1, 0), -2*a), ((1, 0, 1), -2*a), ((0, 1, 1), -2*a),
                ((1, 0, 0), -4*b), ((0, 1, 0), -4*b), ((0, 0, 1), -4*b),
                ((0, 0, 0), a*a))
    for powers, coefficient in template:
        monomial = [0]*len(variables)
        for argument, exponent in zip(arguments, powers):
            if isinstance(argument, str):
                monomial[variables.index(argument)] += exponent
            else:
                coefficient = coefficient*pow(argument, exponent, p) % p
        key = tuple(monomial)
        terms[key] = (terms.get(key, 0)+coefficient) % p
    return terms


def interval_polynomial(base, index, p, variables=VARIABLES):
    terms = {}
    for exponent, coefficient in enumerate(interval_coefficients(base, p)):
        powers = [0]*len(variables)
        powers[index] = exponent
        terms[tuple(powers)] = coefficient
    return format_polynomial(terms, p, variables)


def parse_parametrization(source, p, required_variables=VARIABLES):
    """Read the finite-field output format without evaluating solver text as code."""
    try:
        data = ast.literal_eval(source.strip().removesuffix(':'))
        if data == [-1]:
            return None
        if not isinstance(data, list) or len(data) != 2 or data[0] != 0:
            raise ValueError('not a zero-dimensional parametrization')
        field, count, degree, names, linear_form, packed = data[1]
        if (field != p or type(count) is not int or type(degree) is not int or degree < 1
                or not isinstance(names, list) or count != len(names)
                or len(set(names)) != count or not set(required_variables) <= set(names)
                or any(not isinstance(name, str) for name in names)
                or len(linear_form) != count or packed[0] != 1):
            raise ValueError('invalid field, degree, or variable metadata')
        eliminant, denominator, coordinates = packed[1]

        def polynomial(record):
            declared, coefficients = record
            # msolve uses degree -1 with a single zero coefficient for the zero polynomial.
            if type(declared) is int and declared == -1 and coefficients == [0]:
                return [0]
            if (type(declared) is not int or declared < 0 or len(coefficients) != declared+1
                    or any(type(c) is not int for c in coefficients)
                    or any(not 0 <= c < p for c in coefficients)
                    or (declared and coefficients[-1] == 0)):
                raise ValueError('invalid polynomial coefficients')
            return coefficients

        w, den = polynomial(eliminant), polynomial(denominator)
        if len(w) < 2 or len(w)-1 > degree or den != [1] or len(coordinates) != count-1:
            raise ValueError('invalid finite-field parametrization dimensions')
        params = []
        for record in coordinates:
            if len(record) != 1:
                raise ValueError('unexpected coefficient denominator')
            poly = polynomial(record[0])
            if len(poly) >= len(w):
                raise ValueError('coordinate is not reduced modulo the eliminant')
            params.append(poly)
        return dict(names=names, degree=degree, eliminant=w, coordinates=params)
    except (SyntaxError, TypeError, IndexError, KeyError) as error:
        raise ValueError('malformed msolve parametrization') from error


def rational_models(parametrization, p):
    """Factor only the eliminant; do not enumerate F_p or leaf tuples."""
    from flint import nmod_poly
    if parametrization is None:
        return []
    w = nmod_poly(parametrization['eliminant'], p)
    coordinates = [nmod_poly(poly, p) for poly in parametrization['coordinates']]
    models = []
    for root, _multiplicity in sorted(w.roots(), key=lambda pair: int(pair[0])):
        root = int(root)
        if int(w(root)) != 0:
            raise AssertionError('invalid prime-field root from factorization')
        # msolve returns x_i = -v_i(theta); its last variable is theta.
        values = [-int(poly(root)) % p for poly in coordinates]+[root]
        models.append(dict(zip(parametrization['names'], values)))
    return models


def solver_statistics(stderr):
    stats = {}
    for label, key in (('#pairs reduced', 'pairs_reduced'), ('#rows reduced', 'rows_reduced'),
                       ('#zero reductions', 'zero_reductions'), ('#terms in basis', 'basis_terms')):
        matches = re.findall(r'^'+re.escape(label)+r'\s+(\d+)\s*$', stderr, re.M)
        if matches:
            stats[key] = sum(map(int, matches))
    matrices = re.findall(r'^max\. matrix data\s+(\d+) x (\d+)', stderr, re.M)
    if matrices:
        stats['max_matrix_entries'] = max(int(rows)*int(cols) for rows, cols in matrices)
    degrees = re.findall(r'^\s*(\d+)\s+\d+\s+\d+\s+\d+ x \d+\s+', stderr, re.M)
    if degrees:
        stats['max_pair_degree'] = max(map(int, degrees))
    return stats


def run_msolve(binary, source, p, required_variables, timeout_seconds, seed):
    """A fresh, externally bounded solver process; factorization is charged by caller."""
    start = time.perf_counter()
    result = dict(status='unknown', reason='', statistics={}, parametrization=None,
                  formula_bytes=len(source.encode()))
    with tempfile.TemporaryDirectory(prefix='ecdlp-msolve-') as directory:
        input_path, output_path = Path(directory)/'input.ms', Path(directory)/'output.ms'
        input_path.write_text(source)
        command = [binary, '-f', str(input_path), '-o', str(output_path), '-P', '2',
                   '-l', '2', '-t', '1', '-v', '2', '--random-seed', str(seed)]
        try:
            process = subprocess.run(command, capture_output=True, text=True,
                                     timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            # subprocess.run kills and reaps the child; no retained solver state.
            result.update(reason='wall_timeout', seconds=time.perf_counter()-start)
            return result
        if process.returncode != 0 or not output_path.is_file():
            raise RuntimeError(f'msolve failed ({process.returncode}): {process.stderr[-1000:]}')
        result['statistics'] = solver_statistics(process.stderr)
        result['parametrization'] = parse_parametrization(output_path.read_text(), p, required_variables)
    result.update(status='solved', seconds=time.perf_counter()-start)
    return result


class EliminationOracle:
    def __init__(self, curve, bases, timeout_ms=2000, seed=73, binary=None):
        start = time.perf_counter()
        if not 3 < curve.p < 2**31:
            raise ValueError('msolve requires a prime field with 3 < p < 2**31')
        validate_domain(curve, bases)
        if timeout_ms < 1 or seed < 0:
            raise ValueError('positive timeout and nonnegative seed required')
        import flint
        self.curve, self.bases = curve, tuple(bases)
        self.binary = find_msolve(binary)
        self.timeout_seconds, self.seed = timeout_ms/1000, seed
        version = subprocess.run([self.binary, '--version'], capture_output=True, text=True,
                                 check=True, timeout=5)
        self.equations = [interval_polynomial(base, i, curve.p) for i, base in enumerate(bases)]
        self.equations += [format_polynomial(s3_terms(curve, arguments), curve.p)
                           for arguments in (('x0', 'x1', 't0'), ('x2', 'x3', 't1'))]
        self.metadata = dict(engine='msolve-f4', msolve_version=version.stdout.strip(),
                             flint_version=flint.__version__, query_ms_budget=timeout_ms,
                             leaf_degrees=[base.upper-base.lower for base in bases],
                             s3_equations=3, threads=1, linear_algebra='exact-sparse',
                             membership_setup='quadratic arithmetic, linear coefficients',
                             build_seconds=time.perf_counter()-start)

    def formula(self, target):
        if target is None:
            raise ValueError('identity targets belong in the relation collector')
        if not self.curve.contains(target):
            raise ValueError('target is off curve')
        final = format_polynomial(s3_terms(self.curve, ('t0', 't1', target[0])), self.curve.p)
        return ','.join(VARIABLES)+'\n'+str(self.curve.p)+'\n'+',\n'.join(self.equations+[final])+'\n'

    def decompose(self, target):
        start = time.perf_counter()
        source = self.formula(target)
        result = run_msolve(self.binary, source, self.curve.p, VARIABLES, self.timeout_seconds, self.seed)
        result.update(points=None, abscissae=None, middle=None)
        if result['status'] == 'unknown':
            result['seconds'] = time.perf_counter()-start
            return result
        parametrization = result['parametrization']
        models = rational_models(parametrization, self.curve.p)
        result.update(algebraic_degree=parametrization['degree'] if parametrization else 0,
                      rational_roots=len(models), status='sat' if models else 'unsat')
        # Every rational solution is checked, including discarded alternative witnesses.
        witnesses = []
        for model in models:
            abscissae, middle = [model[f'x{i}'] for i in range(4)], [model[f't{i}'] for i in range(2)]
            witness = lift_s3(self.curve, self.bases, abscissae, middle, target)
            witnesses.append(dict(witness, abscissae=abscissae, middle=middle, model=model))
        if witnesses:
            result.update(witnesses[0])
            result['verification_group_additions'] = sum(w['lift_group_additions'] for w in witnesses)
            result['verification_sqrt_calls'] = sum(w['sqrt_calls'] for w in witnesses)
        result['seconds'] = time.perf_counter()-start
        return result


def solve_elimination(curve, target, width=3, seed=73, timeout_ms=2000,
                      max_attempts=100, max_unknowns=1, max_seeds=128, binary=None):
    def factory(curve, bases, timeout_ms, seed):
        return EliminationOracle(curve, bases, timeout_ms, seed, binary)
    return collect_s3_relations(curve, target, factory, width, seed, timeout_ms,
                                max_attempts, max_unknowns, max_seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=3)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--query-ms', type=int, default=2000)
    parser.add_argument('--max-attempts', type=int, default=100)
    parser.add_argument('--max-unknowns', type=int, default=1)
    parser.add_argument('--msolve')
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_elimination(curve, target, args.width, args.seed, args.query_ms,
                               args.max_attempts, args.max_unknowns, binary=args.msolve)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:report.get(key) for key in ('status', 'reason', 's3_hits', 'rank', 'seconds')}))


if __name__ == '__main__':
    main()
