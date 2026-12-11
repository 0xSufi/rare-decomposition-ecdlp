#!/usr/bin/env python3
"""Search signed-power relations by specializing one short block at a time.

Each branch retains the public target constraint, either as an equation or as
a propagated full residual point. Unknown branches stay unresolved; only a
verified V=1 certificate reports recovery.
Branch enumeration and exponential window setup are charged. No sub-square-root
bound is known. All modes currently retain the tested p < 2**31 input range.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

if __package__:
    from .elimination_oracle import find_msolve, format_polynomial, rational_models, run_msolve, s3_terms
    from .relation_oracle import Arithmetic, read_instance, s3, verify_certificate
    from .s3_common import validate_curve_domain
    from .signed_pair_search import SignedPairSearch
    from .signed_power_oracle import build_window_tree, lift_tree, signed_certificate
    from .split_elimination_oracle import roots_polynomial
else:
    from elimination_oracle import find_msolve, format_polynomial, rational_models, run_msolve, s3_terms
    from relation_oracle import Arithmetic, read_instance, s3, verify_certificate
    from s3_common import validate_curve_domain
    from signed_pair_search import SignedPairSearch
    from signed_power_oracle import build_window_tree, lift_tree, signed_certificate
    from split_elimination_oracle import roots_polynomial


def solve_signed_branches(curve, target, window_bits=6, branch='smallest', search_ms=2000,
                          query_ms=250, shape='balanced', reverse=False, binary=None, backend='f4'):
    start = time.perf_counter()
    digits = (curve.order-1).bit_length()
    if not 3 < curve.p < 2**31 or curve.order < 5:
        raise ValueError('need 3 < p < 2**31 and prime order at least five')
    if not 1 < window_bits < digits:
        raise ValueError('window bits must be between two and digits minus one')
    if branch not in ('smallest', 'largest', 'root-x', 'root') or shape not in ('balanced', 'chain'):
        raise ValueError('unsupported branch selection or tree shape')
    if backend not in ('f4', 'norm', 'scan') or (backend != 'f4' and branch != 'root'):
        raise ValueError('norm and scan backends require root propagation')
    if search_ms < 1 or query_ms < 1:
        raise ValueError('positive search and query budgets required')
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('input_validation'):
        validate_curve_domain(curve, arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order, target) is not None:
            raise ValueError('invalid public target')
    report = dict(status='incomplete', reason='', certificate=None, information_rank_gain=0,
                  recovery_source=None, digits=digits, window_bits=window_bits, branch=branch,
                  shape=shape, reverse=reverse, search_ms_budget=search_ms, query_ms_budget=query_ms,
                  queries=[], branches_total=0, branches_tried=0, unknown_branches=0,
                  excluded_branches=0, points=[], models=[], signs=[], window_records=0,
                  window_degrees=[], propagated_root=branch == 'root', backend=backend)

    def finish():
        report.update(seconds=time.perf_counter()-start, group_additions=arithmetic.total_group_additions(),
                      counts=dict(arithmetic.counts))
        return report

    if target is None:
        certificate = dict(columns=[], U=0, V=1, scalar=0,
                           terms=[dict(weight=1, u=0, v=1, row=[])])
        with arithmetic.phase('certificate_verification'):
            verify_certificate(curve, target, certificate, arithmetic)
        report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                      recovery_source='identity_target', setup_seconds=time.perf_counter()-start)
        return finish()
    import flint
    executable, version_text = None, None
    if backend == 'f4':
        executable = find_msolve(binary)
        version = subprocess.run([executable, '--version'], check=True, capture_output=True, text=True, timeout=5)
        version_text = version.stdout.strip()
    points = [curve.generator]
    with arithmetic.phase('power_setup'):
        for _ in range(digits-1):
            points.append(arithmetic.add(points[-1], points[-1]))
    with arithmetic.phase('window_setup'):
        tree, names, equations, windows = build_window_tree(arithmetic, points, target, window_bits, shape)
    choices = sorted((window for window in windows if isinstance(window['value'], str)),
                     key=lambda window: (len(window['records']), window['lower']))
    rest = None
    if branch in ('root-x', 'root'):
        if tree.right.leaf:
            leaf, other = tree.right, tree.left
        elif tree.left.leaf:
            leaf, other = tree.left, tree.right
        else:
            raise ValueError('root propagation needs a leaf below the root; use the chain shape')
        selected = next(window for window in windows if window['lower'] == leaf.lower)
        if branch == 'root':
            rest = other
            equations = equations[:-1]
            if isinstance(rest.value, str):
                names.remove(rest.value)
    else:
        selected = choices[0 if branch == 'smallest' else -1]
    variable = selected['value']
    if isinstance(variable, str):
        names.remove(variable)
    if reverse:
        names.reverse()
    pair_search = None
    if backend != 'f4' and not rest.leaf:
        if not rest.left.leaf or not rest.right.leaf:
            raise ValueError('norm and scan backends require at most three windows')
        by_lower = {window['lower']: window for window in windows}
        pair_search = SignedPairSearch(curve, by_lower[rest.left.lower], by_lower[rest.right.lower], backend)
    polynomials = []
    for window in choices:
        if backend != 'f4' or window is selected or (rest is not None and rest.leaf):
            continue
        terms = {}
        index = names.index(window['value'])
        for exponent, coefficient in enumerate(roots_polynomial(window['records'], curve.p)):
            powers = [0]*len(names)
            powers[index] = exponent
            terms[tuple(powers)] = int(coefficient)
        polynomials.append(format_polynomial(terms, curve.p, names))
    report.update(points=points, field_variables=len(names), s3_equations=len(equations),
                  window_records=sum(len(window['records']) for window in windows),
                  window_degrees=[len(window['records']) for window in windows],
                  branch_variable=variable if isinstance(variable, str) else None,
                  branch_lower=selected['lower'], branch_bits=selected['upper']-selected['lower'],
                  branches_total=len(selected['records'])*(2 if rest is not None else 1),
                  msolve_version=version_text, flint_version=flint.__version__,
                  pair_search=pair_search.metadata if pair_search else None,
                  setup_seconds=time.perf_counter()-start)
    search_start = time.perf_counter()
    deadline = search_start+search_ms/1000
    branch_values = ((x, point, coefficient, sign)
                     for x, (point, coefficient) in selected['records'].items()
                     for sign in ((1, -1) if rest is not None else (None,)))
    for x, point, coefficient, sign in branch_values:
        if time.perf_counter() >= deadline:
            report['reason'] = 'search_budget'
            break
        substitutions = {variable: x} if isinstance(variable, str) else {}
        residual, allowed, exclusion = None, True, ''
        if rest is not None:
            with arithmetic.phase('root_propagation'):
                signed = point if sign == 1 else arithmetic.neg(point)
                residual = arithmetic.add(target, arithmetic.neg(signed))
                if residual is None:
                    allowed, exclusion = False, 'zero_residual'
                else:
                    if isinstance(rest.value, str):
                        substitutions[rest.value] = residual[0]
                    if rest.leaf:
                        other = next(window for window in windows if window['lower'] == rest.lower)
                        arithmetic.tick('membership_probes')
                        allowed = residual[0] in other['records']
                        if not allowed:
                            exclusion = 'leaf_membership'
        substituted, source = [], ''
        if backend == 'f4':
            substituted = ([tuple(substitutions.get(argument, argument) for argument in args)
                            for args in equations] if allowed else [])
            branch_polynomials = ([format_polynomial(s3_terms(curve, args, names), curve.p, names)
                                   for args in substituted] if allowed else ['1'])
            source = ','.join(names)+'\n'+str(curve.p)+'\n'+',\n'.join(polynomials+branch_polynomials)+'\n'
        remaining = deadline-time.perf_counter()
        if remaining <= 0:
            report['reason'] = 'search_budget'
            break
        if pair_search is not None and allowed:
            with arithmetic.phase('pair_search'):
                query = pair_search.query(arithmetic, residual, min(query_ms/1000, remaining))
            models = query['models']
        elif names and allowed:
            query = run_msolve(executable, source, curve.p, names, min(query_ms/1000, remaining), 73)
        else:
            constant_start = time.perf_counter()
            models = [{}] if allowed and all(s3(curve, *args) == 0 for args in substituted) else []
            query = dict(status='solved', reason=exclusion, engine='constant', statistics={},
                         parametrization=None, formula_bytes=len(source.encode()),
                         constant_models=len(models), seconds=time.perf_counter()-constant_start)
        query.update(fixed_x=x, sign=sign, residual=residual,
                     formula_sha256=hashlib.sha256(source.encode()).hexdigest() if backend == 'f4' else None)
        report['queries'].append(query)
        report['branches_tried'] += 1
        if query['status'] == 'unknown':
            report['unknown_branches'] += 1
            continue
        if query.get('engine') not in ('constant', 'norm-gcd', 'point-scan'):
            models = rational_models(query['parametrization'], curve.p)
        if not models:
            if query['parametrization'] is not None:
                raise AssertionError('branch contradicts rational signed-power coverage')
            report['excluded_branches'] += 1
            continue
        if (not 1 <= len(models) <= (1 if rest is not None else 2)
                or (query.get('engine') not in ('constant', 'norm-gcd', 'point-scan')
                    and query['parametrization']['degree'] != len(models))):
            raise AssertionError('branch contradicts the signed-power model bound')
        candidates = []
        with arithmetic.phase('model_verification'):
            for model in models:
                model.update(substitutions)
                candidate = lift_tree(arithmetic, tree, points, target, model, windows)
                if rest is not None:
                    lower, upper = selected['lower'], selected['upper']
                    recovered_block = sum(candidate[0][i]*(1 << (i-lower)) for i in range(lower, upper))
                    if recovered_block != sign*coefficient:
                        raise AssertionError('lifted signs disagree with the propagated signed block')
                candidates.append(candidate)
        if len({scalar for signs, scalar in candidates}) != 1:
            raise AssertionError('branch models disagree on the unique logarithm')
        certificate = signed_certificate(curve, points, candidates[0][0])
        with arithmetic.phase('certificate_verification'):
            verify_certificate(curve, target, certificate, arithmetic)
        report.update(status='recovered', certificate=certificate, information_rank_gain=1,
                      recovery_source='signed_power_root' if rest is not None else 'signed_power_branch', models=models,
                      signs=[signs for signs, _ in candidates])
        break
    else:
        if not report['unknown_branches']:
            raise AssertionError('all branches contradict complete signed-power coverage')
        report['reason'] = 'unresolved_branches'
    report['search_seconds'] = time.perf_counter()-search_start
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window-bits', type=int, default=6)
    parser.add_argument('--branch', choices=('smallest', 'largest', 'root-x', 'root'), default='smallest',
                        help='root propagates Q plus/minus a root-adjacent leaf; root-x fixes only its x coordinate')
    parser.add_argument('--search-ms', type=int, default=2000,
                        help='search-phase budget across branches, excluding initial setup')
    parser.add_argument('--query-ms', type=int, default=250,
                        help='per-process limit, capped by remaining search budget')
    parser.add_argument('--shape', choices=('balanced', 'chain'), default='balanced')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--msolve')
    parser.add_argument('--backend', choices=('f4', 'norm', 'scan'), default='f4',
                        help='norm and scan require root propagation and at most three windows')
    args = parser.parse_args()
    curve, target = read_instance(json.loads(args.instance.read_text()))
    report = solve_signed_branches(curve, target, args.window_bits, args.branch, args.search_ms,
                                   args.query_ms, args.shape, args.reverse, args.msolve, args.backend)
    report.update(curve=asdict(curve), target=target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report.get(key) for key in
                      ('status', 'reason', 'branches_tried', 'unknown_branches', 'seconds')}))


if __name__ == '__main__':
    main()
