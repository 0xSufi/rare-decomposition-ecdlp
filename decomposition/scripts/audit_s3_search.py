#!/usr/bin/env python3
"""Audit exact zero-indicator ranks and explicit signed-power elimination sizes.

This is a finite verification of two cost restrictions, not a DLP solver or a
general lower bound for coordinate algorithms. The experiment explicitly
enumerates points and dense matrices; that work is never hidden in an oracle.
"""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

if __package__:
    from .relation_oracle import CURVES, Curve, s3
    from .toy_experiment import add, mul
else:
    from relation_oracle import CURVES, Curve, s3
    from toy_experiment import add, mul


def rank_and_determinant(rows, modulus):
    """Independent modular elimination; determinant is for square matrices only."""
    if not rows:
        return 0, 1
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError('ragged matrix')
    matrix = [[entry % modulus for entry in row] for row in rows]
    rank, determinant = 0, 1
    for column in range(width):
        selected = next((i for i in range(rank, len(matrix)) if matrix[i][column]), None)
        if selected is None:
            continue
        if selected != rank:
            matrix[rank], matrix[selected] = matrix[selected], matrix[rank]
            determinant = -determinant
        pivot = matrix[rank][column]
        determinant = determinant*pivot % modulus
        inverse = pow(pivot, -1, modulus)
        nonzero = [(j, matrix[rank][j]) for j in range(column+1, width) if matrix[rank][j]]
        for row in matrix[rank+1:]:
            if row[column]:
                scale = row[column]*inverse % modulus
                row[column] = 0
                for j, value in nonzero:
                    row[j] = (row[j]-scale*value) % modulus
        rank += 1
        if rank == len(matrix):
            break
    if len(matrix) != width:
        determinant = None
    elif rank != width:
        determinant = 0
    return rank, determinant


def anchored_matrices(curve, anchor):
    """Compute S3 values and its 0/1 zero indicator in sorted coordinate order."""
    if curve.order < 5 or curve.order % 2 == 0:
        raise ValueError('odd subgroup order at least five required')
    if anchor is None or not curve.contains(anchor):
        raise ValueError('a finite on-curve anchor is required')
    size = (curve.order-1)//2
    abscissae, point = [], None
    for _ in range(size):
        point = add(point, curve.generator, curve.p, curve.a)
        abscissae.append(point[0])
    abscissae.sort()
    if len(set(abscissae)) != size:
        raise AssertionError('nonidentity abscissae are not distinct')
    values = [[s3(curve, x, y, anchor[0]) for y in abscissae] for x in abscissae]
    indicator = [[int(value == 0) for value in row] for row in values]
    return abscissae, values, indicator


def verify_path_permutation(curve, anchor, abscissae, indicator):
    """Check every entry against a path with a loop at its last vertex."""
    indices = {x: i for i, x in enumerate(abscissae)}
    permutation, point = [], None
    for _ in abscissae:
        point = add(point, anchor, curve.p, curve.a)
        if point is None or point[0] not in indices:
            raise AssertionError('anchor multiples do not cover the subgroup abscissae')
        permutation.append(indices[point[0]])
    if len(set(permutation)) != len(abscissae):
        raise AssertionError('anchor does not generate the subgroup')
    last = len(abscissae)-1
    for i, row_index in enumerate(permutation):
        for j, column_index in enumerate(permutation):
            expected = int(abs(i-j) == 1 or i == j == last)
            if indicator[row_index][column_index] != expected:
                raise AssertionError('S3 zero indicator is not the claimed path matrix')
    return permutation


def audit_anchor(curve, anchor):
    start = time.perf_counter()
    curve.validate()
    abscissae, values, indicator = anchored_matrices(curve, anchor)
    verify_path_permutation(curve, anchor, abscissae, indicator)
    value_rank, _ = rank_and_determinant(values, curve.p)
    if value_rank > 3:
        raise AssertionError('fixed-anchor S3 value rank exceeds three')
    size = len(abscissae)
    expected_determinant = (-1)**(size//2)
    fields = []
    for modulus in dict.fromkeys((curve.p, curve.order, 2)):
        rank, determinant = rank_and_determinant(indicator, modulus)
        if rank != size or determinant != expected_determinant % modulus:
            raise AssertionError('zero-indicator rank or determinant disagrees with the proof')
        fields.append(dict(modulus=modulus, rank=rank, determinant=determinant))
    return dict(curve=asdict(curve), anchor=anchor, dimension=size, value_rank=value_rank,
                indicator_fields=fields, predicted_integer_determinant=expected_determinant,
                indicator_nonzeros=sum(map(sum, indicator)),
                indicator_sha256=hashlib.sha256(bytes(value for row in indicator for value in row)).hexdigest(),
                verified_path=True, seconds=time.perf_counter()-start)


def split_costs(order):
    """Exact degrees if both proper subtrees are eliminated before the root."""
    if order < 5 or order % 2 == 0:
        raise ValueError('odd order at least five required')
    digits = (order-1).bit_length()
    return [dict(left_leaves=left, right_leaves=digits-left,
                 left_degree=1 << (left-1), right_degree=1 << (digits-left-1),
                 total_roots=(1 << (left-1))+(1 << (digits-left-1)))
            for left in range(1, digits)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    curves = (Curve(13, 0, 2, 19, (1, 4)), Curve(31, 0, 3, 43, (1, 2)))+CURVES[:2]
    records, summaries = [], []
    for curve in curves:
        current = []
        for multiplier in (1, 2, 7, 37):
            anchor = mul(multiplier % curve.order, curve.generator, curve.p, curve.a)
            report = audit_anchor(curve, anchor)
            report['anchor_multiplier'] = multiplier % curve.order
            records.append(report)
            current.append(report)
        cuts = split_costs(curve.order)
        best = min(cuts, key=lambda cut: cut['total_roots'])
        summary = dict(p=curve.p, order=curve.order, anchors=len(current),
                       matrix_dimension=current[0]['dimension'],
                       largest_value_rank=max(record['value_rank'] for record in current),
                       indicator_rank=current[0]['dimension'],
                       best_left_leaves=best['left_leaves'], best_right_leaves=best['right_leaves'],
                       smallest_explicit_root_total=best['total_roots'])
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data = dict(complete=True, records=records, summaries=summaries,
                scope='Exact finite audits, not a search algorithm or a general DLP time lower bound',
                matrix_order='Sorted x coordinates; the path permutation is checked independently')
    (out/'s3_search_audit.json').write_text(json.dumps(data, indent=2)+'\n')
    with (out/'s3_search_audit.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    lines = [r'\begin{tabular}{rrrrr}', r'\toprule',
             r'$r$ & Matrix size & Value rank & Zero-indicator rank & Root-list minimum \\', r'\midrule']
    for row in summaries:
        lines.append(' & '.join(f'{row[key]:,}' for key in ('order', 'matrix_dimension',
                     'largest_value_rank', 'indicator_rank', 'smallest_explicit_root_total'))+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (out/'s3_search_audit_table.tex').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
