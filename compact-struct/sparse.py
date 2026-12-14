#!/usr/bin/env python3
"""Sparse relation storage and bounded prime-power target projection."""

import math
import sys


class CsrRelationArena:
    """Append-only CSR relation storage with independent group verification."""

    def __init__(self, modulus, factor_base, p=None, g=None, h=None,
                 verification_modulus=None):
        self.modulus = modulus
        self.verification_modulus = verification_modulus or modulus
        self.factor_base = tuple(factor_base)
        self.p = p
        self.g = g
        self.h = h
        self.offsets = [0]
        self.columns = []
        self.values = []
        self.rhs = []
        self.verification_failures = 0

    def append(self, coefficients, rhs):
        row = {int(key): int(value) % self.modulus
               for key, value in coefficients.items()
               if int(value) % self.modulus}
        if self.p is not None:
            unknown = len(self.factor_base)
            left = 1
            for column, coefficient in coefficients.items():
                base = self.factor_base[column] if column < unknown else self.h
                left = left * pow(int(base), int(coefficient) % self.verification_modulus,
                                  self.p) % self.p
            if left != pow(self.g, int(rhs) % self.verification_modulus, self.p):
                self.verification_failures += 1
                return False
        start = len(self.columns)
        for column in sorted(row):
            self.columns.append(column)
            self.values.append(row[column])
        self.offsets.append(len(self.columns))
        self.rhs.append(int(rhs) % self.modulus)
        return True

    def rows(self):
        result = []
        for start, end, rhs in zip(self.offsets, self.offsets[1:], self.rhs):
            coefficients = {column: value for column, value in
                            zip(self.columns[start:end], self.values[start:end])}
            result.append((coefficients, rhs))
        return result

    def list_bytes(self, values):
        return sys.getsizeof(values) + sum(sys.getsizeof(value) for value in values)

    def stats(self):
        return {
            "relations": len(self.rhs),
            "nnz": len(self.columns),
            "verification_failures": self.verification_failures,
            "retained_bytes": (self.list_bytes(self.offsets) +
                               self.list_bytes(self.columns) +
                               self.list_bytes(self.values) +
                               self.list_bytes(self.rhs)),
        }


def dict_to_csr(rows, unknowns):
    offsets = [0]
    indices = []
    values = []
    for coefficients, rhs in rows:
        for column in sorted(coefficients):
            if 0 <= column < unknowns and coefficients[column]:
                indices.append(column)
                values.append(int(coefficients[column]))
        offsets.append(len(indices))
        indices.append(-1)
        values.append(int(rhs))
    if len(indices):
        offsets[-1] = len(indices) - 1
        del indices[-1]
        del values[-1]
    return offsets, indices, values


def csr_to_rows(offsets, indices, values):
    rows = []
    for start, end in zip(offsets, offsets[1:]):
        coefficients = {}
        for position in range(start, end, 2):
            coefficients[indices[position]] = values[position]
        rhs = values[-1] if end == len(values) else None
        rows.append((coefficients, 0))
    # Preserve rhs separately for callers that need it.
    return rows


def sparse_reduce(rows, modulus, unknowns):
    matrix = []
    rhs = []
    for coefficients, value in rows:
        row = {int(key): int(value) % modulus
               for key, value in coefficients.items()
               if int(key) < unknowns and int(value) % modulus}
        matrix.append(row)
        rhs.append(value % modulus)
    pivots = []
    for column in range(unknowns):
        pivot = next((i for i in range(len(pivots), len(matrix))
                      if matrix[i].get(column, 0) % modulus), None)
        if pivot is None:
            continue
        matrix[len(pivots)], matrix[pivot] = matrix[pivot], matrix[len(pivots)]
        rhs[len(pivots)], rhs[pivot] = rhs[pivot], rhs[len(pivots)]
        inverse = pow(matrix[len(pivots)][column], -1, modulus)
        matrix[len(pivots)] = {
            key: value * inverse % modulus
            for key, value in matrix[len(pivots)].items()
        }
        rhs[len(pivots)] = rhs[len(pivots)] * inverse % modulus
        for index, row in enumerate(matrix):
            if index == len(pivots):
                continue
            factor = row.get(column, 0) % modulus
            if not factor:
                continue
            merged = row.copy()
            for key, value in matrix[len(pivots)].items():
                merged[key] = (merged.get(key, 0) - factor * value) % modulus
            matrix[index] = {key: value for key, value in merged.items()
                             if value % modulus}
            rhs[index] = (rhs[index] - factor * rhs[len(pivots)]) % modulus
        pivots.append(column)
    for row, value in zip(matrix, rhs):
        if not row and value % modulus:
            return None, None, None
    return matrix, rhs, pivots


MAX_ENUMERATED_RESIDUES = 1 << 20


class UnderdeterminedProjection(Exception):
    pass


def unconstrained_residues(modulus):
    if modulus > MAX_ENUMERATED_RESIDUES:
        raise UnderdeterminedProjection("target projection has insufficient rank")
    return list(range(modulus))


def analyze_projection(rows, modulus, unknowns, target_column):
    reduction = sparse_reduce(rows, modulus, unknowns)
    matrix, rhs, pivots = reduction
    if matrix is None:
        diagnostics = {
            "rows": len(rows), "matrix_rank": None, "unknowns": unknowns,
            "nonpivot_columns": None, "target_pivot": False,
            "target_identifiable": False, "inconsistent": True,
        }
        return reduction, diagnostics
    target_pivot = target_column in pivots
    target_identifiable = False
    if target_pivot:
        pivot_row = matrix[pivots.index(target_column)]
        target_identifiable = not any(
            value % modulus for column, value in pivot_row.items()
            if column not in pivots)
    diagnostics = {
        "rows": len(rows), "matrix_rank": len(pivots), "unknowns": unknowns,
        "nonpivot_columns": unknowns - len(pivots),
        "target_pivot": target_pivot,
        "target_identifiable": target_identifiable,
        "inconsistent": False,
    }
    return reduction, diagnostics


def target_residues(rows, modulus, unknowns, target_column, reduction=None):
    if reduction is None:
        reduction = sparse_reduce(rows, modulus, unknowns)
    matrix, rhs, pivots = reduction
    if matrix is None:
        return []
    if target_column not in pivots:
        return unconstrained_residues(modulus)
    row_index = pivots.index(target_column)
    pivot_row = matrix[row_index]
    if any(value % modulus for column, value in pivot_row.items()
           if column not in pivots):
        return unconstrained_residues(modulus)
    return [rhs[row_index] % modulus]


def combine_scalar_residues(residue_lists, moduli):
    total = math.prod(moduli)
    states = [(0, 1)]
    for residues, modulus in zip(residue_lists, moduli):
        updated = []
        for residue, current_modulus in states:
            inverse = pow(current_modulus % modulus, -1, modulus)
            for value in residues:
                delta = ((value - residue) % modulus) * inverse % modulus
                updated.append((residue + current_modulus * delta,
                                current_modulus * modulus))
        states = updated
    return sorted({value % total for value, _ in states})


def square_free_factorization(value):
    factors = []
    remaining = value
    current = 2
    while current * current <= remaining:
        if remaining % current == 0:
            remaining //= current
            if remaining % current == 0:
                raise ValueError("only square-free group orders are supported")
            factors.append(current)
        current += 1 if current == 2 else 2
    if remaining > 1:
        factors.append(remaining)
    return factors


def solve_target_projection(rows, unknowns, modulus, target_column, factors=None,
                            reduction=None):
    if factors is None:
        factors = square_free_factorization(modulus)
    else:
        factors = tuple(int(factor) for factor in factors)
        if (not factors or any(factor <= 1 for factor in factors) or
                math.prod(factors) != modulus):
            raise ValueError("order factors must exceed one and multiply to the group order")
        for index, factor in enumerate(factors):
            for other in factors[index + 1:]:
                if math.gcd(factor, other) != 1:
                    raise ValueError("order factors must be pairwise coprime")
    residue_lists = []
    for factor in factors:
        component_rows = [({int(k): int(v) % factor for k, v in coefficients.items()},
                           value % factor) for coefficients, value in rows]
        residues = target_residues(
            component_rows, factor, unknowns, target_column,
            reduction=reduction if factor == modulus else None)
        if not residues:
            return []
        residue_lists.append(residues)
    return combine_scalar_residues(residue_lists, factors)
