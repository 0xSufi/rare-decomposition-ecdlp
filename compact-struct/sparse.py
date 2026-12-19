#!/usr/bin/env python3
"""Sparse relation storage and bounded prime-power target projection."""

import math
import os
import sys

import numpy as np

from binary_format import relation_int
from native_krylov import (berlekamp_massey_native, block_dot_native,
                           block_reconstruct_native, csr_block_step_native,
                           csr_matvec_block_native, csr_matvec_native,
                           dense_rref_native, polynomial_lcm_native, prepare_csr_native)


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


def independent_square_rows(rows, unknowns, modulus):
    basis = {}
    selected = []
    for original in rows:
        coefficients, value = original
        row = {int(column): int(coefficient) % modulus
               for column, coefficient in coefficients.items()
               if int(column) < unknowns and int(coefficient) % modulus}
        value = value % modulus
        while row:
            column = min(row)
            if column not in basis:
                inverse = pow(row[column], -1, modulus)
                basis[column] = (
                    {key: coefficient * inverse % modulus
                     for key, coefficient in row.items()},
                    value * inverse % modulus)
                selected.append(original)
                break
            factor = row[column]
            pivot, pivot_value = basis[column]
            for key, coefficient in pivot.items():
                row[key] = (row.get(key, 0) - factor * coefficient) % modulus
            value = (value - factor * pivot_value) % modulus
            row = {key: coefficient for key, coefficient in row.items()
                   if coefficient % modulus}
        if len(selected) == unknowns:
            return selected
    raise UnderdeterminedProjection("no independent square relation subset")


def sparse_matvec(matrix, vector, modulus):
    return [sum(coefficient * vector[column]
                for column, coefficient in row.items()) % modulus
            for row in matrix]


def berlekamp_massey(sequence, modulus):
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        native = berlekamp_massey_native(sequence, modulus)
        if native is not None:
            return native
    connection = [1]
    previous = [1]
    degree = 0
    shift = 1
    discrepancy_base = 1
    for index, value in enumerate(sequence):
        discrepancy = value % modulus
        for position in range(1, degree + 1):
            discrepancy = (discrepancy + connection[position] *
                           sequence[index - position]) % modulus
        if discrepancy == 0:
            shift += 1
            continue
        scale = discrepancy * pow(discrepancy_base, -1, modulus) % modulus
        if 2 * degree <= index:
            saved = connection.copy()
            required = max(len(connection), len(previous) + shift)
            connection += [0] * (required - len(connection))
            for position, coefficient in enumerate(previous):
                connection[position + shift] = (
                    connection[position + shift] - scale * coefficient
                ) % modulus
            degree = index + 1 - degree
            previous = saved
            discrepancy_base = discrepancy
            shift = 1
        else:
            required = max(len(connection), len(previous) + shift)
            connection += [0] * (required - len(connection))
            for position, coefficient in enumerate(previous):
                connection[position + shift] = (
                    connection[position + shift] - scale * coefficient
                ) % modulus
            shift += 1
    return connection


def wiedemann_solve(rows, unknowns, modulus):
    reduction = sparse_reduce(rows, modulus, unknowns)
    if reduction[0] is None or len(reduction[2]) != unknowns:
        raise UnderdeterminedProjection("Wiedemann requires a unique full-rank solution")
    square_rows = independent_square_rows(rows, unknowns, modulus)
    matrix = [coefficients for coefficients, _ in square_rows]
    rhs = [value % modulus for _, value in square_rows]
    for attempt in range(8):
        projection = [((37 + 19 * attempt) * index + 11 + 7 * attempt) % modulus
                      for index in range(unknowns)]
        sequence = []
        current = rhs
        for _ in range(2 * unknowns + 2):
            sequence.append(sum(projection[index] * current[index]
                                for index in range(unknowns)) % modulus)
            current = sparse_matvec(matrix, current, modulus)
        connection = berlekamp_massey(sequence, modulus)
        degree = len(connection) - 1
        constant = connection[degree]
        if constant == 0:
            continue
        inverse = pow(constant, -1, modulus)
        powers = [rhs]
        for _ in range(degree - 1):
            powers.append(sparse_matvec(matrix, powers[-1], modulus))
        solution = [0] * unknowns
        for position in range(1, degree + 1):
            coefficient = connection[degree - position]
            for index in range(unknowns):
                solution[index] = (solution[index] - inverse * coefficient *
                                   powers[position - 1][index]) % modulus
        if sparse_matvec(matrix, solution, modulus) != rhs:
            continue
        if all(sum(int(coefficient) * solution[int(column)]
                   for column, coefficient in coefficients.items()) % modulus == value % modulus
               for coefficients, value in rows):
            return solution
    raise UnderdeterminedProjection("Wiedemann reconstruction failed")


def polynomial_trim(poly):
    result = list(poly)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def polynomial_multiply(first, second, modulus):
    result = [0] * (len(first) + len(second) - 1)
    for i, left in enumerate(first):
        for j, right in enumerate(second):
            result[i + j] = (result[i + j] + left * right) % modulus
    return polynomial_trim(result)


def polynomial_remainder(first, second, modulus):
    remainder = polynomial_trim(first)
    divisor = polynomial_trim(second)
    if divisor == [0]:
        raise ValueError("polynomial division by zero")
    inverse = pow(divisor[-1], -1, modulus)
    while len(remainder) >= len(divisor) and remainder != [0]:
        scale = remainder[-1] * inverse % modulus
        shift = len(remainder) - len(divisor)
        for index, coefficient in enumerate(divisor):
            remainder[shift + index] = (
                remainder[shift + index] - scale * coefficient
            ) % modulus
        remainder = polynomial_trim(remainder)
    return remainder


def polynomial_gcd(first, second, modulus):
    left, right = first, second
    while right != [0]:
        left, right = right, polynomial_remainder(left, right, modulus)
    if left == [0]:
        return [1]
    inverse = pow(left[-1], -1, modulus)
    return [coefficient * inverse % modulus for coefficient in left]


def polynomial_lcm(first, second, modulus):
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        native = polynomial_lcm_native(first, second, modulus)
        if native is not None:
            return native
    gcd = polynomial_gcd(first, second, modulus)
    product = polynomial_multiply(first, second, modulus)
    quotient = []
    remainder = product
    while len(remainder) >= len(gcd) and remainder != [0]:
        coefficient = remainder[-1] * pow(gcd[-1], -1, modulus) % modulus
        shift = len(remainder) - len(gcd)
        quotient.append((shift, coefficient))
        for index, value in enumerate(gcd):
            remainder[shift + index] = (
                remainder[shift + index] - coefficient * value
            ) % modulus
        remainder = polynomial_trim(remainder)
    if remainder != [0]:
        raise ValueError("polynomial LCM division was not exact")
    result = [0] * (len(product) - len(gcd) + 1)
    for shift, coefficient in quotient:
        result[shift] = coefficient
    return polynomial_trim(result)


def matrix_multiply(left, right, modulus):
    rows, inner, columns = len(left), len(left[0]), len(right[0])
    return [[sum(left[row][index] * right[index][column]
                 for index in range(inner)) % modulus
             for column in range(columns)] for row in range(rows)]


def matrix_multiply_columns(left, right, modulus):
    return [[sum(left[inner][row] * right[inner][column]
                 for inner in range(len(left))) % modulus
             for row in range(len(left[0]))] for column in range(len(right[0]))]


def matrix_apply_rows(vectors, matrix, modulus):
    return [[sum(vector[index] * matrix[index][column]
                 for index in range(len(vector))) % modulus
             for column in range(len(vector))] for vector in vectors]


def matrix_inverse(matrix, modulus):
    size = len(matrix)
    augmented = [list(row) + [int(index == column) for column in range(size)]
                 for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((index for index in range(column, size)
                      if augmented[index][column] % modulus), None)
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        inverse = pow(augmented[column][column], -1, modulus)
        augmented[column] = [value * inverse % modulus for value in augmented[column]]
        for index in range(size):
            if index == column:
                continue
            factor = augmented[index][column] % modulus
            if factor:
                augmented[index] = [(value - factor * pivot_value) % modulus
                                    for value, pivot_value
                                    in zip(augmented[index], augmented[column])]
    return [row[size:] for row in augmented]


def matrix_block_recurrence(sequences, unknowns, modulus, max_degree=4):
    width = len(sequences[0])
    for degree in range(2, min(unknowns, max_degree) + 1):
        scalar_unknowns = degree * width * width
        equations = []
        dense_values = []
        input_right_side = []
        for index in range(len(sequences) - degree):
            for row in range(width):
                for column in range(width):
                    equation = [0] * scalar_unknowns
                    for term in range(degree):
                        for inner in range(width):
                            variable = (term * width + inner) * width + column
                            equation[variable] = sequences[index + term][row][inner]
                    dense_values.append(equation)
                    input_right_side.append(sequences[index + degree][row][column])
                    equations.append(({variable: value for variable, value in enumerate(equation)
                                      if value}, sequences[index + degree][row][column]))
        reduction = None
        if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
            reduction = dense_rref_native(dense_values, input_right_side, modulus)
        if reduction is None:
            reduction = sparse_reduce(equations, modulus, scalar_unknowns)
        matrix, right_side, pivots = reduction
        if matrix is None:
            continue
        free = [column for column in range(scalar_unknowns) if column not in pivots]
        particular = [0] * scalar_unknowns
        for index, column in enumerate(pivots):
            particular[column] = right_side[index] % modulus
        nullspace = []
        for free_column in free:
            vector = [0] * scalar_unknowns
            vector[free_column] = 1
            for index, column in enumerate(pivots):
                vector[column] = -matrix[index].get(free_column, 0) % modulus
            nullspace.append(vector)
        for attempt in range(17):
            solution = list(particular)
            factor_state = attempt
            if attempt:
                for index, vector in enumerate(nullspace):
                    factor_state = (factor_state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
                    factor = factor_state
                    factor = ((factor ^ (factor >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    factor = ((factor ^ (factor >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
                    factor = (factor ^ (factor >> 31)) % modulus
                    solution = [(value + factor * coefficient) % modulus
                                for value, coefficient in zip(solution, vector)]
            coefficients = []
            for term in range(degree):
                coefficients.append([
                    [solution[(term * width + inner) * width + column]
                     for column in range(width)] for inner in range(width)])
            if matrix_inverse(coefficients[0], modulus) is not None:
                return coefficients
    return None


def matrix_block_reconstruct(matrix, right_sides, projections, modulus, matvec=sparse_matvec,
                             unknowns=None, matvec_block=None, dot_block=None, step_block=None,
                             max_degree=4):
    if unknowns is None:
        unknowns = len(matrix)
    if matvec_block is None:
        matvec_block = lambda current, q: [matvec(matrix, rhs, q) for rhs in current]
    if dot_block is None:
        dot_block = lambda left, right, q: [[sum(left_value * right_value
            for left_value, right_value in zip(left_row, right_row)) % q
            for right_row in right] for left_row in left]
    sequences = []
    current = [list(rhs) for rhs in right_sides]
    for _ in range(2 * unknowns + 2):
        if step_block is None:
            projected = dot_block(projections, current, modulus)
            advanced = matvec_block(current, modulus)
        else:
            projected, advanced = step_block(projections, current, modulus)
        sequences.append(projected)
        current = advanced
    coefficients = matrix_block_recurrence(sequences, unknowns, modulus, max_degree=max_degree)
    if coefficients is None:
        raise UnderdeterminedProjection("matrix block recurrence failed")
    degree = len(coefficients)
    powers = [[list(rhs) for rhs in right_sides]]
    for _ in range(1, degree):
        powers.append(matvec_block(powers[-1], modulus))
    inverse = matrix_inverse(coefficients[0], modulus)
    if inverse is None:
        raise UnderdeterminedProjection("matrix recurrence constant is singular")
    left = powers[degree - 1]
    for term in range(degree - 1):
        contribution = matrix_multiply_columns(powers[term], coefficients[term + 1], modulus)
        left = [[(value[index] - contribution[row][index]) % modulus
                 for index in range(len(value))] for row, value in enumerate(left)]
    return matrix_multiply_columns(left, inverse, modulus)


def block_wiedemann_solve(rows, unknowns, modulus, width=4, rhs_blocks=None):
    if width < 1:
        raise ValueError("block width must be positive")
    reduction = sparse_reduce(rows, modulus, unknowns)
    if reduction[0] is None or len(reduction[2]) != unknowns:
        raise UnderdeterminedProjection("block Wiedemann requires full rank")
    square_rows = independent_square_rows(rows, unknowns, modulus)
    matrix = [coefficients for coefficients, _ in square_rows]
    actual_rhs = [value % modulus for _, value in square_rows]
    if rhs_blocks is None:
        right_sides = [actual_rhs] + [
            [(29 * channel * index + 17 * channel + 3) % modulus
             for index in range(unknowns)]
            for channel in range(1, width)
        ]
    else:
        if len(rhs_blocks) != width or any(len(rhs) != unknowns for rhs in rhs_blocks):
            raise ValueError("right-hand-side block shape mismatch")
        right_sides = [[value % modulus for value in rhs] for rhs in rhs_blocks]
    for attempt in range(8):
        projections = [[((37 + 19 * attempt + 11 * channel) * index +
                         11 + 7 * attempt + 13 * channel) % modulus
                        for index in range(unknowns)]
                       for channel in range(width)]
        sequences = [[] for _ in range(width)]
        current = [list(rhs) for rhs in right_sides]
        for _ in range(2 * unknowns + 2):
            for channel in range(width):
                sequences[channel].append(
                    sum(projections[channel][index] * current[channel][index]
                        for index in range(unknowns)) % modulus)
            current = [sparse_matvec(matrix, rhs, modulus) for rhs in current]
        connection = [1]
        for sequence in sequences:
            connection = polynomial_lcm(
                connection, berlekamp_massey(sequence, modulus), modulus)
        degree = len(connection) - 1
        constant = connection[degree]
        if constant == 0:
            continue
        inverse = pow(constant, -1, modulus)
        powers = [list(rhs) for rhs in right_sides]
        solutions = [[0] * unknowns for _ in range(width)]
        for position in range(1, degree + 1):
            coefficient = connection[degree - position]
            for channel in range(width):
                for index in range(unknowns):
                    solutions[channel][index] = (
                        solutions[channel][index] - inverse * coefficient *
                        powers[channel][index]) % modulus
            if position < degree:
                powers = [sparse_matvec(matrix, rhs, modulus) for rhs in powers]
        if any(sparse_matvec(matrix, solutions[channel], modulus) != right_sides[channel]
               for channel in range(width)):
            continue
        if all(sum(int(coefficient) * solutions[0][int(column)]
                   for column, coefficient in coefficients.items()) % modulus == value % modulus
               for coefficients, value in rows):
            return solutions
    raise UnderdeterminedProjection("block Wiedemann reconstruction failed")


def matrix_wiedemann_solve(rows, unknowns, modulus, width=4, rhs_blocks=None, max_degree=4):
    if width < 1:
        raise ValueError("block width must be positive")
    reduction = sparse_reduce(rows, modulus, unknowns)
    if reduction[0] is None or len(reduction[2]) != unknowns:
        raise UnderdeterminedProjection("matrix Wiedemann requires full rank")
    square_rows = independent_square_rows(rows, unknowns, modulus)
    matrix = [coefficients for coefficients, _ in square_rows]
    actual_rhs = [value % modulus for _, value in square_rows]
    if rhs_blocks is None:
        right_sides = [actual_rhs] + [
            [(29 * channel * index + 17 * channel + 3) % modulus
             for index in range(unknowns)] for channel in range(1, width)]
    else:
        if len(rhs_blocks) != width or any(len(rhs) != unknowns for rhs in rhs_blocks):
            raise ValueError("right-hand-side block shape mismatch")
        right_sides = [[value % modulus for value in rhs] for rhs in rhs_blocks]
    for attempt in range(8):
        projections = [[((37 + 19 * attempt + 11 * channel) * index +
                         11 + 7 * attempt + 13 * channel) % modulus
                        for index in range(unknowns)] for channel in range(width)]
        try:
            solutions = matrix_block_reconstruct(
                matrix, right_sides, projections, modulus, max_degree=max_degree)
        except UnderdeterminedProjection:
            continue
        if any(sparse_matvec(matrix, solutions[channel], modulus) != right_sides[channel]
               for channel in range(width)):
            continue
        if all(sum(int(coefficient) * solutions[0][int(column)]
                   for column, coefficient in coefficients.items()) % modulus == value % modulus
               for coefficients, value in rows):
            return solutions
    raise UnderdeterminedProjection("matrix Wiedemann reconstruction failed")


def matrix_wiedemann_solve_csr(row_ptr, col_idx, values, rhs_a, rhs_b,
                               unknowns, modulus, width=4, rhs_blocks=None, max_degree=4):
    if width < 1:
        raise ValueError("block width must be positive")
    original = (row_ptr, col_idx, values, rhs_a, rhs_b)
    original_rhs = [relation_int(value) % modulus for value in rhs_a]
    indices = csr_independent_square_indices(row_ptr, col_idx, values, rhs_b, unknowns, modulus)
    if len(indices) != unknowns:
        raise UnderdeterminedProjection("matrix CSR Wiedemann requires full rank")
    row_ptr, col_idx, values, rhs_a, rhs_b = csr_take(
        row_ptr, col_idx, values, rhs_a, rhs_b, indices)
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        row_ptr, col_idx, values, rhs_b = prepare_csr_native(
            row_ptr, col_idx, values, rhs_b, modulus)
    actual_rhs = [relation_int(value) % modulus for value in rhs_a]
    if rhs_blocks is None:
        right_sides = [actual_rhs] + [
            [(29 * channel * index + 17 * channel + 3) % modulus
             for index in range(unknowns)] for channel in range(1, width)]
    else:
        if len(rhs_blocks) != width or any(len(rhs) != unknowns for rhs in rhs_blocks):
            raise ValueError("right-hand-side block shape mismatch")
        right_sides = [[relation_int(value) % modulus for value in rhs]
                       for rhs in rhs_blocks]
    for attempt in range(8):
        projections = [[((37 + 19 * attempt + 11 * channel) * index +
                         11 + 7 * attempt + 13 * channel) % modulus
                        for index in range(unknowns)] for channel in range(width)]
        matvec = lambda _, rhs, q: csr_matvec(row_ptr, col_idx, values, rhs_b, rhs, q)
        matvec_block = lambda current, q: csr_matvec_block(
            row_ptr, col_idx, values, rhs_b, current, q)
        dot_block = lambda left, right, q: block_dot(left, right, q)
        step_block = lambda left, current, q: csr_block_step(
            row_ptr, col_idx, values, rhs_b, left, current, q)
        try:
            solutions = matrix_block_reconstruct(
                row_ptr, right_sides, projections, modulus, matvec=matvec,
                unknowns=unknowns, matvec_block=matvec_block, dot_block=dot_block,
                step_block=step_block, max_degree=max_degree)
        except UnderdeterminedProjection:
            continue
        if any(matvec(None, solutions[channel], modulus) != right_sides[channel]
               for channel in range(width)):
            continue
        if csr_matvec(original[0], original[1], original[2], original[4],
                      solutions[0], modulus) == original_rhs:
            return solutions
    raise UnderdeterminedProjection("matrix CSR Wiedemann reconstruction failed")


def csr_matvec(row_ptr, col_idx, values, rhs_b, vector, modulus):
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        native = csr_matvec_native(row_ptr, col_idx, values, rhs_b, vector, modulus)
        if native is not None:
            return native
    target = len(vector) - 1
    result = []
    for row in range(len(row_ptr) - 1):
        total = sum(int(values[position]) * vector[int(col_idx[position])]
                    for position in range(int(row_ptr[row]), int(row_ptr[row + 1])))
        total -= relation_int(rhs_b[row]) * vector[target]
        result.append(total % modulus)
    return result


def csr_matvec_block(row_ptr, col_idx, values, rhs_b, vectors, modulus):
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        native = csr_matvec_block_native(row_ptr, col_idx, values, rhs_b, vectors, modulus)
        if native is not None:
            return native
    return [csr_matvec(row_ptr, col_idx, values, rhs_b, vector, modulus)
            for vector in vectors]


def block_dot(left, right, modulus, diagonal=False):
    if (os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1" and
            int(modulus).bit_length() <= 64):
        native = block_dot_native(left, right, modulus, diagonal=diagonal)
        if native is not None:
            return native
    if int(modulus).bit_length() > 64:
        left_array = np.asarray(left, dtype=object)
        right_array = np.asarray(right, dtype=object)
        if diagonal:
            return (np.sum(left_array * right_array, axis=1) % modulus).tolist()
        return ((left_array @ right_array.T) % modulus).tolist()
    if diagonal:
        return [sum(left_value * right_value
                    for left_value, right_value in zip(left_row, right_row)) % modulus
                for left_row, right_row in zip(left, right)]
    return [[sum(left_value * right_value
                 for left_value, right_value in zip(left_row, right_row)) % modulus
             for right_row in right] for left_row in left]


def csr_block_step(row_ptr, col_idx, values, rhs_b, projections, vectors,
                   modulus, diagonal=False):
    if (os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1" and
            int(modulus).bit_length() <= 64):
        native = csr_block_step_native(
            row_ptr, col_idx, values, rhs_b, projections, vectors, modulus,
            diagonal=diagonal)
        if native is not None:
            return native
    projected = block_dot(projections, vectors, modulus, diagonal=diagonal)
    advanced = csr_matvec_block(row_ptr, col_idx, values, rhs_b, vectors, modulus)
    return projected, advanced


def csr_sparse_value(row, column):
    for other, coefficient in row:
        if other == column:
            return coefficient
        if other > column:
            break
    return 0


def csr_sparse_subtract(row, pivot, factor, modulus):
    merged = []
    left = right = 0
    while left < len(row) or right < len(pivot):
        if right >= len(pivot) or (left < len(row) and row[left][0] < pivot[right][0]):
            column, coefficient = row[left]
            left += 1
        elif left >= len(row) or pivot[right][0] < row[left][0]:
            column, pivot_coefficient = pivot[right]
            coefficient = -factor * pivot_coefficient
            right += 1
        else:
            column, row_coefficient = row[left]
            coefficient = row_coefficient - factor * pivot[right][1]
            left += 1
            right += 1
        coefficient %= modulus
        if coefficient:
            merged.append((column, coefficient))
    return merged


def csr_independent_square_indices(row_ptr, col_idx, values, rhs_b, unknowns, modulus):
    basis = {}
    selected = []
    target_column = unknowns - 1
    for index in range(len(row_ptr) - 1):
        row = [(int(col_idx[position]), int(values[position]) % modulus)
               for position in range(int(row_ptr[index]), int(row_ptr[index + 1]))
               if int(values[position]) % modulus]
        target_value = -relation_int(rhs_b[index]) % modulus
        if target_value:
            if row and row[-1][0] == target_column:
                row[-1] = (target_column, (row[-1][1] + target_value) % modulus)
                if not row[-1][1]:
                    row.pop()
            else:
                row.append((target_column, target_value))
        while row:
            column, factor = row[0]
            if column not in basis:
                inverse = pow(factor, -1, modulus)
                basis[column] = [(other, coefficient * inverse % modulus)
                                 for other, coefficient in row]
                selected.append(index)
                break
            row = csr_sparse_subtract(row, basis[column], factor, modulus)
        if len(selected) == unknowns:
            return selected
    return selected


def csr_analyze_projection(row_ptr, col_idx, values, rhs_a, rhs_b,
                           unknowns, target_column, modulus):
    dense_terms = sum(int(row_ptr[index + 1] - row_ptr[index]) +
                      (relation_int(rhs_b[index]) != 0)
                      for index in range(len(row_ptr) - 1))
    if (os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1" and
            dense_terms * 8 >= (len(row_ptr) - 1) * unknowns):
        dense_rows = []
        right_values = []
        for index in range(len(row_ptr) - 1):
            row = [0] * unknowns
            for position in range(int(row_ptr[index]), int(row_ptr[index + 1])):
                row[int(col_idx[position])] = int(values[position]) % modulus
            row[target_column] = (row[target_column] -
                                  relation_int(rhs_b[index])) % modulus
            dense_rows.append(row)
            right_values.append(relation_int(rhs_a[index]) % modulus)
        matrix, right_side, pivots = dense_rref_native(dense_rows, right_values, modulus)
        if matrix is None:
            return {
                "rows": len(dense_rows), "matrix_rank": None, "unknowns": unknowns,
                "nonpivot_columns": None, "target_pivot": False,
                "target_identifiable": False, "inconsistent": True,
            }
        target_pivot = target_column in pivots
        target_identifiable = False
        if target_pivot:
            pivot_row = matrix[pivots.index(target_column)]
            pivot_columns = set(pivots)
            target_identifiable = not any(coefficient % modulus
                                          for column, coefficient in pivot_row.items()
                                          if column not in pivot_columns)
        return {
            "rows": len(dense_rows), "matrix_rank": len(pivots), "unknowns": unknowns,
            "nonpivot_columns": unknowns - len(pivots), "target_pivot": target_pivot,
            "target_identifiable": target_identifiable, "inconsistent": False,
        }

    def row_value(row, column):
        for other, coefficient in row:
            if other == column:
                return coefficient
            if other > column:
                break
        return 0

    def subtract(row, pivot, factor):
        merged = []
        left = right = 0
        while left < len(row) or right < len(pivot):
            left_column = row[left][0] if left < len(row) else unknowns
            right_column = pivot[right][0] if right < len(pivot) else unknowns
            column = min(left_column, right_column)
            coefficient = 0
            if left_column == column:
                coefficient = row[left][1]
                left += 1
            if right_column == column:
                coefficient -= factor * pivot[right][1]
                right += 1
            coefficient %= modulus
            if coefficient:
                merged.append((column, coefficient))
        return merged

    matrix = []
    right_side = []
    for index in range(len(row_ptr) - 1):
        row = [(int(col_idx[position]), int(values[position]) % modulus)
               for position in range(int(row_ptr[index]), int(row_ptr[index + 1]))
               if int(values[position]) % modulus]
        target_value = -relation_int(rhs_b[index]) % modulus
        if target_value:
            if row and row[-1][0] == target_column:
                row[-1] = (target_column, (row[-1][1] + target_value) % modulus)
                if not row[-1][1]:
                    row.pop()
            else:
                row.append((target_column, target_value))
        matrix.append(row)
        right_side.append(relation_int(rhs_a[index]) % modulus)
    pivots = []
    for column in range(unknowns):
        pivot = next((index for index in range(len(pivots), len(matrix))
                      if row_value(matrix[index], column)), None)
        if pivot is None:
            continue
        matrix[len(pivots)], matrix[pivot] = matrix[pivot], matrix[len(pivots)]
        right_side[len(pivots)], right_side[pivot] = (
            right_side[pivot], right_side[len(pivots)])
        inverse = pow(row_value(matrix[len(pivots)], column), -1, modulus)
        matrix[len(pivots)] = [(other, coefficient * inverse % modulus)
                               for other, coefficient in matrix[len(pivots)]]
        right_side[len(pivots)] = right_side[len(pivots)] * inverse % modulus
        for index, row in enumerate(matrix):
            if index == len(pivots):
                continue
            factor = row_value(row, column)
            if not factor:
                continue
            matrix[index] = subtract(row, matrix[len(pivots)], factor)
            right_side[index] = (right_side[index] -
                                 factor * right_side[len(pivots)]) % modulus
        pivots.append(column)
    inconsistent = any(not row and value % modulus
                       for row, value in zip(matrix, right_side))
    if inconsistent:
        return {
            "rows": len(matrix), "matrix_rank": None, "unknowns": unknowns,
            "nonpivot_columns": None, "target_pivot": False,
            "target_identifiable": False, "inconsistent": True,
        }
    target_pivot = target_column in pivots
    target_identifiable = False
    if target_pivot:
        pivot_row = matrix[pivots.index(target_column)]
        pivot_columns = set(pivots)
        target_identifiable = not any(coefficient % modulus
                                      for column, coefficient in pivot_row
                                      if column not in pivot_columns)
    return {
        "rows": len(matrix), "matrix_rank": len(pivots), "unknowns": unknowns,
        "nonpivot_columns": unknowns - len(pivots), "target_pivot": target_pivot,
        "target_identifiable": target_identifiable, "inconsistent": False,
    }


def csr_take(row_ptr, col_idx, values, rhs_a, rhs_b, indices):
    new_ptr = [0]
    new_cols = []
    new_values = []
    new_a = []
    new_b = []
    for index in indices:
        start, end = int(row_ptr[index]), int(row_ptr[index + 1])
        new_cols.extend(int(value) for value in col_idx[start:end])
        new_values.extend(int(value) for value in values[start:end])
        new_a.append(rhs_a[index])
        new_b.append(rhs_b[index])
        new_ptr.append(len(new_cols))
    return new_ptr, new_cols, new_values, new_a, new_b


def csr_gaussian_solve(row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus,
                       rhs_override=None):
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        dense_rows = []
        right_values = []
        for index in range(len(row_ptr) - 1):
            row = [0] * unknowns
            for position in range(int(row_ptr[index]), int(row_ptr[index + 1])):
                row[int(col_idx[position])] = int(values[position]) % modulus
            row[-1] = (row[-1] - relation_int(rhs_b[index])) % modulus
            dense_rows.append(row)
            right_values.append((relation_int(rhs_override[index])
                                 if rhs_override is not None
                                 else relation_int(rhs_a[index])) % modulus)
        reduction = dense_rref_native(dense_rows, right_values, modulus)
        if reduction is not None:
            matrix, right_side, pivots = reduction
            if matrix is None or len(pivots) != unknowns:
                raise UnderdeterminedProjection("CSR Gaussian solve requires full rank")
            solution = [0] * unknowns
            for column in range(unknowns - 1, -1, -1):
                pivot_index = pivots.index(column)
                pivot_row = matrix[pivot_index]
                solution[column] = (right_side[pivot_index] - sum(
                    pivot_row[other] * solution[other]
                    for other in range(column + 1, unknowns)
                    if other in pivot_row)) % modulus
            products = csr_matvec(row_ptr, col_idx, values, rhs_b, solution, modulus)
            expected = rhs_a if rhs_override is None else rhs_override
            if any(product != relation_int(expected[row]) % modulus
                   for row, product in enumerate(products)):
                raise UnderdeterminedProjection("CSR Gaussian relation verification failed")
            return solution
    basis = {}
    for index in range(len(row_ptr) - 1):
        row = [0] * unknowns
        for position in range(int(row_ptr[index]), int(row_ptr[index + 1])):
            row[int(col_idx[position])] = int(values[position]) % modulus
        row[-1] = (row[-1] - relation_int(rhs_b[index])) % modulus
        value = (relation_int(rhs_override[index]) if rhs_override is not None
                 else relation_int(rhs_a[index])) % modulus
        while any(row):
            column = next(index for index, coefficient in enumerate(row) if coefficient)
            if column not in basis:
                inverse = pow(row[column], -1, modulus)
                basis[column] = (
                    [coefficient * inverse % modulus for coefficient in row],
                    value * inverse % modulus)
                break
            factor = row[column]
            pivot, pivot_value = basis[column]
            row = [(coefficient - factor * pivot_coefficient) % modulus
                   for coefficient, pivot_coefficient in zip(row, pivot)]
            value = (value - factor * pivot_value) % modulus
    if len(basis) != unknowns:
        raise UnderdeterminedProjection("CSR Gaussian solve requires full rank")
    solution = [0] * unknowns
    for column in range(unknowns - 1, -1, -1):
        pivot, value = basis[column]
        solution[column] = (value - sum(
            pivot[other] * solution[other]
            for other in range(column + 1, unknowns))) % modulus
    products = csr_matvec(row_ptr, col_idx, values, rhs_b, solution, modulus)
    expected = rhs_a if rhs_override is None else rhs_override
    if any(product != relation_int(expected[row]) % modulus
           for row, product in enumerate(products)):
        raise UnderdeterminedProjection("CSR Gaussian relation verification failed")
    return solution


def wiedemann_solve_csr(row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus):
    original = (row_ptr, col_idx, values, rhs_a, rhs_b)
    original_rhs = [relation_int(value) % modulus for value in rhs_a]
    indices = csr_independent_square_indices(row_ptr, col_idx, values, rhs_b, unknowns, modulus)
    if len(indices) != unknowns:
        raise UnderdeterminedProjection("CSR Wiedemann requires full rank")
    row_ptr, col_idx, values, rhs_a, rhs_b = csr_take(
        row_ptr, col_idx, values, rhs_a, rhs_b, indices)
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        row_ptr, col_idx, values, rhs_b = prepare_csr_native(
            row_ptr, col_idx, values, rhs_b, modulus)
    square_rhs = [relation_int(value) % modulus for value in rhs_a]
    for attempt in range(8):
        projection = [((37 + 19 * attempt) * index + 11 + 7 * attempt) % modulus
                      for index in range(unknowns)]
        sequence = []
        current = list(square_rhs)
        for _ in range(2 * unknowns + 2):
            sequence.append(sum(projection[index] * current[index]
                                for index in range(unknowns)) % modulus)
            current = csr_matvec(row_ptr, col_idx, values, rhs_b, current, modulus)
        connection = berlekamp_massey(sequence, modulus)
        degree = len(connection) - 1
        constant = connection[degree]
        if constant == 0:
            continue
        inverse = pow(constant, -1, modulus)
        powers = [list(square_rhs)]
        for _ in range(degree - 1):
            powers.append(csr_matvec(row_ptr, col_idx, values, rhs_b, powers[-1], modulus))
        solution = [0] * unknowns
        for position in range(1, degree + 1):
            coefficient = connection[degree - position]
            for index in range(unknowns):
                solution[index] = (solution[index] - inverse * coefficient *
                                   powers[position - 1][index]) % modulus
        if csr_matvec(row_ptr, col_idx, values, rhs_b, solution, modulus) != square_rhs:
            continue
        if csr_matvec(original[0], original[1], original[2], original[4],
                      solution, modulus) == original_rhs:
            return solution
    raise UnderdeterminedProjection("CSR Wiedemann reconstruction failed")


def block_wiedemann_solve_csr(row_ptr, col_idx, values, rhs_a, rhs_b,
                              unknowns, modulus, width=4, rhs_blocks=None):
    if width < 1:
        raise ValueError("block width must be positive")
    original = (row_ptr, col_idx, values, rhs_a, rhs_b)
    original_rhs = [relation_int(value) % modulus for value in rhs_a]
    indices = csr_independent_square_indices(row_ptr, col_idx, values, rhs_b, unknowns, modulus)
    if len(indices) != unknowns:
        raise UnderdeterminedProjection("CSR block Wiedemann requires full rank")
    row_ptr, col_idx, values, rhs_a, rhs_b = csr_take(
        row_ptr, col_idx, values, rhs_a, rhs_b, indices)
    if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
        row_ptr, col_idx, values, rhs_b = prepare_csr_native(
            row_ptr, col_idx, values, rhs_b, modulus)
    actual_rhs = [relation_int(value) % modulus for value in rhs_a]
    if rhs_blocks is None:
        right_sides = [actual_rhs] + [
            [(29 * channel * index + 17 * channel + 3) % modulus
             for index in range(unknowns)]
            for channel in range(1, width)
        ]
    else:
        if len(rhs_blocks) != width or any(len(rhs) != unknowns for rhs in rhs_blocks):
            raise ValueError("right-hand-side block shape mismatch")
        right_sides = [[relation_int(value) % modulus for value in rhs]
                       for rhs in rhs_blocks]
    for attempt in range(8):
        projections = [[((37 + 19 * attempt + 11 * channel) * index +
                         11 + 7 * attempt + 13 * channel) % modulus
                        for index in range(unknowns)]
                       for channel in range(width)]
        sequences = [[] for _ in range(width)]
        current = [list(rhs) for rhs in right_sides]
        for _ in range(2 * unknowns + 2):
            diagonal, current = csr_block_step(
                row_ptr, col_idx, values, rhs_b, projections, current, modulus,
                diagonal=True)
            for channel in range(width):
                sequences[channel].append(diagonal[channel])
        connection = [1]
        for sequence in sequences:
            connection = polynomial_lcm(
                connection, berlekamp_massey(sequence, modulus), modulus)
        degree = len(connection) - 1
        constant = connection[degree]
        if constant == 0:
            continue
        solutions = None
        if os.environ.get("DLP_NATIVE_CSR_MATVEC") == "1":
            solutions = block_reconstruct_native(
                row_ptr, col_idx, values, rhs_b, right_sides, connection, modulus)
        if solutions is None:
            inverse = pow(constant, -1, modulus)
            powers = [list(rhs) for rhs in right_sides]
            solutions = [[0] * unknowns for _ in range(width)]
            for position in range(1, degree + 1):
                coefficient = connection[degree - position]
                for channel in range(width):
                    for index in range(unknowns):
                        solutions[channel][index] = (
                            solutions[channel][index] - inverse * coefficient *
                            powers[channel][index]) % modulus
                if position < degree:
                    powers = csr_matvec_block(
                        row_ptr, col_idx, values, rhs_b, powers, modulus)
        if any(csr_matvec(row_ptr, col_idx, values, rhs_b, solutions[channel], modulus) !=
               right_sides[channel] for channel in range(width)):
            continue
        if csr_matvec(original[0], original[1], original[2], original[4],
                      solutions[0], modulus) == original_rhs:
            return solutions
    raise UnderdeterminedProjection("CSR block Wiedemann reconstruction failed")


def csr_prime_solve(row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus, solver,
                    rhs_override=None, block_width=4, matrix_max_degree=4):
    if solver in ("wiedemann", "block-wiedemann", "matrix-wiedemann"):
        try:
            if rhs_override is not None:
                rhs_a = rhs_override
            if solver == "block-wiedemann":
                return block_wiedemann_solve_csr(
                    row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus,
                    width=block_width)[0]
            if solver == "matrix-wiedemann":
                return matrix_wiedemann_solve_csr(
                    row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus,
                    width=block_width, max_degree=matrix_max_degree)[0]
            return wiedemann_solve_csr(row_ptr, col_idx, values, rhs_a, rhs_b,
                                       unknowns, modulus)
        except UnderdeterminedProjection:
            pass
    if solver in ("gaussian", "wiedemann", "block-wiedemann", "matrix-wiedemann"):
        return csr_gaussian_solve(row_ptr, col_idx, values, rhs_a, rhs_b, unknowns, modulus,
                                  rhs_override)
    raise ValueError(f"unknown linear solver: {solver}")


def csr_prime_power_target_residues(row_ptr, col_idx, values, rhs_a, rhs_b,
                                    unknowns, target_column, modulus, solver, block_width=4,
                                    matrix_max_degree=4):
    prime, _ = prime_power_parts(modulus)
    indices = csr_independent_square_indices(row_ptr, col_idx, values, rhs_b, unknowns, prime)
    if len(indices) != unknowns:
        return unconstrained_residues(modulus)
    solution = csr_prime_solve(row_ptr, col_idx, values, rhs_a, rhs_b,
                               unknowns, prime, solver, block_width=block_width,
                               matrix_max_degree=matrix_max_degree)
    current = prime
    while current < modulus:
        residual_values = []
        products = csr_matvec(row_ptr, col_idx, values, rhs_b, solution, current * prime)
        for index, product in enumerate(products):
            residual = product - relation_int(rhs_a[index])
            if residual % current:
                raise UnderdeterminedProjection("CSR prime-power lift has an invalid residue")
            residual_values.append((-residual // current) % prime)
        correction = csr_prime_solve(row_ptr, col_idx, values, residual_values, rhs_b,
                                     unknowns, prime, solver, rhs_override=residual_values,
                                     block_width=block_width,
                                     matrix_max_degree=matrix_max_degree)
        for index in range(unknowns):
            solution[index] += current * correction[index]
        current *= prime
    products = csr_matvec(row_ptr, col_idx, values, rhs_b, solution, modulus)
    if any(product != relation_int(rhs_a[row]) % modulus
           for row, product in enumerate(products)):
        raise UnderdeterminedProjection("CSR prime-power relation verification failed")
    return [solution[target_column] % modulus]


def csr_solve_target_projection(row_ptr, col_idx, values, rhs_a, rhs_b,
                                unknowns, target_column, modulus, factors=None,
                                solver="gaussian", block_width=4, matrix_max_degree=4):
    if factors is None:
        factors = prime_power_factorization(modulus)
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
        residues = csr_prime_power_target_residues(
            row_ptr, col_idx, values, rhs_a, rhs_b,
            unknowns, target_column, factor, solver, block_width,
            matrix_max_degree=matrix_max_degree)
        if not residues:
            return []
        residue_lists.append(residues)
    return combine_scalar_residues(residue_lists, factors)


def target_residues(rows, modulus, unknowns, target_column, reduction=None,
                    solver="gaussian"):
    if solver == "wiedemann":
        try:
            solution = wiedemann_solve(rows, unknowns, modulus)
        except UnderdeterminedProjection:
            return unconstrained_residues(modulus)
        return [solution[target_column] % modulus]
    if solver != "gaussian":
        raise ValueError(f"unknown linear solver: {solver}")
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


def gaussian_solve(rows, unknowns, modulus):
    matrix, rhs, pivots = sparse_reduce(rows, modulus, unknowns)
    if matrix is None or len(pivots) != unknowns:
        raise UnderdeterminedProjection("Gaussian solve requires full rank")
    solution = [0] * unknowns
    for index, column in enumerate(pivots):
        if any(value % modulus for other, value in matrix[index].items()
               if other not in pivots):
            raise UnderdeterminedProjection("Gaussian solve has free variables")
        solution[column] = rhs[index] % modulus
    return solution


def prime_solve(rows, unknowns, modulus, solver, block_width=4):
    if solver in ("wiedemann", "block-wiedemann", "matrix-wiedemann"):
        try:
            if solver == "block-wiedemann":
                return block_wiedemann_solve(rows, unknowns, modulus, width=block_width)[0]
            if solver == "matrix-wiedemann":
                return matrix_wiedemann_solve(rows, unknowns, modulus, width=block_width)[0]
            return wiedemann_solve(rows, unknowns, modulus)
        except UnderdeterminedProjection:
            return gaussian_solve(rows, unknowns, modulus)
    if solver == "gaussian":
        return gaussian_solve(rows, unknowns, modulus)
    raise ValueError(f"unknown linear solver: {solver}")


def integer_nth_root(value, degree):
    low = 0
    high = 1 << ((value.bit_length() + degree - 1) // degree)
    while high - low > 1:
        middle = (low + high) // 2
        if middle ** degree <= value:
            low = middle
        else:
            high = middle
    return low


def prime_power_parts(modulus):
    if modulus < 2:
        raise ValueError("prime-power modulus must exceed one")
    for exponent in range(modulus.bit_length(), 1, -1):
        base = integer_nth_root(modulus, exponent)
        if base ** exponent == modulus:
            for divisor in range(2, min(base, 1000) + 1):
                if base % divisor == 0:
                    if divisor != base:
                        raise ValueError(f"modulus is not a prime power: {modulus}")
            return base, exponent
    for base in range(2, min(modulus, 1000) + 1):
        if modulus % base == 0:
            if base == modulus:
                return modulus, 1
            raise ValueError(f"modulus is not a prime power: {modulus}")
    return modulus, 1


def prime_power_target_residues(rows, modulus, unknowns, target_column, solver, block_width=4):
    prime, _ = prime_power_parts(modulus)
    base_reduction = sparse_reduce(rows, prime, unknowns)
    if base_reduction[0] is None:
        return []
    if len(base_reduction[2]) != unknowns:
        return unconstrained_residues(modulus)
    solution = prime_solve(rows, unknowns, prime, solver, block_width)
    current = prime
    while current < modulus:
        residual_rows = []
        for coefficients, value in rows:
            residual = sum(int(coefficient) * solution[int(column)]
                           for column, coefficient in coefficients.items()) - value
            if residual % current:
                raise UnderdeterminedProjection("prime-power lift has an invalid residue")
            residual_rows.append((coefficients, (-residual // current) % prime))
        correction = prime_solve(residual_rows, unknowns, prime, solver, block_width)
        for index in range(unknowns):
            solution[index] += current * correction[index]
        current *= prime
    for coefficients, value in rows:
        if sum(int(coefficient) * solution[int(column)]
               for column, coefficient in coefficients.items()) % modulus != value % modulus:
            raise UnderdeterminedProjection("prime-power relation verification failed")
    return [solution[target_column] % modulus]


def prime_power_factorization(value):
    from factorint import prime_power_factors
    return prime_power_factors(value)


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
                            reduction=None, solver="gaussian", block_width=4):
    if factors is None:
        factors = prime_power_factorization(modulus)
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
        residues = prime_power_target_residues(
            component_rows, factor, unknowns, target_column, solver, block_width)
        if not residues:
            return []
        residue_lists.append(residues)
    return combine_scalar_residues(residue_lists, factors)
