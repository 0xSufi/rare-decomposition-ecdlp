#!/usr/bin/env python3
"""Check native arbitrary-precision CSR products and integration performance."""

import os
import random
import time

import numpy as np

from check_csr_krylov import csr_data
from mp_engine import MP_PRIMES
from native_krylov import (block_dot_native, block_reconstruct_native,
                           csr_block_step_native, csr_matvec_block_native,
                           csr_matvec_native, dense_rref_native, limbs,
                           prepare_csr_native)

os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
from sparse import (berlekamp_massey, block_dot, csr_block_step, csr_matvec,
                    csr_matvec_block, polynomial_lcm, sparse_reduce)


def reference(row_ptr, col_idx, values, rhs_a, rhs_b, vector, modulus):
    result = []
    for row in range(len(row_ptr) - 1):
        total = sum(int(values[position]) * vector[int(col_idx[position])]
                    for position in range(int(row_ptr[row]), int(row_ptr[row + 1])))
        total -= int(rhs_b[row]) * vector[-1]
        result.append(total % modulus)
    return result


def synthetic_checks():
    random.seed(71)
    for n in (1, 3, 8, 32):
        for modulus in (3, 101, (1 << 64) - 59, (1 << 128) - 159,
                        (MP_PRIMES[256][0] - 1) // 2):
            matrix = [{column: random.randrange(-5, 6) for column in range(n)
                       if random.random() < 0.4} for _ in range(n)]
            vector = [random.randrange(modulus) for _ in range(n)]
            rhs_b = [random.randrange(modulus) for _ in range(n)]
            data = csr_data(matrix, rhs_b, rhs_b)
            expected = reference(*data, vector, modulus)
            if csr_matvec_native(data[0], data[1], data[2], data[4], vector, modulus) != expected:
                raise SystemExit(f"native CSR product differs at {n=} {modulus=}")
            packed = np.asarray([limbs(value, max(1, (modulus.bit_length() + 63) // 64))
                                 for value in rhs_b], dtype=np.uint64)
            if csr_matvec_native(data[0], data[1], data[2], packed, vector, modulus) != expected:
                raise SystemExit("packed-limb native CSR product differs")
            short_values = [value & ((1 << 128) - 1) for value in rhs_b]
            short_packed = np.asarray([limbs(value, 2) for value in short_values], dtype=np.uint64)
            short_expected = reference(*data[:4], short_values, vector, modulus)
            if csr_matvec_native(data[0], data[1], data[2], short_packed,
                                 vector, modulus) != short_expected:
                raise SystemExit("short-limb native CSR product differs")
            arena_packed = np.asarray([limbs(value, 4) for value in rhs_b], dtype=np.uint64)
            if csr_matvec_native(data[0], data[1], data[2], arena_packed,
                                 vector, modulus) != expected:
                raise SystemExit("four-limb native-arena CSR product differs")
            if csr_matvec(data[0], data[1], data[2], data[4], vector, modulus) != expected:
                raise SystemExit("sparse.py native integration differs")
            vectors = [vector, [(3 * value + 1) % modulus for value in vector]]
            expected_block = [reference(*data, item, modulus) for item in vectors]
            if csr_matvec_block(data[0], data[1], data[2], arena_packed,
                                vectors, modulus) != expected_block:
                raise SystemExit("sparse.py block CSR integration differs")
            if csr_matvec_block_native(
                    data[0], data[1], data[2], arena_packed, vectors, modulus) != expected_block:
                raise SystemExit("native block CSR product differs")
            prepared = prepare_csr_native(data[0], data[1], data[2], data[4], modulus)
            if csr_matvec_native(*prepared, vector, modulus) != expected:
                raise SystemExit("prepared native CSR product differs")
            if csr_matvec_block_native(prepared[0], prepared[1], prepared[2], prepared[3],
                                       vectors, modulus) != expected_block:
                raise SystemExit("prepared native block CSR product differs")
            expected_dot = [[sum(left_value * right_value
                                 for left_value, right_value in zip(left_row, right_row)) % modulus
                             for right_row in vectors] for left_row in vectors]
            expected_diagonal = [expected_dot[index][index] for index in range(len(vectors))]
            if block_dot_native(vectors, vectors, modulus) != expected_dot:
                raise SystemExit("native full block dot differs")
            if block_dot_native(vectors, vectors, modulus, diagonal=True) != expected_diagonal:
                raise SystemExit("native diagonal block dot differs")
            step_projected, step_advanced = csr_block_step(
                data[0], data[1], data[2], arena_packed, vectors, vectors, modulus,
                diagonal=True)
            if (step_projected != expected_diagonal or
                    np.asarray(step_advanced).tolist() != expected_block):
                raise SystemExit("combined CSR block step differs")
    print("native CSR products match Python at small, 64/128-bit, and 255-bit moduli")


def recurrence_checks():
    random.seed(80)
    for modulus in (101, (1 << 64) - 59, (MP_PRIMES[256][0] - 1) // 2):
        for count in (1, 8, 33):
            sequence = [random.randrange(modulus) for _ in range(count)]
            first = [random.randrange(modulus) for _ in range(9)]
            second = [random.randrange(modulus) for _ in range(7)]
            try:
                os.environ["DLP_NATIVE_CSR_MATVEC"] = "0"
                expected_bm = berlekamp_massey(sequence, modulus)
                pairs = ((first, second), (first, first), ([0], first), ([0], [0]))
                expected_lcms = [polynomial_lcm(left, right, modulus)
                                 for left, right in pairs]
                os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
                actual_bm = berlekamp_massey(sequence, modulus)
                actual_lcms = [polynomial_lcm(left, right, modulus)
                               for left, right in pairs]
            finally:
                os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
            if actual_bm != expected_bm or actual_lcms != expected_lcms:
                raise SystemExit(f"native recurrence differs at {modulus=} {count=}")
    print("native Berlekamp-Massey and polynomial LCM match Python")


def rref_checks():
    random.seed(913)
    for modulus in (101, (1 << 64) - 59, (1 << 128) - 159,
                    (MP_PRIMES[256][0] - 1) // 2):
        for n in (1, 3, 8):
            dense = [[random.randrange(modulus) for _ in range(n)] for _ in range(n + 3)]
            right_side = [random.randrange(modulus) for _ in range(n + 3)]
            rows = [({column: value for column, value in enumerate(row) if value}, rhs)
                    for row, rhs in zip(dense, right_side)]
            expected = sparse_reduce(rows, modulus, n)
            actual = dense_rref_native(dense, right_side, modulus)
            if actual != expected:
                raise SystemExit(f"native RREF differs at {modulus=} {n=}")
        dense = [[1, 1], [2, 2]]
        right_side = [3, 7]
        rows = [({0: 1, 1: 1}, 3), ({0: 2, 1: 2}, 7)]
        expected = sparse_reduce(rows, modulus, 2)
        actual = dense_rref_native(dense, right_side, modulus)
        if actual != expected or actual[0] is not None:
            raise SystemExit("native RREF inconsistency handling differs")
    print("native dense RREF matches Python, including inconsistent systems")


def benchmark_wide_rref():
    random.seed(916)
    for modulus in ((1 << 128) - 159, (MP_PRIMES[256][0] - 1) // 2):
        n = 64
        dense = [[random.randrange(modulus) for _ in range(n)] for _ in range(96)]
        right_side = [random.randrange(modulus) for _ in range(96)]
        rows = [({column: value for column, value in enumerate(row) if value}, rhs)
                for row, rhs in zip(dense, right_side)]
        iterations = 10
        started = time.perf_counter()
        for _ in range(iterations):
            expected = sparse_reduce(rows, modulus, n)
        python_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(iterations):
            actual = dense_rref_native(dense, right_side, modulus)
        native_seconds = time.perf_counter() - started
        if actual != expected:
            raise SystemExit("wide native RREF benchmark differs")
        print(f"{modulus.bit_length()}-bit dense RREF, 10 iterations: "
              f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
              f"ratio={python_seconds / native_seconds:.2f}x")


def benchmark():
    random.seed(72)
    n = 64
    modulus = (MP_PRIMES[256][0] - 1) // 2
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    vector = [random.randrange(modulus) for _ in range(n)]
    rhs_b = [random.randrange(modulus) for _ in range(n)]
    data = csr_data(matrix, rhs_b, rhs_b)
    iterations = 200
    started = time.perf_counter()
    for _ in range(iterations):
        expected = reference(*data, vector, modulus)
    reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        actual = csr_matvec_native(data[0], data[1], data[2], data[4], vector, modulus)
    native_seconds = time.perf_counter() - started
    if actual != expected:
        raise SystemExit("benchmark native product differs")
    print(f"CSR matvec 64 rows/{len(data[1])} nnz, 200 iterations: "
          f"Python={reference_seconds:.6f}s native={native_seconds:.6f}s "
          f"ratio={reference_seconds / native_seconds:.2f}x")


def benchmark_u64():
    random.seed(75)
    n = 64
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    for modulus in (101, 1009, 1000003):
        vector = [random.randrange(modulus) for _ in range(n)]
        rhs_b = [random.randrange(modulus) for _ in range(n)]
        data = csr_data(matrix, rhs_b, rhs_b)
        started = time.perf_counter()
        for _ in range(200):
            expected = reference(*data, vector, modulus)
        reference_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(200):
            actual = csr_matvec_native(data[0], data[1], data[2], data[4], vector, modulus)
        native_seconds = time.perf_counter() - started
        if actual != expected:
            raise SystemExit("u64 benchmark native product differs")
        print(f"u64 CSR matvec modulus {modulus}: Python={reference_seconds:.6f}s "
              f"native={native_seconds:.6f}s ratio={reference_seconds / native_seconds:.2f}x")


def benchmark_block_u64():
    random.seed(76)
    n = 64
    modulus = 1000003
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    vectors = [[random.randrange(modulus) for _ in range(n)] for _ in range(64)]
    rhs_b = [random.randrange(modulus) for _ in range(n)]
    data = csr_data(matrix, rhs_b, rhs_b)
    packed = np.asarray([limbs(value, 4) for value in rhs_b], dtype=np.uint64)
    expected = [reference(*data, vector, modulus) for vector in vectors]
    iterations = 20
    started = time.perf_counter()
    for _ in range(iterations):
        separate = [csr_matvec_native(data[0], data[1], data[2], packed, vector, modulus)
                    for vector in vectors]
    separate_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        actual = csr_matvec_block_native(
            data[0], data[1], data[2], packed, vectors, modulus)
    block_seconds = time.perf_counter() - started
    prepared = prepare_csr_native(data[0], data[1], data[2], packed, modulus)
    started = time.perf_counter()
    for _ in range(iterations):
        prepared_actual = csr_matvec_block_native(
            prepared[0], prepared[1], prepared[2], prepared[3], vectors, modulus)
    prepared_seconds = time.perf_counter() - started
    if separate != expected or actual != expected or prepared_actual != expected:
        raise SystemExit("block u64 benchmark native product differs")
    print(f"u64 CSR block matvec 64 channels/{len(data[1])} nnz, 20 iterations: "
          f"separate={separate_seconds:.6f}s block={block_seconds:.6f}s "
          f"ratio={separate_seconds / block_seconds:.2f}x "
          f"prepared={prepared_seconds:.6f}s "
          f"prepared_ratio={block_seconds / prepared_seconds:.2f}x")


def benchmark_block_wide():
    random.seed(77)
    n = 64
    modulus = (MP_PRIMES[256][0] - 1) // 2
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    vectors = [[random.randrange(modulus) for _ in range(n)] for _ in range(64)]
    rhs_b = [random.randrange(modulus) for _ in range(n)]
    data = csr_data(matrix, rhs_b, rhs_b)
    packed = np.asarray([limbs(value, 4) for value in rhs_b], dtype=np.uint64)
    expected = [reference(*data, vector, modulus) for vector in vectors]
    iterations = 20
    started = time.perf_counter()
    for _ in range(iterations):
        separate = [csr_matvec_native(data[0], data[1], data[2], packed, vector, modulus)
                    for vector in vectors]
    separate_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        actual = csr_matvec_block_native(
            data[0], data[1], data[2], packed, vectors, modulus)
    block_seconds = time.perf_counter() - started
    if separate != expected or actual != expected:
        raise SystemExit("wide block benchmark native product differs")
    print(f"255-bit CSR block matvec 64 channels/{len(data[1])} nnz, 20 iterations: "
          f"separate={separate_seconds:.6f}s block={block_seconds:.6f}s "
          f"ratio={separate_seconds / block_seconds:.2f}x")


def benchmark_block_dot():
    random.seed(78)
    n = 220
    wide = (MP_PRIMES[256][0] - 1) // 2
    for modulus, channels, diagonal in ((1000003, 64, True), (1000003, 4, False),
                                        (wide, 64, True), (wide, 4, False)):
        left = [[random.randrange(modulus) for _ in range(n)] for _ in range(channels)]
        right = [[random.randrange(modulus) for _ in range(n)] for _ in range(channels)]
        if diagonal:
            expected = [sum(a * b for a, b in zip(left_row, right_row)) % modulus
                        for left_row, right_row in zip(left, right)]
        else:
            expected = [[sum(a * b for a, b in zip(left_row, right_row)) % modulus
                         for right_row in right] for left_row in left]
        iterations = 20
        started = time.perf_counter()
        for _ in range(iterations):
            if diagonal:
                python = [sum(a * b for a, b in zip(left_row, right_row)) % modulus
                          for left_row, right_row in zip(left, right)]
            else:
                python = [[sum(a * b for a, b in zip(left_row, right_row)) % modulus
                           for right_row in right] for left_row in left]
        python_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(iterations):
            actual = block_dot_native(left, right, modulus, diagonal=diagonal)
        native_seconds = time.perf_counter() - started
        object_seconds = None
        if modulus.bit_length() > 64:
            os.environ["DLP_NATIVE_CSR_MATVEC"] = "0"
            started = time.perf_counter()
            for _ in range(iterations):
                object_actual = block_dot(left, right, modulus, diagonal=diagonal)
            object_seconds = time.perf_counter() - started
            os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
            if object_actual != expected:
                raise SystemExit("object-array block dot benchmark differs")
        if python != expected or actual != expected:
            raise SystemExit("block dot benchmark native product differs")
        shape = "diagonal" if diagonal else "full"
        suffix = (f" object={object_seconds:.6f}s "
                  f"object_ratio={python_seconds / object_seconds:.2f}x"
                  if object_seconds is not None else "")
        print(f"{modulus.bit_length()}-bit {shape} block dot {channels} channels/{n} entries: "
              f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
              f"ratio={python_seconds / native_seconds:.2f}x{suffix}")


def benchmark_block_step():
    random.seed(79)
    n = 64
    modulus = 1000003
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    projections = [[random.randrange(modulus) for _ in range(n)] for _ in range(64)]
    vectors = [[random.randrange(modulus) for _ in range(n)] for _ in range(64)]
    rhs_b = [random.randrange(modulus) for _ in range(n)]
    data = csr_data(matrix, rhs_b, rhs_b)
    prepared = prepare_csr_native(data[0], data[1], data[2], data[4], modulus)
    iterations = 20
    started = time.perf_counter()
    for _ in range(iterations):
        expected_dot = block_dot_native(projections, vectors, modulus, diagonal=True)
        expected_advanced = csr_matvec_block_native(
            prepared[0], prepared[1], prepared[2], prepared[3], vectors, modulus)
    separate_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        actual = csr_block_step_native(
            prepared[0], prepared[1], prepared[2], prepared[3], projections, vectors,
            modulus, diagonal=True)
    combined_seconds = time.perf_counter() - started
    if actual[0] != expected_dot or actual[1].tolist() != expected_advanced:
        raise SystemExit("combined block step benchmark differs")
    print(f"u64 combined block step 64 channels/{len(data[1])} nnz, 20 iterations: "
          f"separate={separate_seconds:.6f}s combined={combined_seconds:.6f}s "
          f"ratio={separate_seconds / combined_seconds:.2f}x")


def benchmark_recurrence():
    random.seed(81)
    for modulus in (1000003, (1 << 64) - 59):
        sequence = [random.randrange(modulus) for _ in range(442)]
        first = [random.randrange(modulus) for _ in range(56)]
        second = [random.randrange(modulus) for _ in range(56)]
        iterations = 50
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "0"
        started = time.perf_counter()
        for _ in range(iterations):
            expected_bm = berlekamp_massey(sequence, modulus)
            expected_lcm = polynomial_lcm(first, second, modulus)
        python_seconds = time.perf_counter() - started
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
        started = time.perf_counter()
        for _ in range(iterations):
            actual_bm = berlekamp_massey(sequence, modulus)
            actual_lcm = polynomial_lcm(first, second, modulus)
        native_seconds = time.perf_counter() - started
        if actual_bm != expected_bm or actual_lcm != expected_lcm:
            raise SystemExit("native recurrence benchmark differs")
        print(f"{modulus.bit_length()}-bit BM/LCM, 50 iterations: "
              f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
              f"ratio={python_seconds / native_seconds:.2f}x")


def benchmark_reconstruction():
    random.seed(82)
    n = 64
    channels = 64
    degree = 55
    modulus = 1000003
    matrix = [{column: random.randrange(-7, 8) for column in range(n)
               if random.random() < 0.12} for _ in range(n)]
    right_sides = [[random.randrange(modulus) for _ in range(n)] for _ in range(channels)]
    rhs_b = [random.randrange(modulus) for _ in range(n)]
    connection = [random.randrange(modulus) for _ in range(degree)] + [1]
    data = csr_data(matrix, rhs_b, rhs_b)
    prepared = prepare_csr_native(data[0], data[1], data[2], data[4], modulus)
    iterations = 20
    started = time.perf_counter()
    for _ in range(iterations):
        inverse = pow(connection[-1], -1, modulus)
        powers = [list(rhs) for rhs in right_sides]
        expected = [[0] * n for _ in range(channels)]
        for position in range(1, degree + 1):
            coefficient = connection[degree - position]
            for channel in range(channels):
                for index in range(n):
                    expected[channel][index] = (
                        expected[channel][index] - inverse * coefficient *
                        powers[channel][index]) % modulus
            if position < degree:
                powers = csr_matvec_block_native(
                    prepared[0], prepared[1], prepared[2], prepared[3], powers, modulus)
    python_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        actual = block_reconstruct_native(
            prepared[0], prepared[1], prepared[2], prepared[3], right_sides,
            connection, modulus)
    native_seconds = time.perf_counter() - started
    if actual != expected:
        raise SystemExit("native block reconstruction benchmark differs")
    print(f"u64 block reconstruction {channels} channels/degree {degree}, 20 iterations: "
          f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
          f"ratio={python_seconds / native_seconds:.2f}x")


def benchmark_wide_berlekamp():
    random.seed(905)
    for modulus in ((1 << 128) - 159, (MP_PRIMES[256][0] - 1) // 2):
        sequence = [random.randrange(modulus) for _ in range(442)]
        iterations = 20
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "0"
        started = time.perf_counter()
        for _ in range(iterations):
            expected = berlekamp_massey(sequence, modulus)
        python_seconds = time.perf_counter() - started
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
        started = time.perf_counter()
        for _ in range(iterations):
            actual = berlekamp_massey(sequence, modulus)
        native_seconds = time.perf_counter() - started
        if actual != expected:
            raise SystemExit("wide native Berlekamp-Massey benchmark differs")
        print(f"{modulus.bit_length()}-bit Berlekamp-Massey, 20 iterations: "
              f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
              f"ratio={python_seconds / native_seconds:.2f}x")


def benchmark_wide_lcm():
    random.seed(908)
    for modulus in ((1 << 128) - 159, (MP_PRIMES[256][0] - 1) // 2):
        first = [random.randrange(modulus) for _ in range(56)]
        second = [random.randrange(modulus) for _ in range(56)]
        iterations = 20
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "0"
        started = time.perf_counter()
        for _ in range(iterations):
            expected = polynomial_lcm(first, second, modulus)
        python_seconds = time.perf_counter() - started
        os.environ["DLP_NATIVE_CSR_MATVEC"] = "1"
        started = time.perf_counter()
        for _ in range(iterations):
            actual = polynomial_lcm(first, second, modulus)
        native_seconds = time.perf_counter() - started
        if actual != expected:
            raise SystemExit("wide native polynomial LCM benchmark differs")
        print(f"{modulus.bit_length()}-bit polynomial LCM, 20 iterations: "
              f"Python={python_seconds:.6f}s native={native_seconds:.6f}s "
              f"ratio={python_seconds / native_seconds:.2f}x")


def benchmark_wide_reconstruction():
    random.seed(911)
    for modulus in ((1 << 128) - 159, (MP_PRIMES[256][0] - 1) // 2):
        n = 64
        channels = 64
        degree = 55
        matrix = [{column: random.randrange(-7, 8) for column in range(n)
                   if random.random() < 0.12} for _ in range(n)]
        right_sides = [[random.randrange(modulus) for _ in range(n)]
                       for _ in range(channels)]
        rhs_b = [random.randrange(modulus) for _ in range(n)]
        connection = [random.randrange(modulus) for _ in range(degree)] + [1]
        data = csr_data(matrix, rhs_b, rhs_b)
        prepared = prepare_csr_native(data[0], data[1], data[2], data[4], modulus)
        iterations = 20
        started = time.perf_counter()
        for _ in range(iterations):
            inverse = pow(connection[-1], -1, modulus)
            powers = [list(rhs) for rhs in right_sides]
            expected = [[0] * n for _ in range(channels)]
            for position in range(1, degree + 1):
                coefficient = connection[degree - position]
                for channel in range(channels):
                    for index in range(n):
                        expected[channel][index] = (
                            expected[channel][index] - inverse * coefficient *
                            powers[channel][index]) % modulus
                if position < degree:
                    powers = csr_matvec_block_native(
                        prepared[0], prepared[1], prepared[2], prepared[3], powers, modulus)
        python_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(iterations):
            actual = block_reconstruct_native(
                prepared[0], prepared[1], prepared[2], prepared[3], right_sides,
                connection, modulus)
        native_seconds = time.perf_counter() - started
        if actual != expected:
            raise SystemExit("wide native block reconstruction benchmark differs")
        print(f"{modulus.bit_length()}-bit block reconstruction {channels} channels/"
              f"degree {degree}, 20 iterations: Python={python_seconds:.6f}s "
              f"native={native_seconds:.6f}s ratio={python_seconds / native_seconds:.2f}x")


def main():
    synthetic_checks()
    recurrence_checks()
    rref_checks()
    benchmark_wide_rref()
    benchmark()
    benchmark_u64()
    benchmark_block_u64()
    benchmark_block_wide()
    benchmark_block_dot()
    benchmark_block_step()
    benchmark_recurrence()
    benchmark_reconstruction()
    benchmark_wide_berlekamp()
    benchmark_wide_lcm()
    benchmark_wide_reconstruction()
    print("native Krylov checks passed")


if __name__ == "__main__":
    main()
