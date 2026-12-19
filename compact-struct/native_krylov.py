"""Optional native arbitrary-precision CSR matrix-vector multiplication."""

import ctypes
from pathlib import Path

import numpy as np

from binary_format import relation_int


_LIBRARY_PATH = Path(__file__).resolve().parent / "build" / "libcsr_krylov.so"
_LIBRARY = None
if _LIBRARY_PATH.exists():
    _LIBRARY = ctypes.CDLL(str(_LIBRARY_PATH))
    _LIBRARY.compact_csr_matvec.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_csr_matvec.restype = ctypes.c_int
    _LIBRARY.compact_csr_matvec_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_csr_matvec_u64.restype = ctypes.c_int
    _LIBRARY.compact_csr_matvec_block_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_csr_matvec_block_u64.restype = ctypes.c_int
    _LIBRARY.compact_csr_matvec_block.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_csr_matvec_block.restype = ctypes.c_int
    _LIBRARY.compact_block_dot_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_block_dot_u64.restype = ctypes.c_int
    _LIBRARY.compact_block_dot.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_block_dot.restype = ctypes.c_int
    _LIBRARY.compact_berlekamp_massey_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_berlekamp_massey_u64.restype = ctypes.c_int64
    _LIBRARY.compact_berlekamp_massey.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_berlekamp_massey.restype = ctypes.c_int64
    _LIBRARY.compact_polynomial_lcm_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_polynomial_lcm_u64.restype = ctypes.c_int64
    _LIBRARY.compact_polynomial_lcm.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_polynomial_lcm.restype = ctypes.c_int64
    _LIBRARY.compact_block_reconstruct_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_block_reconstruct_u64.restype = ctypes.c_int
    _LIBRARY.compact_block_reconstruct.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_block_reconstruct.restype = ctypes.c_int
    _LIBRARY.compact_csr_block_step_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIBRARY.compact_csr_block_step_u64.restype = ctypes.c_int
    _LIBRARY.compact_dense_rref_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    _LIBRARY.compact_dense_rref_u64.restype = ctypes.c_int64
    _LIBRARY.compact_dense_rref.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]
    _LIBRARY.compact_dense_rref.restype = ctypes.c_int64


def limbs(value, count):
    value = int(value)
    return [(value >> (64 * index)) & ((1 << 64) - 1) for index in range(count)]


def pack_limbs(values, count):
    values = np.asarray(values, dtype=object)
    packed = np.zeros(values.shape + (count,), dtype=np.uint64)
    for index in range(count):
        packed[..., index] = (values >> (64 * index)) & ((1 << 64) - 1)
    return packed


def unpack_limbs(values):
    values = np.asarray(values, dtype=object)
    result = values[..., 0]
    for index in range(1, values.shape[-1]):
        result = result + (values[..., index] << (64 * index))
    return result.tolist()


def dense_rref_native(values, right_side, modulus):
    if _LIBRARY is None:
        return None
    if int(modulus).bit_length() <= 64:
        packed = np.ascontiguousarray(values, dtype=np.uint64)
        packed_right = np.ascontiguousarray(right_side, dtype=np.uint64)
        if packed.ndim != 2 or packed_right.ndim != 1 or packed.shape[0] != len(packed_right):
            raise ValueError("native RREF input shape mismatch")
        rows, columns = packed.shape
        output = np.zeros_like(packed)
        output_right = np.zeros_like(packed_right)
        pivots = np.zeros(columns, dtype=np.uint32)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_dense_rref_u64(
            packed.ctypes.data_as(pointer), packed_right.ctypes.data_as(pointer),
            rows, columns, int(modulus), output.ctypes.data_as(pointer),
            output_right.ctypes.data_as(pointer),
            pivots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        if result == -4:
            return None, None, None
        if result < 0:
            raise RuntimeError(f"native RREF failed with code {result}")
        matrix = [{column: int(value) for column, value in enumerate(row) if value}
                  for row in output[:result]]
        return matrix, output_right[:result].tolist(), pivots[:result].tolist()
    rows = len(values)
    if not rows or not len(values[0]) or len(right_side) != rows:
        raise ValueError("native RREF input shape mismatch")
    columns = len(values[0])
    count = max(1, (int(modulus).bit_length() + 63) // 64)
    packed = pack_limbs(values, count)
    packed_right = pack_limbs(right_side, count)
    packed_modulus = pack_limbs(modulus, count)
    output = np.zeros((rows, columns, count), dtype=np.uint64)
    output_right = np.zeros((rows, count), dtype=np.uint64)
    pivots = np.zeros(columns, dtype=np.uint32)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_dense_rref(
        packed.ctypes.data_as(pointer), packed_right.ctypes.data_as(pointer),
        rows, columns, packed_modulus.ctypes.data_as(pointer), count,
        output.ctypes.data_as(pointer), output_right.ctypes.data_as(pointer),
        pivots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    if result == -4:
        return None, None, None
    if result < 0:
        raise RuntimeError(f"native RREF failed with code {result}")
    dense_output = unpack_limbs(output[:result])
    matrix = [{column: value for column, value in enumerate(row) if value}
              for row in dense_output]
    return matrix, unpack_limbs(output_right[:result]), pivots[:result].tolist()


def berlekamp_massey_native(sequence, modulus):
    if _LIBRARY is None:
        return None
    if int(modulus).bit_length() <= 64:
        packed = np.ascontiguousarray(sequence, dtype=np.uint64)
        if packed.ndim != 1 or not len(packed):
            return None
        output = np.zeros(len(packed) + 1, dtype=np.uint64)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_berlekamp_massey_u64(
            packed.ctypes.data_as(pointer), len(packed), int(modulus),
            output.ctypes.data_as(pointer))
        if result < 0:
            raise RuntimeError(f"native Berlekamp-Massey failed with code {result}")
        return output[:result].tolist()
    if not len(sequence):
        return None
    count = max(1, (int(modulus).bit_length() + 63) // 64)
    packed = pack_limbs(sequence, count)
    packed_modulus = pack_limbs(modulus, count)
    output = np.zeros((len(sequence) + 1, count), dtype=np.uint64)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_berlekamp_massey(
        packed.ctypes.data_as(pointer), len(sequence), packed_modulus.ctypes.data_as(pointer),
        count, output.ctypes.data_as(pointer))
    if result < 0:
        raise RuntimeError(f"native Berlekamp-Massey failed with code {result}")
    return unpack_limbs(output[:result])


def polynomial_lcm_native(first, second, modulus):
    if _LIBRARY is None:
        return None
    if int(modulus).bit_length() <= 64:
        first = np.ascontiguousarray(first, dtype=np.uint64)
        second = np.ascontiguousarray(second, dtype=np.uint64)
        if first.ndim != 1 or second.ndim != 1 or not len(first) or not len(second):
            return None
        output = np.zeros(len(first) + len(second), dtype=np.uint64)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_polynomial_lcm_u64(
            first.ctypes.data_as(pointer), len(first), second.ctypes.data_as(pointer),
            len(second), int(modulus), output.ctypes.data_as(pointer))
        if result < 0:
            raise RuntimeError(f"native polynomial LCM failed with code {result}")
        return output[:result].tolist()
    if not len(first) or not len(second):
        return None
    count = max(1, (int(modulus).bit_length() + 63) // 64)
    packed_first = pack_limbs(first, count)
    packed_second = pack_limbs(second, count)
    packed_modulus = pack_limbs(modulus, count)
    output = np.zeros((len(first) + len(second), count), dtype=np.uint64)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_polynomial_lcm(
        packed_first.ctypes.data_as(pointer), len(first),
        packed_second.ctypes.data_as(pointer), len(second),
        packed_modulus.ctypes.data_as(pointer), count, output.ctypes.data_as(pointer))
    if result < 0:
        raise RuntimeError(f"native polynomial LCM failed with code {result}")
    return unpack_limbs(output[:result])


def prepare_csr_native(row_ptr, col_idx, values, rhs_b, modulus):
    if _LIBRARY is None:
        return row_ptr, col_idx, values, rhs_b
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
    col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
    values = np.ascontiguousarray(values, dtype=np.int32)
    if int(modulus).bit_length() <= 64:
        rhs_array = np.asarray(rhs_b, dtype=np.uint64)
        if rhs_array.ndim == 2:
            rhs = np.ascontiguousarray(rhs_array[:, 0], dtype=np.uint64)
        else:
            rhs = np.ascontiguousarray(rhs_array, dtype=np.uint64)
        return row_ptr, col_idx, values, rhs
    modulus_limbs = max(1, (int(modulus).bit_length() + 63) // 64)
    rhs_array = np.asarray(rhs_b)
    source_limbs = rhs_array.shape[1] if rhs_array.ndim == 2 else 1
    count = max(modulus_limbs, source_limbs)
    if rhs_array.ndim == 2 and source_limbs == count:
        rhs = np.ascontiguousarray(rhs_b, dtype=np.uint64)
    else:
        rhs = np.ascontiguousarray(
            [limbs(relation_int(value), count) for value in rhs_b], dtype=np.uint64)
    return row_ptr, col_idx, values, rhs


def csr_matvec_native(row_ptr, col_idx, values, rhs_b, vector, modulus):
    if _LIBRARY is None:
        return None
    unknowns = len(vector)
    modulus_limbs = max(1, (int(modulus).bit_length() + 63) // 64)
    source_limbs = np.asarray(rhs_b).shape[1] if np.asarray(rhs_b).ndim == 2 else 1
    count = max(modulus_limbs, source_limbs)
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
    col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
    values = np.ascontiguousarray(values, dtype=np.int32)
    rows = len(row_ptr) - 1
    if int(modulus).bit_length() <= 64:
        rhs_array = np.asarray(rhs_b, dtype=np.uint64)
        if rhs_array.ndim == 2:
            rhs = np.ascontiguousarray(rhs_array[:, 0], dtype=np.uint64)
        else:
            rhs = np.ascontiguousarray(rhs_array, dtype=np.uint64)
        packed_vector = np.ascontiguousarray(vector, dtype=np.uint64)
        output = np.zeros(rows, dtype=np.uint64)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_csr_matvec_u64(
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rhs.ctypes.data_as(pointer), packed_vector.ctypes.data_as(pointer),
            int(modulus), unknowns, rows, output.ctypes.data_as(pointer))
        if result:
            raise RuntimeError(f"native CSR matvec failed with code {result}")
        return output.tolist()
    rhs_array = np.asarray(rhs_b)
    if rhs_array.ndim == 2 and rhs_array.shape[1] == count:
        rhs = np.ascontiguousarray(rhs_b, dtype=np.uint64)
    else:
        rhs = np.ascontiguousarray(
            [limbs(relation_int(value), count) for value in rhs_b], dtype=np.uint64)
    packed_vector = pack_limbs(vector, count)
    packed_modulus = pack_limbs(modulus, count)
    output = np.zeros((rows, count), dtype=np.uint64)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_csr_matvec(
        row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rhs.ctypes.data_as(pointer), packed_vector.ctypes.data_as(pointer),
        packed_modulus.ctypes.data_as(pointer), unknowns, count, rows,
        output.ctypes.data_as(pointer))
    if result:
        raise RuntimeError(f"native CSR matvec failed with code {result}")
    return unpack_limbs(output)


def csr_matvec_block_native(row_ptr, col_idx, values, rhs_b, vectors, modulus):
    if _LIBRARY is None:
        return None
    if int(modulus).bit_length() <= 64:
        packed_vectors = np.ascontiguousarray(vectors, dtype=np.uint64)
        if (packed_vectors.ndim != 2 or not packed_vectors.shape[0] or
                not packed_vectors.shape[1]):
            raise ValueError("native CSR block vectors must be a nonempty matrix")
        channels, unknowns = packed_vectors.shape
        rhs_array = np.asarray(rhs_b, dtype=np.uint64)
        if rhs_array.ndim == 2:
            rhs = np.ascontiguousarray(rhs_array, dtype=np.uint64)
            rhs_stride = rhs.shape[1]
        elif rhs_array.ndim == 1:
            rhs = np.ascontiguousarray(rhs_array, dtype=np.uint64)
            rhs_stride = 1
        else:
            raise ValueError("native CSR block RHS must be a vector or limb matrix")
        row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
        col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
        values = np.ascontiguousarray(values, dtype=np.int32)
        rows = len(row_ptr) - 1
        output = np.zeros((channels, rows), dtype=np.uint64)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_csr_matvec_block_u64(
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rhs.ctypes.data_as(pointer), packed_vectors.ctypes.data_as(pointer),
            int(modulus), unknowns, channels, rows, rhs_stride,
            output.ctypes.data_as(pointer))
        if result:
            raise RuntimeError(f"native CSR block matvec failed with code {result}")
        return output.tolist()
    channels = len(vectors)
    if not channels:
        raise ValueError("native CSR block vectors must be nonempty")
    unknowns = len(vectors[0])
    if not unknowns or any(len(vector) != unknowns for vector in vectors):
        raise ValueError("native CSR block vectors must be a nonempty matrix")
    modulus_limbs = max(1, (int(modulus).bit_length() + 63) // 64)
    rhs_array = np.asarray(rhs_b)
    source_limbs = rhs_array.shape[1] if rhs_array.ndim == 2 else 1
    count = max(modulus_limbs, source_limbs)
    if rhs_array.ndim == 2 and source_limbs == count:
        rhs = np.ascontiguousarray(rhs_b, dtype=np.uint64)
    elif rhs_array.ndim in (1, 2):
        rhs = np.ascontiguousarray(
            [limbs(relation_int(value), count) for value in rhs_b], dtype=np.uint64)
    else:
        raise ValueError("native CSR block RHS must be a vector or limb matrix")
    packed_vectors = pack_limbs(vectors, count)
    packed_modulus = pack_limbs(modulus, count)
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
    col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
    values = np.ascontiguousarray(values, dtype=np.int32)
    rows = len(row_ptr) - 1
    output = np.zeros((channels, rows, count), dtype=np.uint64)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_csr_matvec_block(
        row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rhs.ctypes.data_as(pointer), packed_vectors.ctypes.data_as(pointer),
        packed_modulus.ctypes.data_as(pointer), unknowns, count, channels, rows,
        output.ctypes.data_as(pointer))
    if result:
        raise RuntimeError(f"native CSR block matvec failed with code {result}")
    return unpack_limbs(output)


def block_dot_native(left, right, modulus, diagonal=False):
    if _LIBRARY is None:
        return None
    pointer = ctypes.POINTER(ctypes.c_uint64)
    if int(modulus).bit_length() <= 64:
        packed_left = np.ascontiguousarray(left, dtype=np.uint64)
        packed_right = np.ascontiguousarray(right, dtype=np.uint64)
        if (packed_left.ndim != 2 or packed_right.shape != packed_left.shape or
                not packed_left.shape[0] or not packed_left.shape[1]):
            raise ValueError("native block dot inputs must be matching nonempty matrices")
        channels, unknowns = packed_left.shape
        output = np.zeros(channels if diagonal else (channels, channels), dtype=np.uint64)
        result = _LIBRARY.compact_block_dot_u64(
            packed_left.ctypes.data_as(pointer), packed_right.ctypes.data_as(pointer),
            int(modulus), unknowns, channels, int(diagonal),
            output.ctypes.data_as(pointer))
        if result:
            raise RuntimeError(f"native block dot failed with code {result}")
        return output.tolist()
    channels = len(left)
    if not channels or len(right) != channels:
        raise ValueError("native block dot inputs must be matching nonempty matrices")
    unknowns = len(left[0])
    if (not unknowns or any(len(vector) != unknowns for vector in left) or
            any(len(vector) != unknowns for vector in right)):
        raise ValueError("native block dot inputs must be matching nonempty matrices")
    count = max(1, (int(modulus).bit_length() + 63) // 64)
    packed_left = pack_limbs(left, count)
    packed_right = pack_limbs(right, count)
    packed_modulus = pack_limbs(modulus, count)
    output = np.zeros((channels, count) if diagonal else (channels, channels, count),
                      dtype=np.uint64)
    result = _LIBRARY.compact_block_dot(
        packed_left.ctypes.data_as(pointer), packed_right.ctypes.data_as(pointer),
        packed_modulus.ctypes.data_as(pointer), unknowns, count, channels, int(diagonal),
        output.ctypes.data_as(pointer))
    if result:
        raise RuntimeError(f"native block dot failed with code {result}")
    return unpack_limbs(output)


def csr_block_step_native(row_ptr, col_idx, values, rhs_b, projections, vectors,
                          modulus, diagonal=False):
    if _LIBRARY is None or int(modulus).bit_length() > 64:
        return None
    packed_projections = np.ascontiguousarray(projections, dtype=np.uint64)
    packed_vectors = np.ascontiguousarray(vectors, dtype=np.uint64)
    if (packed_vectors.ndim != 2 or packed_projections.shape != packed_vectors.shape or
            not packed_vectors.shape[0] or not packed_vectors.shape[1]):
        raise ValueError("native block step inputs must be matching nonempty matrices")
    channels, unknowns = packed_vectors.shape
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
    col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
    values = np.ascontiguousarray(values, dtype=np.int32)
    rhs = np.asarray(rhs_b, dtype=np.uint64)
    rhs_stride = rhs.shape[1] if rhs.ndim == 2 else 1
    projected = np.zeros(channels if diagonal else (channels, channels), dtype=np.uint64)
    advanced = np.zeros_like(packed_vectors)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_csr_block_step_u64(
        row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rhs.ctypes.data_as(pointer), packed_projections.ctypes.data_as(pointer),
        packed_vectors.ctypes.data_as(pointer), int(modulus), unknowns, channels,
        len(row_ptr) - 1, rhs_stride, int(diagonal), projected.ctypes.data_as(pointer),
        advanced.ctypes.data_as(pointer))
    if result:
        raise RuntimeError(f"native CSR block step failed with code {result}")
    return projected.tolist(), advanced


def block_reconstruct_native(row_ptr, col_idx, values, rhs_b, right_sides,
                             connection, modulus):
    if _LIBRARY is None or len(connection) < 2:
        return None
    if int(modulus).bit_length() <= 64:
        packed_sides = np.ascontiguousarray(right_sides, dtype=np.uint64)
        packed_connection = np.ascontiguousarray(connection, dtype=np.uint64)
        if packed_sides.ndim != 2 or not packed_sides.shape[0] or not packed_sides.shape[1]:
            raise ValueError("native reconstruction right sides must be a nonempty matrix")
        channels, unknowns = packed_sides.shape
        rhs = np.asarray(rhs_b, dtype=np.uint64)
        rhs_stride = rhs.shape[1] if rhs.ndim == 2 else 1
        row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
        col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
        values = np.ascontiguousarray(values, dtype=np.int32)
        output = np.zeros_like(packed_sides)
        pointer = ctypes.POINTER(ctypes.c_uint64)
        result = _LIBRARY.compact_block_reconstruct_u64(
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rhs.ctypes.data_as(pointer), packed_sides.ctypes.data_as(pointer),
            packed_connection.ctypes.data_as(pointer), len(packed_connection),
            int(modulus), unknowns, channels, len(row_ptr) - 1, rhs_stride,
            output.ctypes.data_as(pointer))
        if result:
            raise RuntimeError(f"native block reconstruction failed with code {result}")
        return output.tolist()
    channels = len(right_sides)
    if not channels or not len(right_sides[0]):
        raise ValueError("native reconstruction right sides must be a nonempty matrix")
    unknowns = len(right_sides[0])
    count = max(1, (int(modulus).bit_length() + 63) // 64)
    packed_sides = pack_limbs(right_sides, count)
    packed_connection = pack_limbs(connection, count)
    packed_modulus = pack_limbs(modulus, count)
    rhs_array = np.asarray(rhs_b)
    if rhs_array.ndim == 2 and rhs_array.shape[1] == count:
        rhs = np.ascontiguousarray(rhs_b, dtype=np.uint64)
    else:
        rhs = pack_limbs([relation_int(value) for value in rhs_b], count)
    row_ptr = np.ascontiguousarray(row_ptr, dtype=np.uint32)
    col_idx = np.ascontiguousarray(col_idx, dtype=np.uint32)
    values = np.ascontiguousarray(values, dtype=np.int32)
    output = np.zeros((channels, unknowns, count), dtype=np.uint64)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    result = _LIBRARY.compact_block_reconstruct(
        row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rhs.ctypes.data_as(pointer), packed_sides.ctypes.data_as(pointer),
        packed_connection.ctypes.data_as(pointer), len(connection),
        packed_modulus.ctypes.data_as(pointer), unknowns, count, channels,
        len(row_ptr) - 1, output.ctypes.data_as(pointer))
    if result:
        raise RuntimeError(f"native block reconstruction failed with code {result}")
    return unpack_limbs(output)
