#!/usr/bin/env python3
"""Shared packed relation format for CPU and CUDA benchmarking."""

import numpy as np

MAGIC = 0x444c5031
VERSION = 1
VERSION_WIDE = 2
VERSION_MP = 3
VERSION_MP8 = 4
VERSION_MP16 = 5
VERSION_MP32 = 6
VERSION_MP64 = 7
VERSION_MP128 = 8
VERSION_MP256 = 9
VERSION_MP512 = 10
FB_MAX = 64
MP_LIMBS = 4
MP8_LIMBS = 8
MP16_LIMBS = 16
MP32_LIMBS = 32
MP64_LIMBS = 64
MP128_LIMBS = 128
MP256_LIMBS = 256
MP512_LIMBS = 512
UINT64_MASK = (1 << 64) - 1

HEADER_DTYPE = np.dtype([
    ("magic", "<u4"),
    ("version", "<u4"),
    ("candidates", "<u4"),
    ("emitted", "<u4"),
    ("smooth", "<u4"),
    ("cofactor", "<u4"),
    ("overflow", "<u4"),
    ("fb_count", "<u4"),
    ("relation_count_size", "<u4"),
    ("cols_size", "<u4"),
    ("exps_size", "<u4"),
    ("warmup_seconds", "<f8"),
    ("kernel_seconds", "<f8"),
    ("process_seconds", "<f8"),
])

RELATION_DTYPE = np.dtype([
    ("value", "<u4"),
    ("cofactor", "<u4"),
    ("a", "<u4"),
    ("b", "<u4"),
    ("count", "<u4"),
    ("cols", "<u2", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_WIDE = np.dtype([
    ("value", "<u8"),
    ("cofactor", "<u8"),
    ("a", "<u8"),
    ("b", "<u8"),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP = np.dtype([
    ("value", "<u8", (MP_LIMBS,)),
    ("cofactor", "<u8", (MP_LIMBS,)),
    ("a", "<u8", (MP_LIMBS,)),
    ("b", "<u8", (MP_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP8 = np.dtype([
    ("value", "<u8", (MP8_LIMBS,)),
    ("cofactor", "<u8", (MP8_LIMBS,)),
    ("a", "<u8", (MP8_LIMBS,)),
    ("b", "<u8", (MP8_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP16 = np.dtype([
    ("value", "<u8", (MP16_LIMBS,)),
    ("cofactor", "<u8", (MP16_LIMBS,)),
    ("a", "<u8", (MP16_LIMBS,)),
    ("b", "<u8", (MP16_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP32 = np.dtype([
    ("value", "<u8", (MP32_LIMBS,)),
    ("cofactor", "<u8", (MP32_LIMBS,)),
    ("a", "<u8", (MP32_LIMBS,)),
    ("b", "<u8", (MP32_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP64 = np.dtype([
    ("value", "<u8", (MP64_LIMBS,)),
    ("cofactor", "<u8", (MP64_LIMBS,)),
    ("a", "<u8", (MP64_LIMBS,)),
    ("b", "<u8", (MP64_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP128 = np.dtype([
    ("value", "<u8", (MP128_LIMBS,)),
    ("cofactor", "<u8", (MP128_LIMBS,)),
    ("a", "<u8", (MP128_LIMBS,)),
    ("b", "<u8", (MP128_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP256 = np.dtype([
    ("value", "<u8", (MP256_LIMBS,)),
    ("cofactor", "<u8", (MP256_LIMBS,)),
    ("a", "<u8", (MP256_LIMBS,)),
    ("b", "<u8", (MP256_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])

RELATION_DTYPE_MP512 = np.dtype([
    ("value", "<u8", (MP512_LIMBS,)),
    ("cofactor", "<u8", (MP512_LIMBS,)),
    ("a", "<u8", (MP512_LIMBS,)),
    ("b", "<u8", (MP512_LIMBS,)),
    ("count", "<u4"),
    ("cols", "<u4", (FB_MAX,)),
    ("exps", "<i4", (FB_MAX,)),
])


def relation_dtype(version=1):
    version = int(version)
    if version == VERSION:
        return RELATION_DTYPE
    if version == VERSION_WIDE:
        return RELATION_DTYPE_WIDE
    if version == VERSION_MP:
        return RELATION_DTYPE_MP
    if version == VERSION_MP8:
        return RELATION_DTYPE_MP8
    if version == VERSION_MP16:
        return RELATION_DTYPE_MP16
    if version == VERSION_MP32:
        return RELATION_DTYPE_MP32
    if version == VERSION_MP64:
        return RELATION_DTYPE_MP64
    if version == VERSION_MP128:
        return RELATION_DTYPE_MP128
    if version == VERSION_MP256:
        return RELATION_DTYPE_MP256
    if version == VERSION_MP512:
        return RELATION_DTYPE_MP512
    raise ValueError(f"unsupported relation version: {version}")


def record_size(version=1):
    return relation_dtype(version).itemsize


def relation_int(value):
    """Decode either a scalar record field or a little-endian limb array."""
    if np.asarray(value).ndim == 0:
        return int(value)
    return sum(int(limb) << (64 * index)
               for index, limb in enumerate(value))


def int_to_limbs(value, limbs=MP_LIMBS):
    value = int(value)
    if value < 0 or value >= 1 << (64 * limbs):
        raise ValueError(f"integer does not fit in {limbs} limbs")
    return [(value >> (64 * index)) & UINT64_MASK
            for index in range(limbs)]


def make_relation_array(candidates):
    return np.zeros(candidates, dtype=RELATION_DTYPE)


def write_relation_binary(path, header, factor_base, relations):
    with open(path, "wb") as handle:
        handle.write(np.asarray(header, dtype=HEADER_DTYPE).tobytes())
        handle.write(np.asarray(factor_base, dtype="<u4").tobytes())
        handle.write(np.ascontiguousarray(relations).tobytes())


def read_relation_binary(path):
    with open(path, "rb") as handle:
        header = np.fromfile(handle, dtype=HEADER_DTYPE, count=1)
        if len(header) != 1 or int(header["magic"][0]) != MAGIC:
            raise ValueError("bad relation binary header")
        record = header[0]
        fb_count = int(record["fb_count"])
        emitted = int(record["emitted"])
        factor_base = np.fromfile(handle, dtype="<u4", count=fb_count).tolist()
        relations = np.fromfile(handle,
                                dtype=relation_dtype(int(record["version"])),
                                count=emitted)
        return record, factor_base, relations


def parse_relation_bytes(data):
    record = np.frombuffer(data[:HEADER_DTYPE.itemsize], dtype=HEADER_DTYPE, count=1)[0]
    if int(record["magic"]) != MAGIC:
        raise ValueError("bad relation binary header")
    dtype = relation_dtype(int(record["version"]))
    fb_count = int(record["fb_count"])
    emitted = int(record["emitted"])
    factor_start = HEADER_DTYPE.itemsize
    relation_start = factor_start + 4 * fb_count
    factor_base = np.frombuffer(data[factor_start:relation_start],
                                dtype="<u4", count=fb_count).tolist()
    relations = np.frombuffer(data[relation_start:relation_start + emitted * dtype.itemsize],
                              dtype=dtype, count=emitted)
    return record, factor_base, relations


def relation_output_size(candidates, fb_count=6, version=1):
    return HEADER_DTYPE.itemsize + 4 * fb_count + candidates * record_size(version)
