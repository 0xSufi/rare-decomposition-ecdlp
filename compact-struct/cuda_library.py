#!/usr/bin/env python3
"""Persistent pinned CUDA collector exposed through ctypes."""

import ctypes
import numpy as np

from binary_format import (FB_MAX, HEADER_DTYPE, RELATION_DTYPE,
                           RELATION_DTYPE_WIDE, int_to_limbs,
                           parse_relation_bytes, relation_dtype, relation_output_size)

FB_INDEX_MAX = 65536
MAX_RECORD_BYTES = max(RELATION_DTYPE.itemsize, RELATION_DTYPE_WIDE.itemsize)


class DlpMpView(ctypes.Structure):
    _fields_ = [
        ("primes", ctypes.c_void_p),
        ("relations", ctypes.c_void_p),
        ("fb_count", ctypes.c_uint32),
        ("candidates", ctypes.c_uint32),
        ("emitted", ctypes.c_uint32),
        ("smooth", ctypes.c_uint32),
        ("cofactor", ctypes.c_uint32),
        ("overflow", ctypes.c_uint32),
        ("warmup_seconds", ctypes.c_double),
        ("kernel_seconds", ctypes.c_double),
        ("transfer_seconds", ctypes.c_double),
        ("process_seconds", ctypes.c_double),
    ]


class CudaRelationCollector:
    def __init__(self, library_path, max_candidates=262144):
        self.library = ctypes.CDLL(library_path)
        self.max_candidates = max_candidates
        self.context = ctypes.c_void_p()
        self._configure()

    def _configure(self):
        lib = self.library
        lib.dlp_create.argtypes = [ctypes.c_uint32]
        lib.dlp_create.restype = ctypes.c_void_p
        lib.dlp_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_destroy.restype = None
        lib.dlp_collect.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_collect.restype = ctypes.c_int
        self.context = lib.dlp_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create CUDA context")

    def collect(self, p, g, h, bound, candidates, seed):
        if candidates > self.max_candidates:
            raise ValueError("candidates exceed persistent CUDA capacity")
        needed = relation_output_size(candidates, FB_INDEX_MAX, 2 if p >= (1 << 32) else 1)
        output = np.zeros(needed, dtype=np.uint8)
        emitted = ctypes.c_uint32()
        transfer_seconds = ctypes.c_double()
        kernel_seconds = ctypes.c_double()
        result = self.library.dlp_collect(
            self.context, ctypes.c_uint64(p), ctypes.c_uint64(g),
            ctypes.c_uint64(h), ctypes.c_uint64(seed),
            ctypes.c_uint32(bound), ctypes.c_uint32(candidates),
            output.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(output.nbytes),
            ctypes.byref(emitted),
            ctypes.byref(transfer_seconds),
            ctypes.byref(kernel_seconds))
        if result != 0:
            raise RuntimeError(f"CUDA collector failed with code {result}")
        record, factor_base, relations = parse_relation_bytes(output.tobytes())
        return {
            "device": "cuda-library",
            "candidates": int(record["candidates"]),
            "emitted": int(record["emitted"]),
            "smooth": int(record["smooth"]),
            "cofactor": int(record["cofactor"]),
            "overflow": int(record["overflow"]),
            "warmup_seconds": float(record["warmup_seconds"]),
            "kernel_seconds": float(kernel_seconds.value),
            "transfer_seconds": float(transfer_seconds.value),
            "process_seconds": float(kernel_seconds.value + transfer_seconds.value),
            "factor_base": [int(x) for x in factor_base],
            "relations": relations,
        }

    def close(self):
        if self.context:
            self.library.dlp_destroy(self.context)
            self.context = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _configure_view_api(library, symbol):
    limb_pointer = ctypes.POINTER(ctypes.c_uint64)
    function = getattr(library, symbol)
    function.argtypes = [
        ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(DlpMpView), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = ctypes.c_int


class CudaMpRelationCollector:
    version = 3
    device = "cuda-library-mp"
    create_symbol = "dlp_mp_create"
    collect_symbol = "dlp_mp_collect"
    destroy_symbol = "dlp_mp_destroy"
    view_symbol = "dlp_mp_collect_view"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.view_symbol = cls.collect_symbol + "_view"

    def __init__(self, library_path, max_candidates=262144):
        self.library = ctypes.CDLL(library_path)
        self.max_candidates = max_candidates
        self.context = ctypes.c_void_p()
        self._configure()
        _configure_view_api(self.library, self.view_symbol)

    def _configure(self):
        lib = self.library
        lib.dlp_mp_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp_create.restype = ctypes.c_void_p
        lib.dlp_mp_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp_collect.restype = ctypes.c_int
        lib.dlp_mp_collect_view.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(DlpMpView), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp_collect_view.restype = ctypes.c_int
        self.context = lib.dlp_mp_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create multi-precision CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 4)(*int_to_limbs(value))

    def collect(self, p, g, h, bound, candidates, seed):
        if candidates > self.max_candidates:
            raise ValueError("candidates exceed persistent CUDA capacity")
        factor_capacity = max(1, min(int(bound), int(p) - 1) // 2 + 1)
        needed = relation_output_size(candidates, factor_capacity, self.version)
        output = np.zeros(needed, dtype=np.uint8)
        emitted = ctypes.c_uint32()
        transfer_seconds = ctypes.c_double()
        kernel_seconds = ctypes.c_double()
        p_limbs = self._limbs(p)
        g_limbs = self._limbs(g)
        h_limbs = self._limbs(h)
        result = getattr(self.library, self.collect_symbol)(
            self.context, p_limbs, g_limbs, h_limbs,
            ctypes.c_uint64(seed), ctypes.c_uint32(bound),
            ctypes.c_uint32(candidates),
            output.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(output.nbytes), ctypes.byref(emitted),
            ctypes.byref(transfer_seconds), ctypes.byref(kernel_seconds))
        if result != 0:
            raise RuntimeError(f"multi-precision CUDA collector failed with code {result}")
        record, factor_base, relations = parse_relation_bytes(output.tobytes())
        return {
            "device": self.device,
            "candidates": int(record["candidates"]),
            "emitted": int(record["emitted"]),
            "smooth": int(record["smooth"]),
            "cofactor": int(record["cofactor"]),
            "overflow": int(record["overflow"]),
            "warmup_seconds": float(record["warmup_seconds"]),
            "kernel_seconds": float(kernel_seconds.value),
            "transfer_seconds": float(transfer_seconds.value),
            "process_seconds": float(kernel_seconds.value + transfer_seconds.value),
            "factor_base": [int(x) for x in factor_base],
            "relations": relations,
        }

    def collect_view(self, p, g, h, bound, candidates, seed):
        """Return borrowed pinned buffers; consume them before closing this collector."""
        if candidates > self.max_candidates:
            raise ValueError("candidates exceed persistent CUDA capacity")
        view = DlpMpView()
        emitted = ctypes.c_uint32()
        transfer_seconds = ctypes.c_double()
        kernel_seconds = ctypes.c_double()
        result = getattr(self.library, self.view_symbol)(
            self.context, self._limbs(p), self._limbs(g), self._limbs(h),
            ctypes.c_uint64(seed), ctypes.c_uint32(bound),
            ctypes.c_uint32(candidates), ctypes.byref(view), ctypes.byref(emitted),
            ctypes.byref(transfer_seconds), ctypes.byref(kernel_seconds))
        if result != 0:
            raise RuntimeError(f"pinned CUDA view failed with code {result}")
        relation_bytes = ctypes.cast(view.relations, ctypes.POINTER(ctypes.c_uint8))
        byte_count = candidates * relation_dtype(self.version).itemsize
        relations = np.ctypeslib.as_array(relation_bytes, (byte_count,)).view(
            relation_dtype(self.version))
        factor_base = np.ctypeslib.as_array(
            ctypes.cast(view.primes, ctypes.POINTER(ctypes.c_uint32)), (view.fb_count,))
        return {
            "device": self.device,
            "candidates": view.candidates,
            "emitted": view.emitted,
            "smooth": view.smooth,
            "cofactor": view.cofactor,
            "overflow": view.overflow,
            "warmup_seconds": view.warmup_seconds,
            "kernel_seconds": kernel_seconds.value,
            "transfer_seconds": transfer_seconds.value,
            "process_seconds": view.process_seconds,
            "factor_base": factor_base,
            "relations": relations,
        }

    def close(self):
        if self.context:
            getattr(self.library, self.destroy_symbol)(self.context)
            self.context = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CudaMp8RelationCollector(CudaMpRelationCollector):
    version = 4
    device = "cuda-library-mp8"
    create_symbol = "dlp_mp8_create"
    collect_symbol = "dlp_mp8_collect"
    destroy_symbol = "dlp_mp8_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp8_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp8_create.restype = ctypes.c_void_p
        lib.dlp_mp8_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp8_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp8_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp8_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp8_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create eight-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 8)(*int_to_limbs(value, 8))


class CudaMp16RelationCollector(CudaMp8RelationCollector):
    version = 5
    device = "cuda-library-mp16"
    create_symbol = "dlp_mp16_create"
    collect_symbol = "dlp_mp16_collect"
    destroy_symbol = "dlp_mp16_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp16_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp16_create.restype = ctypes.c_void_p
        lib.dlp_mp16_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp16_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp16_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp16_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp16_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create sixteen-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 16)(*int_to_limbs(value, 16))


class CudaMp32RelationCollector(CudaMp16RelationCollector):
    version = 6
    device = "cuda-library-mp32"
    create_symbol = "dlp_mp32_create"
    collect_symbol = "dlp_mp32_collect"
    destroy_symbol = "dlp_mp32_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp32_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp32_create.restype = ctypes.c_void_p
        lib.dlp_mp32_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp32_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp32_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp32_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp32_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create thirty-two-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 32)(*int_to_limbs(value, 32))


class CudaMp64RelationCollector(CudaMp32RelationCollector):
    version = 7
    device = "cuda-library-mp64"
    create_symbol = "dlp_mp64_create"
    collect_symbol = "dlp_mp64_collect"
    destroy_symbol = "dlp_mp64_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp64_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp64_create.restype = ctypes.c_void_p
        lib.dlp_mp64_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp64_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp64_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp64_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp64_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create sixty-four-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 64)(*int_to_limbs(value, 64))


class CudaMp128RelationCollector(CudaMp64RelationCollector):
    version = 8
    device = "cuda-library-mp128"
    create_symbol = "dlp_mp128_create"
    collect_symbol = "dlp_mp128_collect"
    destroy_symbol = "dlp_mp128_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp128_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp128_create.restype = ctypes.c_void_p
        lib.dlp_mp128_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp128_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp128_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp128_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp128_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create 128-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 128)(*int_to_limbs(value, 128))


class CudaMp256RelationCollector(CudaMp128RelationCollector):
    version = 9
    device = "cuda-library-mp256"
    create_symbol = "dlp_mp256_create"
    collect_symbol = "dlp_mp256_collect"
    destroy_symbol = "dlp_mp256_destroy"

    def _configure(self):
        lib = self.library
        lib.dlp_mp256_create.argtypes = [ctypes.c_uint32]
        lib.dlp_mp256_create.restype = ctypes.c_void_p
        lib.dlp_mp256_destroy.argtypes = [ctypes.c_void_p]
        lib.dlp_mp256_destroy.restype = None
        limb_pointer = ctypes.POINTER(ctypes.c_uint64)
        lib.dlp_mp256_collect.argtypes = [
            ctypes.c_void_p, limb_pointer, limb_pointer, limb_pointer,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dlp_mp256_collect.restype = ctypes.c_int
        self.context = lib.dlp_mp256_create(ctypes.c_uint32(self.max_candidates))
        if not self.context:
            raise RuntimeError("failed to create 256-limb CUDA context")

    @staticmethod
    def _limbs(value):
        return (ctypes.c_uint64 * 256)(*int_to_limbs(value, 256))


def self_check():
    collector = CudaRelationCollector("build/libdlp_collect.so", max_candidates=4096)
    with collector:
        data = collector.collect(2311, 3, 1142, 13, 4096, 20261209)
        return {
            "status": "passed" if data["emitted"] == 4096 and data["overflow"] == 0 else "failed",
            "emitted": data["emitted"],
            "kernel_seconds": data["kernel_seconds"],
            "transfer_seconds": data["transfer_seconds"],
        }


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
