#!/usr/bin/env python3
"""ctypes access to native cofactor mapping and flat CSR relation storage."""

import ctypes

import numpy as np

from binary_format import relation_int


class CompactArenaView(ctypes.Structure):
    _fields_ = [
        ("columns", ctypes.POINTER(ctypes.c_uint64)),
        ("row_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("col_idx", ctypes.POINTER(ctypes.c_uint32)),
        ("values", ctypes.POINTER(ctypes.c_int32)),
        ("rhs_a", ctypes.POINTER(ctypes.c_uint64)),
        ("rhs_b", ctypes.POINTER(ctypes.c_uint64)),
        ("column_count", ctypes.c_size_t),
        ("row_count", ctypes.c_size_t),
        ("nnz", ctypes.c_size_t),
        ("limbs", ctypes.c_uint32),
        ("factor_base_count", ctypes.c_uint32),
        ("probes", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("new_columns", ctypes.c_uint64),
        ("discarded", ctypes.c_uint64),
        ("false_relations", ctypes.c_uint64),
        ("duplicates", ctypes.c_uint64),
        ("smooth", ctypes.c_uint64),
    ]


class NativeCofactorArena:
    def __init__(self, version, max_columns, library_path="build/libcofactor_arena.so"):
        self.library = ctypes.CDLL(library_path)
        self.library.compact_arena_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self.library.compact_arena_create.restype = ctypes.c_void_p
        self.library.compact_arena_destroy.argtypes = [ctypes.c_void_p]
        self.library.compact_arena_destroy.restype = None
        self.library.compact_arena_add.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_uint32,
        ]
        self.library.compact_arena_add.restype = ctypes.c_int
        self.library.compact_arena_view.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CompactArenaView),
        ]
        self.library.compact_arena_view.restype = ctypes.c_int
        self.context = self.library.compact_arena_create(version, max_columns)
        if not self.context:
            raise RuntimeError("failed to create native cofactor arena")
        self._view = None
        self._arrays = None

    def add_batch(self, data):
        relations = np.ascontiguousarray(data["relations"])
        factor_base = np.ascontiguousarray(data["factor_base"], dtype=np.uint32)
        result = self.library.compact_arena_add(
            self.context, relations.ctypes.data_as(ctypes.c_void_p), len(relations),
            factor_base.ctypes.data_as(ctypes.c_void_p), len(factor_base))
        if result:
            raise RuntimeError(f"native cofactor arena failed with code {result}")
        self._view = None
        self._arrays = None

    def view(self):
        if self._view is None:
            view = CompactArenaView()
            result = self.library.compact_arena_view(self.context, ctypes.byref(view))
            if result:
                raise RuntimeError(f"native cofactor view failed with code {result}")
            self._view = view
            self._arrays = {
                "columns": np.ctypeslib.as_array(
                    view.columns, (view.column_count, view.limbs)),
                "row_ptr": np.ctypeslib.as_array(view.row_ptr, (view.row_count + 1,)),
                "col_idx": np.ctypeslib.as_array(view.col_idx, (view.nnz,)),
                "values": np.ctypeslib.as_array(view.values, (view.nnz,)),
                "rhs_a": np.ctypeslib.as_array(view.rhs_a, (view.row_count, view.limbs)),
                "rhs_b": np.ctypeslib.as_array(view.rhs_b, (view.row_count, view.limbs)),
            }
        return self._view, self._arrays

    def columns(self):
        _, arrays = self.view()
        return [relation_int(column) for column in arrays["columns"]]

    def rows(self):
        view, arrays = self.view()
        rows = []
        for index in range(view.row_count):
            start, end = arrays["row_ptr"][index:index + 2]
            coefficients = {
                int(column): int(value)
                for column, value in zip(arrays["col_idx"][start:end],
                                         arrays["values"][start:end])
            }
            rows.append((relation_int(arrays["rhs_a"][index]),
                         relation_int(arrays["rhs_b"][index]), coefficients))
        return rows

    def stats(self):
        view, _ = self.view()
        return {
            "probes": view.probes,
            "hits": view.hits,
            "new": view.new_columns,
            "discarded": view.discarded,
            "false": view.false_relations,
            "retained": view.row_count,
            "smooth": view.smooth,
            "pair_closures": 0,
            "duplicates": view.duplicates,
        }

    def close(self):
        if self.context:
            self.library.compact_arena_destroy(self.context)
            self.context = ctypes.c_void_p()
        self._view = None
        self._arrays = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def assemble(data, version, max_columns, library_path="build/libcofactor_arena.so"):
    with NativeCofactorArena(version, max_columns, library_path) as arena:
        arena.add_batch(data)
        return arena.columns(), arena.rows(), arena.stats()
