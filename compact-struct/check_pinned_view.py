#!/usr/bin/env python3
"""Check pinned CUDA views and direct native CSR assembly."""

import time

import numpy as np

from check_factor_base_boundary import BOUND, G, H, P, SEED as WIDE_SEED
from check_mp_engine import CANDIDATES, H_VALUE, SEED
from cuda_harness import build_columns
from cuda_library import CudaMpRelationCollector
from mp_engine import MP_PRIMES
from native_arena import NativeCofactorArena


def check_view(library):
    p, g = MP_PRIMES[128]
    with CudaMpRelationCollector(library, 4096) as collector:
        packed = collector.collect(p, g, H_VALUE, 97, CANDIDATES, SEED)
        view = collector.collect_view(p, g, H_VALUE, 97, CANDIDATES, SEED)
        cached = collector.collect_view(p, g, H_VALUE, 97, CANDIDATES, SEED)
        if not np.array_equal(packed["relations"], view["relations"]):
            raise SystemExit("pinned view differs from packed CUDA output")
        if not np.array_equal(view["relations"], cached["relations"]):
            raise SystemExit("cached pinned views differ")
        if packed["factor_base"] != view["factor_base"].tolist():
            raise SystemExit("pinned factor base differs")
        expected_columns, _, expected_rows, _ = build_columns(
            packed, p, 25 + CANDIDATES)
        with NativeCofactorArena(3, 25 + CANDIDATES) as arena:
            arena.add_batch(view)
            if arena.columns() != expected_columns or arena.rows() != expected_rows:
                raise SystemExit("native CSR differs from Python mapping")
        print("pinned v3 view matches packed output and native CSR on 512 records")

        packed_wide = collector.collect(P, G, H, BOUND, 1, WIDE_SEED)
        view_wide = collector.collect_view(P, G, H, BOUND, 1, WIDE_SEED)
        if not np.array_equal(packed_wide["relations"], view_wide["relations"]):
            raise SystemExit("wide pinned view differs")
        with NativeCofactorArena(3, 78499) as arena:
            arena.add_batch(view_wide)
            if arena.rows()[0][2].get(65536) != 1:
                raise SystemExit("wide native CSR lost column 65536")
        print("pinned view preserves column 65536 through native CSR")

        native = NativeCofactorArena(3, 4121)
        start = time.perf_counter()
        packed_large = collector.collect(p, g, H_VALUE, 97, 4096, SEED)
        native.add_batch(packed_large)
        packed_seconds = time.perf_counter() - start
        start = time.perf_counter()
        view_large = collector.collect_view(p, g, H_VALUE, 97, 4096, SEED)
        native.add_batch(view_large)
        view_seconds = time.perf_counter() - start
        native.close()
        print(f"collect+assemble 4096 rows: packed={packed_seconds:.6f}s "
              f"view={view_seconds:.6f}s")


def main():
    import sys
    check_view(sys.argv[1] if len(sys.argv) > 1 else "build/libdlp_collect_mp.so")
    print("pinned-view checks passed")


if __name__ == "__main__":
    main()
