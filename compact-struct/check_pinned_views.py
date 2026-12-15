#!/usr/bin/env python3
"""Check pinned view/native CSR handoff across persistent CUDA v3–v9."""

import numpy as np

from check_mp_engine import H_VALUE, SEED
from cuda_harness import build_columns
from cuda_library import (CudaMpRelationCollector, CudaMp8RelationCollector,
                          CudaMp16RelationCollector, CudaMp32RelationCollector,
                          CudaMp64RelationCollector, CudaMp128RelationCollector,
                          CudaMp256RelationCollector)
from mp_engine import MP_PRIMES
from native_arena import NativeCofactorArena


def main():
    import sys
    cases = [
        (CudaMpRelationCollector, "build/libdlp_collect_mp.so", 3, 128),
        (CudaMp8RelationCollector, "build/libdlp_collect_mp8.so", 4, 384),
        (CudaMp16RelationCollector, "build/libdlp_collect_mp16.so", 5, 768),
        (CudaMp32RelationCollector, "build/libdlp_collect_mp32.so", 6, 1536),
        (CudaMp64RelationCollector, "build/libdlp_collect_mp64.so", 7, 3072),
        (CudaMp128RelationCollector, "build/libdlp_collect_mp128.so", 8, 6144),
        (CudaMp256RelationCollector, "build/libdlp_collect_mp256.so", 9, 11213),
    ]
    if len(sys.argv) > 1:
        cases = [(cls, sys.argv[1], version, bits)
                 for cls, _, version, bits in cases]
    for cls, library, version, bits in cases:
        p, g = MP_PRIMES[bits]
        with cls(library, 1) as collector:
            packed = collector.collect(p, g, H_VALUE, 97, 1, SEED)
            view = collector.collect_view(p, g, H_VALUE, 97, 1, SEED)
            cached = collector.collect_view(p, g, H_VALUE, 97, 1, SEED)
            if not np.array_equal(packed["relations"], view["relations"]):
                raise SystemExit(f"v{version}: view differs from packed output")
            if not np.array_equal(view["relations"], cached["relations"]):
                raise SystemExit(f"v{version}: cached views differ")
            if packed["factor_base"] != view["factor_base"].tolist():
                raise SystemExit(f"v{version}: factor base differs")
            expected_columns, _, expected_rows, _ = build_columns(packed, p, 26)
            with NativeCofactorArena(version, 26) as arena:
                arena.add_batch(view)
                if arena.columns() != expected_columns or arena.rows() != expected_rows:
                    raise SystemExit(f"v{version}: native CSR differs")
        print(f"v{version} p{bits}: pinned view and native CSR match packed output")


if __name__ == "__main__":
    main()
