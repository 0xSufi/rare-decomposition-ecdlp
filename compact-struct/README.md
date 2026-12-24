# CUDA/FPGA compact decomposition finder

This package (`compact-struct/` in the monorepo) contains an end-to-end prototype for compact decomposition search in finite-field DLP and rare-decomposition ECDLP. It includes bounded factor-base/cofactor state, CUDA relation collection, a shared binary relation format, CPU/CUDA scheduling, sparse relation verification, and Vitis HLS source for an Xilinx U50LV co-accelerator. It consumes the `decomposition/` package's scripts through `PYTHONPATH=../decomposition/scripts`.

The result is mixed and intentionally reported without overclaiming:

- CUDA relation collection is faster than the paired Python CPU path; against the compiled-C baseline the gain is only 1.04-1.11x at toy sizes but 2.1-8.5x at 40-60-bit ladder sizes (see the C-baseline section).
- The toy full finite-field DLP solve is much slower than Pollard rho and BSGS.
- The ECDLP/BRDG path solves verified toy instances locally and on the server through order 2113 (with a 10-second query budget); order 8011 is a clean incomplete.
- The U50LV FPGA kernel compiles as standalone Vitis HLS RTL, but no custom xclbin can be linked because the exact U50LV platform package is absent.

## Measured hardware environment

### Local build workstation

- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GiB.
- Driver: 595.112.07; reported CUDA capability 13.2.
- Installed `nvcc`: 12.0.140, too old for Blackwell optimization.
- Vitis/Vivado: 2020.1 at `/data2/Xilinx`.
- Vivado recognizes `xcu50-fsvh2104-2-e`, `2L-e`, `2LV-e`, and `3-e`.
- No U50LV board platform, `.xsa`, `.xpfm`, or `.sax` was found locally.

### Server runtime target

- Host: `binyu-Super-Server`.
- CPU: AMD EPYC 7532, 128 logical processors.
- GPU: NVIDIA GeForce RTX 3090, 24 GiB.
- `nvcc`: 12.4.131; target `sm_86`.
- XRT: 2.26.0.
- FPGA shell: `xilinx_u50lv_gen3x4_xdma_base_2`.
- PCIe: Gen3 x4, two XDMA channels.
- FPGA memory topology: `DDR Size=0 Bytes`, `DDR Count=0`.
- Shared host memory: disabled.
- P2P: not supported.
- Device status during probe: healthy, FPGA temperature 46 C, no dynamic region loaded.
- Existing platform firmware/test xclbins are present; compiler tools are not.

## Components

### CPU finite-field reference

`finder.py` implements:

- prime modulus validation;
- factor-base anchors;
- deterministic candidate generation matching CUDA;
- trial division and bounded cofactor reuse;
- independent relation verification;
- square-free composite-order linear projection;
- CRT target recovery.

It solves the `F_2311^×` toy instance used throughout the benchmarks.

### Arbitrary-precision reference and version-3 through version-10 records

`mp_engine.py` extends the correctness reference through 32768-bit prime fields. It samples full-width exponents with a deterministic multiword splitmix64 stream and emits version-3 records with four limbs through 256 bits, version-4 records with eight limbs through 512 bits, version-5 records with sixteen limbs through 1024 bits, version-6 records with thirty-two limbs through 2048 bits, version-7 records with sixty-four limbs through 4096 bits, version-8 records with 128 limbs through 8192 bits, version-9 records with 256 limbs through 16384 bits, or version-10 records with 512 limbs above 16384 bits. `check_mp_engine.py` checks the small-field legacy stream, packed round trips, candidate/factorization identities, and cofactor mapping with 512 relations through 4096 bits, 64 relations at 6144/8192 bits, 16 relations at 11213/13217 bits, and four relations at 19937/23209 bits, keeping the larger-field gate practical. The 1536–8192-bit fixtures are RFC 3526 safe primes; their full-group test generators are 31, 11, 5, 5, 5, and 19, respectively. The 11213-, 19937-, and 23209-bit fixtures are known Mersenne primes, and the 13217-bit fixture is a generated ordinary prime; all four non-safe-prime fixtures use base 3 without claiming it is a full-group generator. The v3 CUDA backends remain capped at 256 bits, v4 at 512 bits, v5 at 1024 bits, v6 at 2048 bits, v7 at 4096 bits, v8 at 8192 bits, and v9 at 16384 bits; v9 has Python, compiled-C, standalone-CUDA, persistent-CUDA, and scheduler collection support, while v10 currently has Python and compiled-C writers only. No high-field scalar recovery is claimed.

`c/dlp_engine_mp.c` writes matching v3 records through 256 bits using four-limb values and explicit 512-bit products. Odd-modulus exponentiation uses Montgomery reduction, with the original bitwise path retained for ordinary products and even moduli. Fixed-base tables reduced a 4,096-candidate 256-bit run from 0.160 to 0.0808 seconds, a 1.98x improvement with exact record identity and zero overflows. `check_mp_c_engine.py` proves exact C/Python record identity on the small control and all three high-field sizes. The legacy C and CUDA engines still use version 1/version 2 and remain limited to 64-bit values and exponents; the separate v3 backends below do not change those legacy paths.

`c/dlp_engine_mp8.c` extends the compiled-C backend to 384/512 bits using eight-limb values, 1,024-bit products, and Montgomery reduction. `check_mp8_c_engine.py` proves exact C/Python v4 identity on both high-field sizes and semantic identity on the small control. Fixed-base tables reduced a 4,096-candidate 512-bit run from 0.800 to 0.340 seconds, a 2.35x improvement with exact record identity and zero overflows. This is a single-host correctness/performance measurement, not a higher-field DLP solve.

`c/dlp_engine_mp16.c` extends it to 768/1024 bits with sixteen-limb values, 2,048-bit products, and Montgomery reduction. `check_mp16_c_engine.py` proves exact C/Python v5 identity on both high-field sizes and semantic identity on the small control. Fixed-base tables reduced a 4,096-candidate 1024-bit run from 4.377 to 1.731 seconds, a 2.53x improvement with exact record identity and zero overflows. This is a single-host correctness/performance measurement, not a higher-field DLP solve.

`c/dlp_engine_mp32.c` extends it to 1536/2048 bits with thirty-two-limb values, 4,096-bit products, and Montgomery reduction. `check_mp32_c_engine.py` proves exact C/Python v6 identity on both sizes and semantic identity on the small control. The original binary-exponentiation 4,096-candidate 2048-bit run took 44.196 seconds. Fixed-base tables reduced this to 17.080 seconds, a 2.59x improvement with exact record identity and zero overflows. This is a single-host correctness/performance measurement, not a higher-field DLP solve. Standalone and persistent v6 CUDA backends and their scheduler integration are described below.

`c/dlp_engine_mp64.c` extends it to 3072/4096 bits with sixty-four-limb values, 8,192-bit products, and Montgomery reduction. `check_mp64_c_engine.py` proves exact C/Python v7 identity on both sizes and semantic identity on the small control. The original binary-exponentiation 4,096-candidate 4096-bit run took 302.846 seconds. Fixed-base tables reduced this to 100.119 seconds, a 3.02x improvement with exact record identity and zero overflows. This is a single-host correctness/performance measurement, not a higher-field DLP solve. Standalone and persistent v7 CUDA backends and their scheduler integration are described below.

`c/dlp_engine_mp128.c` extends it to 6144/8192 bits with 128-limb values, 16,384-bit products, Montgomery reduction, and fixed-base tables. `check_mp128_c_engine.py` checks exact C/Python v8 identity on 64 records at each size and semantic identity on the small control. Standalone and persistent v8 CUDA backends and their scheduler integration are described below; no scalar-recovery claim is made.

`c/dlp_engine_mp256.c` extends the compiled-C backend to 16384 bits with 256-limb values, 32,768-bit products, Montgomery reduction, and fixed-base tables. `check_mp256_c_engine.py` checks exact C/Python v9 identity on 16 records at each of 11213 and 13217 bits plus semantic identity on the small control. This raises the arithmetic and serialization ceiling only; no full-rank or scalar-recovery claim is made for v9.

`c/dlp_engine_mp512.c` extends the compiled-C backend to 32768 bits with 512-limb values, 65,536-bit products, Montgomery reduction, and fixed-base tables. `check_mp512_c_engine.py` checks exact C/Python v10 identity on four records at each of 19937 and 23209 bits plus semantic identity on the small control. V10 currently has no CUDA or scheduler integration and no scalar-recovery claim.

A local 4,096-candidate 256-bit run dropped from 11.208 seconds with bitwise exponentiation to 0.160 seconds with Montgomery exponentiation (about 70x), with exact record identity and zero false mapped relations in both cases. This is a single-host arithmetic improvement, not a DLP complexity or cross-hardware claim.

### Compiled-C engine

`c/dlp_engine.c` is the CPU baseline that makes GPU claims meaningful: same deterministic splitmix64 stream as the CUDA kernel, packed relation output (version 1 for `p < 2^32`, version 2 wide uint64 records above), sieve-generated factor bases up to 65,536 primes, `__uint128_t` mul-mod for 40-60-bit primes. `check_c_engine.py` proves byte-identity with the Python reference and self-consistency on the ladder. The separate `c/dlp_engine_mp.c` path uses Montgomery reduction for odd-modulus exponentiation.

### CUDA kernel

`cuda/dlp_collect.cu` implements a flat SoA relation stream:

- deterministic splitmix64 candidate generation;
- batched modular exponentiation (uint128 mul-mod in the wide kernel);
- bounded trial division over a dynamic factor base;
- cofactor emission;
- fixed-capacity relation arena;
- warm-up;
- packed binary output (version 1 and version 2 wide);
- device event timing;
- pinned host allocation and asynchronous H2D/D2H DMA.

The kernel does not materialize pair-product tables. Repeated cofactor reuse is handled by the bounded host cache.

### Standalone 256-bit CUDA collector

`cuda/dlp_collect_mp.cu` ports the C backend's four-limb Montgomery arithmetic to one CUDA thread per candidate and writes version-3 records by candidate index, preserving exact stream order. `check_cuda_mp.py` runs the shared identity gate on the small control and all three high-field sizes. The Makefile builds both `sm_86` machine code and PTX so the standalone executable can run through JIT on the local RTX 5070 Ti despite the older CUDA 12.0 toolkit.

This is the standalone subprocess backend. Its exact-output checks cover 128/192/256 bits. The original binary-exponentiation 4,096-candidate 256-bit run took 0.001736 seconds in the kernel and 0.0788 seconds for the complete subprocess. Fixed-base tables changed the kernel time only slightly to 0.001660 seconds, including table generation. Output remains exactly identical with zero false mapped relations. Kernel time excludes launch, transfer, and host work; these single-host measurements are not a DLP complexity or cross-hardware claim.

### Standalone 512-bit CUDA collector

`cuda/dlp_collect_mp8.cu` extends the standalone kernel to eight-limb values, 1,024-bit products, and version-4 records at 384/512 bits. `check_cuda_mp8.py` proves exact CUDA/Python identity on both sizes. The original binary-exponentiation 4,096-candidate 512-bit run took 0.006564 seconds in the kernel and 0.0998 seconds for the complete subprocess. Fixed-base tables changed kernel time only slightly to 0.006629 seconds, including table generation, so no standalone speedup is claimed. Output remains exactly identical with zero overflows. This is a standalone correctness/performance result, not a higher-field DLP solve.

### Standalone 1024-bit CUDA collector

`cuda/dlp_collect_mp16.cu` extends the standalone kernel to sixteen-limb values, 2,048-bit products, and version-5 records at 768/1024 bits. `check_cuda_mp16.py` proves exact CUDA/Python identity on both sizes. The original binary-exponentiation run took 0.068443 seconds in the kernel and 0.208 seconds for the complete subprocess. Fixed-base tables reduced this to 0.056520 seconds in the kernel and 0.197 seconds end-to-end, including table generation, a 1.21x kernel improvement with exact record identity and zero overflows. This is a standalone correctness/performance result, not a higher-field DLP solve.

### Standalone 2048-bit CUDA collector

`cuda/dlp_collect_mp32.cu` extends the standalone kernel to thirty-two-limb values, 4,096-bit products, and version-6 records at 1536/2048 bits. `check_cuda_mp32.py` proves exact CUDA/Python identity on both sizes. The original binary-exponentiation run took 0.582096 seconds in the kernel and 0.719 seconds for the complete subprocess. Fixed-base tables reduced this to 0.368934 seconds in the kernel and 0.513 seconds end-to-end, including table generation, a 1.58x kernel improvement with exact record identity and zero overflows. This is a standalone correctness/performance result, not a higher-field DLP solve.

### Standalone 4096-bit CUDA collector

`cuda/dlp_collect_mp64.cu` extends the standalone kernel to sixty-four-limb values, 8,192-bit products, and version-7 records at 3072/4096 bits. `check_cuda_mp64.py` proves exact CUDA/Python identity on both sizes. The original binary-exponentiation run took 6.926249 seconds in the kernel and 7.071 seconds for the complete subprocess. Fixed-base tables for \(g^{2^i}\) and \(h^{2^i}\) reduced this to 3.490749 seconds in the kernel and 3.634 seconds end-to-end, including table generation, a 1.98x kernel improvement with exact record identity and zero overflows. This is a standalone correctness/performance result, not a higher-field DLP solve.

### Standalone 8192-bit CUDA collector

`cuda/dlp_collect_mp128.cu` extends the standalone kernel to 128-limb values, 16,384-bit products, fixed-base tables, and version-8 records at 6144/8192 bits. The cached `order` argument is recomputed in-kernel to keep arguments below CUDA's 4KB limit. Four-bit windows reduce fixed-base exponentiation to one multiplication per nonzero hexadecimal digit; at 8192 bits the two tables occupy 64 MiB and are constructed in parallel after generating the bit powers. `check_cuda_mp128.py` proves exact CUDA/Python identity on 64 records at each size. A local 4,096-candidate 8192-bit run improved from 49.376914 to 28.578856 seconds in the kernel and from 49.516 to 28.722 seconds for the complete subprocess, a 1.73x kernel improvement with zero overflows. This is a standalone arithmetic result, not a higher-field DLP solve or an asymptotic improvement.

### Standalone 16384-bit CUDA collector

`cuda/dlp_collect_mp256.cu` extends the standalone kernel to 256-limb values, 32,768-bit products, and version-9 records. Field parameters reside in device memory because three 16,384-bit values would exceed CUDA's 4KB kernel-argument limit. The sequential bit-power tables are generated on the host, while Montgomery-one initialization, parallel four-bit window construction, and relation collection run on CUDA. At 16384 bits the two window tables occupy 256 MiB. `check_cuda_mp256.py` checks exact CUDA/Python identity on 16 records at each of 11213 and 13217 bits. A one-candidate 11213-bit standalone run took 1.977 seconds of host setup, 145.281 seconds of CUDA time, and 147.407 seconds end-to-end; this is a correctness measurement dominated by serial per-candidate exponentiation, not a throughput or DLP-solve claim.

### Persistent 256-limb CUDA library

`cuda/dlp_library_mp256.cu` exposes the v9 kernel through `dlp_mp256_create`, `dlp_mp256_collect`, and `dlp_mp256_destroy`. `CudaMp256RelationCollector` in `cuda_library.py` passes 256-limb parameters through `ctypes`, reuses device and pinned-host buffers, and rebuilds host-generated bit powers and CUDA window tables only when \(p,g,h\) change. It does not run an additional warm-up relation batch. `check_cuda_mp256_library.py` checks two 16-record collections per field against Python and requires zero setup time on the second call. A cached one-candidate 11213-bit call took 108.384 seconds of kernel time with zero setup; this remains a correctness result, not a throughput or scheduler-solve claim.

### Persistent 128-limb CUDA library

`cuda/dlp_library_mp128.cu` exposes the v8 kernel through `dlp_mp128_create`, `dlp_mp128_collect`, and `dlp_mp128_destroy`. `CudaMp128RelationCollector` in `cuda_library.py` passes 128-limb parameters through `ctypes`, reuses device and pinned-host buffers, and rebuilds fixed-base bit powers and window tables only when \(p,g,h\) change. `check_cuda_mp128_library.py` verifies two collections per case on one context against Python at 6144 and 8192 bits.

Two post-warmup 4,096-candidate 8192-bit calls took 8.030–8.036 seconds of Python wall time each; the last reported 8.029077 seconds of kernel time and 0.000823 seconds of transfer time, compared with 28.882241 seconds before windowing. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp128-library`; `check_scheduler_mp128.py` verifies 64 relations on each of the 6144- and 8192-bit fields in collection-only mode. This is not a full high-field DLP solve.

### Persistent sixty-four-limb CUDA library

`cuda/dlp_library_mp64.cu` exposes the v7 kernel through `dlp_mp64_create`, `dlp_mp64_collect`, and `dlp_mp64_destroy`. `CudaMp64RelationCollector` in `cuda_library.py` passes sixty-four-limb parameters through `ctypes`, reuses device and pinned-host buffers, and warms up once per context. Fixed-base tables are rebuilt only when \(p,g,h\) change. `check_cuda_mp64_library.py` verifies two collections per case on one context against Python at 3072 and 4096 bits.

Two post-warmup 4,096-candidate 4096-bit calls took 2.082–2.102 seconds of Python wall time each; the last reported 2.097259 seconds of kernel time and 0.000462 seconds of transfer time. This is a 3.25x kernel improvement over the 6.826751-second binary-exponentiation measurement. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp64-library`; `check_scheduler_mp64.py` verifies 512 relations on each of the 3072- and 4096-bit fields in collection-only mode. This is not a full high-field DLP solve.

### Persistent thirty-two-limb CUDA library

`cuda/dlp_library_mp32.cu` exposes the v6 kernel through `dlp_mp32_create`, `dlp_mp32_collect`, and `dlp_mp32_destroy`. `CudaMp32RelationCollector` in `cuda_library.py` passes thirty-two-limb parameters through `ctypes`, reuses device and pinned-host buffers, and warms up once per context. Fixed-base tables are rebuilt only when \(p,g,h\) change. `check_cuda_mp32_library.py` verifies two collections per case on one context against Python at 1536 and 2048 bits.

Two post-warmup 4,096-candidate 2048-bit calls took 0.237–0.243 seconds of Python wall time each; the last reported 0.234365 seconds of kernel time and 0.000295 seconds of transfer time. This is a 2.51x kernel improvement over the 0.587730-second binary-exponentiation measurement. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp32-library`; `check_scheduler_mp32.py` verifies 512 relations on each of the 1536- and 2048-bit fields in collection-only mode. This is not a full high-field DLP solve.

### Persistent sixteen-limb CUDA library

`cuda/dlp_library_mp16.cu` exposes the v5 kernel through `dlp_mp16_create`, `dlp_mp16_collect`, and `dlp_mp16_destroy`. `CudaMp16RelationCollector` in `cuda_library.py` passes sixteen-limb parameters through `ctypes`, reuses device and pinned-host buffers, and warms up once per context. Fixed-base tables are rebuilt only when \(p,g,h\) change. `check_cuda_mp16_library.py` verifies two collections per case on one context against Python at 768 and 1024 bits.

Two post-warmup 4,096-candidate 1024-bit calls took 0.0357–0.0391 seconds of Python wall time each; the last reported 0.033737 seconds of kernel time and 0.000278 seconds of transfer time. This is a 1.93x kernel improvement over the 0.065230-second binary-exponentiation measurement. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp16-library`; `check_scheduler_mp16.py` verifies 512 relations on each of the 768- and 1024-bit fields in collection-only mode. This is not a full high-field DLP solve.

### Persistent eight-limb CUDA library

`cuda/dlp_library_mp8.cu` exposes the v4 kernel through `dlp_mp8_create`, `dlp_mp8_collect`, and `dlp_mp8_destroy`. `CudaMp8RelationCollector` in `cuda_library.py` passes eight-limb parameters through `ctypes`, reuses device and pinned-host buffers, and warms up once per context. Fixed-base tables are rebuilt only when \(p,g,h\) change. `check_cuda_mp8_library.py` verifies two collections per case on one context against Python at 384 and 512 bits.

Two post-warmup 4,096-candidate 512-bit calls took 0.0041–0.0051 seconds of Python wall time each; the last reported 0.003221 seconds of kernel time and 0.000216 seconds of transfer time. This is a 1.74x kernel improvement over the 0.005592-second binary-exponentiation measurement. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp8-library`; collection-only mode does not constitute a full high-field DLP solve.

### Persistent multi-precision CUDA library

`cuda/dlp_library_mp.cu` exposes the same arithmetic through `dlp_mp_create`, `dlp_mp_collect`, and `dlp_mp_destroy`. `CudaMpRelationCollector` in `cuda_library.py` passes four-limb parameters through `ctypes`, reuses device and pinned-host buffers, and warms up once per context. Fixed-base tables are rebuilt only when \(p,g,h\) change. `check_cuda_mp_library.py` verifies two collections per case on one context against Python, including relation and cofactor checks.

Two post-warmup 4,096-candidate 256-bit calls took 0.00124–0.00183 seconds of Python wall time each; the last reported 0.000882 seconds of kernel time and 0.000110 seconds of transfer time. This is a 1.39x kernel improvement over the 0.001229-second binary-exponentiation measurement. All three outputs matched the standalone CUDA stream, with zero false mapped relations. The scheduler supports this library through `--cuda-mp-library`; collection-only mode does not constitute a full high-field DLP solve.

### Persistent CUDA library

`cuda/dlp_library.cu` and `cuda_library.py` expose a persistent pinned CUDA context through ctypes:

- create once and reuse device/pinned buffers;
- collect into caller memory without subprocess startup;
- report kernel and DMA seconds separately;
- serialize the same packed relation format as the standalone binary;
- use a scheduler lock because the current kernel uses the default stream.

`scheduler.py --cuda-library build/libdlp_collect.so` uses this path instead of `--cuda-bin`.

### Hash-consed arithmetic DAG

`dag.py` implements an interned expression graph over Z/pZ:

- constant, variable, add, subtract, multiply, fixed/variable power, reduce, select;
- symbolic S3 templates;
- structural sharing so identical expressions receive the same node;
- recursive evaluation, integer-indexed topological evaluation, and safe expression compilation;
- compact node/interning statistics.

`benchmark_dag.py` compares the compiler with inline arithmetic. The finite-field CPU collector supports `--use-dag`, so the scheduler can execute the hash-consed expression path.

### Shared binary format

`binary_format.py` defines packed headers and relation records:

```text
header: 11 uint32 fields + 3 doubles
relation: value, cofactor, a, b, count, 64 cols, 64 exps
```

Version 1 uses 32-bit scalar fields, version 2 uses 64-bit scalar fields, version 3 uses four-limb scalar fields through 256 bits, version 4 uses eight-limb scalar fields through 512 bits, version 5 uses sixteen-limb scalar fields through 1024 bits, version 6 uses thirty-two-limb scalar fields through 2048 bits, version 7 uses sixty-four-limb scalar fields through 4096 bits, version 8 uses 128-limb scalar fields through 8192 bits, version 9 uses 256-limb scalar fields through 16384 bits, and version 10 uses 512-limb scalar fields through 32768 bits. The shared parser and cofactor mapper decode all ten versions. Version-3 writers exist in the Python reference, compiled C, standalone CUDA, and persistent CUDA paths; version 4 writers exist in the Python reference, the eight-limb compiled-C backend, and the standalone and persistent CUDA collectors; version 5 writers exist in the Python reference, the sixteen-limb compiled-C backend, and the standalone and persistent CUDA collectors; version 6 writers exist in the Python reference, thirty-two-limb compiled-C backend, and standalone and persistent CUDA collectors; version 7 writers exist in the Python reference, sixty-four-limb compiled-C backend, and standalone and persistent CUDA collectors; version 8 writers exist in the Python reference, 128-limb compiled-C backend, and standalone and persistent CUDA collectors; version 9 writers exist in the Python reference, 256-limb compiled-C backend, and standalone and persistent CUDA collectors; version 10 writers exist in the Python reference and 512-limb compiled-C backend.

### Scheduler

`scheduler.py` dispatches:

- CPU batches;
- CUDA subprocess batches;
- FPGA batches when a runner and xclbin exist;
- bounded in-flight futures;
- thread-safe relation intake;
- append-only CSR relation arena;
- independent finite-field verification during arena insertion;
- sparse target projection.

### Live visualization

Run `python3 viz_server.py` (or `make viz`) from `compact-struct` and open `http://127.0.0.1:8765`. The server is restricted to localhost and accepts one active solver run at a time. The repository-root `viz.html` form launches real CPU/CUDA scheduler configurations with the actual field, generator, target, group order/factors, smoothness and large-prime bounds, candidate/batch budgets, record format, solver, block width, native CSR, filtering, and adaptive-stopping options. `--open` opens the page in a browser; `--port` changes the listen port. Difficulty presets populate the exact toy 2,311 field, 80-bit cycle-producing configuration, and current 128-bit large-prime configuration without starting a run automatically.

`--event-output PATH` makes the scheduler write an atomic latest JSON event, a complete `PATH.jsonl` history, and an atomic latest `PATH.graph.json` when large-prime collection is active. Events cover initialization, batch submission/intake, projection, solving, failure, and final verification. Integer parameters are strings in the browser payload so large fields do not lose JavaScript precision, and the validation-only secret is excluded. Graph snapshots contain exact prime-valued vertices, real endpoints, exponent pairs \(a,b\), smooth-factor coefficients, root/double/repeated-prime edge data, cycle flags, and signed closing paths with their resulting relations; large graph payloads stay out of JSONL history and are capped at 4,096 edges with explicit truncation counts. The dashboard plots only received projections; its history slider replays real events rather than extrapolating a model.

The dependency-free 3D relation graph renders those actual vertices and edges with a deterministic spring/repulsion layout, depth perspective, automatic rotation, drag-to-rotate, wheel zoom, layout pause/reset, cycle-path highlighting, and exact-prime vertex inspection. Automatic relation-flow particles animate actual edges and the latest closing path; tree-only graphs animate a rotating subset of real relations without implying edge direction or inventing cycles. Edge labels show large-prime products; hovering or clicking an edge displays its exact \(g^a h^b\equiv(\prod f_j^{e_j})(\prod\ell_k)\pmod p\) relation, while the cycle panel shows signed edge combinations, the resulting core relation, and any uncancelled incidence. KPI counters animate transitions between measured values and settle on exact results; the wall clock advances only while a run is active, with no simulated progress after completion. Coordinates are only a 3D layout; they are not elliptic-curve geometry or a canonical projection of the solution space. `make viz-check` verifies graph schemas and sidecar separation, actual small-run cycles, real 128-bit tree edges with zero invented cycles, complete event history, scalar 796 recovery, a real 128-bit rank-512/538 underdetermined run, exact 128-bit parameters, zero native Python rows, input validation, served 3D controls, and process stopping.

`--cuda-mp-library` selects the persistent v3 collector, independently of the legacy `--cuda-library` option. `--collect-only` still builds and verifies the CSR arena but returns with `solver: not-run` before target projection or group-order factorization. `check_scheduler_mp.py` verifies 512 relations this way on each of the 128- and 256-bit fields. This makes high-field relation collection executable without implying that the existing full solver scales to those fields. `--cuda-mp8-library` selects the persistent v4 collector; `check_scheduler_mp8.py` verifies 512 relations on each of the 384- and 512-bit fields with the same rank deficit. `--cuda-mp16-library` selects the persistent v5 collector; `check_scheduler_mp16.py` verifies 512 relations on each of the 768- and 1024-bit fields with the same rank deficit. `--cuda-mp32-library` selects the persistent v6 collector; `check_scheduler_mp32.py` verifies 512 relations on each of the 1536- and 2048-bit fields with the same rank deficit. `--cuda-mp64-library` selects the persistent v7 collector; `check_scheduler_mp64.py` verifies 512 relations on each of the 3072- and 4096-bit fields with the same rank deficit. `--cuda-mp128-library` selects the persistent v8 collector; `check_scheduler_mp128.py` verifies 64 relations on each of the 6144- and 8192-bit fields with the same rank deficit. `--cuda-mp256-library` selects the persistent v9 collector; `check_scheduler_mp256.py` verifies 16 relations at 11213 and 13217 bits and reports an explicit mod-2 projection without running a scalar solve.

The standalone and persistent v3 collectors use a two-stage small-prime filter: one multi-limb remainder modulo the product of the first 15 primes rejects non-factors, and confirmed divisions recompute that residue exactly before continuing. Later primes retain the original per-prime residue check. The first 15 hot primes are tiled into per-block shared memory, while all remaining factor-base segments stream from global memory; partial blocks synchronize before exiting. Exact output is unchanged, including repeated factors and cofactors. Five-trial median speed ratios from 32,768-candidate comparisons at 128/256 bits and bounds 97/1009 ranged from 0.991x to 1.011x, so no reliable speedup is claimed. A separate five-trial shared-versus-global comparison at 32,768 candidates gave 0.999x at both 128 and 256 bits, so shared tiling also shows no measured throughput gain. Wider collectors have not been changed by this filter.

`--group-order` changes the relation modulus, and `--order-factors` supplies pairwise-coprime prime factors without trial factorization of `p-1`. The explicit-factor small control recovers scalar 796. On order-\(q\) subgroup tests from 128 through 8192 bits, collection verifies but the matrix is underdetermined because high-field cofactors are essentially unique; the scheduler reports `status: underdetermined` and `solver: insufficient-rank` instead of trying to enumerate the entire residue class. `check_scheduler_mp_solve.py` accepts a library option, field-size list, and optional candidate count, and the v5 through v8 targets exercise the full path through 8192 bits. No high-field scalar recovery is claimed.

For an explicitly supplied single prime factor, the scheduler reuses one prime-field reduction to report `matrix_rank`, `unknowns`, `nonpivot_columns`, `target_pivot`, and `target_identifiable`. High-field checks through 4096 bits measure rank 512 of 538; v8 checks at 6144/8192 bits measure rank 64 of 90. Those checks have 26 non-pivot columns and no target pivot. The v9 fixtures are not safe primes, so their collection-only check uses group order and explicit prime factor 2 rather than incorrectly treating \((p-1)/2\) as prime. The CSR arena verifies original relations modulo \(p-1\) before storing mod-2 coefficients, keeping field-element verification separate from projection; the check measures mod-2 rank 16 of 42 with no target pivot. Composite-order controls keep separate per-factor elimination rather than incorrectly reusing a composite-modulus inverse.

`--until-identifiable` checks the verified matrix after each batch and stops early only when the target is identifiable. `--candidates` is now the total cap, while `--batch-size` is the per-batch count; prior cofactor columns are carried across batches instead of being mistaken for a changed factor base. The order-11 control stops after one batch and recovers scalar 7. All high-field adaptive checks through 8192 bits exhaust four batches and retain the same rank deficit, so adaptive stopping does not hide an underdetermined result.

`--cofactor-pair-closure` checks whether a new residual factors exactly into two already-known cofactors before adding another column. The synthetic residual sequence 5, 7, 35 closes correctly without a third cofactor column. On the real 128- and 256-bit runs it finds zero pair closures and leaves the same 26 non-pivot columns, so large-prime pairing does not resolve the measured connectivity problem.

`--cofactor-gcd-closure` splits old and new large cofactors into nontrivial shared gcd factors and updates every affected row. The synthetic residuals 35, 55, and 77 form a 5/7/11 cycle that survives singleton filtering. On 512-row real runs, the 128-bit case finds 120 shared-factor relations and 73 splits, giving rank 512 of 611 and 99 non-pivot columns; the 256-bit case finds 103 relations and 62 splits, giving rank 512 of 600 and 88 non-pivot columns. Splitting alone therefore adds unknowns without adding rank. Singleton filtering retains zero rows at both sizes, and 4,096-row audits with bounds 97 and 1009 also retain zero: the discovered components are trees, not cycles. Separate 64-row audits find three splits at 6144 bits and two at 8192 bits while rank remains 64; filtering at 8192 bits again retains zero. `check_cofactor_gcd_closure.py` covers the algebra and measured rank effect. The current pairwise-gcd implementation is an audit tool, not a scalable connectivity improvement.

`--large-prime-bound` enables the opt-in Python/reference one/two-large-prime assembler in `large_prime.py`; it replaces, and cannot be combined with, the legacy pair/GCD closure options. The bound is at most \(2^{32}-1\). The assembler exactly divides each unchanged packed record into core factors and residual, accepts a smooth residual, one large prime, or two distinct large primes, and rejects other or malformed residuals. Semiprime factoring is attempted only when the residual is at most the square of the large-prime bound, with deterministic 64-bit primality tests and a per-record Pollard-rho work cap. Single-large-prime relations are edges from root 1 to the prime and double-large-prime relations are edges between primes. Spanning-forest cycles emit signed core-only relations only after every non-root vertex cancels exactly; odd pure-double cycles, which cannot cancel, are rejected. Repeated-prime squares are root edges with multiplicity two; mixed cycles whose prime incidences do not cancel increment `uncancelled_cycles` instead of aborting or emitting a false row. Exact partial/full duplicates and zero rows are discarded. `--large-prime-max-edges`, `--large-prime-max-vertices`, `--large-prime-max-cycle-length`, `--large-prime-max-factor-steps`, and `--max-relations` bound retained state and work. Closed rows enter the existing independently verified CSR arena and solver with the original wide factor-base indices; packed v1-v10 layouts and CUDA kernels are unchanged. CUDA still emits one opaque cofactor, and residual classification/graph assembly remain Python even when `--native-csr` supplies pinned views, so this is not a native CSR closure implementation. `large_prime` statistics, total scheduler `wall_seconds`, and `matrix_rank / wall_seconds` are reported for measured tuning. `make large-prime-check` covers smooth/single/double closure, even and root-containing cycles, odd-cycle rejection, exact field verification, duplicates, malformed records, all capacity bounds, singleton survival, and a small scheduler recovery.

`--large-prime-promote` enables a bounded deferred-residual retry pass. Retained decoded records are rebuilt with discovered large primes promoted into new core columns; multiplicities are divided exactly before reclassification. `PromotingLargePrimeClosure` caps retained records, deferred residuals, and promotions, and the projection event refreshes the 3D graph after promotion. Synthetic checks prove a deferred triple residual can close into an exactly verified cycle, and the small scheduler recovers scalar 796 with promoted columns. At one million candidates, promotion added 1,224 columns at 80 bits and 12 at 128 bits but produced zero new cycles; singleton filtering removed the one-off promoted columns and left rank unchanged. Four-million-candidate runs at \(2^{20}\), \(2^{22}\), and \(2^{28}\) large-prime bounds likewise produced zero cycles, so promotion and larger runs do not solve the connectivity deficit.

Real deterministic CUDA measurements use `benchmark_large_prime.py` and the JSON files under `data/large_prime_*`. At 80 bits with smoothness bound 100,003 and large-prime bound 1,048,576, 65,536 candidates produced 40 smooth rows and no cycles: rank was 40 of 9,594, deficit 9,554, and effective rank throughput was 46.471/s. Increasing to 1,048,576 candidates produced 690 smooth rows plus 40 actual graph cycles; all 730 closed rows survived iterative singleton filtering with zero false relations, rank was 730 of 9,594, and deficit shrank to 8,864. Effective throughput decreased to 29.157/s, so the larger run improves coverage rather than throughput. The target remained non-identifiable and no 80-bit scalar was recovered. At 128 bits with smoothness bound 1,000,003 and large-prime bound \(2^{32}-1\), 65,536 candidates produced 86 tree edges and zero closed rows; 1,048,576 candidates produced seven smooth rows and 1,397 tree edges but zero cycles. All seven rows survived filtering and verified, rank was 7 of 78,500, deficit shrank from 78,500 to 78,493, and effective throughput was 0.243/s. The 128-bit connectivity, target-identifiability, and scalar gates remain unmet. These measurements pass the nonzero-filter and shrinking-deficit gates at both sizes, but only the 80-bit run demonstrates real graph cycles; neither high-field target is identifiable and neither \(g^d\bmod p=h\) recovery is claimed. Intermediate 128-bit large-prime bounds \(2^{24}\), \(2^{28}\), and \(2^{30}\) produced 109, 506, and 839 partial edges at one million candidates, with effective rank throughputs of 0.486/s, 0.446/s, and 0.377/s respectively, but still zero cycles. Repeated-prime squares occurred zero times in the million-candidate 80/128-bit reruns, so that exactness extension did not change their measured outcomes. The separate 2,311 small control did recover scalar 796 from 2,179 exactly verified closed rows, including 1,474 cycles, with zero false relations.

`--filter-singleton-cofactors` removes relations containing a one-off dynamic cofactor before constructing the solver arena, iterates removals caused by pair relations, and renumbers surviving columns. The small control still recovers scalar 796 after filtering 3,727 raw rows to 3,703. At 1536 and 2048 bits, all 512 deterministic test relations contain unique cofactors and are removed, leaving rank 0 of 26 rather than the raw singleton-backed rank 512 of 538. Larger 4,096-row audits at 3072, 4096, 6144, and 8192 bits also retain zero collision relations. `check_singleton_filter.py` covers repeated, singleton, smooth, and cascading synthetic relations plus these real runs and accepts a library, field list, and sample size. This exposes the absence of large-prime collisions; it does not solve the high-field instances.

### Native cofactor arena and CSR assembly

`c/cofactor_arena.cpp` ingests v1/v2 and multi-limb v3–v10 records through caller-owned pointers. It validates factorization residuals with multi-limb division, deduplicates exact records, reuses exact cofactors through a growable open-addressed hash table, enforces the column budget, and exposes column limbs plus flat `row_ptr`, `col_idx`, `values`, `rhs_a`, and `rhs_b` arrays through a C ABI. `native_arena.py` keeps the arena alive while exporting NumPy views and converts completed views to the existing row interface on demand. `make native-arena-check` covers all ten layouts, duplicates, malformed rows, capacity discards, real 128/256-bit batches, and the 78,498-prime/column-65,536 boundary. A 4,096-row assembly comparison took 0.023688 seconds natively versus 0.033172 seconds in Python, a 1.40x improvement with identical output. This is assembly-only evidence, and no sparse-solve speedup is claimed. The v3–v9 `DlpMpView` ABI also exposes existing pinned factor and relation buffers without `output.tobytes()`; borrowed NumPy views must be consumed before closing the collector. `make pinned-view-check` verifies exact packed equality, cached calls, native CSR, and column 65,536, while `make pinned-views-check` repeats packed and native equality at every supported field size. One 4,096-row collect/assemble run took 0.004211 seconds through packed output versus 0.001394 seconds through the view, a small single-run overhead measurement rather than a throughput guarantee. `--native-csr` connects the same pinned views to `RelationIntake`, replacing Python per-row mapping. The default Gaussian solver still converts at the solver boundary; combining it with `--linear-solver wiedemann` or `--linear-solver block-wiedemann` keeps group-equation verification, rank diagnostics, Krylov products, lifting, and CRT on flat arrays without materializing Python relation dictionaries. These direct modes report `materialized_relation_rows: 0`; cofactor-pair, GCD, and singleton-transform paths retain the existing row conversion. Reported native retained bytes cover exported arrays rather than every C++ hash-table or allocator overhead. `make native-scheduler-check` verifies scalar 796, high-field underdetermination, and wide-factor intake with zero false rows. Independent-row selection uses sorted sparse pairs rather than dense elimination vectors. One 512-row 128-bit comparison reported 557,536 default-path bytes versus 67,084 direct exported-array bytes. Five paired runs gave median total times of 0.104857 seconds default, 0.083351 seconds through scalar CSR, and 0.084655 seconds through block CSR (1.26x and 1.24x faster respectively); these are small-instance measurements, not evidence of high-field rank recovery.

### Native multi-limb CSR products

`c/csr_krylov.cpp` computes \(Ax-bx_{\mathrm{target}}\pmod q\) through a C ABI, using overflow-safe unsigned 128-bit modular accumulation for moduli up to 64 bits and header-only Boost.Multiprecision for wider little-endian limbs. `native_krylov.py` packs Python integers and existing CSR arrays without changing record formats; `pack_limbs` and `unpack_limbs` use NumPy object-array shifts and additions rather than per-integer Python comprehensions for wide vectors and outputs. Small-modulus Python lists are converted directly to `uint64`, avoiding NumPy's lossy `float64` inference for mixtures below and above \(2^{63}\). For padded native-arena RHS views at small moduli, the single-vector path extracts the leading limb of each row rather than treating the flat limb buffer as one value per row; four-limb and full-width 64-bit regressions cover these layouts and arithmetic boundaries. The block path shares each CSR traversal across all channels: the fixed-width form accepts an explicit RHS stride, while the multi-limb form packs all channels into contiguous limb matrices and zero-pads shorter RHS representations. `csr_matvec_block` retains the per-channel Python fallback when native arithmetic is disabled. The native path is opt-in through `DLP_NATIVE_CSR_MATVEC=1`; otherwise `sparse.py` retains the Python product. `make native-krylov-check` verifies exact single/block products and full/diagonal projections at small, full-width 64/128-bit, and 255-bit moduli, packed-limb handling, and `sparse.py` integration. `make csr-krylov-check` runs the complete scalar/block CRT and high-field rank checks with the native product enabled. Seven paired 200-iteration measurements on 64 rows and 447 nonzeros gave median Python/native speed ratios of 2.40x, 2.40x, and 2.61x at moduli 101, 1009, and 1000003 respectively, and 0.68x for the 255-bit Boost path after vectorized limb conversion. After making fixed-width accumulation overflow-safe, seven 20-step, 64-channel measurements on 525 nonzeros gave a median 9.53x speed ratio for one block call versus 64 separate native calls. `prepare_csr_native` packs each selected square CSR matrix and its RHS once per solve rather than once per product, adding a 1.06x median ratio in the same block benchmark. `csr_block_step_native` uses one C ABI call for projection and matrix advancement and retains the advanced block as a NumPy array across sequence iterations, avoiding repeated list round-trips and giving a 1.39x median ratio over separate native calls. The corresponding 255-bit comparison on 494 nonzeros gave a 2.15x median ratio after vectorized limb conversion. Native block projection medians were 1.11x for 64 diagonal channels and 2.79x for a full four-channel block at a 20-bit modulus. At 255 bits those projection wrappers were only 0.27x and 0.87x even with vectorized conversion, so `block_dot` deliberately keeps wide projections in Python. NumPy object-array projections improved the Python fallback by 1.07x for 64 diagonal channels and 1.25x for a full four-channel block. These are small-matrix product measurements, not evidence of faster end-to-end solving or improved high-field rank.

### Scalar Wiedemann/Krylov solver

`--linear-solver wiedemann` selects a prime-field Krylov solver while `gaussian` remains the default. `sparse.py` selects an independent square relation subset, generates deterministic Krylov sequences with sparse matrix-vector products, computes a Berlekamp–Massey recurrence, reverses and normalizes the connection polynomial, and reconstructs a candidate solution. It requires full column rank, retries independent projections, and verifies every original relation before returning a vector; prime-power components can fall back to Gaussian elimination after a failed Krylov reconstruction. `make wiedemann-check` verifies full-rank solutions at small and 255-bit moduli, rejects a consistent singular system, and recovers scalar 796 through factors 2, 3, 5, 7, and 11 plus scalar 7 at order 11. With `--native-csr`, the same scalar algorithm operates directly on flat CSR arrays, including independent-row selection, Gaussian fallback, Hensel corrections, and CRT; it does not convert every relation to a Python dictionary. `make csr-krylov-check` covers \(3^3\), \(7^2\), their CRT product, a 255-bit prime squared, singular handling, scalar 796 modulo 1150, and high-field underdetermination. This is scalar rather than matrix-valued block Wiedemann and does not resolve high-field relation rank deficiency.

### Block Krylov with shared recurrence

`--linear-solver block-wiedemann` generates block projections and channel sequences \(V^TA^iU\) in one sparse sequence pass. `--block-width` controls the number of right-hand-side/projection channels and defaults to four; it is threaded through prime-field solves, Hensel corrections, CRT, and both scheduler paths. Per-channel Berlekamp–Massey recurrences are combined by polynomial gcd/LCM into a shared block recurrence, then reversed and normalized to reconstruct all right-hand sides. Projection retries and Gaussian fallback preserve full-rank and original-relation checks. `make block-wiedemann-check` verifies eight and 64 independent channels at small and 255-bit moduli, rejects a singular system, and recovers scalar 796 modulo 1150 through prime-power CRT with width 64. With `--native-csr`, the same shared-recurrence algorithm operates directly on flat CSR arrays without dictionary conversion. `make csr-krylov-check` additionally covers eight- and 64-channel direct CSR solutions, 64-channel block prime-power lifting and CRT, scheduler recovery, singular handling, and high-field underdetermination. Fixed-width diagonal projection/matrix steps use `csr_block_step`; wider systems use exact NumPy object-array projections and native multi-limb matrix products. Berlekamp–Massey and polynomial LCM have exact fixed-width and multi-limb native implementations, with overflow-safe inversion and zero-polynomial equivalence tests. Seven paired 50-iteration BM/LCM benchmarks gave median Python/native ratios of 45.85x at a 20-bit modulus and 41.63x at a full-width 64-bit modulus. Multi-limb Berlekamp–Massey medians were 1.94x at 128 bits and 1.97x at 255 bits; polynomial LCM medians were 1.92x and 1.74x respectively. `block_reconstruct_native` evaluates the linear-combination and CSR-power loop in C++, with a 6.11x fixed-width median ratio over 64 channels and recurrence degree 55. Multi-limb reconstruction medians were 1.58x at 128 bits and 1.68x at 255 bits. One cProfile sequence on the same 220-unknown order-1150 workload reduced reported scheduler wall time from 19.116 seconds to 13.711 seconds with native projections, 13.519 seconds with prepared square CSR arrays, 12.716 seconds with combined steps, 8.100 seconds with native recurrence construction, 4.402 seconds with native reconstruction, and 3.045 seconds after retaining advanced blocks as arrays. The CSR checks also recover exact full-rank 32-column, eight-channel solutions at 128 and 255 bits. A separate 128-column, 16-channel 255-bit profile dropped from 2.486 to 0.959 seconds after vectorized limb conversion, 0.909 seconds with multi-limb Berlekamp–Massey, 0.807 seconds with multi-limb polynomial LCM, 0.657 seconds with multi-limb reconstruction, and 0.625 seconds with object-array projections. These are single profiles rather than medians or scaling guarantees. This uses a shared scalar-polynomial recurrence rather than a full matrix-valued Coppersmith Berlekamp–Massey implementation and does not resolve high-field rank deficiency.

### Matrix-valued block recurrence

`--linear-solver matrix-wiedemann` uses an actual matrix-valued block recurrence rather than the per-channel scalar-polynomial LCM. The solver forms \(V^TA^iU\) sequences, solves block-Hankel equations for matrix coefficients with nullspace sampling, and applies \((A^{L-1}B-\sum_{j< L-1}A^jB C_{j+1})C_0^{-1}\) with column-major right-hand blocks. Recurrence degree defaults to four and is configurable through `--matrix-max-degree` to bound dense elimination work; nullspace sampling uses SplitMix64 to avoid a degenerate one-dimensional search, and exact degree-five fixtures pass at small and 255-bit moduli. Gaussian fallback plus original-relation checks remain mandatory. Block-Hankel systems and the CSR Gaussian fallback use `dense_rref_native` on the original dense equations, with Python sparse elimination and inconsistency handling preserved as fallback and original-relation verification mandatory. Direct RREF tests include full-width 64/128-bit and 255-bit moduli plus inconsistent systems; multi-limb medians were 2.28x at 128 bits and 2.55x at 255 bits. Rank/target projection uses native RREF only when at least one eighth of matrix entries are nonzero; sparse 512/538 high-field projections retain sparse elimination because dense RREF was slower in that regime. CSR sequence generation uses `csr_block_step` for combined fixed-width projection/matrix advancement and `csr_matvec_block` for recurrence powers and multi-limb products. Full projection blocks use native dot products only through 64 bits and otherwise retain Python evaluation; dictionary-based callers retain the original per-channel callback. One order-1150 matrix scheduler profile dropped from 27.488 seconds to 9.494 seconds with native RREF, 6.317 seconds after retaining dense equations, and 5.203 seconds after routing the Gaussian fallback through the same kernel. `make matrix-wiedemann-check` verifies four right-hand sides at small and 255-bit moduli, actual block-callback use, singular handling, and scalar 796 through prime-power CRT with and without native CSR. This is a bounded matrix-valued recurrence implementation, not a high-performance Coppersmith block-Wiedemann implementation or a claim of high-field rank recovery.

### Prime-power lifting and CRT

`solve_target_projection` now factors group orders into pairwise-coprime prime powers and solves each component independently. Full-rank solutions modulo a prime are lifted to \(q^e\) by repeatedly solving \(A\delta=-(Ax-b)/q^k\pmod q\), with every lifted vector verified against all relations. `prime_power_factorization` delegates tractable factor discovery to `factorint.py`, while explicit factors retain pairwise-coprime and product checks before CRT. `make prime-power-check` verifies \(3^3\), \(7^2\), their CRT product, a 255-bit prime squared, and singular handling, then recovers scalar 796 modulo \(1150=2\cdot5^2\cdot23\) using primitive generator 17 modulo 1151 through both solver paths. No high-field rank breakthrough is claimed.

### Factor discovery

`factorint.py` combines small-prime trial division, Miller–Rabin probable-prime checks, and Brent-style Pollard-rho with batched gcds and deterministic restarts. Recursive splitting yields prime exponents and prime-power CRT factors. `make factorization-check` verifies repeated factors, products of larger primes, and implicit discovery of \(1150=2\cdot5^2\cdot23\), recovering scalar 796 through both solver paths without `--order-factors`. Stage-1 ECM uses Montgomery projective doubling, differential addition, scalar multiplication, and batched gcds as a fallback after Pollard-rho failure. `make ecm-check` validates curve identities, direct factors, recursive fallback, and implicit scalar recovery. Stage-2 ECM is not implemented, and cryptographic-size \(p-1\) is not claimed to be tractable.

A `--mode ecdlp` path integrates the BRDG oracle.

### ECDLP BRDG

`ecdlp_engine.py` uses:

- succinct affine x-orbit bases;
- reusable Semaev DAG;
- lazy quotient lanes;
- one-S₃ pair generators;
- two valid pair roots per cached pair;
- exact elliptic-curve relation verification;
- bounded unknown-query stop.

It returns `incomplete` when unknowns exceed the budget; it never converts an unknown into absence.

### U50 HLS

`fpga/src/sieve.cpp` implements a bounded exponent-walk generator, trial-division sieve, and cofactor relation stream:

- AXI-Lite control scalars;
- three `m_axi` memory ports;
- no exhaustive pair table;
- fixed relation capacity;
- deterministic overflow counters.

`fpga/host/walk.h` derives a deterministic starting exponent `a0`, a fixed `b`, and a stride coprime to the group order from the existing seed. The host precomputes `x0 = g^a0 h^b mod p` and `step = g^stride mod p`. Each kernel iteration emits the current relation and advances with `a = (a + stride) mod order` and `x = x * step mod p`, replacing two per-candidate modular exponentiations with one modular multiplication. Different runner seeds provide different fixed-`b` lanes without changing the scheduler CLI or packed relation format.

`fpga/test/tb_sieve.cpp` verifies the standalone C++ model. It checks every exponent and group element against direct modular exponentiation, checks each factorization identity and the recurrence, and exercises exponent wraparound.

`fpga/host/xrt_runner.cpp` is a working XRT runtime integration:

- loads an xclbin;
- selects the `compact_sieve` compute unit;
- allocates host-only buffers;
- performs H2D/D2H synchronization;
- initializes and passes the host-precomputed walk to warm-up and timed invocations;
- writes the same packed binary relation format as CUDA;
- reports bitstream load and kernel seconds.

It has been compiled against the server’s XRT 2.26 libraries. Existing `compact_sieve` xclbins must be regenerated because the kernel scalar interface now takes the five walk parameters instead of `g`, `h`, and `seed`.

## Reproduction commands

### Top-level build and validation

```bash
make cuda
make cuda-library
make fpga-synth
make fpga-runner
make fpga-platform
make dag-check
make ff-check
make ecdlp-check
make bench-cuda
make bench-full
make bench-ecdlp
make bench-dag
```

`make cuda` builds the pinned CUDA subprocess collector and `make cuda-library` builds the persistent shared library for `sm_86`. `make fpga-runner` builds against `/opt/xilinx/xrt`; use `XRT_ROOT=/path/to/xrt` if it is not installed.

### Server CUDA build

```bash
make remote-cuda
```

This builds both `dlp_collect` and `build/libdlp_collect.so` on the server.

### Finite-field relation-collection benchmark

```bash
ssh binyu@server 'cd /home/binyu/compact_struct && /home/binyu/compact-venv/bin/python benchmark_cuda.py --h 1142 --secret 796 --candidates 262144 --trials 10 --cuda-bin ./dlp_collect --cuda-library build/libdlp_collect.so --output benchmark_library10.json'
```

### Compiled-C baseline and ladder (2026-12-11 runs)

```bash
make c-engine            # build/dlp_engine
make c-check             # byte-identity vs Python + ladder row verification
make mp-c-engine         # build/dlp_engine_mp, the 256-bit v3 C backend
make mp-c-check          # exact C/Python identity on the control and all high fields
make mp-check            # C and Python identity through 256 bits
make remote-c-engine     # build and install on the server
make bench-c-p2311       # gate (a), p=2311 bound13, 10 trials, C + CUDA subprocess + library
make bench-c-large       # gate (a), p=1000003 bound100, 5 trials
make bench-ladder        # gate (b), 40/48/56-bit ladder, 3 trials, fixed vs bounded cache
```

Reports land in `data/c/` (`benchmark_c_p2311.json`, `benchmark_c_large.json`, `benchmark_ladder.json`); the identity check is `check_c_engine.py`.

Generate v3 streams locally with Python, C, or CUDA through 256 bits, v4 streams through 512 bits, v5 streams through 1024 bits, v6 streams with Python/C/CUDA through 2048 bits, v7 streams with Python/C/CUDA through 4096 bits, or v8 streams with Python/C/CUDA through 8192 bits, and check the persistent CUDA context:

```bash
python3 mp_engine.py --prime-bits 8192 --bound 97 --candidates 4096 --output data/local/mp_8192.bin
build/dlp_engine_mp128 --p 1090748135619415929450294929359784500348155124953172211774101106966150168922785639028532473848836817769712164169076432969224698752674677662739994265785437233596157045970922338040698100507861033047312331823982435279475700199860971612732540528796554502867919746776983759391475987142521315878719577519148811830879919426939958487087540965716419167467499326156226529675209172277001377591248147563782880558861083327174154014975134893125116015776318890295960698011614157721282527539468816519319333337503114777192360412281721018955834377615480468479252748867320362385355596601795122806756217713579819870634321561907813255153703950795271232652404894983869492174481652303803498881366210508647263668376514131031102336837488999775744046733651827239395353540348414872854639719294694323450186884189822544540647226987292160693184734654941906936646576130260972193280317171696418971553954161446191759093719524951116705577362073481319296041201283516154269044389257727700289684119460283480452306204130024913879981135908026983868205969318167819680850998649694416907952712904962404937775789698917207356355227455066183815847669135530549755439819480321732925869069136146085326382334628745456398071603058051634209386708703306545903199608523824513729625136659128221100967735450519952404248198262813831097374261650380017277916975324134846574681307337017380830353680623216336949471306191686438249305686413380231046096450953594089375540285037292470929395114028305547452584962074309438151825437902976012891749355198678420603722034900311364893046495761404333938686140037848030916292543273684533640032637639100774502371542479302473698388692892420946478947733800387782741417786484770190108867879778991633218628640533982619322466154883011452291890252336487236086654396093853898628805813177559162076363154436494477507871294119841637867701722166609831201845484078070518041336869808398454625586921201308185638888082699408686536045192649569198110353659943111802300636106509865023943661829436426563007917282050894429388841748885398290707743052973605359277515749619730823773215894755121761467887865327707115573804264519206349215850195195364813387526811742474131549802130246506341207020335797706780705406945275438806265978516209706795702579244075380490231741030862614968783306207869687868108423639971983209077624758080499988275591392787267627182442892809646874228263172435642368588260139161962836121481966092745325488641054238839295138992979335446110090325230955276870524611359124918392740353154294858383359 --g 19 --h 796 --bound 97 --candidates 4096 --output data/local/mp128_c_8192.bin
build/dlp_collect_mp128 --p 1090748135619415929450294929359784500348155124953172211774101106966150168922785639028532473848836817769712164169076432969224698752674677662739994265785437233596157045970922338040698100507861033047312331823982435279475700199860971612732540528796554502867919746776983759391475987142521315878719577519148811830879919426939958487087540965716419167467499326156226529675209172277001377591248147563782880558861083327174154014975134893125116015776318890295960698011614157721282527539468816519319333337503114777192360412281721018955834377615480468479252748867320362385355596601795122806756217713579819870634321561907813255153703950795271232652404894983869492174481652303803498881366210508647263668376514131031102336837488999775744046733651827239395353540348414872854639719294694323450186884189822544540647226987292160693184734654941906936646576130260972193280317171696418971553954161446191759093719524951116705577362073481319296041201283516154269044389257727700289684119460283480452306204130024913879981135908026983868205969318167819680850998649694416907952712904962404937775789698917207356355227455066183815847669135530549755439819480321732925869069136146085326382334628745456398071603058051634209386708703306545903199608523824513729625136659128221100967735450519952404248198262813831097374261650380017277916975324134846574681307337017380830353680623216336949471306191686438249305686413380231046096450953594089375540285037292470929395114028305547452584962074309438151825437902976012891749355198678420603722034900311364893046495761404333938686140037848030916292543273684533640032637639100774502371542479302473698388692892420946478947733800387782741417786484770190108867879778991633218628640533982619322466154883011452291890252336487236086654396093853898628805813177559162076363154436494477507871294119841637867701722166609831201845484078070518041336869808398454625586921201308185638888082699408686536045192649569198110353659943111802300636106509865023943661829436426563007917282050894429388841748885398290707743052973605359277515749619730823773215894755121761467887865327707115573804264519206349215850195195364813387526811742474131549802130246506341207020335797706780705406945275438806265978516209706795702579244075380490231741030862614968783306207869687868108423639971983209077624758080499988275591392787267627182442892809646874228263172435642368588260139161962836121481966092745325488641054238839295138992979335446110090325230955276870524611359124918392740353154294858383359 --g 19 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp128_8192.bin
python3 mp_engine.py --prime-bits 4096 --bound 97 --candidates 4096 --output data/local/mp_4096.bin
build/dlp_engine_mp64 --p 1044388881413152506679602719846529545831269060992135009022588756444338172022322690710444046669809783930111585737890362691860127079270495454517218673016928427459146001866885779762982229321192368303346235204368051010309155674155697460347176946394076535157284994895284821633700921811716738972451834979455897010306333468590751358365138782250372269117968985194322444535687415522007151638638141456178420621277822674995027990278673458629544391736919766299005511505446177668154446234882665961680796576903199116089347634947187778906528008004756692571666922964122566174582776707332452371001272163776841229318324903125740713574141005124561965913888899753461735347970011693256316751660678950830027510255804846105583465055446615090444309583050775808509297040039680057435342253926566240898195863631588888936364129920059308455669454034010391478238784189888594672336242763795138176353222845524644040094258962433613354036104643881925238489224010194193088911666165584229424668165441688927790460608264864204237717002054744337988941974661214699689706521543006262604535890998125752275942608772174376107314217749233048217904944409836238235772306749874396760463376480215133461333478395682746608242585133953883882226786118030184028136755970045385534758453247 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/mp64_c_4096.bin
build/dlp_collect_mp64 --p 1044388881413152506679602719846529545831269060992135009022588756444338172022322690710444046669809783930111585737890362691860127079270495454517218673016928427459146001866885779762982229321192368303346235204368051010309155674155697460347176946394076535157284994895284821633700921811716738972451834979455897010306333468590751358365138782250372269117968985194322444535687415522007151638638141456178420621277822674995027990278673458629544391736919766299005511505446177668154446234882665961680796576903199116089347634947187778906528008004756692571666922964122566174582776707332452371001272163776841229318324903125740713574141005124561965913888899753461735347970011693256316751660678950830027510255804846105583465055446615090444309583050775808509297040039680057435342253926566240898195863631588888936364129920059308455669454034010391478238784189888594672336242763795138176353222845524644040094258962433613354036104643881925238489224010194193088911666165584229424668165441688927790460608264864204237717002054744337988941974661214699689706521543006262604535890998125752275942608772174376107314217749233048217904944409836238235772306749874396760463376480215133461333478395682746608242585133953883882226786118030184028136755970045385534758453247 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp64_4096.bin
python3 mp_engine.py --prime-bits 2048 --bound 97 --candidates 4096 --output data/local/mp_2048.bin
build/dlp_engine_mp32 --p 32317006071311007300338913926423828248817941241140239112842009751400741706634354222619689417363569347117901737909704191754605873209195028853758986185622153212175412514901774520270235796078236248884246189477587641105928646099411723245426622522193230540919037680524235519125679715870117001058055877651038861847280257976054903569732561526167081339361799541336476559160368317896729073178384589680639671900977202194168647225871031411336429319536193471636533209717077448227988588565369208645296636077250268955505928362751121174096972998068410554359584866583291642136218231078990999448652468262416972035911852507045361090559 --g 11 --h 796 --bound 97 --candidates 4096 --output data/local/mp32_c_2048.bin
build/dlp_collect_mp32 --p 32317006071311007300338913926423828248817941241140239112842009751400741706634354222619689417363569347117901737909704191754605873209195028853758986185622153212175412514901774520270235796078236248884246189477587641105928646099411723245426622522193230540919037680524235519125679715870117001058055877651038861847280257976054903569732561526167081339361799541336476559160368317896729073178384589680639671900977202194168647225871031411336429319536193471636533209717077448227988588565369208645296636077250268955505928362751121174096972998068410554359584866583291642136218231078990999448652468262416972035911852507045361090559 --g 11 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp32_2048.bin
python3 mp_engine.py --prime-bits 1024 --bound 97 --candidates 4096 --output data/local/mp_1024.bin
build/dlp_engine_mp16 --p 89884656743115795386465259539451236680898848947115328636715040578866337902750481566354238661203768010560056939935696678829394884407208311246423715319737062188883946712432742638151109800623047059726541476042502884419075341171231440736956555270413618581675255342293149119973622969239858152417678164812113740223 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/mp16_c_1024.bin
build/dlp_collect_mp16 --p 89884656743115795386465259539451236680898848947115328636715040578866337902750481566354238661203768010560056939935696678829394884407208311246423715319737062188883946712432742638151109800623047059726541476042502884419075341171231440736956555270413618581675255342293149119973622969239858152417678164812113740223 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp16_1024.bin
python3 mp_engine.py --prime-bits 512 --bound 97 --candidates 4096 --output data/local/mp_512.bin
build/dlp_engine_mp8 --p 6703903964971298549787012499102923063739682910296196688861780721860882015036773488400937149083451713845015929093243025426876941405973284973216824503043347 --g 2 --h 796 --bound 97 --candidates 4096 --output data/local/mp8_c_512.bin
build/dlp_collect_mp8 --p 6703903964971298549787012499102923063739682910296196688861780721860882015036773488400937149083451713845015929093243025426876941405973284973216824503043347 --g 2 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp8_512.bin
python3 mp_engine.py --prime-bits 256 --bound 97 --candidates 4096 --output data/local/mp_256.bin
build/dlp_engine_mp --p 57896044618658097711785492504343953926634992332820282019728792003956565016447 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/mp_c_256.bin
make mp128-c-check cuda-mp128-check cuda-mp128-library-check scheduler-mp128-check scheduler-mp128-solve-check scheduler-mp128-adaptive-check mp64-c-check cuda-mp64-check cuda-mp64-library-check scheduler-mp64-check scheduler-mp64-solve-check scheduler-mp64-adaptive-check mp32-c-check cuda-mp32-check cuda-mp32-library-check scheduler-mp32-check scheduler-mp32-solve-check scheduler-mp32-adaptive-check mp16-c-check cuda-mp16-check cuda-mp16-library-check scheduler-mp16-check scheduler-mp16-solve-check scheduler-mp16-adaptive-check mp8-c-check cuda-mp8-check cuda-mp8-library-check cuda-mp-check cuda-mp-library-check scheduler-mp8-check scheduler-mp-check scheduler-mp-solve-check scheduler-mp-adaptive-check cofactor-pair-check singleton-filter-check singleton-filter-mp64-check singleton-filter-mp128-check
build/dlp_collect_mp --p 57896044618658097711785492504343953926634992332820282019728792003956565016447 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/cuda_mp_256.bin
```

### Full finite-field pipeline

```bash
ssh binyu@server 'cd /home/binyu/compact_struct && python3 benchmark_full.py --candidates 32768 --trials 5 --cuda-bin ./dlp_collect --output benchmark_full.json'
```

### Scheduler finite-field DLP

```bash
ssh binyu@server 'cd /home/binyu/compact_struct && PYTHONPATH=/home/binyu/rare-decomposition-ecdlp/scripts:. /home/binyu/compact-venv/bin/python scheduler.py --mode ff-dlp --device cuda --p 2311 --g 3 --h 1142 --secret 796 --candidates 262144 --batch-size 262144 --max-pending 1 --max-columns 256 --cuda-library build/libdlp_collect.so'
```

### Scheduler ECDLP locally

```bash
export PYTHONPATH=../decomposition/scripts:$PWD
python scheduler.py --mode ecdlp --p 509 --g 1 --h 1 --a 3 --b 3 --order 541 --gx 2 --gy 148 --secret 37 --candidates 5000 --expected-size 2 --max-unknowns 2 --query-ms 10000
```

The same command works on the server with `--p 2039 --a 1 --b 8 --order 2113 --gx 0 --gy 637`.

### ECDLP generic baseline benchmark

```bash
export PYTHONPATH=../decomposition/scripts:$PWD
python benchmark_ecdlp.py --p 509 --a 3 --b 3 --order 541 --gx 2 --gy 148 --secret 37 --trials 5 --output benchmark_ecdlp_order541.json
```

### U50 HLS build

```bash
make -C fpga sim
make -C fpga synth
make -C fpga host-runner
make -C fpga platform-check
```

On the server:

```bash
source /opt/xilinx/xrt/setup.sh
cd /home/binyu/compact_struct
g++ -std=c++17 -O2 -I/opt/xilinx/xrt/include -L/opt/xilinx/xrt/lib \
  -o fpga_runner fpga/host/xrt_runner.cpp -lxrt_coreutil -luuid -pthread
./fpga_runner --xclbin /opt/xilinx/firmware/u50lv/gen3x4-xdma/base/test/verify.xclbin \
  --kernel compact_sieve --p 2311 --g 3 --h 1142 --bound 13 \
  --candidates 1024 --output /tmp/fpga_probe.bin
```

`platform-check` records the reproducible missing-platform error. The runtime probe proves XRT device selection and xclbin loading work; it fails cleanly because the existing test platform does not contain the custom `compact_sieve` compute unit.

Raw reports copied into this tree:

```text
data/server/benchmark_numpy10.json
data/server/benchmark_pinned10.json
data/server/benchmark_library10.json
data/server/benchmark_cache.json
data/server/benchmark_retained.json
data/server/benchmark_large_p.json
data/local/benchmark_dag_compiled_32k.json
data/local/benchmark_dag_array.json
data/local/benchmark_dag_plan.json
data/server/benchmark_full.json
data/server/benchmark_full_pinned.json
data/server/benchmark_cuda.json
data/local/ecdlp_order541.json
data/local/ecdlp_order541_pinned.json
data/local/ecdlp_order2113_q10k.json
data/local/ecdlp_order541_csr.json
data/local/ecdlp_order43_server.json
data/local/ecdlp_order43_server_pinned.json
data/server/ecdlp_order541_server_q10k.json
data/server/ecdlp_order541_server_csr.json
data/server/ecdlp_order2113_server_q10k.json
data/local/benchmark_ecdlp_order19.json
data/local/benchmark_ecdlp_order541.json
data/local/benchmark_ecdlp_order8011.json
data/local/benchmark_ecdlp_order8011_size4.json
data/server/ecdlp19.json
data/server/ecdlp43.json
fpga/build/compact_sieve_csynth.rpt
fpga/build/platform-check.log
fpga/build/runtime-probe.json
data/server/fpga_probe.json
```

## Measured finite-field results

### CUDA relation collection with pinned DMA

Ten paired trials at `p=2311`, 262,144 candidates:

| path | median total | median verified | false | time/relation | mapped bytes |
|---|---:|---:|---:|---:|---:|
| CPU | 4.058 s | 232,167 | 0 | 17.52 µs | 112 MB |
| CUDA subprocess | 2.315 s | 231,567 | 0 | 9.99 µs | 111 MB |
| persistent CUDA library | 1.917 s | 231,493 | 0 | 8.30 µs | 112 MB |

The persistent library is **2.12× faster than CPU** and won **10/10** paired trials. It is also about 21% faster than the subprocess pinned path because the CUDA context and pinned buffers are reused.

A separate three-trial retained-byte run reports:

- 105,906,176 bytes of packed relation records for 262,144 candidates;
- about 111–112 MB of Python mapped relation/column state;
- CPU median total 4.487 s;
- CUDA subprocess median total 2.423 s;
- persistent CUDA median total 2.036 s;
- zero false relations.

The earlier pageable-buffer subprocess measured 3.350 s median; pinned DMA reduced subprocess time to 2.315 s. This is a genuine relation-collection acceleration. It does not include FPGA bitstream or DMA cost because no custom xclbin can yet be linked.

### Larger-prime CUDA relation collection

Five paired server trials at `p=1000003`, primitive root `2`, smoothness bound `100`, and 100,000 candidates:

| path | median total | median verified | false | time/relation |
|---|---:|---:|---:|---:|
| CPU | 1.703 s | 7,243 | 0 | 234.0 µs |
| CUDA subprocess | 1.069 s | 7,243 | 0 | 148.5 µs |
| persistent CUDA library | 0.698 s | 7,243 | 0 | 96.4 µs |

The persistent library is **2.44× faster than CPU** and wins **5/5**. Unlike the smaller prime, this run used a fixed factor base only, so its cache hit rate is zero; the speedup comes from batched exponentiation and trial division rather than cofactor reuse.

### Bounded cofactor cache

Five paired trials at `p=2311`, 32,768 candidates compare the fixed factor base with a bounded dynamic cofactor arena:

| device | mode | median verified | cache hit rate | false |
|---|---|---:|---:|---:|
| CPU | fixed base only | 5,343 | 0 | 0 |
| CPU | bounded reuse | 29,093 | 85.7% | 0 |
| CUDA | fixed base only | 5,343 | 0 | 0 |
| CUDA | bounded reuse | 29,005 | 85.4% | 0 |

The bounded cache produces about **5.44x more verified relations** from the same candidates. It stores only observed cofactors up to the configured limit and discards unseen cofactors after the cap is reached; it does not enumerate all pair products.

Bounded-cache relation-yield gate: **PASS**.

### Full finite-field DLP recovery

Five paired trials at `p=2311`, 32,768 candidates:

- CPU median full time: 0.692 s.
- CUDA median full time: 0.667 s.
- Pollard rho median: 0.000190 s.
- BSGS median: 0.000013 s.
- All four index/CUDA/rho/BSGS runs solved the target.
- False relations: 0.

Pinned DMA and the persistent library make the full CUDA pipeline faster than CPU. With the scheduler using CSR storage, a 32,768-candidate server run completes recovery in 0.213 s: 0.037 s persistent CUDA collection plus 0.177 s verification/solve, 5,424 verified relations, and zero false witnesses.

The index-calculus pipeline still remains orders of magnitude slower than generic toy Pollard rho and BSGS.

Full-DLP acceleration gate: **FAIL** against Pollard rho and BSGS on this toy instance.

### Compiled DAG execution

Five paired trials at 32,768 candidates:

- inline median: 0.0596 s;
- compiled DAG median: 0.0602 s;
- ratio inline/DAG: 0.994;
- mismatches: 0;
- false witnesses: 0.

The recursive interpreter and integer topological plan were initially 2.34× and 1.59× slower than inline arithmetic. The safe expression compiler brings the DAG within 0.7% of inline arithmetic. This validates DAG execution without claiming speedup.

DAG execution gate: **PASS for correctness and parity**; **FAIL as a speedup**.

## Compiled-C baseline and 40-60-bit scaling ladder (2026-12-11)

This section settles two open questions: (a) whether the earlier "2.1-2.4x CUDA" gains were real GPU-vs-C acceleration or Python being slow, and (b) whether the bounded-reuse cache advantage survives scaling to primes where index calculus actually pays.

### The C engine

`c/dlp_engine.c` (Makefile target `c-engine`) mirrors `cpu_engine.py`'s deterministic splitmix64 candidate stream. Identity evidence:

- at `p=2311`, bound 13, 32,768 candidates: C v1 records are byte-identical to the Python reference (`make c-check`, wired into `make check`);
- on the server at `p=2311`, 262,144 candidates: C and CUDA subprocess produce identical relation multisets (262,144 records, 42,319 smooth, zero overflow; CUDA emits in atomic order so the compare is order-insensitive);
- for `p >= 2^32` the engine switches to packed version 2 (uint64 value/cofactor/a/b, uint32 cols) and was verified against an independent Python reference on the 40-bit ladder prime, plus full row re-verification (candidate equation, cofactor consistency) on all three ladder sizes.

The CUDA subprocess and persistent library were upgraded to match: wide kernels with `__uint128_t` mul-mod, sieve-generated dynamic factor bases up to 65,536 primes (the old kernels capped factor bases at 64 primes).

### Gate (a): GPU vs compiled-C at the two toy sizes

Server (RTX 3090) medians, charged collection + serialization + parse + Python cofactor mapping:

| metric | p=2311 (10 trials) | p=1000003 (5 trials) |
|---|---:|---:|
| Python collection / C collection (how slow Python was) | 11.1x | 9.5x |
| persistent library vs C, collection-only | 1.00x | 1.45x |
| subprocess CUDA vs C, collection-only | 0.39x (C wins) | 0.30x (C wins) |
| persistent library vs C, charged s/relation | 1.11x | 1.04x |
| subprocess CUDA vs C, charged s/relation | 0.87x (C wins) | 0.67x (C wins) |

Gate (a) verdict: **the earlier 2.1-2.4x was Python being slow.** Against a compiled-C baseline the persistent library reaches only 1.04-1.11x on the charged metric (below the 1.2x bar; honest negative), and subprocess CUDA loses to C at both sizes. Zero false relations throughout; reports in `data/c/benchmark_c_p2311.json`, `data/c/benchmark_c_large.json`.

### Gate (b): 40-60-bit ladder, fixed vs bounded-reuse cache

Ladder primes (primitive roots verified via sympy): `p=1099511627791` (40-bit, g=3, bound 10^4), `p=281474976710677` (48-bit, g=6, bound 10^5), `p=72057594037928017` (56-bit, g=10, bound 10^5). 131,072 candidates, 3 trials, bounded mode adds a 4,096-cofactor-column budget. The Python collector is excluded at these sizes (its collection cost dominates); C is the CPU baseline. Retained mapping stayed under 9.5 MB at every point, far below the 1 GiB budget; zero false relations in all 54 rows.

| bits | multiplier bounded/fixed (c / lib / cuda) | reuse hit rate bounded (c / lib / cuda) | collection C vs library | charged s/rel C vs lib |
|---|---|---|---|---|
| 40 | 1.70 / 1.68 / 1.68 | 0.67% / 0.57% / 0.56% | 1.32 s vs 0.13 s | 3.1e-4 vs 1.5e-4 (2.1x) |
| 48 | 1.48 / 1.48 / 1.48 | 0.06% / 0.08% / 0.08% | 8.88 s vs 0.14 s | 1.2e-3 vs 1.5e-4 (7.5x) |
| 56 | 2.33 / 2.33 / 2.33 | 0.02% / 0.01% / 0.01% | 10.51 s vs 0.20 s | 3.8e-3 vs 4.5e-4 (8.5x) |

Gate (b) verdict: the literal gate (multiplier >= 2x at the largest size run) **passes at 56-bit: 2.33x on all three devices**. Mechanism honesty: at `p=2311` the 5.4x multiplier was driven by 85% reuse hits; at 40-56-bit primes cofactors are large and almost always distinct, so reuse hits collapse to below 1%. The surviving multiplier comes from the fixed budget of new cofactor columns, not from reuse. So "the cache advantage survives scaling" is true only in the coverage-multiplier sense; the reuse mechanism itself does not survive. Report: `data/c/benchmark_ladder.json`.

Boundary: versions 2–10 already store 32-bit column IDs; version 1 remains 16-bit. The multi-limb C and standalone-CUDA engines no longer truncate their sieve at 65,536 primes, and persistent v3–v9 contexts grow device and pinned-host prime buffers on demand. Python output sizing follows the requested bound without changing the ctypes ABI. `make factor-base-wide-check` exercises bound 10^6 with 78,498 primes and a smooth relation whose only factor is zero-based column 65,536, across Python, C v3–v10, standalone CUDA v3–v9, and repeated persistent calls. The legacy v1/v2 engine family and the 64-distinct-terms-per-relation limit are separate constraints.

### What the ladder changes about GPU acceleration

At ladder sizes the persistent CUDA library genuinely beats the C engine on collection-dominated metrics: 2.1x (40-bit), 7.5x (48-bit), 8.5x (56-bit) charged seconds per relation, because trial division over a 10^5-prime factor base is serial in C and massively parallel on the GPU. The gate (a) negative at toy sizes flips positive once per-candidate work is large enough - the honest statement is "GPU beats C when the factor base is large and the modulus is wide, at 3-trial ladder evidence", not a >=5-trial gate pass.

## Measured ECDLP results

### Local validation

The scheduler recovered:

- order 19, secret 7: complete, one candidate, zero false witnesses;
- order 43, secret 37: complete, one candidate, zero false witnesses;
- order 541, secret 37: complete, 8 verified relations, one candidate, zero false witnesses;
- order 2113, secret 37: complete, 7 verified relations, one candidate, zero false witnesses, 27.1 ms after the pair-warm path.

Order 8011 remains incomplete after three 10-second queries. Expected base sizes 2 and 4 both produced zero accepted relations in the tested trial; the scheduler reported `incomplete` and did not claim absence.

### Server validation

The server venv has Python 3.13, NumPy 2.5.5, and Z3 4.16.0.

- order 19: complete and correct.
- order 43: complete and correct.
- order 541: complete at 2.74 ms with a 10-second query budget, 8 verified relations, and zero false witnesses.
- order 2113: complete at 32.9 ms, 7 verified relations, and zero false witnesses.
- order 8011: three 10-second queries returned unknown; the scheduler reported `incomplete` and did not claim absence.

The earlier order-541 server failure was a 2-second budget artifact, not a solver logic error. ECDLP server correctness gate: **passes through order 2113**; order 8011 is a clean negative.

Both local and server order-541 runs now store their accepted relations in the shared `CsrRelationArena`. The order-541 arena retains 3,752 bytes across 40 nonzero entries, with zero false witnesses.

### ECDLP generic baseline comparison

`benchmark_ecdlp.py` compares the BRDG finder with the referenced project’s Pollard collision oracle and BSGS.

Local order 541, five trials:

- BRDG median: 0.00570 s, 7 verified relations, zero false witnesses, 5/5 solved.
- Pollard collision median: 0.000639 s, one verified relation, zero false witnesses, 5/5 solved.
- BSGS median: 0.000105 s, one verified relation, zero false witnesses, 5/5 solved.

Server order 43, three trials:

- BRDG median: 0.000785 s.
- Pollard collision median: 0.000331 s.
- BSGS median: 0.000064 s.

Local order 8011, one trial with a 10-second query budget and 500 attempts:

- BRDG: 40.2 s, zero accepted relations, `incomplete`, zero false witnesses.
- Pollard collision: 0.00117 s, solved.
- BSGS: 0.000253 s, solved.

The BRDG path produces multiple factor-base relations and is correct through order 2113, but it is **not faster** than generic toy ECDLP baselines.

ECDLP acceleration gate against Pollard/BSGS: **FAIL**. Its positive gate remains the earlier paired relation-collection comparison against fresh/shared SMT search, not generic square-root search.

## U50 HLS measurement

Standalone Vitis HLS synthesis of the exponent-walk kernel succeeded for `xcu50-fsvh2104-2LV-e` at a 5 ns target:

- estimated Fmax: 273.97 MHz;
- estimated total resources: 18,124 LUT, 23,121 FF, 11 DSP, 8 BRAM_18K;
- generated Verilog and VHDL under `fpga/sieve_prj/solution/impl/verilog` and `impl/vhdl`;
- C++ testbench emitted 128 relations, 21 smooth, 107 cofactor, with stride 337, 18 exponent wraps, and zero false witnesses.

Removing per-candidate exponentiation reduced the estimates from 20,754 LUT, 27,837 FF, and 91 DSP to the values above. Loop constraints were still not satisfied: the trial-division modular-remainder loop reached II 71, and candidate advancement retains a sequential 64-bit modular reduction. This is a correct synthesizable prototype, not a fast accelerator. The full server `make check` passed with reference checks through 23,209 bits.

Custom xclbin gate: **BLOCKED**. The clean-room U50LV platform packages are present on the server, but the active card shell is `xilinx_u50lv_gen3x4_xdma_base_2`, not the matching clean-room shell. No `compact_sieve` xclbin has been linked or loaded, and switching the card shell was not attempted.

Runtime integration gate: **PASSES for host plumbing**. The updated XRT runner compiles on the server and loads the existing U50LV `verify.xclbin`. It reaches the expected clean error:

```json
{"device":"fpga","status":"error","message":"No such kernel 'compact_sieve': Invalid argument"}
```

This proves device selection, xclbin loading, and kernel lookup are integrated. It does not prove custom-kernel execution or acceleration.

## What the system does not claim

- No asymptotic ECDLP exponent improvement.
- No P-256 or secp256k1 attack.
- No proof that the CUDA index pipeline is faster than Pollard rho or BSGS.
- No loaded FPGA acceleration result.
- No server ECDLP result through order 8011.
- No compactness claim for native GPU/FPGA solver state; only explicit retained relation and cache structures are bounded.
- No asymptotic subpolynomial decomposition oracle.
- The hash-consed DAG compiles to an execution path used by the CPU scheduler, but it is not yet lowered into CUDA/FPGA kernels.

## Current blockers and next steps

1. **FPGA xclbin:** build against the clean-room U50LV platform and run with its matching shell; the AMD and clean-room xclbins are not interchangeable.
2. **FPGA II:** replace both trial-division and candidate-advance modular reduction with fixed-modulus/Barrett pipelines and streaming AXI-Stream kernels.
3. **Full finite-field solve:** the 40-60-bit ladder now measures collection/coverage at real index-calculus sizes, but no ladder-scale *solve* has been run; mapping/solve cost in Python still dominates and needs a compiled path before a ladder-size recovery claim is possible.
4. **ECDLP server:** order 541/2113 now pass with a 10-second query budget; order 8011 remains unknown and needs a faster exact solver or larger bounded budget.
5. **Sparse linear algebra:** replace the current prime-power projection with block Wiedemann or a structured sparse solver for realistic column counts.
6. **DAG execution:** the CPU scheduler already uses the compiled DAG; next is lowering its instruction plan into CUDA/FPGA kernels.

## Current verdict

The prototype is a working compact decomposition **relation-collection engine** with persistent pinned CUDA acceleration and a synthesizable FPGA source path. It is not yet an end-to-end accelerated DLP/ECDLP attack.

Positive gates:

- persistent CUDA relation collection at `p=2311`: **2.12x faster than paired CPU (Python)**, 10/10 wins, zero false witnesses;
- persistent CUDA relation collection at `p=1000003`: **2.44x faster than paired CPU (Python)**, 5/5 wins, zero false witnesses;
- bounded cofactor reuse at `p=2311`: **5.44x more verified relations** from the same candidates, 85% cache hit rate, zero false witnesses;
- hash-consed DAG compiler: zero mismatches and within 0.7% of inline arithmetic;
- ECDLP correctness through order 2113 locally and on the server;
- compiled-C engine: byte-identical to the Python reference and multiset-identical to CUDA at `p=2311` (`make c-check`);
- 56-bit ladder: bounded-reuse multiplier **2.33x >= 2x gate** on all devices, zero false, retained mapping < 10 MB;
- at ladder sizes the persistent library beats C on charged seconds/relation: 2.1x (40-bit), 7.5x (48-bit), 8.5x (56-bit) - 3-trial evidence, not a >=5-trial gate.

Negative gates:

- toy full finite-field recovery is slower than Pollard rho and BSGS;
- toy ECDLP BRDG recovery is slower than Pollard collision and BSGS;
- the DAG is a correct execution path, not a speedup;
- order 8011 ECDLP remains incomplete under the tested budget;
- custom U50LV xclbin linking is blocked by the missing platform package;
- **GPU-vs-C gate (a) is a negative result at the two toy sizes**: the prior 2.1-2.4x was mostly Python being slow; charged, the persistent library reaches only 1.04-1.11x vs C (below the 1.2x bar) and subprocess CUDA loses to C at both sizes;
- **reuse mechanism does not survive scaling**: the bounded cache's reuse hit rate falls from 85% at `p=2311` to <1% at 40-56-bit, so the surviving multiplier comes from the new-cofactor-column budget, not reuse.
