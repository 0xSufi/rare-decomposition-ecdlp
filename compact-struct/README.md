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

### Arbitrary-precision reference and version-3 records

`mp_engine.py` extends the correctness reference through 256-bit prime fields. It samples full-width exponents with a deterministic multiword splitmix64 stream and emits version-3 records containing four little-endian 64-bit limbs for each value, cofactor, and exponent. `check_mp_engine.py` checks the small-field legacy stream, packed round trips, candidate/factorization identities, cofactor mapping, and 512 relations on each of the 128-, 192-, and 256-bit probable-safe-prime test fields.

This is a correctness milestone, not a higher-field speedup claim. `c/dlp_engine_mp.c` writes matching v3 records through 256 bits using four-limb values, explicit 512-bit products, and overflow-safe modular reduction; `check_mp_c_engine.py` proves exact C/Python record identity on the small control and all three high-field sizes. The legacy C and CUDA engines still use version 1/version 2 and remain limited to 64-bit values and exponents. Tuned multi-limb arithmetic and all v3 CUDA arithmetic remain open backend gates.

### Compiled-C engine

`c/dlp_engine.c` is the CPU baseline that makes GPU claims meaningful: same deterministic splitmix64 stream as the CUDA kernel, packed relation output (version 1 for `p < 2^32`, version 2 wide uint64 records above), sieve-generated factor bases up to 65,536 primes, `__uint128_t` mul-mod for 40-60-bit primes. `check_c_engine.py` proves byte-identity with the Python reference and self-consistency on the ladder. The separate `c/dlp_engine_mp.c` path favors straightforward 256-bit correctness over speed.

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

Version 1 uses 32-bit scalar fields, version 2 uses 64-bit scalar fields, and version 3 uses four-limb scalar fields through 256 bits. The shared parser and cofactor mapper decode all three versions; accelerated v3 writers are not implemented yet.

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

`fpga/src/sieve.cpp` implements a bounded candidate generator, trial-division sieve, and cofactor relation stream:

- AXI-Lite control scalars;
- three `m_axi` memory ports;
- no exhaustive pair table;
- fixed relation capacity;
- deterministic overflow counters.

`fpga/test/tb_sieve.cpp` verifies the standalone C++ model.

`fpga/host/xrt_runner.cpp` is a working XRT runtime integration:

- loads an xclbin;
- selects the `compact_sieve` compute unit;
- allocates host-only buffers;
- performs H2D/D2H synchronization;
- runs a warm-up and timed invocation;
- writes the same packed binary relation format as CUDA;
- reports bitstream load and kernel seconds.

It has been compiled against the server’s XRT 2.26 libraries.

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

Generate version-3 relation streams locally with either backend through 256 bits:

```bash
python3 mp_engine.py --prime-bits 256 --bound 97 --candidates 4096 --output data/local/mp_256.bin
build/dlp_engine_mp --p 57896044618658097711785492504343953926634992332820282019728792003956565016447 --g 5 --h 796 --bound 97 --candidates 4096 --output data/local/mp_c_256.bin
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

Boundary: the packed relation format indexes factor-base entries with a 32-bit column in version 2 but the engines cap the factor base at 65,536 primes, so the ladder stopped at bound 10^5 (9,592 primes); the ~10^6 bound (78,498 primes) was not run and would need a wider index. This is a boundary of the tested configuration, not an absence result.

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

Standalone Vitis HLS synthesis succeeded for `xcu50-fsvh2104-2LV-e` at a 5 ns target:

- estimated Fmax: 273.97 MHz;
- estimated total resources: 20,754 LUT, 27,837 FF, 91 DSP, 8 BRAM_18K;
- generated Verilog and VHDL under `fpga/sieve_prj/solution/impl/verilog` and `impl/vhdl`;
- C++ testbench emitted 128 relations, 23 smooth, 105 cofactor, zero false witnesses.

Loop constraints were not satisfied: the modular reduction loop reached II 70. This is a correct synthesizable prototype, not a fast accelerator.

Custom xclbin gate: **BLOCKED**. The exact `xilinx_u50lv_gen3x4_xdma_base_2` platform is absent from local Vitis. The `make platform-check` command reproduces `ERROR: [v++ 60-1258] No valid platform was found`.

Runtime integration gate: **PASSES for host plumbing**. The XRT runner compiles on the server and loads the existing U50LV `verify.xclbin`. It reaches the expected clean error:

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

1. **FPGA platform:** install or supply Vitis platform files for `xilinx_u50lv_gen3x4_xdma_base_2`, then compile and run an overlay.
2. **FPGA II:** redesign the modular loop with fixed modulus/Barrett pipelines and streaming AXI-Stream kernels.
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
