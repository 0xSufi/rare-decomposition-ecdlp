# CUDA/FPGA compact decomposition architecture

## Hardware inventory measured before coding

### Local workstation

- Host: `workstation`, Linux 7.0.0-44-generic.
- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GiB.
- NVIDIA driver: 595.112.07.
- Reported CUDA capability: 13.2.
- Installed `nvcc`: 12.0.140.
- `/usr/local/cuda-11.4` exists but is too old for this GPU.
- Vitis/Vivado 2020.1 is installed at `/data2/Xilinx`.
- Vivado supports `xcu50-fsvh2104-2-e`, `2L-e`, `2LV-e`, and `3-e`.
- No `u50lv` board platform, `.xpfm`, `.xsa`, or `.sax` was found locally.
- The local toolchain can build generic FPGA RTL/HLS objects, but it cannot yet link against the exact `xilinx_u50lv_gen3x4_xdma_base_2` shell installed on the server.

Consequence: the local Blackwell GPU needs a newer toolkit than the installed 12.0. Compute validation should use the server first.

### Server

- Host: `binyu-Super-Server`, Linux 6.17.0-41-generic, Ubuntu 25.10.
- CPU: AMD EPYC 7532, 128 logical processors.
- Memory: about 511 GiB.
- GPU: NVIDIA GeForce RTX 3090, 24 GiB.
- `nvcc`: 12.4.131; target Ampere `sm_86`.
- XRT: 2.26.0, xocl/xclmgmt 2.26.0.
- FPGA: Xilinx device at `0000:21:00.0/1`, subsystem `0x10ee:0x000e`.
- Shell: `xilinx_u50lv_gen3x4_xdma_base_2`.
- PCIe: Gen3 x4, two DMA channels.
- FPGA temperature during probe: 46 C.
- Device status: healthy, no dynamic region loaded.
- Platform memory: `DDR Size=0 Bytes`, `DDR Count=0`; host-memory status disabled.
- Shared host memory: 0 bytes.
- P2P: not supported.
- Vitis/Vivado binaries are not installed on the server; only XRT runtime and U50LV firmware/test xclbins are present.
- The matching board platform files are also absent from `/opt/xilinx/firmware/u50lv`; the firmware directory contains JSON plus `bandwidth.xclbin` and `verify.xclbin`, not `.xsa`/`.xpfm`.

Consequence: the server is a valid runtime and CUDA 12.4 target, while the local workstation is the candidate build host because it has Vitis/Vivado 2020.1. Custom U50LV xclbin generation still requires the exact Alveo U50LV platform package or a newer Vitis installation. The kernel design must assume no FPGA-side DDR and no host-memory aperture; all bulk data is streamed through PCIe.

## Decomposition problem shapes

### Finite-field multiplicative DLP

For \(h=g^d\pmod p\), use factor-base primes \(F=\{f_i\}\). A candidate is:

\[
x = g^a h^b \bmod p.
\]

If the integer representative of \(x\) factors as:

\[
x \equiv \prod_i f_i^{e_i}\pmod p,
\]

then:

\[
\sum_i e_i \log_g(f_i) = a + b d \pmod{p-1}.
\]

The relation matrix is sparse, and the target coefficient is \(-b\). Logs and \(d\) are solved modulo \(p-1\) through CRT prime-power components, then checked directly by exponentiation.

### Rare-decomposition ECDLP

Keep the existing Python BRDG result as the reference path:

- succinct affine x-orbit bases;
- shared four-leaf Semaev DAG;
- lazy quotient lanes;
- reusable one-S₃ pair generators;
- two valid middle roots per pair;
- bounded residual/middle caches;
- exact group verification.

The GPU/FPGA engine should accelerate the same decomposition semantics, not replace them with a full enumeration table.

## Module layout

```text
engine/
    factor_base.py
    smoothness.py
    caches.py
    dag.py
    relations.py
    solver.py
    dlp.py
    ecdlp.py
    scheduler.py
    verifier.py
    metrics.py
cuda/
    kernels.cu
    scheduler.cu
    host.cu
fpga/
    src/
    constraints/
    Makefile
    README
host/
    xrt_adapter.cpp
```

## Data structures

### Factor-base anchor table

```text
primes[]
recip[]
power_base[]
degree/norm[]
status[]
```

Memory is linear in factor-base size. `recip` accelerates modular division. Logs remain unresolved until linear algebra finishes; no known-log shortcut is assumed.

### Hash-consed DAG

Flat node arrays plus child offsets. Node kinds:

```text
CONST, VAR, ADD, SUB, MUL, REDUCE, COMPARE,
HASH_ORBIT, S3, MASK, JOIN, VERIFY
```

The DAG is reused across candidates and backends. It never stores solution sets.

### Cofactor cache

Fixed capacity:

```text
tag[]
key_hash[]
payload[]
generation[]
```

Open addressing with deterministic probes and bounded eviction. It recognizes only cached partial products. A miss is not absence.

### Relation arena

```text
row_offsets[]
column_indices[]
values[]
rhs[]
tags[]
provenance[]
```

CSR storage is reused. Every row is verified before insertion.

## Kernel split

### CPU

- exact prototypes;
- factorization;
- matrix assembly;
- CRT linear algebra;
- independent verification;
- scheduler;
- hardware abstraction.

### CUDA

- candidate-state arrays;
- batched modular exponentiation;
- batched trial division/sieving;
- bounded cache probes;
- DAG evaluation;
- ECDLP S3 pair generation;
- quotient-lane racing;
- relation collection;
- sparse matrix-vector products.

### U50LV FPGA

Possible custom kernels:

- fixed-modulus multiply/reduce pipeline;
- small-prime divisibility/sieve pipeline;
- bounded cofactor hash probe;
- compact relation streaming;
- fixed S3 arithmetic evaluation.

Hard constraints:

- no FPGA DDR;
- no host-memory aperture;
- PCIe Gen3 x4 only;
- on-chip cache must be small;
- bitstream must be compiled from an external Vitis installation or a future toolchain install.

## Scheduler policy

```text
batch = CPU prepare
  -> GPU bulk search
  -> FPGA arithmetic filter, if xclbin available
  -> CPU verify
  -> CSR append
  -> sparse linear algebra
```

Use pinned DMA and CUDA streams. The FPGA and GPU must not write the same cache concurrently. Backpressure comes from fixed batch sizes and queue watermarks.

## Honest cost model

Charge:

- factor-base construction;
- DAG compilation;
- CUDA module load;
- FPGA bitstream load;
- DMA and synchronization;
- warm-up;
- cache misses and eviction;
- lane retries;
- failed queries;
- CPU verification;
- matrix assembly and linear algebra.

Report:

```text
verified relations/second
seconds per verified relation
bytes retained
peak RSS
cache hit/miss/eviction
unknown/not-found rates
false witnesses
```

Genuine acceleration requires:

\[
T_{\text{accelerator}} < T_{\text{paired baseline}}
\]

at comparable verified coverage and bounded retained memory.

## Current build blocker

Custom U50LV xclbin generation requires both a Vitis/Vivado compiler and the exact `xilinx_u50lv_gen3x4_xdma_base_2` platform package. The local workstation has Vitis/Vivado 2020.1 and recognizes the `xcu50` device family, including the `2LV` speed variant, but does not have the U50LV board platform files. The server has XRT runtime and U50LV firmware/test xclbins but no compiler.

The next practical path is therefore:

1. build the CPU/CUDA engine locally;
2. use the server for CUDA validation on Ampere `sm_86`;
3. write FPGA source and build scripts as deliverables;
4. attempt a `sw_emu`/`hw_emu` generic or U50 build only after confirming platform compatibility;
5. obtain/install the exact U50LV platform package before claiming a loaded custom xclbin.

Runtime integration code can target the confirmed shell and `PCIe Gen3 x4`, two-channel XDMA topology. A custom bitstream is currently blocked by missing platform metadata, not by absence of the FPGA itself.
