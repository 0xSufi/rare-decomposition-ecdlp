# Rare-decomposition ECDLP monorepo

A single repository for two related research projects on discrete-log
decomposition:

| package | contents |
|---|---|
| `decomposition/` | The original research project: Semaev k-th equivalence ECDLP rare-decomposition audits, P-256 gate analyses, MOV/weak-curve and AlpoDge audits, the `paper.tex` manuscript, 173 audit/benchmark scripts, and committed data evidence. |
| `compact-struct/` | The compact-structure accelerator built on top of it: bounded factor-base/cofactor state, a packed relation format (u32 v1 / u64 v2), compiled-C + CUDA subprocess + persistent pinned CUDA relation engines, a 40-60-bit scaling ladder, sparse verification/solve, and Vitis HLS source for a Xilinx U50LV co-accelerator. |

`compact-struct/` consumes `decomposition/scripts/` as a library through
`PYTHONPATH=../decomposition/scripts` (see its `Makefile`); the dependency
is one-directional.

## Quick start

```bash
make check                          # both packages' self-checks
make -C compact-struct c-check      # C-engine identity proof
make -C decomposition check         # research unittest + toy benchmarks
```

Individual packages have their own README/build entry points:

- `compact-struct/README.md` - measured gates (GPU-vs-C baseline, ladder
  cache survival), reproduction commands, and the not-claim list.
- `decomposition/Makefile` - `make all` builds the paper PDF; `make
  <benchmark-name>` regenerates each data table.

## Layout

```
.
├── decomposition/      # research project (scripts/, paper.tex, data/, ...)
├── compact-struct/     # accelerator (finder.py, cuda/, c/, fpga/, data/, ...)
├── Makefile            # workspace dispatcher
└── .gitignore          # shared ignores (build scratch, tool output, harness state)
```

## Hardware used

- Build/verify host: local workstation (RTX 5070 Ti, Vitis/Vivado 2020.1).
- GPU benchmarks: `binyu@server` (RTX 3090, `nvcc 12.4`, XRT 2.26). The
  server keeps its own working copies under `/home/binyu/` - the
  `compact-struct/Makefile` `remote-*`/`server-sync`/`bench-*` targets
  reference those paths and are unaffected by this repository layout.

## History

The repository history contains the imported compact-struct development
commits (rewritten under their `compact-struct/` prefix) and the initial
import of the research project, which previously had no version control.
