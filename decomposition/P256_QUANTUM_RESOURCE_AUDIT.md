# P-256 quantum ECDLP resource audit

This is a separate quantum resource estimate. It does not change the classical
work gate in [`P256_SUB85_GATE.md`](P256_SUB85_GATE.md).

## Source-level count

I cloned the authors' resource-counter repository at commit
`e64aa3c1198d96aeb389e64bc7ae48edbb9712ec` (2026-08-29) and ran its compiled
blockwise counter with Qiskit 1.4.6. The 1,620-step, 256-bit EEA schedule
counted to 15,308,333 CCX gates. Supplying the SEC 2 P-256 prime and generator
to the affine point-addition counter gave:

| Quantity | Count |
| --- | ---: |
| Logical qubits reported by the point-addition circuit | 835 |
| CCX gates per controlled affine point addition | 70,692,720 |
| Signed-window additions | 28 |
| Lookup CCX gates per window, `5 * 2^16` | 327,680 |
| Estimated full Shor circuit CCX count, `28 * (70,692,720 + 327,680)` | 1,988,571,200 |
| Logarithm of that count | 30.8891 |

The computation is reproducible from the upstream repository and its scripts:
[`count_s835_fastdual_wrapped_point_addition_blocks_compiled.py`](https://github.com/ZeroWang030221/Quantum-Algorithm-for-Elliptic-Curve-Discrete-Logarithms-with-Space-Efficient-Point-Addition/blob/e64aa3c1198d96aeb389e64bc7ae48edbb9712ec/count_s835_fastdual_wrapped_point_addition_blocks_compiled.py)
and
[`run_eea_s835_fastdual_recursive_chunks_checkpoint.py`](https://github.com/ZeroWang030221/Quantum-Algorithm-for-Elliptic-Curve-Discrete-Logarithms-with-Space-Efficient-Point-Addition/blob/e64aa3c1198d96aeb389e64bc7ae48edbb9712ec/run_eea_s835_fastdual_recursive_chunks_checkpoint.py).
The normalized counts and input hashes are saved in
[`data/p256_quantum_resource_audit.json`](data/p256_quantum_resource_audit.json).

## Scope and discrepancy

This is a quantum Toffoli-gate estimate, not a classical operation count or a
demonstrated P-256 key recovery. The current paper version (v3, September 5,
2026) reports 70.29 million Toffolis for its 256-bit point-addition circuit
and estimates the full Shor circuit at `2^30.88` Toffolis. The checked source
commit gives 70,692,720 point-addition CCX gates, 0.57% above the rounded
paper table, and `1,988,571,200 = 2^30.889` Toffolis for the full circuit
using the same 28-window formula. The older 58.78-million comparison was
from a prior paper version and is no longer current. See the
[current v3 paper, Table 6 and Section 6.4](https://arxiv.org/abs/2607.13816v3).

Under the quantum circuit model, this is a concrete sub-85 gate-count route
for P-256 ECDLP: about `2^30.89` logical Toffolis with 835 logical qubits.
The estimate excludes physical error-correction overhead, runtime, and
machine availability; it is not a demonstrated key recovery. It does not
establish a sub-85 classical ECDLP algorithm. Whether this satisfies the
active goal depends on whether quantum attacks count.
