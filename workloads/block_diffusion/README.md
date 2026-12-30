# Block diffusion workload

This directory contains the primary workload family for the research.

Block-diffusion execution has block-local computation and shared-context dependencies. The exact communication schedule must be taken from the selected algorithm/paper and represented with explicit operation dependencies.

## Planned variants

- **Block Parallelism (BP):** model complete target-block computations on assigned ranks and document any repeated context representation.
- **Context-Sharded Block Parallelism (CSBP):** model context ownership, context exchange, and gradient return according to the verified reference algorithm.
- **Topology-aware variants:** change rank/block placement and communication scheduling while preserving the same workload semantics.

## Required trace documentation

- sequence length, number and size of blocks;
- rank count and block-to-rank assignment;
- clean-context and corrupted-block ownership;
- forward and backward communication operations;
- exact collective semantics and payload sizes;
- computation durations and overlap assumptions;
- source paper/version and the mapping from its algorithm to the trace.

AllGather and ReduceScatter may be relevant to a context-sharded design, but the exact operations, payloads, and ordering must be validated against the reference algorithm before implementation.

No block-diffusion trace has been committed yet.
