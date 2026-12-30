# First block-diffusion CP vs CSBP communication baseline

## Objective

This experiment begins characterizing the attention communication requirements of block-parallel diffusion training. It compares a Context Parallelism (CP) communication abstraction against Context-Sharded Block Parallelism (CSBP) using the same simulated resources and network configuration.

This is a **communication-only, serialized attention-exchange experiment**. It is not a complete training iteration benchmark.

## Configuration

| Parameter | Value |
|---|---:|
| Simulated ranks | 4 |
| Target blocks | 8 |
| Sequence length | 8,192 tokens |
| K/V projection width used for payload accounting | 1,024 |
| Element size | 2 bytes (BF16 payload assumption) |
| Network | Ring |
| Bandwidth | 50 GB/s |
| Link latency | 500 ns |
| System collective configuration | `Ring_4chunks.json` |
| Remote memory configuration | `no_memory_expansion.json` |
| ASTRA-Sim backend | Analytical, congestion-aware |
| ASTRA-Sim revision | `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f` |

## Communication model

The Chakra trace for each rank contains two ordered collective nodes:

1. Forward AllGather.
2. Backward ReduceScatter, dependent on completion of the AllGather node.

The CP abstraction exchanges the combined clean and corrupted K/V representation. The CSBP abstraction exchanges clean K/V only; corrupted-block K/V remains local.

| Quantity | CP | CSBP |
|---|---:|---:|
| Forward AllGather input per rank | 16 MiB | 8 MiB |
| Backward ReduceScatter input buffer per rank | 64 MiB | 32 MiB |
| Collective order | AllGather → ReduceScatter | AllGather → ReduceScatter |

These are collective input-buffer sizes supplied to ASTRA-Sim, not total physical bytes transmitted over network links. ASTRA-Sim's selected collective algorithm and topology determine the resulting network transfers.

## Simulation results

All four ranks reported the same completion value in each run.

| Strategy | Reported completion time |
|---|---:|
| CP | 1,981,676 cycles |
| CSBP | 996,968 cycles |

The CSBP communication-only run is 49.69% lower than the CP run in this configuration. The CP result is approximately 1.99 times the CSBP result.

## Interpretation

The result is consistent with the modeled payload difference: CSBP communicates the clean K/V representation, while the CP abstraction communicates the combined clean and corrupted representation. Both collective input sizes are half as large in the CSBP trace, and the measured serialized communication completion time is correspondingly close to half.

This is evidence for the communication model under this specific configuration. It does **not** establish a 49.69% reduction in full training iteration time.

## Limitations

- Attention computation is not included.
- BP has not yet been simulated with its replicated clean-prefix computation and memory costs.
- No parameter-gradient synchronization or optimizer work is included.
- Communication and computation are not overlapped; the two collective nodes are serialized.
- The CP trace is a collective-level abstraction of context-parallel K/V exchange, not a kernel-faithful Ring Attention implementation.
- The result is from ASTRA-Sim's analytical backend, not physical GPU/NCCL measurements.

## Next experiment

Add a documented compute model for CP, BP and CSBP; represent the legal dependencies of local corrupted-block attention, clean-context attention and clean K/V gradient accumulation; then compare serialized and overlapped schedules. Only after that should we report an attention-subgraph iteration proxy. A full training-iteration model will additionally require parameter-gradient synchronization and other required training steps.

The next optimization experiments will compare supported collective algorithms and rank/block mappings while keeping workload semantics and resource assumptions fixed.
