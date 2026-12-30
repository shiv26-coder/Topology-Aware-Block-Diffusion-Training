# Collective Microbenchmark Baselines

## Purpose

This experiment measures ASTRA-Sim analytical-backend communication completion for four collective primitives under one common Ring-network configuration. These are **collective microbenchmarks**, not end-to-end Transformer or MoE training iterations.

## Configuration

| Parameter | Value |
|---|---:|
| Ranks / NPUs | 16 |
| Per-rank collective payload configured in Chakra trace | 1 MiB (generator argument: 1 MB) |
| Network topology | Ring |
| Link bandwidth | 50 GB/s |
| Link latency | 500 ns |
| System collective configuration | `Ring_4chunks.json` |
| Network configuration | `Ring_16npus.yml` |
| Simulator backend | Analytical, congestion-aware |

The standard ASTRA-Sim microbenchmark generators encode a single Chakra `COMM_COLL_NODE` per rank, with `comm_type` and `comm_size` attributes. The `comm_size` attribute is set to the requested collective size in bytes by the generator.

## Results

| Collective | NPUs | Configured payload per NPU | Reported completion time |
|---|---:|---:|---:|
| AllGather | 16 | 1 MiB | 323,560 cycles |
| AllReduce | 16 | 1 MiB | 99,640 cycles |
| ReduceScatter | 16 | 1 MiB | 50,740 cycles |
| All-to-All | 16 | 1 MiB | 391,240 cycles |

AllGather is the previously recorded baseline. AllReduce, ReduceScatter, and All-to-All were run using the same stated Ring configuration. The new run logs show the same reported wall time and communication time for the displayed ranks, and report the workload as finished with the same cycle count.

## Initial observations

- All-to-All has the largest reported completion time in this set: 391,240 cycles.
- AllReduce reports 99,640 cycles.
- ReduceScatter reports 50,740 cycles.
- The AllGather baseline reports 323,560 cycles.

These numbers are specific to this ASTRA-Sim version, configuration, and microbenchmark model. They do **not** establish that one collective is universally faster than another. Although the configured per-rank payload is held at 1 MiB, the collectives have different data-distribution and communication semantics, and their bytes transferred over the network are not necessarily equal.

In particular, the All-to-All generator represents a uniform collective payload. It does not by itself model router-driven, skewed MoE expert traffic. A realistic MoE model must specify expert placement, token routing, send/receive sizes, and traffic imbalance.

Likewise, these single collective nodes do not represent full Transformer or block-diffusion training. Those models must compose collectives, point-to-point communication where needed, compute durations, and dependency edges into a workload execution trace.

## Reproducibility

ASTRA-Sim source revision: `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`

The standard generators used were:

- `examples/workload/microbenchmarks/generator_scripts/all_gather.py`
- `examples/workload/microbenchmarks/generator_scripts/all_reduce.py`
- `examples/workload/microbenchmarks/generator_scripts/reduce_scatter.py`
- `examples/workload/microbenchmarks/generator_scripts/all_to_all.py`

Each generator was invoked for 16 NPUs and a 1 MB collective size. The analytical congestion-aware executable was run with `Ring_16npus.yml`, `Ring_4chunks.json`, and `no_memory_expansion.json`.

The earlier AllGather result is retained as a previously measured baseline. Raw terminal screenshots are retained in the experiment record outside this repository unless separately committed.

## Interpretation limits

- Values are simulator cycles, not microseconds or measured GPU execution time.
- The analytical backend models the communication/system abstraction; it is not a physical GPU/NCCL benchmark.
- The standard All-to-All microbenchmark should not be interpreted as a complete MoE dispatch/combine trace.
- Reported collective completion values should be compared only with the configuration and semantic differences stated above.
