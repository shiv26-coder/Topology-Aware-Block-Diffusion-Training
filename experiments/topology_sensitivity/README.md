# Physical network topology sensitivity for block-diffusion CSBP

## Goal

Measure how the physical network topology changes communication performance for the same block-diffusion workload. This is the first topology sensitivity experiment supporting the topology-aware collective communication objective.

## Fixed workload

Use the existing 16K CSBP overlap workload prefix:

`/tmp/block-diffusion-16k/generated/traces/context_sharded_block_parallelism/overlap/context_sharded_block_parallelism_overlap`

Do not regenerate or modify the workload between runs.

Keep fixed:
- 4 simulated ranks;
- CSBP overlap schedule;
- AllGather and ReduceScatter collective nodes and payload sizes;
- logical collective algorithms from `Ring_4chunks.json`;
- 50 GB/s per link;
- 500 ns link latency;
- remote-memory configuration;
- congestion-aware analytical executable.

## Physical network configurations

Three one-dimensional physical topologies are compared:

| Physical network | Configuration |
|---|---|
| Ring | `network_configs/Ring_4npus.yml` |
| Switch | `network_configs/Switch_4npus.yml` |
| Fully connected | `network_configs/FullyConnected_4npus.yml` |

The same 4-rank workload and logical Ring collective implementation are used for all three. This isolates the physical-network topology as the changed variable.

The congestion-aware analytical backend in the pinned ASTRA-Sim/network-backend revision supports one-dimensional Ring, Switch and FullyConnected topologies. It explicitly rejects multi-dimensional network configurations. Therefore, this experiment does **not** use a 2D Ring configuration. Multi-dimensional topology experiments require the congestion-unaware backend and a separate baseline; they must not be mixed into this comparison.

## Run

Use the same congestion-aware executable, system configuration and memory configuration for all three runs. Only `--network-configuration` changes.

Record:
- maximum rank completion time (makespan);
- communication time;
- exposed communication time;
- per-rank completion time.

Keep the existing Ring result as the baseline reference. The Switch and FullyConnected runs are new measurements.

## Interpretation

A lower time on one topology demonstrates a benefit only for this workload, this collective algorithm, these link parameters and this analytical backend. It does not prove that the topology is universally superior.

This first experiment is physical network topology sensitivity. It does not yet optimize GPU placement or compare different collective algorithms. Those are separate experiments so each contribution can be evaluated independently.

## Source constraint

Pinned ASTRA-Sim commit: `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`.

Pinned analytical network backend commit: `e8c5119f8d5a690b955e25c37a74359f23ac64cc`.
