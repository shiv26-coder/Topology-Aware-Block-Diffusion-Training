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


## First topology sensitivity results

Workload: 16K CSBP overlap, four ranks. Logical collective implementation: Ring for AllGather and ReduceScatter. Link bandwidth and latency were held at 50 GB/s and 500 ns respectively. Only the physical one-dimensional network topology changed.

| Physical topology | Makespan | Communication time | Exposed communication |
|---|---:|---:|---:|
| Ring | 3,882,676 cycles | 1,981,676 cycles | 1,729,676 cycles |
| FullyConnected | 3,882,676 cycles | 1,981,676 cycles | 1,729,676 cycles |
| Switch | 5,769,676 cycles | 3,868,676 cycles | 3,616,676 cycles |

All four ranks reported the same completion time for each topology.

### Interpretation

- Ring and FullyConnected give identical results for this workload and collective configuration. The native collective algorithm is still Ring, so it communicates between adjacent logical ranks. In the fully connected physical topology, each such pair has a direct link; the Ring physical topology also provides a direct neighbour link. With equal link bandwidth and latency, no difference is expected for this pattern.
- Switch is slower in this model. The Switch topology routes each GPU-to-GPU transfer through a central switch, adding a second link traversal. Communication time increases by 1,887,000 cycles (95.22%) relative to the Ring result, and total makespan increases by 1,887,000 cycles (48.60%).
- This result demonstrates that physical topology affects collective performance, but it also shows that a richer physical topology does not automatically improve a workload if the selected collective algorithm does not exploit its extra paths.

### Limitation and next experiment

This test used Ring collectives on all three physical topologies. The next controlled experiment should hold the physical Ring network and workload fixed while comparing native Ring and Halving-Doubling AllGather/ReduceScatter implementations. This separates collective algorithm choice from physical topology choice.

The result is specific to ASTRA-Sim's analytical topology model, the selected algorithm, and equal per-link parameters. It is not a measured hardware result.
