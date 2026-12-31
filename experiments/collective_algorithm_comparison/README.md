# Collective algorithm comparison for block-diffusion attention

## Objective

The prior physical-network sensitivity experiment showed that the physical Ring and FullyConnected topologies had equal results when the workload used Ring collectives. This follow-up keeps the physical Ring network fixed and varies the native collective algorithm used for the CSBP AllGather and ReduceScatter.

This isolates the collective implementation as the changed variable.

## Fixed workload and network

- Workload: 16K CSBP overlap trace prefix.
- Four simulated ranks.
- Physical network: `Ring_4npus.yml`.
- 50 GB/s link bandwidth and 500 ns link latency.
- Same remote-memory configuration.
- Same Chakra trace files and collective payloads.
- Same compute durations and dependencies.

## Configurations

The four system-configuration files in this directory compare:

| Variant | AllGather | ReduceScatter |
|---|---|---|
| `ring_allgather_ring_reducescatter.json` | Ring | Ring |
| `halving_doubling_both.json` | Halving-Doubling | Halving-Doubling |
| `halving_doubling_allgather.json` | Halving-Doubling | Ring |
| `halving_doubling_reducescatter.json` | Ring | Halving-Doubling |

ASTRA-Sim's pinned collective implementation lookup explicitly recognises `ring` and `halvingDoubling` for native collectives. The Halving-Doubling implementation uses log2 stages; four ranks satisfy its power-of-two assumption for this experiment.

## Run

Use the same CSBP overlap workload prefix for all four runs:

`/tmp/block-diffusion-16k/generated/traces/context_sharded_block_parallelism/overlap/context_sharded_block_parallelism_overlap`

Use the congestion-aware executable and physical Ring network for every run. Change only the system configuration file. Store logs separately for each variant.

## Metrics

Record:
- maximum rank completion time (makespan);
- communication time;
- exposed communication time;
- per-rank completion time.

The Ring/Ring variant should reproduce the existing Ring baseline (3,882,676 cycles). If it does not, first investigate whether the workload, system configuration, or executable differs.

## Interpretation

Compare the two mixed variants to identify whether AllGather or ReduceScatter benefits more from Halving-Doubling under the same physical Ring network. Compare Halving-Doubling for both collectives against Ring for both.

This experiment evaluates native collective choice on the analytical model. It is not a physical hardware benchmark and not a complete training iteration.
