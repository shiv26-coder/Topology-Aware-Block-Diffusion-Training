# Collective algorithm scaling: matched 4-rank and 8-rank runs

## Objective

Test whether the best native collective choice changes when the same block-diffusion communication workload is run with more ranks.

## Fair comparison

The earlier 16K, 4-rank experiment used 8 blocks (2,048 tokens per block). That is not a fair direct comparison to an 8-rank run with 16 blocks.

For this experiment, use two matched configurations:
- 4 ranks, 16 blocks, sequence length 16,384;
- 8 ranks, 16 blocks, sequence length 16,384.

Both have 1,024 tokens per block. The sequence length, block count, block size, K/V projection width, element size, compute scaling and backward multiplier are identical. The rank count and corresponding network size are the only intended changes.

## Files

- `workloads/block_diffusion/configs/collective_scaling_4rank_16block.json`
- `workloads/block_diffusion/configs/collective_scaling_8rank_16block.json`
- `topology/network_configs/Ring_8npus.yml`

Use the existing four collective system configurations:
- `ring_allgather_ring_reducescatter.json`
- `halving_doubling_allgather.json`
- `halving_doubling_reducescatter.json`
- `halving_doubling_both.json`

Use the existing generator `generate_three_strategy_attention.py`. It generates CP, BP and CSBP traces; for this algorithm study, run only the CSBP overlap prefix from each generated trace set.

## Network and system settings

- 4-rank case: `Ring_4npus.yml`.
- 8-rank case: `Ring_8npus.yml`.
- Both networks: 50 GB/s and 500 ns per link.
- System settings: the same four native collective configurations.
- Use the existing congestion-aware analytical executable.
- Use `no_memory_expansion.json`.

The pinned congestion-aware backend supports one-dimensional Ring networks. Eight ranks are supported by the Ring topology, and eight is also a power of two for the native Halving-Doubling collective implementation.

## First validate both plans

Run the generator in `--plan-only` mode for both rank configurations. Check that:
- both report 16 blocks;
- both report 1,024 tokens per block;
- the 4-rank assignment is balanced with four blocks per rank;
- the 8-rank assignment is balanced with two blocks per rank;
- clean K/V total is 64 MiB in both;
- CSBP AllGather contribution per rank is 16 MiB at 4 ranks and 8 MiB at 8 ranks;
- CSBP ReduceScatter input buffer remains 64 MiB per rank.

## Generate traces and run

Generate one trace set for each rank configuration. For each set, run the four collective configurations against the CSBP overlap workload prefix:
- Ring AllGather + Ring ReduceScatter;
- Halving-Doubling AllGather + Ring ReduceScatter;
- Ring AllGather + Halving-Doubling ReduceScatter;
- Halving-Doubling AllGather + Halving-Doubling ReduceScatter.

Change only the collective system config within each rank-count case. Between 4 and 8 ranks, change the network file and use the matching trace set. Preserve all eight result logs separately.

## Metrics

For every run, record:
- maximum rank completion time (makespan);
- communication time;
- exposed communication time;
- per-rank completion time.

Use the existing Ring/Ring results as reference only. The new 4-rank/16-block case is the matched control for the 8-rank/16-block case; do not compare the new 8-rank results directly against the earlier 4-rank/8-block result.

## Interpretation

This experiment tests rank-count scaling for two message sizes per rank under the same global sequence and block decomposition. It will show whether Ring or Halving-Doubling changes relative performance when rank count increases from four to eight.

All compute durations remain synthetic assumptions. Results are analytical ASTRA-Sim cycles for a single attention-layer subgraph, not physical GPU timings or full training-iteration performance.
