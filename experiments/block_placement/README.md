# CSBP block-to-GPU placement comparison

## Goal

Evaluate whether assigning early and late target blocks to the same GPU balances the attention work better than assigning consecutive blocks to each GPU.

This is the first controlled block-to-GPU placement experiment. It is related to the GPU placement objective, but it does not yet test asymmetric physical GPU/link locations.

## Placements

With 4 ranks and 8 blocks:

| Rank | Dual-end placement | Contiguous placement |
|---|---|---|
| 0 | 1, 8 | 1, 2 |
| 1 | 2, 7 | 3, 4 |
| 2 | 3, 6 | 5, 6 |
| 3 | 4, 5 | 7, 8 |

## Fixed conditions

- 16K sequence, 8 blocks, 4 ranks.
- CSBP overlap schedule.
- AllGather and ReduceScatter payloads unchanged.
- Physical Ring network at 50 GB/s and 500 ns.
- Ring implementation for AllGather and ReduceScatter.
- Same attention-pair-to-compute scaling and backward multiplier.

Only the block-to-rank mapping changes.

## Generate and validate

On macOS, from the project root:

```bash
git pull --ff-only origin main

python3 workloads/block_diffusion/generators/generate_csbp_placement.py \
  --config workloads/block_diffusion/configs/placement_16k.json \
  --output-dir workloads/block_diffusion/generated/placement_16k --plan-only
```

The plan-only output shows per-rank clean-context compute, local corrupted-block compute, K/V storage proxy and clean-compute imbalance.

Generate Chakra traces by copying the Python file and config into the existing Docker container and running the script from `/app/astra-sim` with `PYTHONPATH=/app/astra-sim`.

Expected: 8 traces total (4 ranks for dual-end and 4 ranks for contiguous).

## Run

Run each prefix separately with the same congestion-aware analytical executable, `Ring_4chunks.json`, `Ring_4npus.yml`, and `no_memory_expansion.json`.

- dual-end prefix: `.../traces/dual_end/csbp_dual_end`
- contiguous prefix: `.../traces/contiguous/csbp_contiguous`

Record the maximum rank completion time, per-rank completion, communication time and exposed communication.

## Interpretation

The collective payloads and physical topology are identical, so communication service time should remain the same. A change in makespan will primarily reflect the per-rank compute distribution and its interaction with collective dependencies.

The dual-end mapping is expected to balance early/late block work. The contiguous mapping is a deliberately simple comparison baseline. This test does not prove topology-aware physical rank placement; that requires a network model with meaningful non-uniform paths or a separately validated placement-cost model.

Compute durations are synthetic assumptions. K/V storage is a K/V-only proxy. Results represent one attention-layer subgraph, not full training iteration time.
