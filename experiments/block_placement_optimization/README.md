# Block-to-GPU placement analysis

## Goal

Compare practical block-to-rank placements before generating new ASTRA-Sim traces. The aim is to reduce rank workload imbalance while tracking the K/V memory cost of each assignment.

This experiment uses the equal-block attention-pair equations in Appendix B of [Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242):

- Target-block work: `W_target(b) = b * M^2`
- Clean causal work: `W_clean(b) = (b-1) * M^2 + M*(M+1)/2`

The paper's dual-end rule pairs block `b` with `B+1-b`. Each pair has the same combined target and clean attention work for equal-sized blocks.

## Candidate placements

The planner compares six assignments:
1. **Contiguous:** adjacent blocks are assigned to each rank.
2. **Round-robin:** blocks are assigned cyclically across ranks.
3. **Dual-end grouped:** complementary early/late pairs are grouped in rank order (the current project baseline).
4. **Dual-end interleaved:** the same complementary pairs are spread across ranks in a different order. Pair work stays balanced, but BP prefix-memory distribution can change.
5. **CSBP greedy LPT:** assigns the largest estimated per-block attention work to the rank with the smallest current CSBP work.
6. **BP greedy minimax:** assigns later/heavier blocks first, selecting the rank that minimizes projected maximum BP attention work, then peak K/V storage, then total replicated work.

The two greedy policies are workload-model heuristics. They are not claimed to be globally optimal.

## What is measured by the planner

For each placement, the script reports:
- block IDs assigned to each rank;
- estimated attention-pair work and compute microseconds per rank for BP and CSBP;
- maximum-rank compute estimate (makespan proxy);
- compute imbalance ratio (maximum divided by minimum nonzero rank estimate);
- K/V storage proxy per rank and maximum/total K/V storage.

BP's clean-prefix query work and K/V storage are replicated through the highest target block assigned to each rank. CSBP stores one clean-context shard plus its assigned complete corrupted blocks. For this model, clean query/context work follows the same block ownership as the target blocks.

## Initial test configuration

- 4 ranks;
- 16 equal blocks;
- 16,384 sequence tokens;
- 1,024 tokens per block;
- K/V projection width 1,024;
- BF16 payload size (2 bytes);
- same synthetic compute scale as the earlier experiments.

Compute estimates are not measured GPU timings. K/V values are proxies, not total HBM usage.

## Run the placement analysis

From the project root on macOS:

```bash
git pull --ff-only origin main

python3 -m py_compile workloads/block_diffusion/generators/analyze_block_placement.py

python3 workloads/block_diffusion/generators/analyze_block_placement.py \
  --config workloads/block_diffusion/configs/placement_study_4rank_16block.json \
  --output-dir workloads/block_diffusion/generated/placement_study_4rank
```

The script writes `placement_analysis.json` and prints a compact comparison table. It does not generate Chakra traces or execute ASTRA-Sim yet.

## Next step

Use the plan output to select:
- the current dual-end grouped assignment as the paper baseline;
- the best BP candidate under the stated compute/memory objective;
- the best CSBP candidate under the stated balance objective.

Then generate matched Chakra traces for those selected assignments and verify the estimated placement effect in ASTRA-Sim. Hold sequence length, block count, rank count, topology, collective algorithm and communication payload model fixed during that simulation.


The planner's estimated compute microseconds include both forward and backward attention, using the configured `backward_attention_multiplier`. They remain synthetic estimates based on attention-pair counts and are used only to compare placement candidates consistently.
