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


## First 4-rank placement-analysis output

Configuration: 16K sequence, 16 equal blocks (1,024 tokens each), 4 ranks. The table below transcribes the placement analyzer output. These are synthetic attention-work and K/V-storage estimates, not ASTRA-Sim simulation results.

| Placement | BP max compute estimate | BP max K/V proxy | CSBP max compute estimate | CSBP compute imbalance |
|---|---:|---:|---:|---:|
| Contiguous | 5,364 us | 76 MiB | 3,587 us | 6.326 |
| Round-robin | 4,798 us | 76 MiB | 2,454 us | 1.444 |
| Dual-end grouped | 4,609 us | 76 MiB | 2,077 us | 1.000 |
| Dual-end interleaved | 4,609 us | 76 MiB | 2,077 us | 1.000 |
| CSBP greedy LPT | 4,609 us | 76 MiB | 2,077 us | 1.000 |
| BP greedy minimax | 4,043 us | 68 MiB | 2,832 us | 2.858 |

### Candidate selection

- **BP:** `bp_greedy_minimax` is selected by the current model objective. Its predicted maximum compute falls from 4,609 us for dual-end grouped to 4,043 us (12.28% lower), and its maximum K/V storage proxy falls from 76 MiB to 68 MiB (10.53% lower). Its rank compute imbalance is still 2.858, so this candidate improves the maximum but does not fully balance the ranks.
- **CSBP:** `dual_end_grouped` is selected as the paper-aligned baseline. It has a 2,077 us maximum compute estimate and 1.000 imbalance, meaning the model predicts equal compute across ranks. The interleaved and LPT variants tie on these aggregate CSBP metrics in this configuration.

### Next validation

Inspect and preserve the exact per-rank block assignments from `placement_analysis.json`. Then generate Chakra traces for:
1. BP with the current dual-end grouped baseline;
2. BP with `bp_greedy_minimax`;
3. CSBP with dual-end grouped placement.

Use the same 16K/16-block configuration, physical Ring network, collective implementations, and compute scaling. Compare makespan and per-rank finish time in ASTRA-Sim. Treat the analyzer's estimates as candidate-selection guidance only; ASTRA-Sim traces are needed to test the result.


## ASTRA-Sim trace validation for selected placements

The placement analyzer output identified these assignments for the 4-rank, 16-block case:

**BP dual-end grouped reference**
- Rank 0: blocks 1, 2, 15, 16
- Rank 1: blocks 3, 4, 13, 14
- Rank 2: blocks 5, 6, 11, 12
- Rank 3: blocks 7, 8, 9, 10

**BP greedy minimax candidate**
- Rank 0: block 16
- Rank 1: blocks 1, 14, 15
- Rank 2: blocks 10, 11, 12, 13
- Rank 3: blocks 2 through 9

**CSBP dual-end grouped reference**
- Rank 0: blocks 1, 2, 15, 16
- Rank 1: blocks 3, 4, 13, 14
- Rank 2: blocks 5, 6, 11, 12
- Rank 3: blocks 7, 8, 9, 10

The selected BP greedy minimax estimate is 4,043 us maximum rank compute, compared with 4,609 us for the dual-end BP reference. Its maximum K/V proxy is 68 MiB instead of 76 MiB. The CSBP dual-end reference has 2,077 us compute per rank and 32 MiB K/V per rank.

These estimates are not simulation results. The next validation is to generate and run three Chakra workload variants using the exact assignments from `placement_analysis.json`.

### Generate selected-placement traces

On the Mac, update the project and copy the generator, config and placement-analysis JSON into the existing container:

```bash
cd ~/projects/Topology-Aware-Block-Diffusion-Training
git pull --ff-only origin main

docker exec astra-sim-latest mkdir -p /tmp/block-diffusion-placement

docker cp workloads/block_diffusion/generators/generate_placement_traces.py \
  astra-sim-latest:/tmp/block-diffusion-placement/

docker cp workloads/block_diffusion/configs/placement_study_4rank_16block.json \
  astra-sim-latest:/tmp/block-diffusion-placement/

docker cp workloads/block_diffusion/generated/placement_study_4rank/placement_analysis.json \
  astra-sim-latest:/tmp/block-diffusion-placement/
```

Inside Docker:

```bash
docker exec -it astra-sim-latest bash
cd /app/astra-sim
export PYTHONPATH=/app/astra-sim

python3 -m py_compile /tmp/block-diffusion-placement/generate_placement_traces.py

python3 /tmp/block-diffusion-placement/generate_placement_traces.py \
  --config /tmp/block-diffusion-placement/placement_study_4rank_16block.json \
  --analysis /tmp/block-diffusion-placement/placement_analysis.json \
  --output-dir /tmp/block-diffusion-placement/generated
```

Expected: 12 rank traces, four for each of the three variants. The manifest prints the block assignment, compute estimate and K/V proxy for each rank.

### Run the ASTRA-Sim comparison

Use the same four-rank Ring network, Ring collective configuration and remote-memory configuration for every variant. Run these workload prefixes separately:

- `/tmp/block-diffusion-placement/generated/traces/bp_dual_end_grouped/bp_dual_end_grouped`
- `/tmp/block-diffusion-placement/generated/traces/bp_greedy_minimax/bp_greedy_minimax`
- `/tmp/block-diffusion-placement/generated/traces/csbp_dual_end_grouped/csbp_dual_end_grouped`

Compare maximum rank completion time (makespan), per-rank completion time, communication time and exposed communication. The two BP variants contain compute nodes only. The CSBP variant contains clean K/V AllGather and ReduceScatter nodes as well as compute nodes.

Do not claim improvement based only on the placement analyzer. The claim must be supported by the ASTRA-Sim trace results. The experiment remains a single-attention-layer analytical model with synthetic compute durations, not a real GPU benchmark or complete training iteration.
