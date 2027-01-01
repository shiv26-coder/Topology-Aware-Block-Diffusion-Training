# Communication-aware block-to-GPU placement

## Goal

Extend the earlier compute-only placement heuristic by considering the clean-context K/V data dependencies between target blocks and clean blocks. The placement unit remains a complementary early/late pair so the paper's compute-balancing property is preserved.

The attention work model follows the equal-block formulas used in the project's earlier placement experiments:
- Target attention work: `W_target(b) = b * M^2`
- Clean causal attention work: `W_clean(b) = (b-1) * M^2 + M*(M+1)/2`

Pair each early block `b` with late block `B+1-b`. Each pair has equal combined target-plus-clean attention work for this model. With two pairs per rank, every rank receives equal compute work.

## Communication model

For every target block `b), its attention uses clean K/V from earlier blocks `c < b`.

The planner assumes:
1. Each clean block has one owner: the rank assigned that block's complementary pair.
2. A destination rank transfers each distinct clean K/V block it needs from its owner once, then caches it for all later target blocks on that rank.
3. During backward, the destination aggregates the clean K/V gradients and sends one reverse transfer per source/destination pair.
4. Messages use the shortest path on a bidirectional Ring. Equal-length route ties use clockwise.

The K/V payload for one clean block is `2 * tokens_per_block * kv_projection_width * bytes_per_element`, accounting for K and V.

For each candidate placement the script estimates:
- per-rank attention compute;
- per-rank communication service time from bytes, bandwidth, latency and hop count;
- maximum directional Ring-link traffic;
- total traffic and byte-hops;
- K/V storage proxy per rank.

This is a block-level demand-graph approximation. It is more explicit than the earlier single AllGather abstraction, but caching and reverse-gradient aggregation are modeling assumptions that must be checked against the intended implementation.

## Placement search

The search enumerates every balanced allocation of complementary block pairs to rank IDs. For 16 blocks and four ranks, there are eight pairs and each rank receives two pairs. The search evaluates 2,520 labelled assignments.

The objective is lexicographic:
1. minimize the maximum rank's estimated compute plus communication service time;
2. minimize peak directional Ring-link bytes;
3. minimize total byte-hops;
4. use a deterministic tie-break.

The current grouped dual-end and interleaved dual-end assignments are retained as baselines.

## Configuration

`workloads/block_diffusion/configs/communication_aware_placement_4rank_16block.json`

- 4 ranks
- 16 blocks
- 16,384 sequence tokens (1,024 tokens per block)
- K/V width 1,024
- BF16 element size (2 bytes)
- bidirectional Ring with 50 GB/s and 500 ns
- same synthetic compute scale and backward multiplier used in earlier placement studies

## Run

From the project root on macOS:

```bash
git pull --ff-only origin main

python3 -m py_compile workloads/block_diffusion/generators/optimize_communication_aware_placement.py

python3 workloads/block_diffusion/generators/optimize_communication_aware_placement.py \
  --config workloads/block_diffusion/configs/communication_aware_placement_4rank_16block.json \
  --output-dir workloads/block_diffusion/generated/communication_aware_placement_4rank
```

The script writes `communication_aware_placement.json` and prints baseline and selected-placement summaries. This is an analytical planning step only; it does not generate Chakra traces or run ASTRA-Sim.

## ASTRA-Sim validation

The next stage is to generate matched point-to-point Chakra SEND/RECV nodes from the selected demand graph, using the same rank assignments, clean K/V message sizes and reverse gradient aggregation. The baseline dual-end grouped assignment and the communication-aware assignment must be run with the same four-rank Ring network, compute durations and dependencies.

Use the slowest rank finish time as makespan, and record per-rank completion, communication time and exposed communication. Do not claim optimization until ASTRA-Sim validates the candidate.

## Limitations

- All compute times are synthetic estimates, not measured GPU kernel durations.
- The communication cost estimator uses a simplified shortest-path Ring model. ASTRA-Sim is the validation authority for its own routing and contention model.
- The clean K/V caching and reverse-gradient aggregation assumptions are explicit simplifications.
- K/V storage excludes queries, hidden states, residuals, workspaces, optimizer state and allocator overhead.
- This models one attention-layer forward/backward dependency graph, not a complete training iteration.
- Results must not be described as physical GPU speedups or end-to-end training speedups.
