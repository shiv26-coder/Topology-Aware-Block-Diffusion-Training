# CSBP point-to-point clean-context exchange

## Purpose

The communication-aware placement search evaluated 2,520 balanced assignments of complementary block pairs. Under its current communication model, it selected the same dual-end grouped assignment as the baseline. The interleaved alternative was worse. This experiment therefore validates the model with explicit point-to-point transfers instead of claiming that a new placement was found.

## Optimizer result

For 4 ranks, 16 blocks and 16K sequence:
- Dual-end grouped: estimated makespan 6,111.532 us; total bidirectional traffic 288 MiB; byte-hops 384 MiB.
- Dual-end interleaved: estimated makespan 6,782.620 us; traffic 336 MiB; byte-hops 448 MiB.
- Communication-aware selected: same assignment and values as dual-end grouped.

The selected mapping is:
- Rank 0: blocks 1, 2, 15, 16
- Rank 1: blocks 3, 4, 13, 14
- Rank 2: blocks 5, 6, 11, 12
- Rank 3: blocks 7, 8, 9, 10

## Point-to-point traffic model

For every destination rank, the planner finds earlier clean blocks owned by another rank that are required by that destination's target blocks. Each distinct clean K/V block is transferred once per source/destination pair and cached at the destination.

Backward traffic reverses each source/destination flow. The destination rank aggregates gradients for the clean blocks and sends one reverse message to each owner.

Each clean block payload is:
`2 * tokens_per_block * kv_projection_width * bytes_per_element`
(bytes for K and V).

The trace generator creates matched Chakra SEND and RECV nodes with source, destination, size and tag attributes. The receiver-side clean-context attention waits for all incoming forward K/V messages. Backward gradient sends depend on clean-context backward computation. Finalization waits for local corrupted backward and incoming gradient receives.

This is an explicit point-to-point abstraction, not a claim that the paper's full implementation uses exactly this message protocol. The caching and gradient aggregation assumptions must be documented with results.

## Generate traces

Copy these files into the ASTRA-Sim container:
- `workloads/block_diffusion/generators/generate_csbp_p2p_traces.py`
- `workloads/block_diffusion/configs/communication_aware_placement_4rank_16block.json`
- `workloads/block_diffusion/generated/communication_aware_placement_4rank/communication_aware_placement.json`

Run inside `/app/astra-sim` with `PYTHONPATH=/app/astra-sim`:

```bash
python3 -m py_compile /tmp/block-diffusion-p2p/generate_csbp_p2p_traces.py

python3 /tmp/block-diffusion-p2p/generate_csbp_p2p_traces.py \
  --config /tmp/block-diffusion-p2p/communication_aware_placement_4rank_16block.json \
  --plan /tmp/block-diffusion-p2p/communication_aware_placement.json \
  --output-dir /tmp/block-diffusion-p2p/generated
```

Expected: two variants with four rank traces each (8 ET files total).

## ASTRA-Sim validation

Run both variants using the same 4-rank Ring network, Ring_4chunks system config and no-memory-expansion config. The traces contain explicit SEND/RECV nodes rather than global AllGather/ReduceScatter nodes.

Record:
- per-rank finish time and makespan;
- communication time and exposed communication;
- number of messages and bytes per direction;
- any trace parsing, tag matching or communication errors.

The point-to-point model and the previous collective model are not automatically equivalent. Compare them as two communication abstractions and clearly state the different message/caching assumptions.

## Limitations

- Compute durations are synthetic attention-pair estimates.
- K/V is assumed ready before forward sends.
- Each clean block is sent once per source/destination pair and cached.
- Reverse K/V gradients are aggregated once per source/destination pair.
- The model covers one attention-layer subgraph, not a complete training iteration.
- ASTRA-Sim analytical cycles are not measured GPU time.


## First optimizer output (January 1, 2027)

The Mac-side planner evaluated 2,520 balanced complementary-pair assignments for four ranks and 16 blocks.

| Placement | Estimated makespan | Maximum directional-link traffic | Total traffic, both directions | Byte-hops |
|---|---:|---:|---:|---:|
| Dual-end grouped | 6,111.532 us | 72 MiB | 288 MiB | 384 MiB |
| Dual-end interleaved | 6,782.620 us | 84 MiB | 336 MiB | 448 MiB |
| Communication-aware selected | 6,111.532 us | 72 MiB | 288 MiB | 384 MiB |

The search selected the same rank assignment as the dual-end grouped baseline:
- Rank 0: blocks 1, 2, 15, 16
- Rank 1: blocks 3, 4, 13, 14
- Rank 2: blocks 5, 6, 11, 12
- Rank 3: blocks 7, 8, 9, 10

Each rank's estimated compute is 2,077 us, communication service estimate is 4,034.532 us, and K/V storage proxy is 32 MiB.

The interleaved assignment is 10.98% higher in estimated makespan and 16.67% higher in total traffic and byte-hops. Thus, the search did not discover a placement that improves on dual-end grouped under the current pair-preserving Ring communication model. This is a valid negative result, not an optimization win.

The next validation step is to represent the same block-level K/V demand with explicit Chakra point-to-point SEND/RECV nodes and run it through ASTRA-Sim. This tests whether the block-level communication model behaves consistently with ASTRA-Sim's packet and routing model.

The communication-aware planner and its exact selected mapping should be retained as an experiment artifact. Do not describe the result as a new superior placement.


## ASTRA-Sim point-to-point validation results

Two four-rank CSBP point-to-point variants were executed using the same 16K/16-block configuration and 4-rank Ring network.

### Per-rank completion

| Placement | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Makespan |
|---|---:|---:|---:|---:|---:|
| Dual-end grouped | 3,842,000 | 4,623,250 | 4,310,750 | 4,624,250 | 4,624,250 |
| Dual-end interleaved | 4,076,375 | 4,466,500 | 4,779,000 | 4,780,000 | 4,780,000 |

### Communication time

| Placement | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
|---|---:|---:|---:|---:|
| Dual-end grouped | 3,841,000 | 4,623,250 | 4,310,750 | 4,623,250 |
| Dual-end interleaved | 4,075,375 | 4,466,500 | 4,779,000 | 4,779,000 |

### Result

Dual-end grouped finishes 155,750 cycles earlier than dual-end interleaved, a 3.26% lower makespan relative to the interleaved result. The observed ranking is consistent with the communication-aware planner, which also ranked grouped ahead of interleaved. The ASTRA-Sim difference is smaller than the planner's estimated difference, so report the simulated 3.26% result—not the planner's predicted percentage—as the measured result of this analytical experiment.

The point-to-point traces show large communication times relative to makespan, indicating that communication is a major cost in this simplified model. The makespan is determined by rank 3 for grouped placement and rank 3 for interleaved placement.

### Interpretation limits

- These are analytical ASTRA-Sim cycles, not physical GPU timings.
- Compute durations are synthetic attention-pair estimates.
- The trace assumes each destination receives each distinct required clean K/V block once and caches it; reverse clean K/V gradients are aggregated once per source/destination pair.
- The point-to-point experiment is a distinct communication abstraction from the earlier AllGather/ReduceScatter runs. Their raw times should not be directly compared as if they modelled identical protocols.
- This demonstrates that, under the current point-to-point communication model, grouped dual-end placement is preferable to the interleaved alternative. It does not show that the communication-aware search found an assignment better than the existing grouped baseline.


## Next: controlled communication-scheduling comparison

The point-to-point generator now supports two dependency schedules via `--schedule-mode`:

- **overlap:** corrupted attention forward runs independently while clean K/V SEND/RECV operations proceed. In backward, aggregated clean-gradient sends can start after clean-context backward while corrupted backward continues.
- **serialized:** forward attention waits for all required incoming clean K/V receives. Backward gradient sends wait for both clean-context and corrupted backward compute to finish.

This changes only graph dependencies. The placements, message sizes, source/destination pairs, tags, compute durations, network and system configuration remain fixed.

### Generate both schedule modes

Pull the latest generator on the Mac and copy it into the container:

```bash
cd ~/projects/Topology-Aware-Block-Diffusion-Training
git pull --ff-only origin main

docker cp workloads/block_diffusion/generators/generate_csbp_p2p_traces.py \
  astra-sim-latest:/tmp/block-diffusion-p2p/
```

Inside the container:

```bash
docker exec -it astra-sim-latest bash
cd /app/astra-sim
export PYTHONPATH=/app/astra-sim

python3 -m py_compile /tmp/block-diffusion-p2p/generate_csbp_p2p_traces.py

python3 /tmp/block-diffusion-p2p/generate_csbp_p2p_traces.py \
  --config /tmp/block-diffusion-p2p/communication_aware_placement_4rank_16block.json \
  --plan /tmp/block-diffusion-p2p/communication_aware_placement.json \
  --output-dir /tmp/block-diffusion-p2p/scheduling \
  --schedule-mode both
```

Expected: 16 rank traces (2 placements x 2 schedule modes x 4 ranks).

### Run schedule variants

Use the same ASTRA-Sim executable, `Ring_4chunks.json`, `Ring_4npus.yml`, and `no_memory_expansion.json` for every variant. Workload prefixes appear in `scheduling/p2p_trace_manifest.json`:
- `dual_end_grouped_p2p_overlap`
- `dual_end_grouped_p2p_serialized`
- `dual_end_interleaved_p2p_overlap`
- `dual_end_interleaved_p2p_serialized`

Record maximum rank completion time, per-rank completion, communication time and exposed communication. For each placement compare overlap against serialized. This isolates the scheduling effect under the explicit point-to-point model.


## Point-to-point scheduling comparison (January 1, 2027)

The same two block placements and point-to-point K/V/gradient message flows were run with two dependency schedules: overlap and serialized. The network, collective/system configuration, message sizes, source/destination pairs and compute-duration assumptions were held fixed.

### Per-rank completion time

| Placement / schedule | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Makespan |
|---|---:|---:|---:|---:|---:|
| Grouped / overlap | 3,842,000 | 4,623,250 | 4,310,750 | 4,624,250 | 4,624,250 |
| Grouped / serialized | 3,968,000 | 4,749,250 | 4,436,750 | 4,750,250 | 4,750,250 |
| Interleaved / overlap | 4,076,375 | 4,466,500 | 4,779,000 | 4,780,000 | 4,780,000 |
| Interleaved / serialized | 4,202,375 | 4,592,500 | 4,905,000 | 4,906,000 | 4,906,000 |

### Scheduling benefit

| Placement | Serialized makespan | Overlap makespan | Cycles saved | Reduction |
|---|---:|---:|---:|---:|
| Dual-end grouped | 4,750,250 | 4,624,250 | 126,000 | 2.65% |
| Dual-end interleaved | 4,906,000 | 4,780,000 | 126,000 | 2.57% |

Overlap reduces makespan for both placements in this point-to-point trace model. The best of the four configurations is dual-end grouped with overlap at 4,624,250 cycles.

### Combined placement and scheduling comparison

- Grouped placement is 155,750 cycles (3.26%) faster than interleaved under overlap.
- Grouped placement is 155,750 cycles (3.17%) faster than interleaved under serialized scheduling.
- The overlap schedule saves 126,000 cycles for either placement in these traces.

This shows that placement and scheduling both affect the analytical makespan in this configured subgraph. The percentage improvements apply only to these ASTRA-Sim point-to-point traces, not to a complete training iteration or real GPU training.

### Communication-time note

The ASTRA-Sim `Comm time` statistic is reported per rank and can differ by rank because the point-to-point message schedule differs by rank. The makespan is the maximum rank `Wall time`, not the sum or average of rank times.

### Limitations

- Synthetic attention compute durations; not measured GPU kernel times.
- Clean K/V is assumed ready before forward transfers.
- The destination caches each distinct clean K/V block received from a remote owner.
- Reverse clean K/V gradients are aggregated once per source/destination pair.
- The overlap/serialized difference is created by the trace dependency graph; it is not a measurement of actual CUDA stream overlap.
- These are single-attention-subgraph analytical cycles, not full end-to-end training iteration measurements.
