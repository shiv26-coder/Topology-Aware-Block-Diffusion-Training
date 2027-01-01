# Final experimental evaluation — Block-diffusion communication

**Project:** Topology-Aware Communication Optimization for Distributed Block Diffusion Language Model Training  
**Evaluation snapshot:** 1 January 2027  
**Simulator:** ASTRA-Sim analytical congestion-aware backend  
**ASTRA-Sim revision:** `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`

## 1. Scope and what this evaluation establishes

The primary target is communication in block-parallel diffusion language-model training, especially the dependency between target blocks and shared clean context. The experiments model Context Parallelism (CP), Block Parallelism (BP), and Context-Sharded Block Parallelism (CSBP), then examine collective choice, network topology, block-to-rank placement, point-to-point K/V exchange, and communication/computation overlap.

Dense Transformer and Mixture-of-Experts (MoE) are comparison context in the problem statement. The repository contains basic collective microbenchmarks (including AllReduce, All-to-All and ReduceScatter), but this evaluation does **not** yet claim a full Transformer-training trace or a complete MoE expert-routing training trace. For MoE, All-to-All is the natural abstraction for token dispatch/combine under expert parallelism; the exact traffic depends on routing and top-k assumptions.

## 2. Baseline characterization: CP, BP and CSBP

These runs compare one modeled attention-layer forward/backward subgraph with four ranks and eight blocks. Compute durations are synthetic estimates derived from attention-pair counts.

### 8K sequence

| Strategy | Schedule | Makespan |
|---|---|---:|
| CP | Serialized | 2,529,676 cycles |
| CP | Overlap | 2,466,676 cycles |
| BP | Baseline | 1,067,000 cycles |
| CSBP | Serialized | 1,544,968 cycles |
| CSBP | Overlap | 1,481,968 cycles |

### 16K sequence

| Strategy | Schedule | Makespan |
|---|---|---:|
| CP | Serialized | 6,104,032 cycles |
| CP | Overlap | 5,850,232 cycles |
| BP | Baseline | 4,229,000 cycles |
| CSBP | Serialized | 4,134,676 cycles |
| CSBP | Overlap | 3,882,676 cycles |

### Interpretation

- CP communicates the combined context representation in the modeled trace.
- BP keeps target-block corrupted K/V local and avoids the attention K/V collective in this abstraction, but duplicates clean-prefix work and storage and can have substantial rank imbalance.
- CSBP shards clean context and models clean K/V AllGather and clean K/V-gradient ReduceScatter.
- At 16K, CSBP overlap is 33.63% lower in makespan than CP overlap in this configured model. At 8K, BP has the lowest makespan of these three synthetic configurations; at 16K, CSBP overlap is lower than BP baseline. These results show a workload-size-dependent trade-off, not a universal winner.

## 3. Collective algorithm selection

All comparisons below use CSBP-overlap attention traces on a physical Ring. Makespan is the maximum rank completion time.

### 8K, four ranks

| AllGather | ReduceScatter | Makespan |
|---|---|---:|
| Ring | Ring | 1,481,968 cycles |
| Halving-Doubling | Ring | 1,638,180 cycles |
| Ring | Halving-Doubling | 1,606,740 cycles |
| Halving-Doubling | Halving-Doubling | 1,762,952 cycles |

### 16K, four ranks

| AllGather | ReduceScatter | Makespan |
|---|---|---:|
| Ring | Ring | 3,882,676 cycles |
| Halving-Doubling | Ring | 4,195,136 cycles |
| Ring | Halving-Doubling | 4,132,232 cycles |
| Halving-Doubling | Halving-Doubling | 4,444,692 cycles |

### Matched 16K / 16-block rank scaling

The matched rank-scaling experiment uses 16 blocks at both four and eight ranks (1,024 tokens per block).

| AllGather | ReduceScatter | 4-rank makespan | 8-rank makespan |
|---|---|---:|---:|
| Ring | Ring | 3,945,676 | 3,315,152 |
| Halving-Doubling | Ring | 4,258,136 | 4,096,248 |
| Ring | Halving-Doubling | 4,195,232 | 4,033,380 |
| Halving-Doubling | Halving-Doubling | 4,507,692 | 4,814,476 |

### Interpretation

Ring/Ring is the fastest of the tested choices at both message sizes and both rank counts. At eight ranks, the penalty for replacing Ring with Halving-Doubling is larger in this model. This finding applies to the tested ring networks, payloads and native ASTRA-Sim implementations only.

## 4. Physical network topology

The 16K CSBP-overlap workload was run with Ring collectives on three physical topologies, holding four ranks, 50 GB/s and 500 ns fixed.

| Physical topology | Makespan | Communication time | Exposed communication |
|---|---:|---:|---:|
| Ring | 3,882,676 cycles | 1,981,676 cycles | 1,729,676 cycles |
| Fully Connected | 3,882,676 cycles | 1,981,676 cycles | 1,729,676 cycles |
| Switch | 5,769,676 cycles | 3,868,676 cycles | 3,616,676 cycles |

Ring and Fully Connected are equal for this Ring-neighbour communication pattern. Switch is slower under this analytical topology configuration. A more connected topology does not automatically help unless the collective communication pattern exploits its extra paths.

The congestion-aware analytical backend used here supports one-dimensional topologies; the two-dimensional Ring examples must not be passed to this executable.

## 5. Block-to-GPU placement

### Compute-only placement heuristic

For 16K, 16 blocks and four ranks, the Python analyzer compared contiguous, round-robin, dual-end grouped/interleaved, CSBP greedy LPT and BP greedy minimax assignments.

The analyzer estimated BP greedy minimax's maximum compute at 4,043 us versus 4,609 us for dual-end grouped (12.28% lower), with a maximum K/V storage proxy of 68 MiB versus 76 MiB. These estimates are synthetic and are not ASTRA-Sim outputs.

The subsequent BP trace runs reported a greedy-minimax makespan of 4,058,000 cycles and a dual-end grouped makespan of 4,622,000 cycles, a 12.20% lower observed makespan for this compute-only trace model. The BP traces have zero communication because that simplified BP attention trace contains compute nodes only; this must not be interpreted as zero communication for an entire training system.

### Communication-aware pair-placement search

The communication-aware planner enumerated 2,520 balanced assignments of complementary early/late block pairs. It selected the same dual-end grouped assignment as the baseline.

| Placement | Estimated makespan | Total bidirectional traffic | Byte-hops |
|---|---:|---:|---:|
| Dual-end grouped | 6,111.532 us | 288 MiB | 384 MiB |
| Dual-end interleaved | 6,782.620 us | 336 MiB | 448 MiB |
| Selected communication-aware | 6,111.532 us | 288 MiB | 384 MiB |

This is a valid negative result: the search did not find a placement better than the paper-aligned dual-end grouped baseline under the current pair-level demand and Ring-route model.

## 6. Point-to-point clean K/V exchange and scheduling

A separate CSBP point-to-point abstraction was generated using Chakra SEND/RECV operations. It assumes each destination receives each distinct required clean K/V block once and caches it; backward gradients are aggregated once per source/destination pair. These assumptions differ from the earlier AllGather/ReduceScatter model, so the absolute cycle counts must not be compared across those two protocols as if they were identical workloads.

### Placement comparison under overlap

| Placement | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Makespan |
|---|---:|---:|---:|---:|---:|
| Dual-end grouped | 3,842,000 | 4,623,250 | 4,310,750 | 4,624,250 | 4,624,250 cycles |
| Dual-end interleaved | 4,076,375 | 4,466,500 | 4,779,000 | 4,780,000 | 4,780,000 cycles |

Grouped placement is 155,750 cycles (3.26%) lower than interleaved in this point-to-point model.

### Serialized versus overlap scheduling

| Placement | Serialized makespan | Overlap makespan | Cycles saved | Reduction |
|---|---:|---:|---:|---:|
| Dual-end grouped | 4,750,250 | 4,624,250 | 126,000 | 2.65% |
| Dual-end interleaved | 4,906,000 | 4,780,000 | 126,000 | 2.57% |

The best of these four point-to-point variants is dual-end grouped with overlap at 4,624,250 cycles.

This is a trace-dependency scheduling result in ASTRA-Sim's analytical backend. It is not evidence of actual CUDA stream overlap or end-to-end training speedup.

## 7. Main findings

1. CP, BP and CSBP have different communication, compute-replication and K/V-storage trade-offs.
2. Ring/Ring was the fastest tested native collective combination across the 8K/16K four-rank and matched four/eight-rank cases.
3. Physical topology affected the modeled communication: Switch was slower than Ring for the tested Ring collective; Fully Connected tied Ring.
4. BP greedy minimax reduced the observed maximum rank completion time in the compute-only placement model, but rank imbalance remained.
5. The communication-aware exhaustive pair-placement search selected the dual-end grouped baseline rather than finding a better mapping.
6. In the point-to-point model, dual-end grouped beat dual-end interleaved by 3.26%; overlapping independent compute and communication reduced makespan by about 2.6%.

## 8. Limitations and claims boundary

- The ASTRA-Sim congestion-aware analytical backend models network communication. Compute durations here are synthetic estimates from attention-pair counts, not calibrated GPU kernel timings.
- The traces represent a single attention-layer forward/backward subgraph, not a full end-to-end training iteration.
- K/V storage values are proxies and omit other activations, workspaces, optimizer state and allocator overhead.
- BP compute-only traces do not include every communication operation in an entire distributed training system.
- The point-to-point K/V cache and aggregated-gradient protocol is an explicit modelling assumption; it is not claimed to reproduce every detail of a full CSBP implementation.
- Full Dense Transformer and MoE training traces are not yet included. Basic collective microbenchmarks are not equivalent to end-to-end workload baselines.
- Results are analytical simulator cycles, not measured GPU time, network hardware performance, or production training speedups.

## 9. Remaining work before submission

1. Verify and preserve raw logs and manifests for each result.
2. Ensure the root README accurately reflects the implemented experiments.
3. Add any missing comparison workload material required by the supervisor (particularly a minimal MoE All-to-All dispatch/combine baseline, if explicitly required).
4. Generate final plots/tables from the recorded results.
5. Review every claim against the raw log and simulator configuration.
6. Complete the final report and reproducibility instructions.
