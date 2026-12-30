# Block-Diffusion Communication Model: First Simulation Specification

## 1. Purpose and research alignment

This experiment is the first workload model directly aligned with the internship problem:

> Topology-Aware Communication Optimization for Distributed Block Diffusion Language Model Training.

The primary question is how to reduce the attention communication exposed on the critical path of block-diffusion training by choosing suitable communication algorithms, rank/block placement, and schedules.

The model is based on *Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training* (arXiv:2609.19242, v1, 16 Sep 2026), especially Sections 3–4 and Appendices B–C.

This is a system-level simulation abstraction. It does not implement the neural network's mathematical attention kernels or claim physical GPU measurements.

## 2. Execution semantics to preserve

A sequence of length L is split into B equal blocks, each of M=L/B tokens. For target block b:

- its corrupted queries attend to the corrupted K/V from block b;
- they also attend to clean K/V from the clean prefix before b;
- they do not attend to corrupted K/V belonging to any other target block;
- the per-block losses are additive, so complete target-block computations can be assigned to different ranks without changing the objective, provided all block losses and shared-parameter gradients are accounted for.

The three strategies differ in where these tensors live and which tensors cross ranks.

### Conventional Context Parallelism (CP)

CP shards the combined clean-plus-corrupted sequence by token position. Its distributed attention communicates clean and corrupted K/V in the forward pass and their corresponding gradient contributions in the backward pass.

### Block Parallelism (BP)

BP assigns each complete corrupted target-block computation to one rank. Corrupted Q/K/V, activations and gradients stay local. BP alone replicates clean prefixes across ranks, so the model must account for the additional clean-prefix computation and memory rather than treating BP as communication-free at no cost.

### Context-Sharded Block Parallelism (CSBP)

CSBP combines complete corrupted-block ownership with sharding of the shared clean sequence:

- Forward attention: all-gather clean K/V shards; corrupted-block attention remains local.
- Backward attention: corrupted Q/K/V gradients remain local; clean K/V gradient contributions are reduced and scattered to clean-shard owners.
- Scheduling: launch the clean K/V all-gather asynchronously, perform local corrupted-block attention while it progresses, then wait for the gathered clean K/V before the clean-context attention and output merge.
- Block assignment: pair early and late blocks, b and B+1-b, on the same rank. Apply the matching zigzag strategy to clean-sequence shards.

The paper's implementation merges independent attention contributions using online-softmax/log-sum-exp statistics. The first ASTRA-Sim model represents the dependency and timing of these operations; it does not emulate the CUDA softmax kernel.

## 3. First controlled test configuration

Use a deliberately small, synthetic case to validate trace semantics before scaling up.

| Parameter | Initial value |
|---|---:|
| Ranks / simulated NPUs P | 4 |
| Target blocks B | 8 |
| Sequence length L | 8,192 tokens |
| Tokens per block M=L/B | 1,024 |
| Hidden dimension D | 1,024 |
| Element format | BF16 (2 bytes) |
| Attention layers represented initially | 1 |
| Network topology | Ring |
| Link bandwidth | 50 GB/s |
| Link latency | 500 ns |
| System collective algorithms | Ring initially |

These are test-harness values, not values claimed by the paper or intended to reproduce the paper's H100/H200 results.

### Dual-end placement

| Rank | Corrupted target blocks |
|---|---|
| 0 | 1, 8 |
| 1 | 2, 7 |
| 2 | 3, 6 |
| 3 | 4, 5 |

Clean-sequence shard ownership should use the corresponding early/late zigzag mapping. Record the exact token ranges in the generated experiment manifest.

## 4. Communication-volume model

Let e be bytes per element and D the hidden width. The bytes for K and V for N tokens are:

`KVBytes(N) = 2 (K and V) × N × D × e`

For the initial BF16 configuration:

- Full clean K/V: 32 MiB.
- Each CSBP rank's clean K/V shard: 8 MiB.
- Full clean-plus-corrupted K/V: 64 MiB.
- Each CP rank's combined K/V shard: 16 MiB.

For the first collective abstraction:

| Strategy | Forward attention exchange | Backward attention-gradient exchange |
|---|---|---|
| CP | AllGather combined clean + corrupted K/V shards | ReduceScatter combined clean + corrupted K/V contributions |
| BP | No cross-rank attention K/V exchange; model replicated clean-prefix computation/storage | No cross-rank attention K/V-gradient exchange; model replicated clean-prefix backward work |
| CSBP | AllGather clean K/V shards only | ReduceScatter clean K/V-gradient contributions only |

Important ASTRA-Sim size convention: its AllGather input size is the per-rank contribution, whereas ReduceScatter's input size is the full per-rank tensor to be reduced before scattering. The generator must set these sizes accordingly. Do not give both operations the same `comm_size` merely because they belong to the same layer.

The initial volume model predicts a factor-of-two reduction in the attention K/V payload represented by CSBP versus CP, because CSBP communicates the clean length-L representation rather than the combined clean-plus-corrupted length-2L representation. This is a model-derived expectation to validate in trace accounting and simulator output, not a measured speedup claim.

## 5. Compute and dependency model

Each rank trace should contain Chakra nodes for compute and communication. Use explicit dependencies to represent the execution graph.

Suggested forward dependency structure for CSBP:

1. Local input/projection preparation.
2. In parallel:
   - clean K/V AllGather;
   - local corrupted-block attention for all blocks owned by that rank.
3. Clean-context attention depends on completion of the AllGather.
4. Attention output merge depends on both local corrupted attention and clean-context attention.
5. Loss computation.

Suggested backward dependency structure:

1. Backward begins after the loss.
2. Local corrupted Q/K/V backward remains on the block owner.
3. Compute and accumulate clean K/V gradient contributions.
4. Clean K/V ReduceScatter depends on completion of all local contributions.
5. Continue the remaining local backward work.

For CP, include communication for both clean and corrupted K/V and their gradients. For BP, include repeated clean-prefix compute and memory accounting. Keep a common model-parameter gradient synchronization phase out of the first attention-only milestone; add it consistently to all variants in a later end-to-end iteration model.

When ASTRA-Sim is run with roofline mode disabled, its workload implementation replays a Chakra compute node's runtime as microseconds converted to nanoseconds. Therefore, any assigned compute duration must be documented as an explicit synthetic assumption or separately calibrated value. Do not present it as measured GPU compute time.

## 6. Metrics for the first milestone

Record each strategy's:
- forward attention communication bytes;
- backward attention communication bytes;
- number and size of collective operations;
- per-rank compute duration and load imbalance;
- communication duration;
- communication time exposed on the critical path;
- attention-subgraph iteration proxy (forward + backward dependency graph);
- peak clean-context and corrupted-activation storage estimates per rank.

Do not call this an end-to-end training iteration time yet. The first milestone models one attention layer's forward/backward communication subgraph. Later milestones will add more layers, parameter-gradient synchronization, optimizer work, and other parallel dimensions.

## 7. Optimization experiments after baseline validation

1. Compare native Ring and HalvingDoubling implementations for AllGather and ReduceScatter when the chosen topology/backend supports both.
2. Compare contiguous block assignment with dual-end pairing.
3. Compare baseline rank order with clean-context/block communication-aware rank mappings.
4. Compare serialized communication with legal overlap of AllGather and local corrupted-block compute.
5. Sweep rank count, block count, sequence length, bandwidth and latency.
6. Evaluate combined optimization only after individual effects are measured.

Preserve the same logical workload, tensor sizes, and compute assumptions when comparing placements or collective schedules.

## 8. ASTRA-Sim implementation notes

- Generate one Chakra ET file per simulated rank using a common workload prefix.
- Use `COMM_COLL_NODE` for supported AllGather and ReduceScatter collectives.
- Use `COMP_NODE` and explicit dependencies for abstract compute durations.
- Keep collective node IDs and their communication semantics consistent across ranks.
- Validate generated ET files using ASTRA-Sim before running parameter sweeps.
- Do not modify ASTRA-Sim core code until the first CP/BP/CSBP workload is expressible and a concrete limitation is demonstrated.

## 9. Source

Tarun Suresh et al., *Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training*, arXiv:2609.19242v1, 16 September 2026. See Sections 3–4 and Appendices B–C: https://arxiv.org/html/2609.19242

Pinned simulator source: ASTRA-Sim commit `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`.
