# Topology-Aware Block Diffusion Training

Research prototype for **Topology-Aware Communication Optimization for Distributed Block Diffusion Language Model Training**, using [ASTRA-Sim](https://github.com/astra-sim/astra-sim) as an analytical communication-system simulator.

## Research objective

Characterise the communication requirements of block-parallel diffusion language-model training, then investigate topology-aware collective communication, GPU/block placement and communication scheduling to reduce simulated training iteration time.

Dense Transformer and Mixture-of-Experts (MoE) are comparison context. The current implemented experiments focus on block-diffusion attention communication (CP, BP and CSBP). Basic collective microbenchmarks include AllReduce, All-to-All and ReduceScatter, but full Dense Transformer and MoE training traces are not yet claimed as complete.

## Implemented work

- ASTRA-Sim analytical congestion-aware backend integrated as a pinned dependency.
- CP, BP and CSBP attention-subgraph traces with serialized and overlap variants.
- 8K and 16K sequence-length comparisons.
- Ring, Switch and Fully Connected physical topology sensitivity.
- Ring versus Halving-Doubling AllGather and ReduceScatter comparisons.
- Matched 4-rank and 8-rank collective scaling for a 16K/16-block workload.
- Compute-only placement analysis, including BP greedy minimax.
- Communication-aware search over 2,520 balanced complementary block-pair assignments.
- Chakra point-to-point clean K/V and reverse-gradient SEND/RECV traces.
- Serialized versus overlap scheduling experiments for two point-to-point placements.

## Current best tested configuration

For the tested 4-rank, 16K/16-block point-to-point CSBP abstraction, dual-end grouped placement with overlap has the lowest makespan among the four tested placement/schedule combinations: **4,624,250 analytical cycles**. It is 3.26% lower than dual-end interleaved with overlap. The schedule overlap reduces makespan by 2.65% versus grouped serialized execution.

For the collective-based CSBP attention-subgraph experiments, Ring AllGather + Ring ReduceScatter was the fastest tested combination at 8K and 16K and at both four and eight ranks.

These are results within separate analytical trace models. Do not compare their absolute cycle counts across models as if the communication protocol and workload graph were identical.

## Important limitations

- Compute durations are synthetic attention-pair estimates, not measured GPU kernel timings.
- The experiments model a single attention-layer forward/backward subgraph, not a complete training iteration.
- K/V memory is an estimate and excludes other activations and runtime allocations.
- The point-to-point K/V cache and gradient-aggregation protocol is an explicit modelling assumption.
- The congestion-aware analytical backend is not a physical GPU/NCCL benchmark.
- Full Dense Transformer and MoE end-to-end traces remain outside the completed experimental scope.

## Reproducing the evaluation

Start with:
- [Consolidated experimental evaluation](docs/final_evaluation.md)
- [Curated results table](results/curated_results.csv)
- [Final plotting script](scripts/plot_final_results.py)
- [Research plan](docs/research-plan.md)
- [CP/BP/CSBP experiment](experiments/block_diffusion_three_way/README.md)
- [Collective algorithm and rank scaling](experiments/collective_algorithm_comparison/README.md)
- [Physical topology sensitivity](experiments/topology_sensitivity/README.md)
- [Block placement and point-to-point scheduling](experiments/block_placement_optimization/communication_aware/README.md)

For each experiment, preserve the exact config, ASTRA-Sim revision, command, Chakra trace manifest, raw output, and a statement of the assumptions. Use the maximum rank completion time as distributed makespan.

## References

- [ASTRA-Sim](https://github.com/astra-sim/astra-sim)
- [Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242)
