# Topology-Aware Block Diffusion Training

Research implementation for **Topology-Aware Communication Optimization for Distributed Block Diffusion Language Model Training**, using [ASTRA-Sim](https://github.com/astra-sim/astra-sim) as the communication-system simulator.

## Research objective

Characterize the communication requirements of distributed training workloads and investigate topology-aware mechanisms that reduce communication overhead and end-to-end simulated training iteration time.

The project studies three workload families:

1. **Dense Transformer** — a conventional distributed-training baseline, with communication determined by the selected data-, tensor-, and/or pipeline-parallel strategy.
2. **Mixture of Experts (MoE)** — an expert-routing baseline, including token dispatch and combine traffic commonly modeled with All-to-All communication.
3. **Block diffusion language models** — the primary research target, with block-local computation and shared clean-context dependencies.

Transformer and MoE are comparison workloads. The principal research contribution is expected to be the characterization and optimization of block-diffusion communication, including GPU placement, topology-aware collective choices, and communication scheduling.

## Research questions

- How do communication volume, message sizes, collective frequency, and dependency structure differ across dense Transformer, MoE, and block-diffusion workloads?
- How do network topology, link bandwidth, latency, and contention affect communication completion time?
- Can topology-aware GPU/block placement reduce communication cost while preserving required dependencies?
- Which collective and scheduling choices are effective for the communication patterns under study?
- How much can communication/computation overlap reduce simulated iteration time?
- How do the results change with GPU count, sequence length, block count, context length, and model/workload parameters?

## Workload and communication scope

| Workload family | Communication patterns to model | Role in this study |
|---|---|---|
| Dense Transformer | AllReduce, AllGather, ReduceScatter, and any additional collectives required by the chosen parallelism strategy | Conventional baseline |
| MoE | All-to-All token dispatch and combine; additional collectives where required by the chosen training strategy | Expert-routing baseline |
| Block diffusion | Context-dependent communication; candidate AllGather/ReduceScatter patterns for context-sharded execution, plus required synchronization | Primary optimization target |

These are modeling targets, not assumptions that every implementation uses every listed collective. Each trace must document its parallelism strategy, tensor sizes, participants, dependencies, and collective semantics.

## Proposed methodology

1. **Verify the reference algorithm.** Record the exact block-diffusion algorithm, block assignment, forward/backward dependencies, and communication semantics from the selected research paper before encoding them.
2. **Establish baselines.** Build reproducible dense Transformer and MoE communication traces, followed by block-diffusion baselines such as Block Parallelism and Context-Sharded Block Parallelism where supported by the reference method.
3. **Characterize traffic.** Measure bytes transferred, message sizes/counts, per-rank communication, collective duration, and dependency-induced waiting.
4. **Model topologies.** Compare supported ASTRA-Sim network configurations under documented link bandwidth and latency assumptions.
5. **Optimize placement and communication.** Evaluate topology-aware rank/block/expert placement, collective choices, and dependency-aware schedules.
6. **Evaluate overlap and scaling.** Compare serialized and overlapped schedules, then vary GPU count, workload size, and network parameters.
7. **Report reproducibly.** Preserve configurations, scripts, raw outputs, analysis code, and plots. Report simulated metrics separately from hardware measurements.

## Metrics

- Simulated iteration time and communication time
- Communication volume and message count
- Per-rank communication and load imbalance
- Network/link utilization and congestion indicators available from the simulator
- Communication exposed on the critical path
- Scaling with rank count and workload size

## Simulator and interpretation limits

ASTRA-Sim is used to model distributed workload communication and network behavior. Results from the analytical backend are **simulation results**, not direct measurements of CUDA kernels, GPU execution, or NCCL on physical clusters. Compute durations and dependencies must be represented explicitly in the workload model and their assumptions documented. Hardware validation, if later available, should be reported as a separate experiment.

The ASTRA-Sim source should be pinned to a specific upstream commit or release when integrated. Keep its license and attribution intact. Do not copy or modify upstream source silently.

## Repository layout

```text
.
├── workloads/
│   ├── transformer/
│   ├── moe/
│   └── block_diffusion/
├── communication/
│   ├── collectives/
│   └── schedules/
├── topology/
├── placement/
├── experiments/
├── results/
├── scripts/
├── docs/
└── tests/
```

Directories will gain implementation-specific files as the ASTRA-Sim trace format and experiment conventions are inspected.

## Reproducibility

Every experiment should include:
- workload and topology configuration;
- simulator version/commit and build/backend details;
- rank count, message sizes, bandwidth and latency assumptions;
- command used to run the experiment;
- raw simulator output and analysis script;
- a short interpretation, including limitations.

Do not compare results unless the workload size, simulator settings, and measurement units are clearly stated.

## Current status

This repository currently establishes the research scope and planned structure. The simulator integration, workload traces, topology-aware algorithms, and evaluation results are **not yet implemented**.

## References

- [ASTRA-Sim](https://github.com/astra-sim/astra-sim)
- [Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242) — verify the paper's exact algorithmic details before implementing its communication schedule.

## License

A license has not yet been selected. Until one is added, do not assume that this repository grants permission to reuse, distribute, or modify its contents beyond applicable legal exceptions.
