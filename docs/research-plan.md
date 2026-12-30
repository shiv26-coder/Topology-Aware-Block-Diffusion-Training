# Research execution plan

## Research objective

Develop and evaluate topology-aware communication optimization for distributed block-diffusion language-model training. Dense Transformer and Mixture-of-Experts (MoE) workloads are comparison baselines; block diffusion is the main optimization target.

## Work packages

### WP0 — Reproducible simulator environment
- Record the ASTRA-Sim upstream URL, exact commit, backend, build command, compiler/toolchain, and host/container architecture.
- Keep local ASTRA-Sim changes separate until a concrete extension is required.
- Store the simulator commit and any patch identifier in every experiment manifest.

**Exit condition:** another user can reproduce a documented baseline from the repository instructions.

### WP1 — Workload characterization
For each modeled workload, document:
- parallelism strategy and number of ranks;
- per-rank tensor/token/block ownership;
- collective participants and semantics;
- message sizes and bytes transferred;
- operation dependencies and any compute durations;
- assumptions that are abstracted by the simulator.

Do not infer a communication trace only from a model label. Derive it from a clearly specified parallelism strategy.

### WP2 — Baseline workloads
- Dense Transformer: choose and document a concrete distributed strategy before generating communication traces.
- MoE: model router-driven token dispatch and output combine; represent dispatch/combine as All-to-All only when that matches the chosen rank ownership and routing abstraction.
- Block diffusion: implement a reference schedule from the selected paper after validating its exact algorithm and dependencies.

### WP3 — Topology and placement
- Identify topology families actually supported by the selected ASTRA-Sim version/backend.
- Define the logical-to-physical rank mapping.
- Compare baseline placement with topology-aware placement.
- Record link bandwidth, latency, routing assumptions, and oversubscription where applicable.

### WP4 — Collective and schedule optimization
Investigate, where supported:
- collective algorithm selection;
- rank ordering and grouping;
- block/expert placement;
- dependency-aware communication ordering;
- communication/computation overlap.

An optimization must preserve collective semantics and workload dependencies.

### WP5 — Evaluation
Report at minimum:
- simulated iteration time;
- exposed communication time on the critical path;
- communication bytes and message count;
- per-rank load/communication imbalance;
- network utilization or congestion metrics available from the simulator;
- scaling with rank count and workload size.

Use controlled comparisons: change one design variable at a time unless conducting a clearly described combined experiment.

## Experimental discipline

Each experiment should have a unique ID and preserve:
1. configuration files;
2. exact command line;
3. simulator commit/backend;
4. stdout/stderr or raw simulator output;
5. analysis script and generated plots;
6. a short interpretation and limitations.

Do not mix analytical simulation results with hardware measurements. State the unit used for every reported duration (cycles, simulator time units, microseconds, etc.).

## Initial milestone sequence

1. Inspect the existing ASTRA-Sim checkout and record its exact commit and local modifications.
2. Inspect example workload/trace formats and supported collectives/topologies.
3. Reproduce one known ASTRA-Sim example from a clean command.
4. Add one minimal trace for each workload family.
5. Validate trace semantics and expected message volumes.
6. Establish baseline measurements.
7. Add one topology-aware placement or scheduling strategy.
8. Compare against baselines and document limitations.
