# Attention compute/communication scheduling test

This experiment compares two schedules for the same abstract CP and CSBP attention subgraph.

- Serialized: communication waits for the dependent compute branch.
- Overlap: independent communication and computation are allowed to run concurrently.

Each rank trace contains:
1. Forward clean K/V AllGather.
2. Corrupted-block attention compute.
3. Clean-context attention compute, dependent on AllGather.
4. Attention merge, dependent on both attention branches.
5. Backward preparation.
6. Clean K/V gradient computation.
7. Corrupted-block backward computation.
8. Clean K/V gradient ReduceScatter.
9. Finalization.

In the overlap schedule, forward AllGather and corrupted-block attention are independent. In the backward pass, ReduceScatter depends on clean K/V gradient computation but can overlap the independent corrupted-block backward operation. The final node waits for both branches.

ASTRA-Sim reads a compute node's Chakra duration_micros field as its runtime. With roofline disabled, it replays this duration as simulated compute time. The simulator has separate in-flight resource slots for GPU compute and GPU communication, allowing independent nodes to overlap when dependencies permit.

## Compute assumptions

The supplied configuration uses fixed synthetic durations in microseconds. These are not measured GPU attention times and are not taken from the paper. They are only for testing dependencies and scheduling. The resulting totals are simulated completion times for one attention-layer forward/backward subgraph, not complete training iteration times.

Use the same durations for CP and CSBP. Later, sweep these values or replace them with calibrated kernel timings if available.

## Generate

Run the generator inside the existing ASTRA-Sim container with the ASTRA-Sim root on the Python import path.

The output contains 16 rank traces:
- CP serialized: 4 files
- CP overlap: 4 files
- CSBP serialized: 4 files
- CSBP overlap: 4 files

Use the same 4-NPU Ring network and system configuration as the first CP/CSBP experiment. Run each workload prefix separately and save its console output.

## Interpretation

Compare serialized versus overlap completion time for each strategy, then compare CP versus CSBP under each schedule. Do not report these results as physical GPU speedups or full training-iteration speedups.

This stage does not yet include Block Parallelism's replicated clean-prefix compute and memory costs, parameter-gradient communication, or optimizer work. Those will be added after this schedule model is validated.
