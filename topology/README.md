# Topology and rank placement

This directory will contain topology configurations and rank-mapping experiments.

First inspect which topology types and configuration parameters are supported by the pinned ASTRA-Sim version and selected backend. Do not assume that every topology family listed in an early proposal is available.

For each experiment, record:
- topology type and parameters;
- number of endpoints/ranks;
- link bandwidth and latency;
- routing and contention assumptions;
- logical-to-physical rank mapping;
- baseline versus optimized placement.

A topology-aware placement comparison must keep workload semantics and total resources constant.
