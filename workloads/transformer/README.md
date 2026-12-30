# Dense Transformer workload

This directory will contain reproducible dense Transformer communication workloads.

Before adding a trace, specify:
- model/operation abstraction and sequence/batch dimensions;
- number of ranks;
- data-, tensor-, or pipeline-parallel strategy (or a documented combination);
- tensor ownership and collective participants;
- message sizes and dependency order.

Potential collectives include AllReduce, AllGather, and ReduceScatter, depending on the selected parallelism strategy. Do not treat this list as a universal fixed schedule.

Planned contents:
- `configs/`: workload parameters and simulator configuration references;
- `traces/`: generated trace files;
- `README.md` or experiment notes: trace provenance and assumptions.

No Transformer trace has been committed yet.
