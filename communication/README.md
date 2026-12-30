# Communication modeling

This area will hold reusable workload descriptions, collective modeling notes, and scheduling experiments.

Collective folders are organized by operation name for clarity:
- `collectives/all_reduce/`
- `collectives/all_gather/`
- `collectives/reduce_scatter/`
- `collectives/all_to_all/`

The exact implementation location depends on ASTRA-Sim's existing workload and system APIs. Initially, prefer generating supported workload traces over changing simulator internals. Add simulator patches only when the research requires behavior not expressible through existing interfaces.

For each modeled collective, document participant ranks, per-rank send/receive bytes, algorithm assumptions, and dependency constraints.
