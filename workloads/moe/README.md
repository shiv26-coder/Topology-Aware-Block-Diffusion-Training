# Mixture-of-Experts (MoE) workload

This directory will contain MoE communication workloads used as a comparison baseline.

## Communication phases to model

1. **Dispatch:** tokens are routed to the ranks that host the selected experts.
2. **Expert computation:** each expert processes its assigned tokens.
3. **Combine:** expert outputs are returned to the ranks that own the original token positions.

All-to-All is a common abstraction for dispatch and combine when tokens are exchanged across multiple ranks. The actual communication pattern depends on expert placement, routing, capacity policy, and rank ownership. Do not assume every expert communicates with every other expert.

For each trace, record:
- number of ranks and experts;
- expert-to-rank placement;
- routing/top-k assumptions and token counts;
- dispatch and combine payload sizes;
- whether traffic is uniform or skewed;
- any additional collectives required by the selected training strategy.

No MoE trace has been committed yet.
