# GPU/rank placement

This directory will hold mapping strategies from logical workload entities to simulator ranks and, where modeled, physical network locations.

Candidate mappings include:
- baseline rank ordering;
- block-aware placement for block-diffusion workloads;
- expert-aware placement for MoE workloads;
- communication-volume-aware placement.

Every mapping must state its input graph/traffic model, objective, constraints, and output mapping. The term GPU placement refers to simulated rank-to-device placement unless validated on physical GPUs.
