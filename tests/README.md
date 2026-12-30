# Validation and tests

Tests should validate trace generation and experiment bookkeeping before expensive simulation runs.

Planned checks:
- generated traces parse with the selected ASTRA-Sim/Chakra tooling;
- collective participant counts and payload sizes match the workload specification;
- per-rank byte totals are consistent with the modeled communication;
- dependency ordering is valid;
- baseline and optimized variants preserve the same workload semantics;
- experiment manifests include the simulator version and configuration.

No automated tests have been added yet.
