# Experiments

Use one directory per experiment or a structured manifest per run. Keep each result tied to its exact workload, topology, simulator version, and command.

Suggested experiment ID format: `YYYYMMDD-workload-topology-variant`.

Each experiment record should include:
- hypothesis and variable being changed;
- workload and topology configuration paths;
- simulator commit, backend, and build information;
- run command and exit status;
- output artifact locations;
- metrics, units, and interpretation;
- known limitations.

Avoid reporting a speedup unless baseline and optimized runs use comparable simulator settings and the same workload semantics.
