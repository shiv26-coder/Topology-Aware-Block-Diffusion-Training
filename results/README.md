# Results

Store curated, reproducible result summaries here. Large temporary logs and raw artifacts should not be committed unless needed for reproducibility and reasonably sized.

Every table/plot must identify:
- workload variant;
- rank count;
- topology and network parameters;
- simulator backend/version;
- metric and unit;
- experiment ID.

Clearly label all ASTRA-Sim analytical-backend outputs as simulated results, not hardware measurements.


## Current curated summary

The consolidated experiment values are in [`curated_results.csv`](curated_results.csv). Four separate figures can be regenerated from the repository root using:

```bash
python3 -m py_compile scripts/plot_final_results.py
python3 scripts/plot_final_results.py
```

The script writes figures to `results/figures/`. It deliberately creates separate plots for the CP/BP/CSBP comparison, matched 4/8-rank collective sweep, topology sensitivity, and point-to-point placement/scheduling. Do not combine cycle values from different trace models into one speedup claim.
