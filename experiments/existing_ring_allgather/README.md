# Existing Ring AllGather Experiments

This directory preserves the initial ASTRA-Sim analytical-backend
experiments developed before the block-diffusion research work.

## 1. Experiment configuration

- Collective: AllGather
- Network: Ring
- Baseline: 16 NPUs
- Input: 1 MB per NPU
- Baseline network bandwidth: 50 GB/s
- Baseline network latency: 500 ns

## 2. Bandwidth sensitivity

| Bandwidth | Simulated cycles |
|---:|---:|
| 25 GB/s | 616540 |
| 50 GB/s | 323560 |
| 100 GB/s | 177100 |

## 3. Latency sensitivity

| Latency | Simulated cycles |
|---:|---:|
| 250 ns | 308560 |
| 500 ns | 323560 |
| 1000 ns | 353560 |

## 4. Strong scaling

The aggregate input is kept constant at 16 MB.

| NPUs | Input per NPU | Simulated cycles |
|---:|---:|---:|
| 4 | 4 MB | 240532 |
| 8 | 2 MB | 287740 |
| 16 | 1 MB | 323560 |

## 5. Preserved files

- network_configs/: Ring network configurations
- run_scripts/: Original AllGather execution scripts
- workloads/strong_scaling/: Generated Chakra execution traces

Expected contents:
- 5 network configuration files
- 10 execution scripts
- 28 execution traces

## 6. Reproducibility notes

The scripts have been preserved from the original ASTRA-Sim
checkout. Review their path assumptions before executing them
from this repository.

The experiments use ASTRA-Sim's analytical network backend.
Reported cycles are simulation outputs, not physical GPU
execution measurements.

## 7. Provenance

Files were copied from the existing local ASTRA-Sim installation.
The original source files were not moved or deleted.
