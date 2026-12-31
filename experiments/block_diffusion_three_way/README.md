# CP vs BP vs CSBP: matched attention-work comparison

This is the next block-diffusion experiment. It adds pure Block Parallelism (BP) to the CP and CSBP comparison and explicitly accounts for BP's replicated clean-prefix work and K/V storage.

## Paper model

The workload model follows Section 4 and Appendix B of [Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242).

For equal-sized blocks of M tokens, the paper gives the valid attention-pair counts:

- Target-block attention: `W_target(b) = b * M^2`.
- Clean causal attention: `W_clean(b) = (b-1) * M^2 + M*(M+1)/2`.

Under dual-end pairing, a rank owns target blocks b and B+1-b. This balances target-block work and clean-query work for CSBP.

## Strategies in this experiment

- **CP:** token-position sharding of the combined clean and corrupted representations. AllGather and ReduceScatter use the combined K/V payload.
- **BP:** complete target blocks are assigned to ranks. Corrupted K/V stays local. Each rank computes and stores the clean prefix through its latest owned target block, so clean-query attention and clean-prefix work are duplicated across ranks.
- **CSBP:** complete target blocks are assigned to ranks, while clean query/context work is sharded with the matching dual-end/zigzag assignment. Only clean K/V and clean K/V gradients use AllGather and ReduceScatter.

## Synthetic timing model

The script converts valid attention-pair counts into Chakra compute durations using the configured `compute_us_per_million_attention_pairs`. The backward duration is a configured multiple of the corresponding forward attention duration.

These values are **synthetic modeling assumptions**, not measured GPU kernel timings. The test is intended to compare workload balance and communication/computation structure. It is one attention layer's forward/backward subgraph, not a full training iteration.

## K/V memory proxy

The manifest estimates K/V storage per rank only:
- CP: its share of the combined clean + corrupted sequence.
- CSBP: one clean sequence shard plus the complete corrupted blocks owned by that rank.
- BP: the clean prefix through the latest owned block plus local corrupted blocks.

This is not total GPU memory or HBM use. It excludes Q, hidden states, residuals, workspaces, optimizer state and allocator overhead.

## Generate and inspect

On macOS, first run plan-only validation:

```bash
python3 workloads/block_diffusion/generators/generate_three_strategy_attention.py \
  --config workloads/block_diffusion/configs/three_strategy_comparison.json \
  --output-dir workloads/block_diffusion/generated/three_strategy --plan-only
```

The plan reports block assignment, attention-pair counts, synthetic compute durations and the K/V memory proxy.

To generate Chakra traces, copy the config and generator into the existing ASTRA-Sim Docker container, then run from `/app/astra-sim` with `PYTHONPATH=/app/astra-sim`.

Generated variants (4 traces per variant):
- CP serialized
- CP overlap
- BP baseline
- CSBP serialized
- CSBP overlap

Total: 20 rank traces.

## Run settings

Use the same four-rank Ring topology for every variant:
- `Ring_4npus.yml`
- `Ring_4chunks.json`
- `no_memory_expansion.json`

Each variant must be run separately using the workload prefix recorded in `trace_manifest.json`.

## Interpretation

Compare CP, BP, and CSBP completion times, per-rank compute work and K/V memory proxies. Then compare serialized and overlap schedules for CP and CSBP.

Do not interpret simulator cycles as physical GPU time or report these results as a complete training-iteration speedup. The next research step after validating this fair three-way model is topology-aware rank placement and collective selection, followed by a broader iteration model.


## Generate the first three-way trace set

On macOS, from the project root, validate the arithmetic first:

```bash
git pull --ff-only origin main

python3 workloads/block_diffusion/generators/generate_three_strategy_attention.py \
  --config workloads/block_diffusion/configs/three_strategy_comparison.json \
  --output-dir workloads/block_diffusion/generated/three_strategy --plan-only
```

To generate the Chakra traces in the existing Docker container:

```bash
docker exec astra-sim-latest mkdir -p /tmp/block-diffusion-three-way

docker cp workloads/block_diffusion/generators/generate_three_strategy_attention.py \
  astra-sim-latest:/tmp/block-diffusion-three-way/

docker cp workloads/block_diffusion/configs/three_strategy_comparison.json \
  astra-sim-latest:/tmp/block-diffusion-three-way/
```

Then enter the container and run:

```bash
docker exec -it astra-sim-latest bash

cd /app/astra-sim
export PYTHONPATH=/app/astra-sim

python3 -m py_compile /tmp/block-diffusion-three-way/generate_three_strategy_attention.py

python3 /tmp/block-diffusion-three-way/generate_three_strategy_attention.py \
  --config /tmp/block-diffusion-three-way/three_strategy_comparison.json \
  --output-dir /tmp/block-diffusion-three-way/generated
```

Expected output: 20 Chakra ET files (4 ranks x 5 variants). The comparison plan and per-rank work/memory accounting are written alongside the traces.

Before running ASTRA-Sim, count the trace files:

```bash
find /tmp/block-diffusion-three-way/generated/traces -name "*.et" | wc -l
```

Use the prefixes in `generated/traces/trace_manifest.json` for the five simulations. The same four-rank Ring system, network, and remote-memory configurations must be used for every variant.

Do not compare this new work-proportional model numerically with the earlier fixed-duration CP/CSBP schedule test: the compute assumptions and workload graph are different. Record its results as a separate experiment.


## First ASTRA-Sim results

All variants used four simulated ranks and the same 4-NPU Ring configuration (50 GB/s, 500 ns). These are results for the configured single-attention-layer subgraph with synthetic compute scaling, not a full training iteration.

### Completion times

For a distributed iteration, use the slowest rank's finish time as the makespan.

| Strategy | Schedule | Per-rank completion times | Makespan |
|---|---|---|---:|
| CP | Serialized | 2,529,676 on each rank | 2,529,676 cycles |
| CP | Overlap | 2,466,676 on each rank | 2,466,676 cycles |
| BP | Baseline | R0: 1,067,000; R1: 863,000; R2: 689,000; R3: 548,000 | 1,067,000 cycles |
| CSBP | Serialized | 1,544,968 on each rank | 1,544,968 cycles |
| CSBP | Overlap | 1,481,968 on each rank | 1,481,968 cycles |

### Communication time

| Strategy | Schedule | Communication time per rank |
|---|---|---:|
| CP | Serialized | 1,981,676 cycles |
| CP | Overlap | 1,981,676 cycles |
| BP | Baseline | 0 cycles |
| CSBP | Serialized | 996,968 cycles |
| CSBP | Overlap | 996,968 cycles |

### Initial observations

- In this configuration, BP has the lowest makespan (1,067,000 cycles), because attention K/V communication is local in the BP model. Its rank completion times are uneven: the slowest rank takes about 1.95 times the fastest rank.
- BP's K/V storage proxy is 36, 32, 28 and 24 MiB on ranks 0–3 respectively, versus 16 MiB per rank for CP/CSBP in the configured model. BP therefore trades communication for duplicated clean-prefix storage and computation.
- CSBP reduces the collective communication time relative to CP from 1,981,676 to 996,968 cycles in this run, while keeping the modeled K/V storage at 16 MiB per rank.
- Overlap reduces the CP makespan by 63,000 cycles (2.49%) and the CSBP makespan by 63,000 cycles (4.08%) compared with their respective serialized schedules. Communication service time itself is unchanged; a portion of independent compute hides communication on the critical path.
- CSBP overlap is faster than CP overlap in this run (1,481,968 versus 2,466,676 cycles), but BP is faster for this small synthetic configuration. The result illustrates a communication–compute–memory trade-off rather than proving one strategy is universally best.

### Important interpretation limits

- Compute durations are synthetic and derived from a configured attention-pair scaling factor. They are not measured GPU kernel timings.
- The BP run's distributed makespan is the maximum of its four rank completion times, not the average.
- K/V storage numbers are estimates for K and V only. They do not represent total GPU memory usage.
- The model omits parameter-gradient synchronization, MLPs, output projections, optimizer work and other training operations.
- These are analytical ASTRA-Sim cycles for a single attention-layer subgraph, not measured wall-clock training iteration times.
- Do not claim an end-to-end training speedup from this experiment.

### Next experiment

Repeat the same CP/BP/CSBP comparison at longer sequence lengths while holding ranks, blocks, hidden/K/V width, network and compute scaling assumptions fixed. Track:
1. makespan (maximum rank completion);
2. per-rank completion imbalance;
3. attention communication time;
4. per-rank K/V storage proxy.

This will reveal how BP's replicated clean-prefix compute and memory grow relative to CSBP. After that, evaluate topology-aware rank placement and collective choices on the same workload.


## 16K sequence-length scaling case

A second configuration, `workloads/block_diffusion/configs/three_strategy_16k.json`, doubles sequence length from 8,192 to 16,384 tokens while keeping ranks (4), blocks (8), K/V projection width (1,024), element size, compute scaling, backward multiplier, and network settings unchanged.

Expected K/V accounting from the model:
- CP/CSBP K/V storage proxy: 32 MiB per rank.
- BP K/V storage proxy: 72, 64, 56 and 48 MiB on ranks 0–3.
- CP AllGather input per rank: 32 MiB.
- CSBP AllGather input per rank: 16 MiB.

These are model-derived expectations to check in plan-only output. Run the same five variants and compare the maximum rank completion time, per-rank imbalance, communication time and K/V storage proxy against the 8K configuration. This is a separate scale point; do not replace the original 8K results.


## 16K plan-only validation

The 16K configuration passed the Python plan-only check. It retains four ranks and eight blocks with the same K/V projection width and compute scaling assumptions as the 8K case.

The validated dual-end mapping is:
- Rank 0: blocks 1 and 8
- Rank 1: blocks 2 and 7
- Rank 2: blocks 3 and 6
- Rank 3: blocks 4 and 5

Plan output:

| Rank | CP/CSBP context compute | BP clean-context compute | Local corrupted compute | CP/CSBP K/V proxy | BP K/V proxy |
|---|---:|---:|---:|---:|---:|
| 0 | 630 us | 1,322 us | 84 us | 32 MiB | 72 MiB |
| 1 | 630 us | 1,049 us | 84 us | 32 MiB | 64 MiB |
| 2 | 630 us | 818 us | 84 us | 32 MiB | 56 MiB |
| 3 | 630 us | 630 us | 84 us | 32 MiB | 48 MiB |

The BP clean-query replication factor from this plan is 1.969x.

These compute durations are synthetic values derived from attention-pair counts using the configured scale. The K/V figures are storage proxies. This is a plan-only calculation, not an ASTRA-Sim result or measured GPU memory use.


## 16K ASTRA-Sim results

All five 16K variants completed with four simulated ranks, the 4-NPU Ring topology, 50 GB/s bandwidth and 500 ns latency. The compute scaling settings were the same as the 8K case.

### Completion time (makespan)

| Strategy | Schedule | Per-rank completion | Makespan |
|---|---|---|---:|
| CP | Serialized | 6,104,032 on each rank | 6,104,032 cycles |
| CP | Overlap | 5,850,232 on each rank | 5,850,232 cycles |
| BP | Baseline | R0: 4,229,000; R1: 3,410,000; R2: 2,717,000; R3: 2,153,000 | 4,229,000 cycles |
| CSBP | Serialized | 4,134,676 on each rank | 4,134,676 cycles |
| CSBP | Overlap | 3,882,676 on each rank | 3,882,676 cycles |

### Communication statistics

| Strategy | Schedule | Communication time | Exposed communication |
|---|---|---:|---:|
| CP | Serialized | 3,951,032 cycles | 3,951,032 cycles |
| CP | Overlap | 3,951,032 cycles | 3,695,032 cycles |
| BP | Baseline | 0 cycles | 0 cycles |
| CSBP | Serialized | 1,981,676 cycles | 1,981,676 cycles |
| CSBP | Overlap | 1,981,676 cycles | 1,729,676 cycles |

### Observations

- CSBP overlap has the lowest makespan in this 16K test: 3,882,676 cycles.
- Relative to CP overlap, CSBP overlap reduces this modeled subgraph's makespan by 1,967,556 cycles (33.63%).
- CSBP overlap is 346,324 cycles (8.19%) lower than the BP makespan in this configuration.
- Overlap reduces CP makespan by 253,800 cycles (4.16%) and CSBP makespan by 252,000 cycles (6.09%) relative to their serialized versions.
- BP has no cross-rank attention K/V communication in this abstraction, but its rank completion is imbalanced: the slowest rank is about 1.96 times the fastest rank. Its K/V storage proxy is 72, 64, 56 and 48 MiB on ranks 0–3, compared with 32 MiB per rank for CP/CSBP.
- The results illustrate the trade-off: BP avoids the modeled attention collectives but has replicated clean-prefix computation and uneven rank completion; CSBP retains communication but distributes clean-context storage and computation more evenly.

### 8K-to-16K scaling observation

| Strategy | 8K makespan | 16K makespan | 16K / 8K |
|---|---:|---:|---:|
| CP serialized | 2,529,676 | 6,104,032 | 2.41x |
| CP overlap | 2,466,676 | 5,850,232 | 2.37x |
| BP baseline | 1,067,000 | 4,229,000 | 3.96x |
| CSBP serialized | 1,544,968 | 4,134,676 | 2.68x |
| CSBP overlap | 1,481,968 | 3,882,676 | 2.62x |

The BP makespan grows more strongly in this synthetic model than the CP/CSBP makespans, consistent with its repeated clean-prefix work. These are only two modelled context lengths and do not establish asymptotic scaling.

### Interpretation limits

- Compute times are synthetic estimates from attention-pair counts, not measured or calibrated GPU kernel timings.
- The makespan is the maximum completion time over ranks.
- K/V storage values are proxies and exclude other activations, workspaces, optimizer state and allocator overhead.
- The model represents one attention-layer forward/backward subgraph. It excludes other training operations and cannot yet be called full training-iteration time.
- ASTRA-Sim analytical cycles are not physical GPU measurements.
- These results should guide the next experiment, not be presented as proof that CSBP is universally superior.

## Next: topology-aware rank placement

Keep the same 16K workload, block assignment, synthetic compute model and communication payloads. Change only the logical-to-physical rank placement (and, where the supported topology permits, topology configuration). Compare baseline placement with an explicitly defined communication-aware placement. Use the slowest rank completion time, communication time, exposed communication and rank imbalance as metrics. Do not alter the workload graph while testing placement.


## 16K simulation interpretation

Using the maximum rank completion as makespan:
- CP overlap: 5,850,232 cycles.
- CSBP overlap: 3,882,676 cycles.
- BP baseline: 4,229,000 cycles (rank 0 is the straggler).

CSBP overlap is 33.63% lower than CP overlap in this configured 16K attention-subgraph simulation. It is 8.19% lower than the BP makespan. These are comparisons within this model and parameter set, not full training iteration speedups.

Overlap reduces makespan relative to the serialized variant by:
- CP: 253,800 cycles (4.16%).
- CSBP: 252,000 cycles (6.09%).

Communication service time remains unchanged between serialized and overlap variants:
- CP: 3,951,032 cycles.
- CSBP: 1,981,676 cycles.

The reduction is in communication exposed on the critical path, because independent compute is allowed to proceed concurrently.

The 8K-to-16K makespan growth in this model is:
- CP serialized: 2.41x; CP overlap: 2.37x.
- BP baseline: 3.96x.
- CSBP serialized: 2.68x; CSBP overlap: 2.62x.

BP's rank completion imbalance is visible at 16K: rank 0 completes in 4,229,000 cycles while rank 3 completes in 2,153,000 cycles, a ratio of 1.96x. This confirms that block placement/load balance should be included in the next experiment.

These results are from the supplied 16K simulator logs and use synthetic compute assumptions. They represent the modeled one-layer attention subgraph only.
