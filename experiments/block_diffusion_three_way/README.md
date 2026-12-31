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
