# Computation-aware block-diffusion attention subgraph

This is the next step after the first CP/CSBP communication-only baseline. It adds explicit compute nodes and dependencies for CP, BP, and CSBP.

## What it represents

The model covers one attention-layer subgraph, not a complete training iteration.

- **CP:** combined clean+corrupted K/V AllGather; an estimated local-shard attention share can run while AllGather is in flight; remaining attention follows the gather; backward attention precedes ReduceScatter of combined K/V gradients.
- **BP:** complete target-block attention is local; each rank also computes the clean causal prefix needed by its assigned blocks. This captures the clean-prefix replication cost of pure BP. No attention K/V collective is generated.
- **CSBP:** clean K/V AllGather runs independently of local within-corrupted-block attention. Clean-prefix plus clean-query attention follows AllGather; the two attention contributions are merged; backward attention/clean-gradient accumulation precedes ReduceScatter of clean K/V gradients.

The valid query/key pair counts follow Appendix B of the reference paper:
- target block b: (bM^2);
- clean query block b: ((b-1)M^2+M(M+1)/2).

The dual-end placement pairs early and late blocks on the same rank. The corresponding clean work is balanced with the same zigzag partition.

## Timing assumption

ASTRA-Sim executes Chakra `COMP_NODE` nodes using their `duration_micros` field when roofline mode is disabled. The initial config uses a provisional value of 50 microseconds per million valid attention query/key pairs and a 2x backward multiplier. These are **synthetic scenario parameters** used to exercise the dependency graph. They are not profiled GPU measurements and must be replaced or calibrated before making performance claims.

## Check the model without Docker

From the repository root:

```bash
python3 workloads/block_diffusion/generators/generate_attention_subgraph.py --plan-only
```

This writes `generated_attention_subgraph/attention_subgraph_model.json`.

## Generate traces in the existing Docker container

The current container mounts the original ASTRA-Sim checkout at `/app/astra-sim`, not this research repository. Copy the generator and config into the container:

```bash
docker exec astra-sim-latest mkdir -p /tmp/block-diffusion-subgraph
docker cp workloads/block_diffusion/generators/generate_attention_subgraph.py astra-sim-latest:/tmp/block-diffusion-subgraph/
docker cp workloads/block_diffusion/configs/initial_4rank_8block_compute.json astra-sim-latest:/tmp/block-diffusion-subgraph/
```

Inside the container:

```bash
cd /app/astra-sim
PYTHONPATH=/app/astra-sim python3 /tmp/block-diffusion-subgraph/generate_attention_subgraph.py \
  --config /tmp/block-diffusion-subgraph/initial_4rank_8block_compute.json \
  --output-dir /tmp/block-diffusion-subgraph/generated
```

The generator writes 12 rank traces: four each for CP, BP, and CSBP.

## Run the simulations

Use the existing congestion-aware analytical executable with:
- `examples/system/native_collectives/Ring_4chunks.json`;
- `examples/network/analytical/Ring_4npus.yml`;
- `examples/remote_memory/analytical/no_memory_expansion.json`.

Workload prefixes:
- `.../traces/context_parallelism/context_parallelism`
- `.../traces/block_parallelism/block_parallelism`
- `.../traces/context_sharded_block_parallelism/context_sharded_block_parallelism`

## Overlap assumptions and limits

ASTRA-Sim's workload resource model tracks one in-flight GPU compute operation and one in-flight GPU communication operation separately per rank. Independent `COMP_NODE` and collective nodes can therefore be issued concurrently. This generator uses explicit dependencies so:
- CP local-shard attention can overlap with combined K/V AllGather;
- CSBP local corrupted within-block attention can overlap with clean K/V AllGather.

This is a rank-level abstraction. CP's local-vs-remote attention split uses a simple (1/P) local-shard share, not exact token-mask/chunk-level ring scheduling. The traces do not model CUDA kernels, real GPU occupancy, network chunk streaming, parameter-gradient synchronization, optimizer work, or the complete training iteration.

BP is attention-communication-free in this model, not communication-free for all of training: synchronization of shared model-parameter gradients is outside the current attention subgraph.

The next research step after validating these traces is to calibrate compute durations, improve CP's local/remote work partition, compare supported collective algorithms and rank mappings, and then report attention-subgraph exposed communication and end-to-end simulated training time only after the remaining training components are represented.
