# Block-diffusion workload

This is the primary workload for the research project.

The first implementation creates a small communication-only model for three block-diffusion execution strategies:

- **Context Parallelism (CP):** token-position sharding of the combined clean and corrupted representation.
- **Block Parallelism (BP):** complete corrupted target blocks are assigned to ranks; their K/V and gradients stay local. Clean prefixes can be replicated across ranks.
- **Context-Sharded Block Parallelism (CSBP):** complete corrupted blocks are assigned to ranks, while the shared clean sequence is sharded over those same ranks.

The execution semantics follow Sections 3–4 and Appendix C of [Block Parallelism for Efficient Distributed Long-Context Diffusion Language Model Training](https://arxiv.org/abs/2609.19242).

## Initial configuration

`configs/initial_4rank_8block.json` sets:
- 4 simulated ranks;
- 8 equal target blocks;
- sequence length 8,192;
- aggregate K/V projection width 1,024;
- BF16 payload (2 bytes per element);
- Ring network, 50 GB/s, 500 ns (use ASTRA-Sim's `Ring_4npus.yml`).

These are synthetic test settings for validating the communication model. They are not the paper's model or hardware configuration.

## What the generator measures

The script `generators/generate_attention_communication.py` calculates the K/V payloads and writes the per-rank Chakra collective traces.

K and V are counted together:

`K/V bytes = 2 (K and V) x tokens x K/V projection width x bytes per element`.

| Strategy | Forward attention exchange | Backward attention-gradient exchange |
|---|---|---|
| CP | AllGather combined clean + corrupted K/V shards | ReduceScatter combined clean + corrupted K/V gradients |
| BP | No cross-rank attention K/V collective | No cross-rank attention K/V-gradient collective |
| CSBP | AllGather clean K/V shards only | ReduceScatter clean K/V gradients only |

For BP, the manifest also records dual-end block placement and the maximum clean-prefix length required by each rank. BP's clean-prefix computation and memory replication are not zero-cost.

The CP AllGather/ReduceScatter representation is a **collective-level abstraction** of context-parallel K/V exchange. It is not a kernel-faithful Ring Attention trace.

## Validate the model on macOS

From the project root:

```bash
git pull --ff-only origin main
python3 workloads/block_diffusion/generators/generate_attention_communication.py --plan-only
```

This writes `workloads/block_diffusion/generated/communication_model.json` and checks the byte calculations without requiring Chakra imports.

For the initial configuration, the expected values are:
- full clean K/V: 32 MiB;
- full clean + corrupted K/V: 64 MiB;
- CP AllGather input per rank: 16 MiB;
- CSBP AllGather input per rank: 8 MiB;
- CP ReduceScatter input buffer per rank: 64 MiB;
- CSBP ReduceScatter input buffer per rank: 32 MiB.

These are collective input-buffer sizes, not total physical network bytes. ASTRA-Sim derives network transfers from the selected collective algorithm and topology.

## Generate Chakra traces using the existing Docker container

The container currently mounts the original ASTRA-Sim checkout at `/app/astra-sim`; it does not mount this research repository. Copy only the generator and configuration into a temporary directory in the container:

On macOS, from the project root:

```bash
docker exec astra-sim-latest mkdir -p /tmp/block-diffusion-model
docker cp workloads/block_diffusion/generators/generate_attention_communication.py astra-sim-latest:/tmp/block-diffusion-model/
docker cp workloads/block_diffusion/configs/initial_4rank_8block.json astra-sim-latest:/tmp/block-diffusion-model/
```

Then generate the traces inside the container:

```bash
docker exec -it astra-sim-latest bash
cd /app/astra-sim
PYTHONPATH=/app/astra-sim python3 /tmp/block-diffusion-model/generate_attention_communication.py \
  --config /tmp/block-diffusion-model/initial_4rank_8block.json \
  --output-dir /tmp/block-diffusion-model/generated
```

The generator creates four rank files for CP and four for CSBP. BP is recorded in the manifest only at this communication-only stage because it has no cross-rank attention K/V collective.

Back on macOS, copy the generated output into the research repository:

```bash
docker cp astra-sim-latest:/tmp/block-diffusion-model/generated workloads/block_diffusion/
```

## Scope and limitations of version 1

- This is an attention communication model, not a complete training iteration.
- Attention compute durations are not included yet.
- Parameter-gradient synchronization and optimizer communication are excluded.
- The first traces serialize forward AllGather before backward ReduceScatter. They do not model communication/computation overlap.
- BP's replicated clean-prefix compute and memory cost must be included before comparing iteration time.
- Do not describe the collective input sizes as link-level transmitted bytes or claim a training speedup from this stage.

The next version will add a documented compute model and dependencies, then test whether the ASTRA-Sim execution path can represent legal communication/computation overlap. Topology-aware rank placement and collective selection will be evaluated after the baseline traces are validated.
