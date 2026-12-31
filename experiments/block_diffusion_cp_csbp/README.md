# CP vs CSBP: first communication-only simulation

## Objective

This experiment is the first ASTRA-Sim comparison for the block-diffusion communication model. It compares the attention K/V collective abstraction used for Context Parallelism (CP) and Context-Sharded Block Parallelism (CSBP).

This is a communication-only result. It is **not** a full block-diffusion training iteration and must not be reported as an end-to-end training speedup.

## Configuration

| Parameter | Value |
|---|---:|
| Simulated ranks | 4 |
| Target blocks | 8 |
| Sequence length | 8,192 tokens |
| K/V projection width used for payload accounting | 1,024 |
| Element size | 2 bytes (BF16 assumption) |
| Network topology | Ring |
| Link bandwidth | 50 GB/s |
| Link latency | 500 ns |
| System collective configuration | `Ring_4chunks.json` |
| Network configuration | `Ring_4npus.yml` |
| ASTRA-Sim source commit | `4ce9ecfe746a3ee5fe47559a11d91644d641fa7f` |

## Results

| Strategy | Simulated completion time |
|---|---:|
| CP | 1,981,676 cycles |
| CSBP | 996,968 cycles |

The measured difference is 984,708 cycles. CSBP's communication-only completion time is 49.69% lower than CP in this particular configured experiment.

All four ranks report the same completion, wall-time, and communication-time values in the supplied run output.

## What was simulated

Each rank trace contains two ordered collective nodes:

1. Forward AllGather.
2. Backward ReduceScatter, dependent on completion of the forward collective.

The configured collective input buffers were:

| Strategy | Forward AllGather input per rank | Backward ReduceScatter input buffer per rank |
|---|---:|---:|
| CP | 16 MiB | 64 MiB |
| CSBP | 8 MiB | 32 MiB |

The model treats CP as exchanging the combined clean-plus-corrupted K/V representation and CSBP as exchanging clean K/V only. These payload sizes are assumptions encoded by the current communication abstraction. They are not measured byte counters from the physical network.

## Interpretation and limitations

The simulation shows lower communication completion time for the smaller CSBP collective inputs under this Ring configuration. The approximately 50% reduction is consistent with the model using half-sized AllGather and ReduceScatter input buffers for CSBP.

This result is **not yet evidence of a 49.69% reduction in training iteration time**. The current traces:
- contain only the two communication operations;
- serialize forward AllGather before backward ReduceScatter;
- do not include attention compute nodes;
- do not include BP's replicated clean-prefix computation or memory cost;
- do not model communication/computation overlap;
- do not include parameter-gradient synchronization or optimizer work.

The CP trace is a collective-level abstraction of context-parallel K/V exchange, not a kernel-faithful ring-attention implementation. The result should therefore be described as a first communication-model comparison only.

## Next experiment

Build a dependency-aware attention forward/backward workload model with:
- local corrupted-block attention compute;
- clean-context attention compute;
- clean K/V AllGather;
- clean K/V gradient accumulation and ReduceScatter;
- BP clean-prefix compute and memory accounting;
- controlled serialized and overlapped schedules.

Then compare CP, BP, and CSBP under identical compute assumptions. Only after that should topology-aware rank placement and alternative collective algorithms be evaluated.

## Provenance

The cycle counts were transcribed from the terminal output supplied for the CP and CSBP runs. Preserve the raw simulator logs alongside future experiment artefacts where possible.
