# Collective algorithm comparison for block-diffusion attention

## Objective

The prior physical-network sensitivity experiment showed that the physical Ring and FullyConnected topologies had equal results when the workload used Ring collectives. This follow-up keeps the physical Ring network fixed and varies the native collective algorithm used for the CSBP AllGather and ReduceScatter.

This isolates the collective implementation as the changed variable.

## Fixed workload and network

- Workload: 16K CSBP overlap trace prefix.
- Four simulated ranks.
- Physical network: `Ring_4npus.yml`.
- 50 GB/s link bandwidth and 500 ns link latency.
- Same remote-memory configuration.
- Same Chakra trace files and collective payloads.
- Same compute durations and dependencies.

## Configurations

The four system-configuration files in this directory compare:

| Variant | AllGather | ReduceScatter |
|---|---|---|
| `ring_allgather_ring_reducescatter.json` | Ring | Ring |
| `halving_doubling_both.json` | Halving-Doubling | Halving-Doubling |
| `halving_doubling_allgather.json` | Halving-Doubling | Ring |
| `halving_doubling_reducescatter.json` | Ring | Halving-Doubling |

ASTRA-Sim's pinned collective implementation lookup explicitly recognises `ring` and `halvingDoubling` for native collectives. The Halving-Doubling implementation uses log2 stages; four ranks satisfy its power-of-two assumption for this experiment.

## Run

Use the same CSBP overlap workload prefix for all four runs:

`/tmp/block-diffusion-16k/generated/traces/context_sharded_block_parallelism/overlap/context_sharded_block_parallelism_overlap`

Use the congestion-aware executable and physical Ring network for every run. Change only the system configuration file. Store logs separately for each variant.

## Metrics

Record:
- maximum rank completion time (makespan);
- communication time;
- exposed communication time;
- per-rank completion time.

The Ring/Ring variant should reproduce the existing Ring baseline (3,882,676 cycles). If it does not, first investigate whether the workload, system configuration, or executable differs.

## Interpretation

Compare the two mixed variants to identify whether AllGather or ReduceScatter benefits more from Halving-Doubling under the same physical Ring network. Compare Halving-Doubling for both collectives against Ring for both.

This experiment evaluates native collective choice on the analytical model. It is not a physical hardware benchmark and not a complete training iteration.


## First ASTRA-Sim results

All four variants completed on the same 16K CSBP-overlap workload, four-rank physical Ring network, 50 GB/s links and 500 ns link latency. The only changed input was the native AllGather and ReduceScatter algorithm in the system configuration.

| AllGather | ReduceScatter | Makespan | Communication time | Exposed communication |
|---|---|---:|---:|---:|
| Ring | Ring | 3,882,676 | 1,981,676 | 1,729,676 |
| Halving-Doubling | Ring | 4,195,136 | 2,294,136 | 2,042,136 |
| Ring | Halving-Doubling | 4,132,232 | 2,231,232 | 1,979,232 |
| Halving-Doubling | Halving-Doubling | 4,444,692 | 2,543,692 | 2,291,692 |

All four ranks reported identical completion times for each configuration.

### Comparison with Ring/Ring

| Variant | Additional cycles | Makespan increase |
|---|---:|---:|
| Halving-Doubling AllGather only | 312,460 | 8.05% |
| Halving-Doubling ReduceScatter only | 249,556 | 6.43% |
| Halving-Doubling for both | 562,016 | 14.47% |

### Initial interpretation

- Ring/Ring is the fastest configuration for this four-rank workload.
- Replacing only AllGather with Halving-Doubling increases makespan by 312,460 cycles.
- Replacing only ReduceScatter with Halving-Doubling increases makespan by 249,556 cycles.
- Replacing both increases makespan by 562,016 cycles.
- In this run, Halving-Doubling performs worse than Ring for both collectives under the selected physical Ring network and workload sizes.

This does not establish that Ring is universally better. The result is specific to four ranks, the 16K clean-context payload, the analytical Ring network, and ASTRA-Sim's native implementations. It motivates testing more ranks and larger payloads before drawing a broader algorithm-selection conclusion.

### Next experiment: 8K vs 16K message-size sensitivity

Before changing the rank count, repeat the four collective configurations on the existing 8K CSBP-overlap workload. This changes message size while keeping the number of ranks and physical network fixed.

Use the existing 8K workload prefix:
`/tmp/block-diffusion-three-way/generated/traces/context_sharded_block_parallelism/overlap/context_sharded_block_parallelism_overlap`

Expected CSBP collective input sizes for the 8K trace:
- AllGather input per rank: 8 MiB.
- ReduceScatter input buffer per rank: 32 MiB.

For 16K, the respective inputs were 16 MiB and 64 MiB. The same four system configuration files and physical Ring network must be used. Store the 8K logs separately from the 16K logs.

Compare Ring/Ring, Halving-Doubling/Ring, Ring/Halving-Doubling, and Halving-Doubling/Halving-Doubling across both payload sizes. This will show whether the preferred collective choice changes with message size. Only after this test should we increase the rank count, regenerating matched traces and configurations for that rank count.


## 8K message-size sensitivity results

The 8K CSBP-overlap workload was run with the same four collective configurations on the four-rank physical Ring network.

| AllGather | ReduceScatter | Makespan | Communication time | Exposed communication |
|---|---|---:|---:|---:|
| Ring | Ring | 1,481,968 | 996,968 | 933,968 |
| Halving-Doubling | Ring | 1,638,180 | 1,153,180 | 1,090,180 |
| Ring | Halving-Doubling | 1,606,740 | 1,121,740 | 1,058,740 |
| Halving-Doubling | Halving-Doubling | 1,762,952 | 1,277,952 | 1,214,952 |

The Ring/Ring row uses the previously recorded 8K CSBP-overlap result. The newly supplied terminal screenshot shows the three Halving-Doubling rows and the `ring_both.log` heading, but does not show the Ring/Ring statistics. Re-check `/tmp/block-diffusion-collectives/8k-results/ring_both.log` before treating the 8K baseline as re-run and independently confirmed in this sweep.

### Comparison with the 8K Ring/Ring baseline

| Variant | Additional cycles | Makespan increase |
|---|---:|---:|
| Halving-Doubling AllGather only | 156,212 | 10.54% |
| Halving-Doubling ReduceScatter only | 124,772 | 8.42% |
| Halving-Doubling for both | 280,984 | 18.96% |

### Interpretation

- Ring/Ring is the best observed configuration at 8K as well as 16K.
- At both message sizes, replacing either Ring collective with Halving-Doubling increased simulated completion time in this four-rank Ring-network setup.
- Halving-Doubling ReduceScatter has a smaller penalty than Halving-Doubling AllGather in this experiment.
- Using Halving-Doubling for both collectives gives the largest penalty.
- These results are specific to this four-rank topology, workload trace, collective input sizes, and analytical implementation. They do not prove Ring is always best at other GPU counts or network designs.

### Next step

Proceed to the GPU/block placement study using the existing dual-end and a deliberately defined alternative block assignment. First quantify per-rank attention work and K/V memory for each placement. Then generate matched traces and compare makespan and communication without changing the physical topology or collective algorithms.


### 8K result note

The three Halving-Doubling runs shown in the 8K terminal output were:

| AllGather | ReduceScatter | Makespan | Communication time |
|---|---|---:|---:|
| Halving-Doubling | Ring | 1,638,180 | 1,153,180 |
| Ring | Halving-Doubling | 1,606,740 | 1,121,740 |
| Halving-Doubling | Halving-Doubling | 1,762,952 | 1,277,952 |

The comparison baseline is the previously recorded 8K CSBP-overlap Ring/Ring run: 1,481,968 cycles makespan and 996,968 cycles communication time. The supplied screenshot shows the `ring_both.log` heading but no Ring/Ring statistics below it, so the Ring/Ring case should be re-run or its saved log checked to independently confirm the control in this sweep.

Against the recorded Ring/Ring baseline, the completion-time increases are 10.54%, 8.42%, and 18.96%, respectively. This agrees in direction with the 16K sweep: Ring/Ring is currently the best observed configuration at both sequence lengths, but the 8K control needs log verification.



## Verified 8K Ring/Ring control

The Ring/Ring control was rerun on the 8K CSBP-overlap workload after the original `ring_both.log` was found to contain no result. The subsequent terminal output confirms all four ranks completed at 1,481,968 cycles, with 996,968 communication cycles and 933,968 exposed communication cycles. This confirms the control value used in the 8K comparison table.
