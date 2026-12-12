# 1. Training platform for a 70B model

![Training platform](../assets/excalidraw/sd-training-platform.png)

*Editable: [sd-training-platform.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/sd-training-platform.excalidraw)*

## Requirements

- Pre-train a 70B-parameter dense transformer on 2T tokens, then let researchers run
  smaller experiments on the same cluster.
- Finish in about a month; lose as little work as possible to failures.
- Reproducible runs: data version, code and config recorded for every checkpoint.

## Estimates

| Quantity | Value | How |
|---|---|---|
| training FLOPs | 8.4e23 | 6 × 70e9 × 2e12 |
| time on 1024 H100 at 40 % MFU | **24 days** | 8.4e23 ÷ (1024 × 989e12 × 0.4) |
| model state | 1.12 TB | 16 B/param ([page 6](../ml/06-memory.md)); needs sharding |
| checkpoint | **980 GB** | bf16 weights + fp32 master + Adam m, v (14 B/param) |
| checkpoint write at 100 GB/s aggregate | ~10 s | parallel FS or local NVMe then drain |
| job MTBF | **~49 hours** | per-GPU MTBF of ~50,000 h ÷ 1024 GPUs. Assumption based on Llama 3's report: 419 unexpected interruptions in 54 days on 16,384 GPUs |
| checkpoint interval | **~31 min** | Young/Daly: √(2 × 10 s × 49 h) |

## High-level design

- **Compute:** 128 nodes × 8 H100, NVLink inside each node, eight 400 Gb/s NICs per node
  on a rail-optimized, non-blocking InfiniBand or RoCE fabric ([interconnects](../hpc/03-interconnects.md)).
- **Parallelism:** TP=8 inside each node, FSDP (or PP + DP) across nodes
  ([page 13](../ml/13-parallelism-layout.md)). Activation checkpointing per block.
- **Scheduler:** Slurm or Kubernetes with gang scheduling; whole nodes only; topology-aware
  placement so TP groups never straddle nodes ([Slurm](../hpc/07-slurm-and-meta-schedulers.md)).
- **Storage tiers:** object store for datasets and kept checkpoints; parallel filesystem for
  active checkpoints; local NVMe as data cache and first checkpoint stage ([storage](../hpc/04-parallel-storage.md)).
- **Reliability loop:** health checks before and during the job, monitoring, asynchronous
  checkpoints, automatic restart on spare nodes.

## Deep dives

**Failures are routine.** A failure every ~2 days means the job must restart itself:
detect (NCCL timeout, XID error, heartbeat), drain the bad node, take a spare, restart from
the last checkpoint, all without a human. Keep ~2–5 % spare nodes hot. With a 31-minute
interval, each failure costs on average ~15 minutes of recompute plus restart time. Fast
restarts (cached container images, pre-loaded data, DCP resharding) matter as much as
checkpoint speed.

**Asynchronous checkpointing.** Copy the shards to CPU memory (seconds), resume training,
and write to storage in the background (`dcp.async_save`). Each rank writes its own shard,
so write bandwidth scales with nodes. Keep the last few on the parallel FS, copy selected
ones to the object store.

**Stragglers.** One slow GPU slows every collective. Track per-rank step time; a rank
consistently a few % slower is a candidate for draining ([troubleshooting](../hpc/08-troubleshooting.md)).

**Reproducibility.** Every checkpoint records the code commit, config, dataset manifest
version and data-loader position, so a restart continues on exactly the next sample.

## Trade-offs

| Choice | For | Against |
|---|---|---|
| FSDP + TP vs TP + PP + DP | FSDP is simpler, no pipeline bubble | PP sends less across nodes; needed at the largest scale |
| checkpoint more often | less lost work | more I/O and pauses; Young/Daly gives the balance |
| spare nodes | fast recovery | idle capacity (~2–5 %) |
| bigger global batch | more data parallelism, higher MFU | convergence gets worse past the critical batch size |
