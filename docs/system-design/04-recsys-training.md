# 4. Recommendation model training

![Recsys training](../assets/excalidraw/sd-recsys.png)

*Editable: [sd-recsys.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/sd-recsys.excalidraw)*

## Requirements

- Train a ranking model (DLRM-style) on billions of user-item interactions per day,
  retrained daily or continuously.
- Sparse features: user IDs, item IDs, categories, with up to a billion rows per table.
- Serve the result with a latency budget of a few milliseconds per request.

## Estimates

| Quantity | Value | How |
|---|---|---|
| one large embedding table | **512 GB** | 1e9 rows × 128 dims × 4 B (fp32) |
| all-to-all per step (forward) | **1.68 GB** | batch 65,536 × 100 features × 128 dims × 2 B (bf16) |
| dense MLP | small (tens of MB) | replicated everywhere |

The tables do not fit on one GPU (and often not on one node), so they are **sharded**:
model parallel for the sparse part, data parallel for the dense part.

## High-level design

- **Embedding shards:** table-wise (whole tables per GPU), row-wise (rows split across GPUs)
  or column-wise, chosen per table by size and access frequency (TorchRec's planner does this).
- **Lookups:** each GPU sends the IDs it needs to the owner of those rows and gets the
  pooled vectors back: an **all-to-all** in forward and backward.
- **Dense part:** feature interaction and MLP towers, replicated with DDP.
- **Features:** an offline store (for training joins) and an online store (for serving)
  built from the same feature definitions, so training and serving agree.

## Deep dives

**The all-to-all is the bottleneck.** 1.68 GB per step in each direction, every GPU talking to
every other, is the hardest pattern for a network ([traffic table](../hpc/02-distributed-training.md#parallelism-strategies-and-the-traffic-they-create)).
Remedies: keep it inside NVLink domains where possible, send bf16 or fp8 vectors,
pipeline the next batch's lookups with this batch's dense compute, and cache or replicate
the hottest rows (access is heavily skewed).

**Optimizer state.** Adam on a 512 GB table would add 1 TB of state. Embedding tables use
row-wise Adagrad or similar (one scalar per row), and the update is fused into the backward
kernel so the gradient for a row never materializes separately (FBGEMM's TBE). The
pooling itself is the [embedding-bag kernel](../kernels/09-embedding-bag.md).

**Freshness.** Continuous training on a stream of new interactions, with periodic
snapshots pushed to serving; new IDs get hashed or added to tables with eviction.

## Trade-offs

| Choice | For | Against |
|---|---|---|
| row-wise sharding | balances huge tables | every lookup crosses GPUs |
| table-wise sharding | simple, fewer messages | imbalance when tables differ in size and traffic |
| fp16/bf16 or int8 embeddings | halves memory and all-to-all bytes | precision for rare rows |
| CPU-hosted tables with a GPU cache | very large tables fit | PCIe-bound lookups on misses |
