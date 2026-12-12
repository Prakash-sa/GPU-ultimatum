# 3. Training data pipeline

![Data pipeline](../assets/excalidraw/sd-data-pipeline.png)

*Editable: [sd-data-pipeline.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/sd-data-pipeline.excalidraw)*

## Requirements

- Turn tens of TB of raw text and code into a deduplicated, filtered, tokenized dataset
  of ~2T tokens.
- Feed 1024 GPUs during training without them ever waiting.
- Versioned and reproducible: a checkpoint names the exact data it has seen.

## Estimates

| Quantity | Value | How |
|---|---|---|
| tokenized dataset | ~8 TB | 2T tokens × 4 bytes (uint32 ids; uint16 if the vocab is < 65,536) |
| read rate during training | **~3.9 MB/s in total** | 2T tokens × 4 B ÷ 24 days |
| per GPU | ~4 KB/s | trivially small |

Text training is **not** I/O-bound at training time. The work is offline: deduplication
and filtering over the raw corpus, which is many times larger than the result. (Images,
video and audio are different: decoded pixels per step can saturate CPUs and storage, so
there the loader and decode path are the deep dive, see [page 2](../ml/02-input-and-sync.md).)

## High-level design

1. **Ingest:** pull sources into the object store with a manifest (source, licence, date).
2. **Deduplicate:** exact (hashes) and near-duplicate (MinHash + LSH) at document level.
3. **Filter:** language ID, quality classifiers, PII scrubbing, decontamination against eval sets.
4. **Tokenize and pack:** concatenate documents with separators into fixed-length sequences,
   so no compute is wasted on padding.
5. **Shard:** a few hundred MB per shard (Parquet, WebDataset tar or raw token arrays), so
   loaders read large sequential objects ([file formats](../hpc/05-file-formats-compression.md)).
6. **Version:** an immutable manifest per dataset version: shard list, checksums, mixture weights.

Steps 1–5 are batch jobs on CPU clusters (Spark, Ray Data). At training time each node
caches its assigned shards on local NVMe and streams from there.

## Deep dives

**Exact resume.** The loader's state (shard index, offset, shuffle-buffer RNG) is saved in
every checkpoint. After a restart the model sees exactly the samples it would have seen,
which keeps runs reproducible and avoids repeating or skipping data.

**Mixture control.** Sampling weights per source (web, code, books, maths) live in the
manifest, so researchers can change the mixture without rewriting shards.

**Shuffling at scale.** Global shuffle once offline (by shard assignment), plus a local
shuffle buffer in each loader, gives near-random order without random reads.

## Trade-offs

| Choice | For | Against |
|---|---|---|
| pre-tokenize offline | zero tokenizer CPU at training time | re-run when the tokenizer changes |
| tokenize on the fly | flexible | CPU cost on every node, harder exact resume |
| aggressive near-dedup | better quality, less memorization | compute-heavy; may drop legitimate repeats |
| many small shards | fine-grained balancing | metadata load on the filesystem ([small files](../hpc/04-parallel-storage.md)) |
