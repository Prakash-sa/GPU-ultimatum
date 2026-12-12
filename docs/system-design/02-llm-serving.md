# 2. LLM serving

![LLM serving](../assets/excalidraw/sd-llm-serving.png)

*Editable: [sd-llm-serving.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/sd-llm-serving.excalidraw)*

## Requirements

- Serve a 70B chat model (80 layers, 8 KV heads, head_dim 128) to 100 requests/s at peak.
- Average prompt 1,000 tokens, average answer 500 tokens, streamed.
- SLOs: time to first token (TTFT) under 1 s at p95; inter-token latency (ITL) under 50 ms.

## Estimates

| Quantity | Value | How |
|---|---|---|
| weights (bf16) | 140 GB | needs TP across 2+ GPUs; TP=8 on one node |
| KV cache | **0.3125 MiB per token** | 2 × 80 × 8 × 128 × 2 B (GQA keeps it small) |
| decode step, batch 64, 2k context | **≥ 6.83 ms** | (140 GB + 64 × 2048 × 0.3125 MiB) ÷ (8 × 3.35 TB/s) |
| decode throughput per replica | ≤ 9,375 tokens/s | 64 ÷ 6.83 ms; plan for ~50 % of that |
| decode load | 50,000 tokens/s | 100 req/s × 500 tokens |
| decode replicas | **11 × TP=8 = 88 GPUs** | 50,000 ÷ (9,375 × 0.5) |
| prefill compute | **~28 GPUs** | 100 × 1,000 tokens × 2 × 70e9 FLOPs ÷ (989e12 × 0.5) |

The ITL target sets the largest batch: 6.83 ms at batch 64 is well under 50 ms, so batch
can grow until the KV cache fills memory or ITL approaches the SLO.

## High-level design

- **API gateway:** authentication, rate limits per tenant, streaming over SSE or gRPC.
- **Router:** sends requests that share a prefix (a system prompt, a conversation) to the
  replica that has it cached; otherwise least-loaded by queued tokens.
- **Prefill pool:** compute-bound; batches prompts; writes the KV cache.
- **Decode pool:** memory-bound; **continuous batching** adds and removes sequences at
  every step instead of waiting for a whole batch to finish.
- **KV cache manager:** paged blocks (as in vLLM's PagedAttention) so a sequence only holds
  memory for tokens it has; shared blocks for common prefixes.
- **Autoscaler:** scales each pool on its own signal: queue depth and TTFT for prefill,
  KV-cache occupancy and ITL for decode.

## Deep dives

**Why split prefill and decode?** On the same GPU a long prefill stalls every decoding
sequence for its duration, which spikes ITL. Separate pools let each run at its own batch
size and parallelism. The cost is moving the KV cache: 1,000 tokens × 0.3125 MiB ≈ 0.33
GB per request over NVLink or RDMA. The simpler alternative is **chunked prefill**: split
prompts into chunks and mix them into decode batches on the same GPUs.

**Making decode cheaper (fewer bytes per token):** int8 or fp8 weights halve the 140 GB read
every step; int4 quarters it. Speculative decoding verifies several draft tokens per big-model
step. CUDA graphs remove launch overhead at small batch ([inference page](../ml/08-inference.md)).

**KV-cache memory is the batch limit.** Per replica: 8 × 80 GB = 640 GB, minus 140 GB of
weights, leaves ~500 GB, or about 1.5 M tokens of cache: e.g. 64 sequences of ~23k tokens, or
~740 of 2k. Paging and prefix sharing decide how close to that you get.

## Failure modes and trade-offs

| Risk / choice | Handling |
|---|---|
| a replica dies mid-stream | the gateway retries on another replica from the prompt plus the tokens already sent |
| traffic spike | queue with a TTFT budget, shed or downgrade (smaller model) beyond it |
| long-context requests | separate pool or admission limit: one 100k-token request holds ~33 GB of cache |
| bigger batch | more tokens/s per GPU, higher ITL |
| quantization | fewer GPUs, small quality risk: evaluate per model |
