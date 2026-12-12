# ML system design

Design write-ups for the systems around GPUs: training platforms, LLM serving, data
pipelines and recommendation training. Each one follows the same steps, starts from
numbers, and has an Excalidraw diagram you can open and edit.

![Approach](../assets/excalidraw/sd-approach.png)

*Every diagram in this section is a real Excalidraw file: open the `.excalidraw` link under
it at [excalidraw.com](https://excalidraw.com) (File → Open) to edit or present it.
Source: [scripts/make_excalidraw_diagrams.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/scripts/make_excalidraw_diagrams.py).*

## Designs

| # | Design | The numbers that drive it |
|---|---|---|
| 1 | [Training platform for a 70B model](01-training-platform.md) | 24 days on 1024 H100s at 40 % MFU; a failure every ~2 days; 980 GB checkpoints |
| 2 | [LLM serving](02-llm-serving.md) | decode is bandwidth-bound: ~6.8 ms per step at TP=8; 88 GPUs for 100 req/s |
| 3 | [Training data pipeline](03-data-pipeline.md) | text needs only ~4 MB/s at training time; the hard part is the offline processing |
| 4 | [Recommendation model training](04-recsys-training.md) | 512 GB embedding tables; 1.7 GB of all-to-all per step |

## The method

| Step | What to produce | Typical GPU-system questions |
|---|---|---|
| 1. Requirements | users, scale, latency/throughput targets, budget, what may fail | training or serving? model size? SLO on TTFT or tokens/s? |
| 2. Estimates | FLOPs, bytes, GPU count, storage, bandwidth | 6·N·D training FLOPs; 16 B/param; KV bytes per token; decode = bytes/bandwidth |
| 3. API and data | interfaces, schemas, storage choice | streaming tokens, job specs, dataset manifests, checkpoint format |
| 4. High-level design | the diagram | which pools of machines, which network, which storage tier |
| 5. Deep dives | the 2–3 hardest parts | parallelism layout, batching scheduler, checkpoint/restart, sharding |
| 6. Trade-offs | bottlenecks, failure modes, what you'd change at 10× | cost vs latency, memory vs bandwidth, consistency vs speed |

All numbers on these pages are computed in [capacity.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/system-design/src/capacity.py)
and checked in [the tests](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_distributed.py). They are estimates from
stated assumptions and spec-sheet peaks, not measurements.

Related: [ML optimization](../ml/index.md), [HPC infrastructure](../hpc/index.md),
[GPU spec sheets](../gpu-spec-sheets.md).
