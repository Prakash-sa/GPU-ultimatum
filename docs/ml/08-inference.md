# 8. Inference

![Decode roofline](../assets/img/ml/decode-roofline.png)

An LLM generates in two phases. **Prefill** runs the whole prompt at once: big matmuls,
compute-bound. **Decode** generates one token per sequence per step: every weight is read
from HBM to do 2 FLOPs per sequence in the batch. With bf16 weights that is about
`batch` FLOPs per byte, far left of the H100's ridge (~295 FLOP/B). So decode speed is
set by bytes read, and every inference optimization either reads fewer bytes or uses
each byte for more sequences.

| Technique | What it does |
|---|---|
| `torch.inference_mode()` | no autograd bookkeeping at all (stronger than `no_grad`) |
| **KV cache** | keep K and V of past tokens instead of recomputing them: 0.5 MiB per token for Llama-2-7B in fp16 (2 GiB per 4096-token sequence) |
| **GQA / MQA** | share K/V heads: 8 KV heads instead of 32 cut the cache 4× (0.5 GiB per sequence) |
| **batching** (continuous / in-flight) | more sequences per weight read: intensity rises ~linearly with batch until the ridge |
| **paged KV cache** (vLLM) | allocate the cache in pages so memory isn't reserved for the maximum length |
| **weight-only quantization** | int8 halves and int4 quarters the bytes per weight: direct speed-up for decode ([int8 kernel](../kernels/08-int8-quant.md)) |
| **FP8** (H100) | weights and activations in 8 bits: helps prefill (compute) and decode (bytes) |
| **CUDA graphs** | decode at small batch is launch-bound: `torch.compile(mode="reduce-overhead")` with a static KV cache |
| **speculative decoding** | a small draft model proposes k tokens, the big model checks them in one pass |

```python
model.eval()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model.generate(ids, max_new_tokens=256)        # or a serving engine: vLLM, TensorRT-LLM, SGLang
```

**KV-cache size** = 2 (K and V) × layers × KV heads × head_dim × tokens × batch × bytes.
At batch 64 and 4096 tokens, Llama-2-7B's cache (128 GiB in fp16) is ~10× the weights (13.5 GB): at
large batch, the cache, not the model, is what fills the GPU.

For non-LLM models (vision, recommendation) the training rules apply: bf16/fp16, fused
kernels, `channels_last`, `torch.compile`, and large enough batches; or export to
TensorRT for a fixed deployment target.
