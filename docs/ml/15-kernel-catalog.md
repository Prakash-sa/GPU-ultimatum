# 15. Custom kernel catalog for a transformer

![Fused transformer block](../assets/excalidraw/transformer-fused.png)

*Editable diagram: [transformer-fused.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/transformer-fused.excalidraw).*

Where the time goes in an LLM training step, and the fused kernel that replaces each
group of eager ops. Use a library kernel when one exists. The "write it yourself"
column links to a tested implementation in this repo that shows how it works.

| Op group | Why eager is slow | Library kernel | Write it yourself |
|---|---|---|---|
| residual add + RMSNorm / LayerNorm | 3–5 passes over activations | Liger, Apex, Transformer Engine, `torch.compile` | [LeetGPU 8](../leetgpu/08-fused-residual-rms-norm.md), [7](../leetgpu/07-layer-norm.md) |
| norm backward | row + column reductions | same | [LeetGPU 19](../leetgpu/19-rms-norm-backward.md), [20](../leetgpu/20-layer-norm-backward.md) |
| QKV / MLP GEMMs | compute-bound: precision and shape matter | cuBLAS(Lt), CUTLASS, TE FP8 | [LeetGPU 9](../leetgpu/09-gemm.md), [Hopper WGMMA](../h100/06-wgmma-part-1.md) |
| GEMM + bias + activation epilogue | an extra pass for the activation | cuBLASLt epilogues, `torch.compile` | [LeetGPU 17](../leetgpu/17-fused-layernorm-linear-gelu.md) |
| RoPE | elementwise on q and k, often unfused | Liger, FlashAttention's rotary | [kernel 2](../kernels/02-rope.md) |
| attention | N × N scores in HBM | FlashAttention 2/3, cuDNN, SDPA | [LeetGPU 18](../leetgpu/18-softmax-attention.md) |
| SwiGLU / GELU MLP activation | 3 passes over the 4×-wide hidden state | Liger, `torch.compile` | [kernel 1](../kernels/01-activations.md) |
| logits + cross-entropy | fp32 logits = batch × seq × vocab × 4 bytes | Liger fused linear cross-entropy | [kernel 3](../kernels/03-cross-entropy.md) |
| AdamW | several kernels per parameter tensor | `fused=True`, Apex FusedAdam | multi-tensor apply (page 5) |
| dropout | stores a mask | Philox regenerated in backward | [kernel 7](../kernels/07-dropout.md) |
| quantized inference GEMM | dequantize then multiply | Marlin, torchao, bitsandbytes, TensorRT-LLM | [kernel 8](../kernels/08-int8-quant.md) |
| MoE routing | top-k, sort and scatter of tokens | MegaBlocks, grouped GEMM | [top-k](../kernels/04-topk.md), [radix sort](../kernels/06-radix-sort.md) |
| embedding bag (recsys) | gather + sum per bag | FBGEMM TBE (TorchRec) | [kernel 9](../kernels/09-embedding-bag.md) |

## How much fusion buys: count the bytes

For a memory-bound op group, time ≈ bytes moved ÷ bandwidth. Example: the logits for
batch 8 × sequence 4096 × vocab 128k in fp32 are 8 × 4096 × 128,000 × 4 B ≈ 16.8 GB,
written and read back. A fused linear + cross-entropy computes the loss in chunks and never
stores them. At 3.35 TB/s each pass over 16.8 GB is ~5 ms, so skipping the write and the
read-back saves ~10 ms per step, and 16.8 GB of memory.

## Order of attack

1. `torch.compile` the model and profile: whatever it fused is done.
2. Swap in the library kernels for attention, cross-entropy and the optimizer.
3. Only for the op that still dominates: write a kernel ([page 14](14-custom-ops.md)),
   prove it matches PyTorch, benchmark on real shapes, and register it as an op.
