"""Back-of-envelope GPU memory for training and inference.

    python docs/ml/src/memory_calc.py            # prints the tables used on the memory and inference pages

Training state per parameter with mixed-precision Adam (the ZeRO paper's accounting):
bf16 weights (2 B) + bf16 gradients (2 B) + fp32 master weights, Adam m and v (4 + 4 + 4 B)
= 16 B. Activations are extra and depend on batch, sequence length and checkpointing.
"""

WEIGHTS, GRADS, OPTIM = 2, 2, 12          # bytes per parameter


def train_bytes_per_gpu(n_params, n_gpus=1, strategy="ddp"):
    """Model state (no activations) held by each GPU."""
    w, g, o = WEIGHTS, GRADS, OPTIM
    shard = {
        "ddp":   (w, g, o),                               # everything replicated
        "zero1": (w, g, o / n_gpus),                      # optimizer state sharded
        "zero2": (w, g / n_gpus, o / n_gpus),             # + gradients sharded
        "fsdp":  (w / n_gpus, g / n_gpus, o / n_gpus),    # ZeRO-3: + weights sharded
    }[strategy]
    return n_params * sum(shard)


def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch=1, bytes_per=2):
    """K and V for every layer, head and token."""
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per


def decode_intensity(batch, bytes_per_weight=2):
    """FLOPs per byte of weights read in one decode step: 2 FLOPs (multiply-add) per
    weight per sequence, and each weight is read once for the whole batch."""
    return 2 * batch / bytes_per_weight


GB = 1e9

if __name__ == "__main__":
    n = 7e9
    print("7B model, mixed-precision Adam, model state per GPU (no activations):")
    for s in ["ddp", "zero1", "zero2", "fsdp"]:
        print(f"  {s:6s} on 8 GPUs: {train_bytes_per_gpu(n, 8, s) / GB:6.1f} GB")
    per_tok = kv_cache_bytes(32, 32, 128, 1)
    print(f"\nLlama-2-7B KV cache (32 layers, 32 KV heads, d=128, fp16): {per_tok / 2**20:.2f} MiB per token")
    print(f"  4096 tokens: {kv_cache_bytes(32, 32, 128, 4096) / 2**30:.1f} GiB per sequence")
    print(f"  with 8 KV heads (GQA): {kv_cache_bytes(32, 8, 128, 4096) / 2**30:.2f} GiB per sequence")
    print(f"\nDecode intensity, bf16 weights: batch 1 -> {decode_intensity(1):.0f} FLOP/B, "
          f"batch 64 -> {decode_intensity(64):.0f} FLOP/B; H100 ridge ~ 989e12/3.35e12 = {989/3.35:.0f} FLOP/B")
