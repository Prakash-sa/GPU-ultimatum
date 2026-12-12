"""Back-of-envelope numbers for the system design pages.

    python docs/system-design/src/capacity.py

Every number quoted on those pages is computed here and checked in
tests/ml/test_distributed.py. Inputs are stated assumptions, not measurements.
"""
import math

H100_BF16 = 989e12          # dense FLOP/s, spec sheet
H100_HBM = 3.35e12          # B/s
DAY = 86400


def train_days(params, tokens, gpus, mfu, peak=H100_BF16):
    """Transformer training time: FLOPs ~ 6 * params * tokens."""
    return 6 * params * tokens / (gpus * peak * mfu) / DAY


def checkpoint_bytes(params, weight_bytes=2, optim_bytes=12):
    """bf16 weights + fp32 master, Adam m and v (gradients are not saved)."""
    return params * (weight_bytes + optim_bytes)


def young_daly_interval(checkpoint_seconds, mtbf_seconds):
    """Checkpoint interval that minimises expected lost work: sqrt(2 * C * MTBF)."""
    return math.sqrt(2 * checkpoint_seconds * mtbf_seconds)


def job_mtbf_hours(gpu_mtbf_hours, gpus):
    """Failures are roughly independent, so the job fails N times as often."""
    return gpu_mtbf_hours / gpus


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per


def decode_step_seconds(weight_bytes, batch, context, kv_per_token, gpus, hbm=H100_HBM, efficiency=1.0):
    """Lower bound for one decode step: read all weights once plus every sequence's KV
    cache, spread over `gpus` (tensor parallel), at `efficiency` of peak bandwidth."""
    return (weight_bytes + batch * context * kv_per_token) / (gpus * hbm * efficiency)


def decode_replicas(req_per_s, out_tokens, tokens_per_s_per_replica, efficiency):
    """Replicas to serve the decode load, at a fraction of the bandwidth upper bound."""
    return math.ceil(req_per_s * out_tokens / (tokens_per_s_per_replica * efficiency))


def prefill_gpus(req_per_s, prompt_tokens, params, mfu, peak=H100_BF16):
    """GPUs for prefill: 2 * params FLOPs per prompt token (forward only)."""
    return req_per_s * prompt_tokens * 2 * params / (peak * mfu)


def loader_bytes_per_s(total_tokens, days, bytes_per_token=4):
    """Input bandwidth a text-LLM training run needs from storage."""
    return total_tokens / (days * DAY) * bytes_per_token


def embedding_table_bytes(rows, dim, bytes_per=4):
    return rows * dim * bytes_per


def all_to_all_bytes(batch, features, dim, bytes_per=2):
    """Pooled embedding vectors exchanged per step, forward direction."""
    return batch * features * dim * bytes_per


if __name__ == "__main__":
    d = train_days(70e9, 2e12, 1024, 0.40)
    print(f"70B on 2T tokens, 1024 H100 at 40% MFU: {d:.1f} days")
    cb = checkpoint_bytes(70e9)
    print(f"checkpoint: {cb / 1e9:.0f} GB; at 100 GB/s aggregate: {cb / 100e9:.0f} s")
    mtbf = job_mtbf_hours(50_000, 1024)
    print(f"job MTBF with a 50,000 h per-GPU MTBF: {mtbf:.1f} h")
    iv = young_daly_interval(cb / 100e9, mtbf * 3600)
    print(f"Young/Daly interval: {iv / 60:.0f} min")
    kv = kv_bytes_per_token(80, 8, 128)
    print(f"70B (80 layers, 8 KV heads, d=128) KV cache: {kv / 2**20:.4f} MiB/token")
    t1 = decode_step_seconds(140e9, 64, 0, kv, 8)
    t2 = decode_step_seconds(140e9, 64, 2048, kv, 8)
    print(f"decode step, TP=8, batch 64: weights only {t1 * 1e3:.2f} ms; + 2048-token KV {t2 * 1e3:.2f} ms "
          f"-> {64 / t2:,.0f} tokens/s upper bound")
    r = decode_replicas(100, 500, 64 / t2, 0.5)
    print(f"100 req/s x 500 output tokens at 50% of that bound: {r} TP=8 replicas = {8 * r} GPUs")
    print(f"prefill, 1000-token prompts at 50% MFU: {prefill_gpus(100, 1000, 70e9, 0.5):.1f} GPUs")
    print(f"loader for 2T tokens in 24 days: {loader_bytes_per_s(2e12, 24) / 1e6:.1f} MB/s in total")
    print(f"1B x 128 fp32 embedding table: {embedding_table_bytes(1e9, 128) / 1e9:.0f} GB")
    print(f"all-to-all, batch 65536 x 100 features x 128 dim bf16: {all_to_all_bytes(65536, 100, 128) / 1e9:.2f} GB/step")
