"""CPU tests for the claims on the ML optimization pages that can be checked without a GPU.

    docker run --rm -v "$PWD":/w -w /w cuda-cpu-test python tests/ml/test_ml.py

Speed is not tested here (no GPU); these check that each technique leaves the maths
unchanged, or changes it only as the page says, and that the memory numbers add up.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "ml" / "src"))
import memory_calc as mc                                    # noqa: E402
import optimized_step as ops                                # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {detail}")
    if not ok:
        FAILED.append(name)


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_memory_numbers():
    gb = lambda s: mc.train_bytes_per_gpu(7e9, 8, s) / 1e9
    check("7B DDP model state = 112 GB", abs(gb("ddp") - 112) < 1e-6, f"{gb('ddp'):.1f}")
    check("7B ZeRO-1 / 8 GPUs = 38.5 GB", abs(gb("zero1") - 38.5) < 1e-6, f"{gb('zero1'):.2f}")
    check("7B ZeRO-2 / 8 GPUs = 26.25 GB", abs(gb("zero2") - 26.25) < 1e-6, f"{gb('zero2'):.2f}")
    check("7B FSDP / 8 GPUs = 14 GB", abs(gb("fsdp") - 14) < 1e-6, f"{gb('fsdp'):.2f}")
    per_tok = mc.kv_cache_bytes(32, 32, 128, 1)
    check("Llama-2-7B KV cache = 0.5 MiB/token", per_tok == 2**19, f"{per_tok} B")
    check("4096 tokens = 2 GiB", mc.kv_cache_bytes(32, 32, 128, 4096) == 2 * 2**30)
    check("decode batch 1 = 1 FLOP/B (bf16)", mc.decode_intensity(1) == 1.0)


def test_checkpoint_same_grads():
    x = torch.randint(0, 1000, (4, 32))
    out = []
    for ckpt in (False, True):
        m, _, _ = ops.make(compile_model=False, ckpt=ckpt, seed=1)
        F.cross_entropy(m(x).flatten(0, 1), x.flatten()).backward()
        out.append(grads(m))
    err = (out[0] - out[1]).abs().max().item()
    check("activation checkpointing: same gradients", err < 1e-6, f"max diff {err:.1e}")


def test_accumulation_equals_big_batch():
    x = torch.randint(0, 1000, (8, 32))
    out = []
    for accum in (1, 4):
        m, _, _ = ops.make(compile_model=False, seed=2)
        for xm in x.chunk(accum):
            (F.cross_entropy(m(xm).flatten(0, 1), xm.flatten()) / accum).backward()
        out.append(grads(m))
    err = (out[0] - out[1]).abs().max().item()
    check("4 micro-batches of 2 = one batch of 8 (gradients)", err < 1e-5, f"max diff {err:.1e}")


def test_sdpa_matches_manual():
    q, k, v = (torch.randn(2, 4, 64, 32) for _ in range(3))
    s = (q @ k.transpose(-1, -2)) / 32 ** 0.5
    s = s.masked_fill(torch.ones(64, 64, dtype=torch.bool).triu(1), float("-inf"))
    want = s.softmax(-1) @ v
    err = (F.scaled_dot_product_attention(q, k, v, is_causal=True) - want).abs().max().item()
    check("SDPA(is_causal) = softmax(QK^T/sqrt(d) + mask) V", err < 1e-5, f"max diff {err:.1e}")


def test_compile_matches_eager():
    m, cm, _ = ops.make(compile_model=True, seed=3)
    x = torch.randint(0, 1000, (4, 32))
    with torch.no_grad():
        err = (cm(x) - m(x)).abs().max().item()
    check("torch.compile output = eager output", err < 1e-4, f"max diff {err:.1e}")
    import torch._dynamo as dynamo

    def breaks(x):
        y = x.sin()
        print("side effect")                                # a graph break
        return y.cos()
    n = dynamo.explain(breaks)(torch.randn(8)).graph_break_count
    check("print() inside a compiled function = 1 graph break", n == 1, f"{n}")


def test_bf16_autocast():
    a, b = torch.randn(64, 64), torch.randn(64, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        c = a @ b
        s = c.float().softmax(-1)
    rel = ((c.float() - a @ b).norm() / (a @ b).norm()).item()
    check("autocast: matmul runs in bf16", c.dtype == torch.bfloat16, str(c.dtype))
    check("bf16 matmul relative error ~1e-3, not 1e-7", 1e-4 < rel < 1e-2, f"{rel:.1e}")
    check("bf16 keeps fp32's range (1e38 finite), fp16 does not",
          torch.tensor(1e38).bfloat16().isfinite().item() and not torch.tensor(1e38).half().isfinite().item())
    big = torch.tensor(70000.0)
    check("fp16 overflows at 65504: why fp16 needs a GradScaler", not big.half().isfinite().item())
    tiny = torch.tensor(1e-8)
    check("fp16 flushes 1e-8 to 0 (gradient underflow)", tiny.half().item() == 0.0 and tiny.bfloat16().item() != 0.0)
    del s


def test_foreach_adamw_same_update():
    out = []
    for foreach in (False, True):
        m, _, _ = ops.make(compile_model=False, seed=4)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, foreach=foreach)
        x = torch.randint(0, 1000, (4, 32))
        for _ in range(3):
            F.cross_entropy(m(x).flatten(0, 1), x.flatten()).backward()
            opt.step()
            opt.zero_grad()
        out.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    err = (out[0] - out[1]).abs().max().item()
    check("AdamW foreach (multi-tensor) = per-parameter loop", err < 1e-6, f"max diff {err:.1e}")


def test_channels_last_same_result():
    conv = torch.nn.Conv2d(16, 32, 3, padding=1)
    x = torch.randn(4, 16, 28, 28)
    want = conv(x)
    got = conv.to(memory_format=torch.channels_last)(x.to(memory_format=torch.channels_last))
    err = (got - want).abs().max().item()
    check("channels_last conv: same values, NHWC strides",
          err < 1e-4 and got.is_contiguous(memory_format=torch.channels_last), f"max diff {err:.1e}")


def test_vocab_padding():
    m, _, _ = ops.make(compile_model=False, seed=5)
    check("vocab 1000 padded to 1024 (multiple of 64)", m.head.out_features == 1024)


def test_training_runs():
    model, step_model, opt = ops.make(compile_model=True, seed=6)
    x = torch.randint(0, 1000, (8, 64))
    batch = (x, x.roll(-1, 1))
    losses = [ops.train_step(step_model, opt, batch, accum=2).item() for _ in range(15)]
    check("optimized_step: compiled + bf16 + accum trains", losses[-1] < losses[0] - 0.5,
          f"{losses[0]:.2f} -> {losses[-1]:.2f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            f()
    print(f"\n{len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)
