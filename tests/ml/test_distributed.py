"""CPU tests for the distributed-training, custom-op and system-design pages.

    docker run --rm -v "$PWD":/w -w /w cuda-cpu-test python tests/ml/test_distributed.py

Distributed runs use 2 processes with the gloo backend; DeepSpeed is not installed in the
test image, so its page has no tests. The Triton path of the custom op needs a CUDA GPU
and is not exercised here.
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "ml" / "src"))
sys.path.insert(0, str(ROOT / "docs" / "system-design" / "src"))
import capacity as cap                                      # noqa: E402
import custom_op                                            # noqa: E402
import distributed_demo as dd                               # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name:62s} {detail}")
    if not ok:
        FAILED.append(name)


def test_custom_op():
    x, b = torch.randn(8, 16), torch.randn(16)
    err = (custom_op.bias_gelu(x, b) - custom_op._reference(x, b)).abs().max().item()
    check("bias_gelu = gelu_tanh(x + b)", err == 0.0, f"{err:.1e}")
    xd = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    bd = torch.randn(6, dtype=torch.float64, requires_grad=True)
    check("analytic backward passes gradcheck (float64)",
          torch.autograd.gradcheck(custom_op.bias_gelu, (xd, bd)))
    try:
        torch.library.opcheck(custom_op.bias_gelu, (torch.randn(4, 8, requires_grad=True), torch.randn(8, requires_grad=True)))
        ok = True
    except Exception as e:                                    # noqa: BLE001
        ok, msg = False, str(e)[:80]
    check("torch.library.opcheck (schema, fake, autograd, compile)", ok)
    import torch._dynamo as dynamo
    n = dynamo.explain(lambda x, b: custom_op.bias_gelu(x, b) * 2)(x, b).graph_break_count
    check("custom op inside torch.compile: 0 graph breaks", n == 0, f"{n}")


def test_distributed_matches_single():
    ref = dd.train_single()
    for i, mode in enumerate(["ddp", "ddp_no_sync", "fsdp2"]):
        got = dd.train_distributed(mode, port=29541 + i)
        err = max((a - b).abs().max().item() for a, b in zip(got, ref))
        check(f"{mode} on 2 ranks = 1 process on the full batch", err < 1e-5, f"max diff {err:.1e}")


def test_capacity_numbers():
    d = cap.train_days(70e9, 2e12, 1024, 0.40)
    check("70B x 2T tokens on 1024 H100 @ 40% MFU = 24 days", abs(d - 24.0) < 0.05, f"{d:.2f}")
    check("70B checkpoint = 980 GB", cap.checkpoint_bytes(70e9) == 980e9)
    mtbf = cap.job_mtbf_hours(50_000, 1024)
    check("job MTBF at 50,000 h/GPU and 1024 GPUs = 48.8 h", abs(mtbf - 48.83) < 0.01, f"{mtbf:.2f}")
    iv = cap.young_daly_interval(9.8, mtbf * 3600) / 60
    check("Young/Daly interval = 31 min", abs(iv - 31) < 0.5, f"{iv:.1f}")
    kv = cap.kv_bytes_per_token(80, 8, 128)
    check("70B GQA KV cache = 0.3125 MiB/token", kv == 327_680)
    t = cap.decode_step_seconds(140e9, 64, 2048, kv, 8) * 1e3
    check("decode step TP=8 batch 64 ctx 2048 = 6.83 ms", abs(t - 6.83) < 0.01, f"{t:.3f}")
    r = cap.decode_replicas(100, 500, 64 / (t / 1e3), 0.5)
    check("100 req/s x 500 tokens = 11 TP=8 replicas (88 GPUs)", r == 11, f"{r}")
    pg = cap.prefill_gpus(100, 1000, 70e9, 0.5)
    check("prefill 100 req/s x 1000 tokens @ 50% MFU = 28.3 GPUs", abs(pg - 28.31) < 0.01, f"{pg:.2f}")
    lb = cap.loader_bytes_per_s(2e12, 24) / 1e6
    check("text loader for 2T tokens / 24 days = 3.9 MB/s total", abs(lb - 3.86) < 0.01, f"{lb:.2f}")
    check("1B x 128 fp32 embedding table = 512 GB", cap.embedding_table_bytes(1e9, 128) == 512e9)
    a2a = cap.all_to_all_bytes(65536, 100, 128) / 1e9
    check("recsys all-to-all = 1.68 GB per step", abs(a2a - 1.678) < 0.001, f"{a2a:.3f}")


def test_excalidraw_files():
    files = sorted((ROOT / "docs" / "assets" / "excalidraw").glob("*.excalidraw"))
    check("excalidraw files exist", len(files) >= 10, f"{len(files)} files")
    for f in files:
        doc = json.loads(f.read_text())
        els = doc["elements"]
        ids = {e["id"] for e in els}
        ok = doc["type"] == "excalidraw" and doc["version"] == 2 and len(ids) == len(els)
        for e in els:
            if e.get("containerId"):
                ok &= e["containerId"] in ids
            for k in ("startBinding", "endBinding"):
                if e.get(k):
                    ok &= e[k]["elementId"] in ids
            for be in e["boundElements"]:
                ok &= be["id"] in ids
            ok &= all(math.isfinite(e[k]) for k in ("x", "y", "width", "height"))
        png = f.with_suffix(".png")
        check(f"{f.name}: valid ids and bindings, PNG present", ok and png.exists())


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            f()
    print(f"\n{len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)
