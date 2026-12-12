"""Generate the figures for the ML optimization section.

Run from the repo root:

    .venv/bin/python scripts/make_ml_figures.py

Writes PNG files into docs/assets/img/ml/. Reuses the palette and helpers from
make_figures.py so all figures look the same. Hardware numbers are H100 SXM dense spec
values from docs/gpu-spec-sheets.md; memory numbers come from docs/ml/src/memory_calc.py.
"""
import sys
from pathlib import Path

import numpy as np

from make_figures import (AMBER, AMBER_L, BLUE, BLUE_L, GRAY, GRAY_L, INK, MONO, OUT, PURPLE,
                          PURPLE_L, RED, RED_L, TEAL, TEAL_L, box, canvas, plt)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "docs" / "ml" / "src"))
import memory_calc as mc  # noqa: E402

DIR = OUT / "ml"
DIR.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(DIR / name, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote ml/" + name)


def cell(ax, x, y, w, h, text, fc, ec, fs=9, mono=True):
    box(ax, x, y, w, h, fc, ec, lw=1.1)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                family=MONO if mono else None)


def arrow(ax, a, b, color=INK, lw=1.4, rad=0.0):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                                    mutation_scale=12, connectionstyle=f"arc3,rad={rad}"))


def title(ax, text, y):
    ax.text(0.3, y, text, fontsize=13.5, weight="bold")


# 1. anatomy of a step ----------------------------------------------------------------------

def step_anatomy():
    fig, ax = canvas(14, 6.4, (0, 30), (0, 13.6))
    title(ax, "One training step: the GPU is only busy in the coloured boxes", 12.9)
    yc, yg = 10.2, 8.2
    ax.text(0.3, yc + 0.4, "CPU", fontsize=10, weight="bold", va="center")
    ax.text(0.3, yg + 0.4, "GPU", fontsize=10, weight="bold", va="center")
    cell(ax, 2.5, yc, 4.0, 0.8, "load + augment batch", RED_L, RED, fs=8.5)
    cell(ax, 6.6, yc, 1.4, 0.8, ".to(dev)", GRAY_L, GRAY, fs=8)
    cell(ax, 8.1, yc, 9.5, 0.8, "launch ~hundreds of small kernels", GRAY_L, GRAY, fs=8.5)
    cell(ax, 17.7, yc, 2.0, 0.8, ".item()", RED_L, RED, fs=8.5)
    gpu = [(2.5, 4.1, "", GRAY_L, GRAY), (6.6, 1.4, "H2D", BLUE_L, BLUE), (8.4, 3.2, "forward", TEAL_L, TEAL),
           (11.9, 5.4, "backward", TEAL_L, TEAL), (17.4, 1.2, "optim", PURPLE_L, PURPLE)]
    for x, w, t, fc, ec in gpu:
        if t:
            cell(ax, x, yg, w, 0.8, t, fc, ec, fs=8.5)
    for x, w, lab in [(2.5, 4.0, "idle: waiting for data"), (18.7, 1.8, "idle")]:
        box(ax, x, yg, w, 0.8, "white", RED, lw=1.0, ls="--")
        ax.text(x + w / 2, yg + 0.4, lab, ha="center", va="center", fontsize=8, color=RED)
    for x in (8.05, 11.75, 17.25):
        ax.plot([x, x], [yg, yg + 0.8], color=RED, lw=2.2)
    ax.text(12.0, 7.4, "red ticks: gaps between kernels (launch overhead)", fontsize=8.5, color=RED, ha="center")

    rows = [("GPU idle waiting for data", "input pipeline, pinned memory", "2", RED),
            ("gaps between many tiny kernels", "torch.compile, CUDA graphs", "4", RED),
            ("CPU blocked on .item() / .cpu()", "remove sync points", "2", RED),
            ("forward + backward too slow", "bf16, fused attention, shapes", "3, 5, 7", TEAL),
            ("out of memory", "checkpointing, sharding, accumulation", "6", PURPLE)]
    ax.text(2.5, 5.9, "what you see in the profile", fontsize=10, weight="bold")
    ax.text(12.5, 5.9, "what to try", fontsize=10, weight="bold")
    ax.text(24.0, 5.9, "page", fontsize=10, weight="bold")
    for i, (a, b, p, c) in enumerate(rows):
        y = 5.0 - 0.95 * i
        ax.text(2.5, y, a, fontsize=9.5, color=c)
        ax.text(12.5, y, b, fontsize=9.5)
        ax.text(24.0, y, p, fontsize=9.5, family=MONO)
    save(fig, "step-anatomy.png")


# 2. sync points ----------------------------------------------------------------------------

def sync_points():
    fig, ax = canvas(14, 5.6, (0, 30), (0, 12))
    title(ax, "A sync point stops the CPU from running ahead, so the GPU starves", 11.3)
    for row, (y0, label, synced) in enumerate([(7.6, "print(loss.item()) every step", True),
                                               (2.6, "keep loss on the GPU, read it every 100 steps", False)]):
        ax.text(0.3, y0 + 2.0, label, fontsize=10.5, weight="bold", color=RED if synced else TEAL)
        ax.text(0.3, y0 + 1.0, "CPU", fontsize=9)
        ax.text(0.3, y0 - 0.1, "GPU", fontsize=9)
        x = 2.5
        if synced:
            gx = 2.5
            for s in range(3):
                cell(ax, x, y0 + 0.8, 2.4, 0.6, f"launch {s}", GRAY_L, GRAY, fs=7.5)
                gx = x + 0.6
                cell(ax, gx, y0 - 0.3, 3.4, 0.6, f"step {s}", TEAL_L, TEAL, fs=7.5)
                box(ax, x + 2.4, y0 + 0.8, gx + 3.4 - x - 2.4, 0.6, "white", RED, lw=1.0, ls="--")
                ax.text((x + 2.4 + gx + 3.4) / 2, y0 + 1.1, "wait", ha="center", va="center", fontsize=7.5, color=RED)
                x = gx + 3.4 + 0.1
            ax.text(x + 0.5, y0 + 0.2, "GPU idles every time\nthe CPU launches", fontsize=9, color=RED, va="center")
        else:
            for s in range(5):
                cell(ax, x + s * 2.5, y0 + 0.8, 2.4, 0.6, f"launch {s}", GRAY_L, GRAY, fs=7.5)
            for s in range(5):
                cell(ax, 3.1 + s * 3.45, y0 - 0.3, 3.4, 0.6, f"step {s}", TEAL_L, TEAL, fs=7.5)
            ax.text(21.0, y0 + 1.1, "CPU runs ahead; the queue\nkeeps the GPU busy", fontsize=9, color=TEAL, va="center")
    ax.text(0.3, 0.8, "hidden syncs: .item()  .cpu()  .tolist()  print(t)  if t:  x[mask]  torch.nonzero  "
            "torch.unique  — find them with torch.cuda.set_sync_debug_mode('warn')", fontsize=8.8, family=MONO)
    save(fig, "sync-points.png")


# 3. precision -------------------------------------------------------------------------------

def precision():
    fig, ax = canvas(14, 6.6, (0, 30), (0, 14))
    title(ax, "Number formats: exponent bits set the range, mantissa bits the precision", 13.3)
    fmts = [("FP32", 8, 23), ("TF32", 8, 10), ("BF16", 8, 7), ("FP16", 5, 10), ("FP8 E4M3", 4, 3), ("FP8 E5M2", 5, 2)]
    u = 0.42
    for i, (n, e, m) in enumerate(fmts):
        y = 11.4 - 1.25 * i
        ax.text(0.3, y + 0.25, n, fontsize=9.5, weight="bold", family=MONO)
        x = 3.6
        cell(ax, x, y, u, 0.6, "", RED_L, RED)
        x += u
        cell(ax, x, y, e * u, 0.6, f"{e}", BLUE_L, BLUE, fs=8)
        x += e * u
        cell(ax, x, y, m * u, 0.6, f"{m}" if m > 1 else "", AMBER_L, AMBER, fs=8)
    for x, t, c in [(3.6, "sign", RED), (5.0, "exponent (range)", BLUE), (9.5, "mantissa (precision)", AMBER)]:
        ax.text(x, 12.3, t, fontsize=8.5, color=c)
    notes = ["max 3.4e38", "TF32 storage is 32 bits; tensor cores read 19", "same range as FP32: no loss scaling",
             "max 65504: needs a GradScaler", "forward activations / weights", "gradients (more range)"]
    for i, t in enumerate(notes):
        ax.text(18.0, 11.6 - 1.25 * i, t, fontsize=8.5, color=INK)

    # throughput bars
    vals = [("FP32", 67, GRAY), ("TF32", 495, BLUE), ("BF16", 989, TEAL), ("FP8", 1979, PURPLE)]
    x0, y0, scale = 3.6, 0.6, 2.0 / 1979
    ax.text(0.3, 3.4, "H100 SXM", fontsize=9.5, weight="bold")
    ax.text(0.3, 2.8, "dense TFLOPS", fontsize=8.5)
    for i, (n, v, c) in enumerate(vals):
        x = x0 + i * 6.0
        h = max(v * scale, 0.05)
        box(ax, x, y0, 2.4, h, c, c, lw=0.8, alpha=0.75)
        ax.text(x + 1.2, y0 + h + 0.15, f"{n}: {v:,}", ha="center", fontsize=9, family=MONO)
    save(fig, "precision.png")


# 4. torch.compile fusion ---------------------------------------------------------------------

def compile_fusion():
    fig, ax = canvas(14, 5.8, (0, 30), (0, 12.4))
    title(ax, "torch.compile: four elementwise ops become one kernel", 11.7)
    ax.text(0.5, 10.2, "eager: y = gelu(x * w + b) * scale   →  4 kernels, 4 round trips to DRAM",
            fontsize=10, color=RED, weight="bold")
    ops = ["mul", "add", "gelu", "mul"]
    for k, op in enumerate(ops):
        x = 0.8 + k * 6.6
        cell(ax, x, 8.2, 2.2, 0.9, "DRAM", RED_L, RED, fs=8)
        cell(ax, x + 2.8, 8.2, 2.0, 0.9, op, TEAL_L, TEAL, fs=9)
        arrow(ax, (x + 2.2, 8.65), (x + 2.8, 8.65), RED)
        arrow(ax, (x + 4.8, 8.65), (x + 6.6, 8.65), RED)
    cell(ax, 0.8 + 4 * 6.6, 8.2, 2.2, 0.9, "DRAM", RED_L, RED, fs=8)
    ax.text(0.8, 7.4, "bytes moved ≈ 4 reads + 4 writes of the tensor; 4 launches", fontsize=9, color=RED)

    ax.text(0.5, 5.8, "compiled (Inductor): one generated Triton kernel, intermediates stay in registers",
            fontsize=10, color=TEAL, weight="bold")
    cell(ax, 0.8, 3.8, 2.2, 0.9, "DRAM", RED_L, RED, fs=8)
    cell(ax, 3.6, 3.8, 10.0, 0.9, "mul → add → gelu → mul (registers)", TEAL_L, TEAL, fs=9)
    cell(ax, 14.2, 3.8, 2.2, 0.9, "DRAM", RED_L, RED, fs=8)
    arrow(ax, (3.0, 4.25), (3.6, 4.25), TEAL)
    arrow(ax, (13.6, 4.25), (14.2, 4.25), TEAL)
    ax.text(0.8, 3.0, "bytes moved ≈ 1 read + 1 write; 1 launch → up to 4× less time for a memory-bound chain",
            fontsize=9, color=TEAL)
    ax.text(18.0, 4.9, "What breaks the graph:", fontsize=9.5, weight="bold")
    for i, t in enumerate(["print(), logging", ".item(), .tolist()", "data-dependent if/for",
                           "unsupported Python / C ext."]):
        ax.text(18.0, 4.2 - 0.6 * i, "• " + t, fontsize=9, family=MONO)
    ax.text(18.0, 1.4, "each break = a separate graph + a\nround trip through Python", fontsize=8.5, color=PURPLE)
    save(fig, "compile-fusion.png")


# 5. attention memory --------------------------------------------------------------------------

def attention():
    fig, ax = canvas(14, 6.2, (0, 30), (0, 13.2))
    title(ax, "Attention: the naive version writes an N × N matrix to HBM; flash attention never does", 12.5)
    ax.text(0.5, 10.9, "naive: S = QKᵀ, P = softmax(S), O = PV", fontsize=10, color=RED, weight="bold")
    cell(ax, 0.8, 7.9, 1.6, 2.0, "Q", BLUE_L, BLUE)
    cell(ax, 2.8, 7.9, 1.6, 2.0, "K", BLUE_L, BLUE)
    arrow(ax, (4.6, 8.9), (5.6, 8.9), INK)
    cell(ax, 5.8, 7.2, 3.6, 3.3, "S (N×N)\nin HBM", RED_L, RED, fs=8.5)
    arrow(ax, (9.6, 8.9), (10.4, 8.9), INK)
    cell(ax, 10.6, 7.2, 3.6, 3.3, "P (N×N)\nin HBM", RED_L, RED, fs=8.5)
    ax.text(0.8, 6.6, "N = 8192, 32 heads, bf16: S alone = 8192² × 32 × 2 B = 4.3 GB per sequence per layer",
            fontsize=9, color=RED)

    ax.text(16.0, 10.9, "flash: tiles of K/V stream through SRAM", fontsize=10, color=TEAL, weight="bold")
    for i in range(4):
        cell(ax, 16.4 + i * 1.5, 9.3, 1.3, 0.9, f"K{i}V{i}", BLUE_L, BLUE, fs=7.5)
    cell(ax, 16.4, 7.4, 2.5, 1.2, "Q tile", BLUE_L, BLUE, fs=8)
    cell(ax, 19.6, 7.4, 4.0, 1.2, "S tile (SRAM)", TEAL_L, TEAL, fs=8)
    arrow(ax, (18.0, 9.2), (21.0, 8.7), TEAL)
    cell(ax, 24.4, 7.4, 3.6, 1.2, "running max,\nsum, O", TEAL_L, TEAL, fs=7.5)
    arrow(ax, (23.6, 8.0), (24.4, 8.0), TEAL)
    ax.text(16.4, 6.6, "online softmax: keep a running max and sum per row", fontsize=9, color=TEAL)

    rows = [("HBM traffic", "O(N²) for S and P", "no N×N tensor; K, V re-read once per Q tile (from L2/HBM)"),
            ("extra memory", "O(N²)", "O(N) (max and sum per row)"),
            ("backward", "reads stored P", "recomputes S tiles (more FLOPs, less memory traffic)"),
            ("in PyTorch", "manual softmax(QKᵀ)V", "F.scaled_dot_product_attention(q, k, v, is_causal=True)")]
    ax.text(0.8, 5.0, "", fontsize=9)
    ax.text(6.5, 5.0, "naive", fontsize=9.5, weight="bold", color=RED)
    ax.text(14.0, 5.0, "flash", fontsize=9.5, weight="bold", color=TEAL)
    for i, (a, b, c) in enumerate(rows):
        y = 4.1 - 0.9 * i
        ax.text(0.8, y, a, fontsize=9.2, weight="bold")
        ax.text(6.5, y, b, fontsize=9.0, family=MONO if i == 3 else None)
        ax.text(14.0, y, c, fontsize=9.0, family=MONO if i == 3 else None)
    save(fig, "attention-memory.png")


# 6. memory budget -------------------------------------------------------------------------------

def memory_budget():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    strategies = [("DDP", "ddp"), ("ZeRO-1", "zero1"), ("ZeRO-2", "zero2"), ("FSDP / ZeRO-3", "fsdp")]
    n, g = 7e9, 8
    parts = {"ddp": (2, 2, 12), "zero1": (2, 2, 12 / g), "zero2": (2, 2 / g, 12 / g), "fsdp": (2 / g, 2 / g, 12 / g)}
    x = np.arange(len(strategies))
    bottoms = np.zeros(len(strategies))
    for k, (lab, c) in enumerate([("bf16 weights (2 B/param)", BLUE), ("bf16 gradients (2 B)", TEAL),
                                  ("Adam: fp32 master + m + v (12 B)", PURPLE)]):
        vals = np.array([parts[s][k] * n / 1e9 for _, s in strategies])
        ax.bar(x, vals, 0.55, bottom=bottoms, color=c, alpha=0.8, label=lab)
        bottoms += vals
    for i, (_, s) in enumerate(strategies):
        tot = mc.train_bytes_per_gpu(n, g, s) / 1e9
        assert abs(tot - bottoms[i]) < 1e-6
        ax.text(i, tot + 2, f"{tot:.1f} GB", ha="center", fontsize=10, family=MONO)
    ax.axhline(80, color=RED, ls="--", lw=1.2)
    ax.text(3.45, 82, "H100: 80 GB", color=RED, fontsize=9.5, ha="right")
    ax.set_xticks(x, [s for s, _ in strategies], fontsize=10)
    ax.set_ylabel("GB per GPU (model state only)")
    ax.set_title("7B model, mixed-precision Adam, 8 GPUs: what each GPU holds before activations",
                 fontsize=12, weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 125)
    save(fig, "memory-budget.png")


# 7. tile quantization ---------------------------------------------------------------------------

def tiles():
    fig, ax = canvas(14, 5.4, (0, 30), (0, 11.6))
    title(ax, "Shapes: a GEMM is computed in fixed tiles, so one extra row costs a whole tile", 10.9)
    for col, (n, x0, c, cl) in enumerate([(4096, 1.0, TEAL, TEAL_L), (4097, 15.5, RED, RED_L)]):
        tiles_n = -(-n // 128)
        ax.text(x0, 9.4, f"N = {n} → {tiles_n} tiles of 128", fontsize=10.5, weight="bold", color=c)
        w = 12.0 / 33
        for i in range(tiles_n):
            last = i == tiles_n - 1 and n % 128
            fc, ec = (RED_L, RED) if last else (TEAL_L, TEAL)
            box(ax, x0 + i * w, 6.6, w * 0.9, 2.2, fc, ec, lw=0.8)
        if n % 128:
            ax.text(x0 + 32.5 * w, 6.1, "1 useful row of 128", ha="center", fontsize=8.5, color=RED)
        work = tiles_n * 128 / n
        ax.text(x0, 5.2, f"work done / useful = {work:.3f}", fontsize=9.5, family=MONO, color=c)
    ax.text(1.0, 3.6, "The same effect at the vocabulary: GPT-2's 50257 → padded to 50304 (a multiple of 64).",
            fontsize=9.5)
    ax.text(1.0, 2.7, "Rules: matmul dims multiples of 8 (fp16/bf16) or 16 (fp8), ideally 64–128; "
            "batch × seq a multiple of 128.", fontsize=9.5)
    ax.text(1.0, 1.8, "Also whole waves: 132 SMs on H100 — 133 tiles take two waves, the second one nearly empty.",
            fontsize=9.5, color=PURPLE)
    save(fig, "tile-quantization.png")


# 8. decode roofline -----------------------------------------------------------------------------

def decode_roofline():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    peak, bw = 989.0, 3.35          # TFLOPS, TB/s
    ridge = peak / bw
    x = np.logspace(-0.3, 4, 300)
    ax.loglog(x, np.minimum(peak, bw * x), color=INK, lw=2)
    ax.axvline(ridge, color=GRAY, ls=":", lw=1)
    ax.text(ridge * 1.08, 12, f"ridge ≈ {ridge:.0f} FLOP/B", fontsize=9, color=GRAY)
    for b, c in [(1, RED), (8, RED), (64, AMBER), (256, AMBER)]:
        i = mc.decode_intensity(b)
        ax.plot(i, bw * i, "o", color=c, ms=8)
        ax.text(i * 1.15, bw * i * 0.62, f"decode, batch {b}", fontsize=9, color=c)
    ax.plot(2048, peak, "s", color=TEAL, ms=8)
    ax.text(2048 * 0.42, peak * 1.25, "prefill (2048 tokens)", fontsize=9, color=TEAL)
    ax.set_xlabel("arithmetic intensity (FLOPs per byte of weights)")
    ax.set_ylabel("attainable TFLOPS (H100 SXM, bf16 dense)")
    ax.set_title("LLM inference: decode reads every weight for one token per sequence → memory-bound",
                 fontsize=12, weight="bold", loc="left")
    ax.set_ylim(1, 3000)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(1.3, 1500, "batching raises intensity ~linearly;\nweight quantization (int8/int4) cuts the bytes",
            fontsize=9.5, color=PURPLE)
    save(fig, "decode-roofline.png")


if __name__ == "__main__":
    step_anatomy()
    sync_points()
    precision()
    compile_fusion()
    attention()
    memory_budget()
    tiles()
    decode_roofline()
