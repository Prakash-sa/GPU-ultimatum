"""Excalidraw diagrams for the distributed-training, custom-kernel and system design pages.

Run from the repo root:

    .venv/bin/python scripts/make_excalidraw_diagrams.py

Writes NAME.excalidraw (open and edit at https://excalidraw.com) and NAME.png into
docs/assets/excalidraw/. See scripts/excalidraw.py for how both are produced.
"""
from pathlib import Path

from excalidraw import Diagram

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "excalidraw"


# ---------------------------------------------------------------- ML: distributed training

def ddp_overlap():
    d = Diagram("ddp-overlap", 1300, 720, title="DDP: all-reduce gradient buckets while backward is still running")
    for r, y in enumerate([110, 380]):
        d.frame(30, y, 1240, 220, f"rank {r} (full model copy, its own slice of the batch)", "gray")
        layers = []
        for i, name in enumerate(["layer 4", "layer 3", "layer 2", "layer 1"]):
            layers.append(d.box(60 + i * 200, y + 30, 160, 60, f"backward\n{name}", "green", size=16))
        for i in range(3):
            d.arrow(layers[i], layers[i + 1])
        b2 = d.box(250, y + 115, 260, 50, "bucket A: layers 4+3 grads", "yellow", size=15)
        b1 = d.box(650, y + 115, 260, 50, "bucket B: layers 2+1 grads", "yellow", size=15)
        d.arrow(layers[1], b2, dashed=True)
        d.arrow(layers[3], b1, dashed=True)
        ar = d.box(1030, y + 40, 200, 110, "all-reduce\n(NCCL)\naverage grads", "blue", size=16)
        d.arrow(b2, ar, via=[(380, y + 200), (1130, y + 200)])
        d.text(560, y + 176, "bucket A starts while layers 2, 1 still run", size=13)
        d.arrow(b1, ar)
    d.text(40, 640, "Buckets fill in reverse layer order. Each bucket's all-reduce starts as soon as it is full, so the\n"
                    "communication hides behind the rest of backward. Only the last bucket is exposed.", size=17)
    d.save(OUT)


def fsdp_unit():
    d = Diagram("fsdp-unit", 1300, 700, title="FSDP / ZeRO-3: each GPU stores 1/N of every layer, gathers it just in time")
    d.frame(30, 100, 330, 520, "4 GPUs, each holds a shard", "gray")
    shards = [d.box(60, 140 + i * 115, 270, 80, f"GPU {i}: 1/4 of every\nlayer's weights,\ngrads, Adam state",
                    ["blue", "green", "yellow", "violet"][i], size=14) for i in range(4)]
    d.frame(420, 100, 850, 230, "forward, per FSDP unit (one transformer block)", "blue")
    ag = d.box(450, 160, 220, 80, "all-gather\nfull weights", "blue", size=16)
    fw = d.box(730, 160, 200, 80, "forward\nthis block", "green", size=16)
    fr = d.box(990, 160, 240, 80, "free full weights\n(keep shard)", "gray", size=16)
    d.arrow(ag, fw)
    d.arrow(fw, fr)
    d.text(450, 265, "prefetch: start the next block's all-gather during this forward", size=15, color="#1971c2")
    d.frame(420, 390, 850, 230, "backward, per unit (reverse order)", "red")
    ag2 = d.box(450, 450, 180, 80, "all-gather\nweights again", "blue", size=15)
    bw = d.box(670, 450, 180, 80, "backward\nthis block", "green", size=15)
    rs = d.box(890, 450, 180, 80, "reduce-scatter\ngrads", "orange", size=15)
    st = d.box(1100, 450, 140, 80, "free;\nkeep grad\nshard", "gray", size=14)
    d.arrow(ag2, bw)
    d.arrow(bw, rs)
    d.arrow(rs, st)
    d.arrow(shards[0], ag, "shards in", size=13)
    d.arrow(shards[3], ag2, size=13)
    d.text(40, 640, "Peak memory = shards of everything + ONE full block at a time. Traffic per step is about 3x the model size\n"
                    "(2 all-gathers + 1 reduce-scatter), versus 2x for DDP: memory is bought with bandwidth.", size=16)
    d.save(OUT)


def zero_offload():
    d = Diagram("zero-offload", 1300, 620, title="DeepSpeed ZeRO stages and offload: where each part of the training state lives")
    stages = [("ZeRO-0 (DDP)", "everything replicated"), ("ZeRO-1", "shard optimizer state"),
              ("ZeRO-2", "+ shard gradients"), ("ZeRO-3", "+ shard weights")]
    prev = None
    for i, (n, s) in enumerate(stages):
        b = d.box(40 + i * 310, 90, 260, 90, f"{n}\n{s}", ["gray", "yellow", "orange", "red"][i], size=16)
        if prev:
            d.arrow(prev, b)
        prev = b
    d.text(40, 195, "left to right: less memory per GPU, more communication per step", size=15)
    d.frame(40, 260, 360, 250, "GPU HBM (fast, small)", "blue")
    g1 = d.box(70, 300, 300, 70, "bf16 weight shard\n(gathered per layer)", "blue", size=15)
    g2 = d.box(70, 400, 300, 70, "forward / backward\ncompute", "green", size=15)
    d.frame(480, 260, 360, 250, "CPU RAM (ZeRO-Offload)", "violet")
    c1 = d.box(510, 300, 300, 70, "fp32 master weights,\nAdam m, v (12 B/param)", "violet", size=15)
    c2 = d.box(510, 400, 300, 70, "optimizer step on CPU\n(DeepSpeedCPUAdam)", "violet", size=15)
    d.frame(920, 260, 340, 250, "NVMe (ZeRO-Infinity)", "gray")
    n1 = d.box(950, 340, 280, 90, "optimizer state and\nweights, streamed in\nand out of RAM", "gray", size=15)
    d.arrow(g2, c2, "grads\n(PCIe)", size=13)
    d.arrow(c1, g1, "new bf16\nweights", size=13)
    d.arrow(c1, n1, both=True, dashed=True)
    d.text(40, 540, "Each step down the memory hierarchy fits a larger model on the same GPUs, and is slower: PCIe (~25-50 GB/s)\n"
                    "and NVMe (a few GB/s per drive) are far below HBM (3.35 TB/s). Offload is for fitting, not for speed.", size=16)
    d.save(OUT)


def parallelism_3d():
    d = Diagram("parallelism-3d", 1300, 700, title="3-D parallelism: TP inside a node, PP across nodes, DP across replicas")
    for rep, y in enumerate([100, 400]):
        d.frame(30, y, 1240, 230, f"data-parallel replica {rep} (FSDP/DDP across replicas)", "gray")
        stages = []
        for s in range(3):
            x = 60 + s * 410
            d.frame(x, y + 40, 350, 160, f"node {rep * 3 + s}: pipeline stage {s}", "blue")
            gpus = [d.box(x + 15 + g * 82, y + 80, 72, 60, f"GPU\n{g}", "green", size=13) for g in range(4)]
            d.text(x + 20, y + 150, "TP=4 over NVLink: every layer", size=14, color="#2f9e44")
            stages.append(gpus)
        for s in range(2):
            d.arrow(stages[s][3], stages[s + 1][0], "activations\n(IB)", size=13)
    d.text(40, 640, "TP all-reduces activations twice per layer: keep it on NVLink. PP sends one activation tensor per micro-batch:\n"
                    "fine across nodes. DP/FSDP syncs gradients once per step and overlaps with backward.", size=16)
    d.save(OUT)


# ---------------------------------------------------------------- ML: custom kernels

def custom_op_anatomy():
    d = Diagram("custom-op-anatomy", 1300, 660, title="A custom op in PyTorch: one schema, several registrations")
    op = d.box(460, 250, 380, 110, "torch.library op\ngpuu::bias_gelu(Tensor x, Tensor b)\n-> Tensor", "violet", size=17)
    cuda = d.box(60, 90, 300, 80, "CUDA / C++ kernel\n(TORCH_LIBRARY_IMPL CUDA)", "green", size=15)
    tri = d.box(60, 250, 300, 80, "Triton kernel\n(triton_op + wrap_triton)", "green", size=15)
    cpu = d.box(60, 410, 300, 80, "CPU / reference\n(plain PyTorch)", "gray", size=15)
    fake = d.box(940, 90, 310, 90, "register_fake\nshape + dtype only\n-> torch.compile, meta", "yellow", size=15)
    ag = d.box(940, 250, 310, 90, "register_autograd\nbackward formula\n(also a custom op)", "orange", size=15)
    oc = d.box(940, 410, 310, 90, "torch.library.opcheck\n+ gradcheck\n(tests)", "blue", size=15)
    for k in (cuda, tri, cpu):
        d.arrow(op, k, "dispatch" if k is tri else "")
    for k in (fake, ag, oc):
        d.arrow(op, k)
    d.text(60, 560, "The dispatcher picks the kernel by device. torch.compile never runs the kernel while tracing: it uses the\n"
                    "fake implementation, so the op sits inside the graph with no graph break.", size=16)
    d.save(OUT)


def transformer_fused():
    d = Diagram("transformer-fused", 1300, 860, title="A transformer block and the fused kernel that replaces each group of ops")
    rows = [("x + RMSNorm(x)", "fused residual + RMSNorm", "LeetGPU 8"),
            ("QKV projection (GEMM)", "cuBLAS / bf16 / fp8 GEMM", "LeetGPU 9"),
            ("RoPE on q, k", "fused into the QKV epilogue", "kernel 2"),
            ("softmax(QK^T/sqrt(d)) V", "flash attention (SDPA)", "LeetGPU 18"),
            ("out proj + residual + RMSNorm", "GEMM + fused residual/norm", "LeetGPU 8"),
            ("SwiGLU MLP", "fused gate*up activation", "kernel 1"),
            ("logits + cross-entropy", "chunked fused cross-entropy", "kernel 3")]
    prev = None
    for i, (op, fused, ref) in enumerate(rows):
        y = 90 + i * 100
        a = d.box(60, y, 400, 66, op, "blue", size=16)
        b = d.box(620, y, 420, 66, fused, "green", size=16)
        d.text(1070, y + 20, ref, size=16, color="#6741d9")
        d.arrow(a, b)
        if prev:
            d.arrow(prev, a)
        prev = a
    d.text(60, 800, "Left: eager PyTorch ops (several kernels each, intermediates in DRAM). Right: the fused replacement.", size=16)
    d.save(OUT)


# ---------------------------------------------------------------- system design

def sd_approach():
    d = Diagram("sd-approach", 1300, 380, title="A system design answer in six steps")
    steps = [("1. requirements", "functional +\nnon-functional", "blue"), ("2. estimates", "QPS, bytes,\nFLOPs, GPUs", "yellow"),
             ("3. API + data", "interfaces,\nstorage", "green"), ("4. high-level", "boxes and\narrows", "violet"),
             ("5. deep dives", "the 2-3 hard\nparts", "orange"), ("6. trade-offs", "bottlenecks,\nfailures", "red")]
    prev = None
    for i, (a, b, c) in enumerate(steps):
        e = d.box(30 + i * 210, 110, 180, 120, f"{a}\n\n{b}", c, size=16)
        if prev:
            d.arrow(prev, e)
        prev = e
    d.text(40, 280, "Spend the first minutes on 1-2: the numbers decide the design (one GPU or a thousand, memory-bound or not).",
           size=17)
    d.save(OUT)


def sd_training_platform():
    d = Diagram("sd-training-platform", 1400, 860, title="Training platform for a 70B model on 1024 GPUs")
    users = d.ellipse(40, 100, 200, 80, "researchers", "gray")
    sub = d.box(320, 100, 230, 80, "job submission\n(CLI / API)", "blue", size=16)
    sch = d.box(630, 100, 260, 80, "scheduler\n(Slurm / Kubernetes)", "violet", size=16)
    trk = d.box(1000, 100, 330, 80, "experiment tracking\n(metrics, configs, lineage)", "gray", size=16)
    d.arrow(users, sub)
    d.arrow(sub, sch)
    d.frame(40, 260, 860, 330, "GPU cluster: 128 nodes x 8 H100", "green")
    nodes = [d.box(70 + i * 205, 300, 180, 110, f"node {i}\n8 GPU, NVLink\n8x400G NIC", "green", size=15)
             for i in range(4)]
    fab = d.box(70, 470, 800, 80, "InfiniBand / RoCE fabric, rail-optimized, non-blocking", "teal", size=17)
    for n in nodes:
        d.arrow(n, fab, both=True)
    d.arrow(sch, nodes[2], "allocate\nwhole nodes", size=13)
    d.frame(980, 260, 360, 330, "storage tiers", "orange")
    obj = d.box(1010, 295, 300, 62, "object store\n(datasets, final ckpts)", "orange", size=15)
    pfs = d.box(1010, 402, 300, 62, "parallel FS\n(Lustre / VAST)", "orange", size=15)
    nv = d.box(1010, 512, 300, 55, "local NVMe cache", "yellow", size=15)
    d.arrow(obj, pfs, both=True)
    d.arrow(pfs, nv)
    d.arrow(fab, pfs, "data in,\nckpts out", size=13, both=True)
    d.frame(40, 650, 1300, 150, "reliability", "red")
    hc = d.box(70, 690, 290, 80, "health checks\n(DCGM, NCCL tests)", "red", size=15)
    mon = d.box(400, 690, 290, 80, "monitoring\n(Prometheus, logs)", "red", size=15)
    ck = d.box(730, 690, 290, 80, "async checkpoint\nevery ~30 min", "red", size=15)
    rs = d.box(1060, 690, 250, 80, "auto-restart\non spare nodes", "red", size=15)
    d.arrow(hc, mon)
    d.arrow(mon, rs, via=[(545, 788), (1185, 788)])
    d.arrow(ck, rs)
    d.arrow(nodes[1], trk, via=[(365, 215), (1165, 215)], dashed=True)
    d.save(OUT)


def sd_llm_serving():
    d = Diagram("sd-llm-serving", 1400, 820, title="LLM serving: disaggregated prefill and decode with a paged KV cache")
    cl = d.ellipse(30, 330, 160, 80, "clients", "gray")
    gw = d.box(250, 320, 200, 100, "API gateway\nauth, rate limit,\nstreaming", "blue", size=15)
    rt = d.box(520, 320, 220, 100, "router\nprefix-cache aware,\nleast loaded", "violet", size=15)
    d.arrow(cl, gw)
    d.arrow(gw, rt)
    d.frame(820, 90, 540, 220, "prefill pool (compute-bound)", "orange")
    pf = d.box(850, 140, 480, 120, "batch prompts, big GEMMs\nTP=8 per replica\nwrite KV cache", "orange", size=16)
    d.frame(820, 430, 540, 240, "decode pool (memory-bound)", "green")
    dc = d.box(850, 480, 480, 130, "continuous batching:\nadd/remove sequences every step\nCUDA graphs, int8/fp8 weights", "green", size=16)
    d.arrow(rt, pf, "new prompt", size=13)
    d.arrow(pf, dc, "KV cache transfer\n(NVLink / RDMA)", size=13)
    d.arrow(dc, gw, "tokens\n(streamed)", size=13, via=[(1090, 720), (350, 720)])
    kv = d.box(520, 520, 220, 110, "KV cache manager\npaged blocks,\nprefix sharing", "yellow", size=15)
    d.arrow(dc, kv, both=True, dashed=True)
    asg = d.box(250, 90, 220, 90, "autoscaler\nqueue depth,\nTTFT, ITL", "red", size=15)
    reg = d.box(520, 90, 220, 90, "model registry\nweights on\nobject store", "gray", size=15)
    d.arrow(asg, pf, dashed=True, via=[(360, 60), (1090, 60)])
    d.arrow(reg, pf, dashed=True)
    d.text(30, 770, "SLOs: time to first token (prefill + queue) and inter-token latency (decode step time).", size=16)
    d.save(OUT)


def sd_data_pipeline():
    d = Diagram("sd-data-pipeline", 1400, 640, title="Training data pipeline: from raw text to a streaming loader")
    stages = [("raw sources\nweb, code, docs", "gray"), ("ingest\n+ dedup\n(MinHash)", "blue"),
              ("filter\nquality, PII,\nlanguage", "violet"), ("tokenize\n+ pack to\nseq length", "green"),
              ("shards\n(Parquet /\nWebDataset)", "orange"), ("object store\nversioned\nmanifest", "yellow")]
    prev = None
    for i, (t, c) in enumerate(stages):
        e = d.box(30 + i * 225, 110, 190, 120, t, c, size=15)
        if prev:
            d.arrow(prev, e)
        prev = e
    d.text(260, 250, "batch jobs on CPU nodes (Spark / Ray): run once per dataset version", size=15, color="#1971c2")
    d.frame(30, 330, 1340, 210, "training time: every GPU node", "green")
    cache = d.box(70, 380, 280, 100, "local NVMe cache\nof assigned shards", "yellow", size=15)
    load = d.box(430, 380, 300, 100, "streaming loader\nshuffle buffer, workers,\npinned memory", "green", size=15)
    gpu = d.box(810, 380, 240, 100, "GPU\n(next batch ready\nbefore it is needed)", "blue", size=15)
    st = d.box(1110, 380, 230, 100, "loader state\nin checkpoint\n(exact resume)", "red", size=15)
    d.arrow(prev, cache, "prefetch shards", size=13, via=[(1155, 300), (210, 300)])
    d.arrow(cache, load)
    d.arrow(load, gpu, "non_blocking\ncopy", size=13)
    d.arrow(load, st, dashed=True, via=[(580, 520), (1225, 520)])
    d.text(30, 570, "Rule: the loader must deliver a batch faster than one training step, on every node, or the GPUs wait.", size=16)
    d.save(OUT)


def sd_recsys():
    d = Diagram("sd-recsys", 1400, 720, title="Recommendation model training: sharded embeddings + data-parallel MLPs")
    d.frame(30, 90, 640, 330, "sparse part: model parallel", "orange")
    for i in range(4):
        d.box(60 + i * 150, 140, 130, 110, f"GPU {i}\nembedding\ntables\nshard {i}", "orange", size=14)
    a2a = d.box(60, 300, 580, 80, "all-to-all: send each lookup to the GPU\nthat owns the row, send vectors back", "yellow", size=15)
    d.frame(730, 90, 640, 330, "dense part: data parallel", "blue")
    mlp = d.box(760, 140, 580, 110, "feature interaction + MLP towers\nreplicated on every GPU", "blue", size=16)
    ar = d.box(760, 300, 580, 80, "all-reduce dense gradients (DDP)", "teal", size=16)
    d.arrow(a2a, mlp, "pooled\nembeddings", size=13)
    d.arrow(mlp, ar)
    d.frame(30, 480, 1340, 170, "features", "gray")
    off = d.box(60, 520, 380, 90, "offline store\n(training logs, joins)", "gray", size=15)
    on = d.box(520, 520, 380, 90, "online store\n(low-latency serving)", "gray", size=15)
    srv = d.box(980, 520, 360, 90, "serving: retrieval -> ranking\n(ms budget)", "violet", size=15)
    d.arrow(off, on, "same feature\ndefinitions", size=13)
    d.arrow(on, srv)
    d.text(40, 670, "Tables are terabytes: they cannot be replicated. The all-to-all is the bottleneck; hot rows get cached or replicated.",
           size=15)
    d.save(OUT)


if __name__ == "__main__":
    for f in [ddp_overlap, fsdp_unit, zero_offload, parallelism_3d, custom_op_anatomy, transformer_fused,
              sd_approach, sd_training_platform, sd_llm_serving, sd_data_pipeline, sd_recsys]:
        f()
