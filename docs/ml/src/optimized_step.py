"""A training step with the usual PyTorch speed-ups switched on, small enough to read.

    python docs/ml/src/optimized_step.py         # runs on a GPU if there is one, else the CPU

Each line marked [n] is explained on page n of the ML optimization section.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")                 # [3] TF32 for any fp32 matmul left


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def attn(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # [5] fused attention
        return self.proj(y.transpose(1, 2).reshape(B, T, D))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Model(nn.Module):
    def __init__(self, vocab=1000, d=128, heads=4, layers=4, ckpt=False):
        super().__init__()
        vocab = (vocab + 63) // 64 * 64                     # [7] pad the vocab to a multiple of 64
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.head = nn.Linear(d, vocab, bias=False)
        self.ckpt = ckpt

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:                               # [6] recompute instead of storing
            x = checkpoint(b, x, use_reentrant=False) if self.ckpt else b(x)
        return self.head(x)


def make(compile_model=True, ckpt=False, seed=0):
    torch.manual_seed(seed)
    model = Model(ckpt=ckpt).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4,
                            fused=DEV == "cuda")            # [5] one kernel for the whole update
    step_model = torch.compile(model) if compile_model else model   # [4]
    return model, step_model, opt


def train_step(step_model, opt, batch, accum=1):
    """batch: (inputs, targets) already on the device. accum: micro-batches per update [6]."""
    x, y = batch
    for xm, ym in zip(x.chunk(accum), y.chunk(accum)):
        with torch.autocast(DEV, dtype=torch.bfloat16):    # [3] bf16 matmuls, no GradScaler
            logits = step_model(xm)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), ym.flatten()) / accum
        loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach() * accum                            # [2] no .item(): no sync per step


if __name__ == "__main__":
    model, step_model, opt = make()
    x = torch.randint(0, 1000, (8, 64), device=DEV)
    batch = (x, x.roll(-1, 1))
    losses = [train_step(step_model, opt, batch) for _ in range(20)]
    print(f"{DEV}: loss {losses[0].item():.3f} -> {losses[-1].item():.3f}")   # one sync, at the end
