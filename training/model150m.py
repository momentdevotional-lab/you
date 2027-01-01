"""Decoder-only Transformer matching Rust `dont-care-ai-rust-v0.1/config/dcai23m.toml`.

RoPE, RMSNorm, SwiGLU, grouped-query attention (GQA), tied embeddings.
Default preset (`150m`): vocab 8192, hidden 512, 24 layers, 8 Q heads (4 KV), FFN 3442, ctx 1024.
  - PyTorch params:     149,979,648 (scale-only RMSNorm)
  - Rust DCAICKP4 export: 150,004,736 (adds zero-filled norm biases via to_rust.py)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(vocab=8192, dim=512, layers=24, heads=8, kv_heads=4, ffn=3442, ctx=1024)

PRESETS = {
    # Fast sanity-check model matched to ~1.2k clean rows
    "micro": dict(vocab=8192, dim=128, layers=4, heads=4, kv_heads=2, ffn=384, ctx=512),
    # Mid-size Colab experiment model
    "small": dict(vocab=8192, dim=256, layers=6, heads=8, kv_heads=4, ffn=768, ctx=512),
    # Full Rust-matched student architecture (config/dcai23m.toml)
    "150m": dict(vocab=8192, dim=512, layers=24, heads=8, kv_heads=4, ffn=3442, ctx=1024),
}


def rust_export_param_count(c=CFG):
    """Exact parameter count after `to_rust.py` exports to Rust DCAICKP4 (adds norm bias vectors)."""
    d = c["dim"]
    attn = 2 * d * d + 2 * d * d * c["kv_heads"] // c["heads"]
    mlp = 3 * d * c["ffn"]
    per_layer = attn + mlp + 4 * d
    emb = c["vocab"] * d  # tied
    return emb + c["layers"] * per_layer + 2 * d


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, base=10000.0):
    b, h, t, d = x.shape
    half = d // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device).float() / half))
    ang = torch.outer(torch.arange(t, device=x.device).float(), freqs)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h, kv = c["dim"], c["heads"], c["kv_heads"]
        assert d % h == 0 and h % kv == 0, "dim % heads and heads % kv_heads must be 0"
        self.h, self.kv, self.hd = h, kv, d // h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, h * self.hd, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(h * self.hd, d, bias=False)
        self.gate = nn.Linear(d, c["ffn"], bias=False)
        self.up = nn.Linear(d, c["ffn"], bias=False)
        self.down = nn.Linear(c["ffn"], d, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        y = self.n1(x)
        q = self.q(y).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k(y).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.v(y).view(b, t, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, -1))
        y = self.n2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class DCAI150M(nn.Module):
    def __init__(self, c=None):
        super().__init__()
        self.cfg = dict(CFG if c is None else c)
        c = self.cfg
        self.emb = nn.Embedding(c["vocab"], c["dim"])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = RMSNorm(c["dim"])
        self.head = nn.Linear(c["dim"], c["vocab"], bias=False)
        self.head.weight = self.emb.weight  # tied
        self.apply(self._init)
        for blk in self.blocks:
            for lin in (blk.o, blk.down):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02 / math.sqrt(2 * c["layers"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss


if __name__ == "__main__":
    for name, c in PRESETS.items():
        m = DCAI150M(c)
        pt_n = sum(p.numel() for p in m.parameters())
        rs_n = rust_export_param_count(c)
        print(f"{name:5s} -> PyTorch params: {pt_n:>13,} | Rust DCAICKP4 export: {rs_n:>13,}")
