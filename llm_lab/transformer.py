"""Decoder pre-norm pequeno; entrada B×T de IDs, saída B×T×V de logits."""
import torch
from torch import nn
from .attention import CausalSelfAttention


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_a = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads)
        self.norm_m = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x):
        x = x + self.attn(self.norm_a(x))
        return x + self.mlp(self.norm_m(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, context_len, width=32, heads=4, layers=2):
        super().__init__()
        if min(vocab_size, context_len, width, heads, layers) < 1:
            raise ValueError("dimensões devem ser positivas")
        self.context_len = context_len
        self.token = nn.Embedding(vocab_size,width)
        self.pos = nn.Embedding(context_len,width)
        self.blocks = nn.Sequential(*(Block(width,heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,vocab_size,bias=False)

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.context_len:
            raise ValueError("esperado [B,T] com 1 <= T <= context_len")
        x = self.token(ids) + self.pos(torch.arange(ids.size(1),device=ids.device))
        return self.head(self.norm(self.blocks(x)))
