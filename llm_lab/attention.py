"""Autoatenção causal explícita: [B,T,C] → [B,T,C]."""
import math
import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width deve ser divisível pelo número positivo de cabeças")
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x, *, causal=True):
        # causal=False existe para o controle negativo do experimento, não para o GPT.
        b, t, c = x.shape
        d = c // self.heads
        q, k, v = (z.reshape(b,t,self.heads,d).transpose(1,2)
                   for z in self.qkv(x).chunk(3, dim=-1))
        scores = (q @ k.transpose(-2,-1)) / math.sqrt(d)
        if causal:
            future = torch.ones(t,t, device=x.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        mixed = scores.softmax(dim=-1) @ v
        return self.proj(mixed.transpose(1,2).reshape(b,t,c))
