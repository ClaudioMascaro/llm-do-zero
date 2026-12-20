"""Previsão de vários tokens: o mesmo tronco, uma cabeça a mais que prevê o byte depois do próximo."""
import torch
import torch.nn.functional as F
from torch import nn

from .transformer import TinyGPT


class DoisAFrente(nn.Module):
    def __init__(self, **arch):
        super().__init__()
        self.gpt = TinyGPT(**arch)
        self.cabeca2 = nn.Linear(arch.get("width", 32), arch["vocab_size"], bias=False)

    def tronco(self, ids):
        g = self.gpt
        x = g.token(ids) + g.pos(torch.arange(ids.size(1), device=ids.device))
        return g.norm(g.blocks(x))

    def forward(self, ids):
        """Logits do próximo byte (a cabeça de sempre) e do byte seguinte (a cabeça nova)."""
        h = self.tronco(ids)
        return self.gpt.head(h), self.cabeca2(h)


def multa_dois_a_frente(model, x, y, peso):
    """multa do próximo byte + peso × multa do byte depois do próximo (a última posição não tem esse alvo)."""
    l1, l2 = model(x)
    proximo = F.cross_entropy(l1.flatten(0, 1), y.flatten())
    if peso == 0:
        return proximo, proximo, None
    seguinte = F.cross_entropy(l2[:, :-1].flatten(0, 1), y[:, 1:].flatten())
    return proximo + peso * seguinte, proximo, seguinte
