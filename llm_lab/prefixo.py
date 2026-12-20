"""Prompt suave: k vetores treináveis colados antes dos bytes; os pesos do modelo ficam congelados."""
import torch
from torch import nn


class PromptSuave(nn.Module):
    def __init__(self, model, k):
        super().__init__()
        if k < 1:
            raise ValueError("k deve ser positivo")
        self.model = model
        for p in model.parameters():
            p.requires_grad_(False)
        largura = model.token.embedding_dim
        # começa perto de embeddings de verdade: k bytes sorteados do próprio vocabulário
        ids = torch.randint(0, model.token.num_embeddings, (k,))
        self.prefixo = nn.Parameter(model.token.weight[ids].detach().clone())
        self.k = k

    def forward(self, ids):
        b, t = ids.shape
        if self.k + t > self.model.context_len:
            raise ValueError("prefixo + texto passam do contexto")
        m = self.model
        x = torch.cat([self.prefixo.expand(b, -1, -1), m.token(ids)], 1)
        x = x + m.pos(torch.arange(self.k + t, device=ids.device))
        return m.head(m.norm(m.blocks(x)))[:, self.k:]
