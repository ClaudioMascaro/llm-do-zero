"""LoRA: congela uma camada linear e aprende só uma correção de posto baixo, B·A."""
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, posto, alfa=None):
        super().__init__()
        if posto < 1:
            raise ValueError("posto deve ser positivo")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(posto, base.in_features) / base.in_features ** .5)
        self.B = nn.Parameter(torch.zeros(base.out_features, posto))  # começa sem mudar nada
        self.escala = (alfa or posto) / posto

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.escala

    def fundir(self):
        """Devolve uma Linear comum com W + escala·B·A, sem custo extra na inferência."""
        nova = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            nova.weight.copy_(self.base.weight + self.escala * self.B @ self.A)
            if self.base.bias is not None:
                nova.bias.copy_(self.base.bias)
        return nova


ALVOS = ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")


def aplicar_lora(model, posto, alfa=None):
    """Congela o modelo inteiro e troca as 4 matrizes de cada bloco por LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    for bloco in model.blocks:
        for caminho in ALVOS:
            pai_nome, filho = caminho.rsplit(".", 1)
            pai = bloco.get_submodule(pai_nome)
            setattr(pai, filho, LoRALinear(getattr(pai, filho), posto, alfa))
    return model


def treinaveis(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
