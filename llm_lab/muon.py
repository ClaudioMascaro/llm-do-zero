"""Muon: momento + ortogonalização de Newton–Schulz para matrizes ocultas."""
import torch


def ortogonalizar(g, passos=5):
    """Aproxima U·Vᵀ de g = U·S·Vᵀ: todos os valores singulares viram perto de 1."""
    if g.ndim != 2:
        raise ValueError("Muon só ortogonaliza matrizes")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    alta = x.size(0) > x.size(1)
    if alta:
        x = x.T
    for _ in range(passos):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return x.T if alta else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=.02, momento=.95, passos=5):
        super().__init__(params, dict(lr=lr, momento=momento, passos=passos))

    @torch.no_grad()
    def step(self):
        for grupo in self.param_groups:
            for p in grupo["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("v", torch.zeros_like(p))
                buf.mul_(grupo["momento"]).add_(p.grad)
                g = p.grad.add(buf, alpha=grupo["momento"])  # Nesterov
                d = ortogonalizar(g, grupo["passos"])
                escala = max(1, p.size(0) / p.size(1)) ** .5
                p.add_(d, alpha=-grupo["lr"] * escala)


def dividir_parametros(model):
    """Matrizes dos blocos vão para o Muon; embeddings, cabeça e normas, para o AdamW."""
    muon, adam = [], []
    for nome, p in model.named_parameters():
        (muon if p.ndim == 2 and nome.startswith("blocks.") else adam).append(p)
    return muon, adam
