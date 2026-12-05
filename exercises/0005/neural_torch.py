"""Versão PyTorch opcional (CPU); os mesmos dados, taxa e 80 passos."""
import torch
from torch.nn.functional import cross_entropy
from neural import TREINO, VALIDACAO, VOCAB, exemplos, perda_contagem

def tabela_torch(pares, n, passos=80, taxa=1.):
    x, y = torch.tensor(pares).T
    tabela = torch.zeros((n,n), dtype=torch.float64, requires_grad=True)
    for _ in range(passos):
        (g,) = torch.autograd.grad(cross_entropy(tabela[x], y), tabela)
        with torch.no_grad():
            tabela -= taxa*g
    return tabela.detach()

if __name__ == "__main__":
    torch.set_num_threads(1)
    treino = exemplos(TREINO)
    w = tabela_torch(treino, len(VOCAB))
    for nome, docs in [("treino", TREINO), ("validação", VALIDACAO)]:
        pares = exemplos(docs)
        x, y = torch.tensor(pares).T
        print(f"{nome}: contagem={perda_contagem(treino,pares):.6f} torch={cross_entropy(w[x],y).item():.6f}")
