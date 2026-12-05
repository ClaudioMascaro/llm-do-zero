"""Bigramas: uma linha de logits por contexto; SGD de lote completo."""
from collections import Counter
from math import exp, log

TREINO = ("aba", "aab", "bba", "bab")
VALIDACAO = ("aaaa", "bbbb")
VOCAB = tuple(sorted(set("".join(TREINO))))
IDS = {c:i for i,c in enumerate(VOCAB)}

def exemplos(docs):
    return [(IDS[a], IDS[b]) for d in docs for a,b in zip(d, d[1:])]

def log_probs(linha):
    m = max(linha)
    z = log(sum(exp(x-m) for x in linha))
    return [(x-m)-z for x in linha]

def perda(w, pares):
    return -sum(log_probs(w[x])[y] for x,y in pares) / len(pares)

def gradiente(w, pares):
    grad = [[0.] * len(linha) for linha in w]
    for x, y in pares:
        for j, lp in enumerate(log_probs(w[x])):
            grad[x][j] += (exp(lp) - (j == y)) / len(pares)
    return grad

def treinar(pares, n, passos=80, taxa=1.):
    w = [[0.]*n for _ in range(n)]
    for _ in range(passos):
        grad = gradiente(w, pares)
        w = [[val-taxa*g for val,g in zip(linha, dg)] for linha,dg in zip(w,grad)]
    return w

def perda_contagem(treino, avaliacao):
    # Sem suavização: neste desenho, as quatro transições ocorrem no treino.
    pares, ctx = Counter(treino), Counter(x for x,y in treino)
    if any(pares[x,y] == 0 for x,y in avaliacao):
        return float("inf")
    return -sum(log(pares[x,y]/ctx[x]) for x,y in avaliacao) / len(avaliacao)

if __name__ == "__main__":
    treino = exemplos(TREINO)
    w = treinar(treino, len(VOCAB))
    for nome, dados in [("treino", treino), ("validação", exemplos(VALIDACAO))]:
        print(f"{nome}: alvos={len(dados)} contagem={perda_contagem(treino,dados):.6f} neural={perda(w,dados):.6f}")
