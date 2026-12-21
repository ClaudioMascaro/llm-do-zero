"""Caracteres: split por documento, vocabulário fechado no treino, NLL em nats."""
from collections import Counter
from math import exp, inf, isfinite, log

UNK = "<desconhecido>"
TREINO = ("aba", "aba", "aca")
VALIDACAO = ("abaca", "az")

def pares(documentos):
    for doc in documentos:
        yield from zip(doc, doc[1:])

class Contagem:
    def __init__(self, treino):
        treino = tuple(treino)
        self.vocab = set("".join(treino)) | {UNK}
        self.duplas = Counter(pares(treino))
        self.contextos = Counter()
        self.alvos = Counter()
        for (x, y), n in self.duplas.items():
            self.contextos[x] += n
            self.alvos[y] += n

    def prob(self, x, y, ordem, alpha):
        if ordem not in (1, 2) or not isfinite(alpha) or alpha < 0:
            raise ValueError("ordem 1 ou 2 e alpha finito não negativo")
        x = x if x in self.vocab else UNK
        y = y if y in self.vocab else UNK
        n, total = ((self.alvos[y], self.alvos.total()) if ordem == 1
                    else (self.duplas[x, y], self.contextos[x]))
        den = total + alpha * len(self.vocab)
        if den == 0:
            raise ValueError("contexto sem observações: use suavização")
        return (n + alpha) / den

def avaliar(modelo, docs, ordem, alpha):
    custos = []
    for x, y in pares(docs):
        p = modelo.prob(x, y, ordem, alpha)
        custos.append(-log(p) if p else inf)
    if not custos:
        raise ValueError("não há alvos")
    nll = sum(custos) / len(custos)
    return nll, exp(nll)

if __name__ == "__main__":
    m = Contagem(TREINO)
    for ordem, alpha in [(1, 1), (2, 0), (2, 1)]:
        nll, ppl = avaliar(m, VALIDACAO, ordem, alpha)
        print(f"ordem={ordem} alpha={alpha} alvos=5 NLL={nll:.4f} PPL={ppl:.4f}")
