"""Otimizadores em Python puro: SGD, momento, AdamW e o cronograma da taxa."""
from math import cos, pi, sqrt

CURVAS = (1., 100.)  # vale comprido: 100 vezes mais íngreme na segunda direção


def perda(w, curvas=CURVAS):
    return .5 * sum(c * x * x for c, x in zip(curvas, w))


def gradiente(w, curvas=CURVAS):
    return [c * x for c, x in zip(curvas, w)]


class SGD:
    def passo(self, w, g, taxa):
        return [x - taxa * d for x, d in zip(w, g)]


class Momento:
    def __init__(self, beta=.9):
        self.beta, self.v = beta, None

    def passo(self, w, g, taxa):
        if self.v is None:
            self.v = [0.] * len(w)
        self.v = [self.beta * v + d for v, d in zip(self.v, g)]
        return [x - taxa * v for x, v in zip(w, self.v)]


class AdamW:
    def __init__(self, beta1=.9, beta2=.999, eps=1e-8, decaimento=0.):
        self.b1, self.b2, self.eps, self.decaimento = beta1, beta2, eps, decaimento
        self.m = self.v = None
        self.t = 0

    def passo(self, w, g, taxa):
        if self.m is None:
            self.m, self.v = [0.] * len(w), [0.] * len(w)
        self.t += 1
        self.m = [self.b1 * m + (1 - self.b1) * d for m, d in zip(self.m, g)]
        self.v = [self.b2 * v + (1 - self.b2) * d * d for v, d in zip(self.v, g)]
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        return [x - taxa * ((m / c1) / (sqrt(v / c2) + self.eps) + self.decaimento * x)
                for x, m, v in zip(w, self.m, self.v)]


def cronograma(t, total, pico, aquecimento):
    """Sobe em linha reta até o pico e desce em cosseno até zero no último passo."""
    if not 0 <= t < total or not 0 <= aquecimento < total:
        raise ValueError("passo ou aquecimento fora do treino")
    if t < aquecimento:
        return pico * (t + 1) / aquecimento
    resto = (t - aquecimento) / max(1, total - 1 - aquecimento)
    return pico * .5 * (1 + cos(pi * resto))


def otimizar(otimizador, passos, taxa, w=(1., 1.), aquecimento=None):
    w, historico = list(w), [perda(w)]
    for t in range(passos):
        eta = taxa if aquecimento is None else cronograma(t, passos, taxa, aquecimento)
        w = otimizador.passo(w, gradiente(w), eta)
        historico.append(perda(w))
    return w, historico


RECEITAS = (
    ("SGD, taxa 0,019", SGD, .019, None),
    ("SGD, taxa 0,02", SGD, .02, None),
    ("SGD, taxa 0,021", SGD, .021, None),
    ("momento, taxa 0,005", Momento, .005, None),
    # Decaimento zero nas duas receitas abaixo: comparamos só o jeito de andar.
    ("AdamW sem decaimento, taxa 0,1", AdamW, .1, None),
    ("AdamW sem decaimento, pico 0,1, aquecimento 10 e cosseno", AdamW, .1, 10),
)


if __name__ == "__main__":
    for nome, classe, taxa, aquecimento in RECEITAS:
        _, h = otimizar(classe(), 100, taxa, aquecimento=aquecimento)
        print(f"{nome:56} perda após 100 passos = {h[-1]:.2g}")
