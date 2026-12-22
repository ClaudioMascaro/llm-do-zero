"""Sorteio condicional em uma tabela fixa. Sem treino, sem GPU."""
from math import exp, isfinite, log
from random import Random

TOKENS = ("a", "b")
# Log-pesos; softmax a T=1 recupera 3/4 e 1/4 na primeira linha.
LOGITS = {"a": (log(3), 0.), "b": (log(4), log(6))}

def probabilidades(logits, temperatura):
    if not isfinite(temperatura) or temperatura <= 0:
        raise ValueError("temperatura finita positiva")
    maior = max(logits)
    massas = [exp((s - maior) / temperatura) for s in logits]
    return [m / sum(massas) for m in massas]

def gerar(inicio, passos, modo, seed=0, temperatura=1., logits=LOGITS):
    if modo not in ("guloso", "amostra") or passos < 0:
        raise ValueError("modo inválido ou passos negativos")
    rng = Random(seed)
    texto = inicio
    for _ in range(passos):
        linha = logits[texto[-1]]
        if modo == "guloso":
            # Em empate vale o primeiro token, na ordem fixa do vocabulário.
            token = TOKENS[max(range(len(TOKENS)), key=linha.__getitem__)]
        else:
            token = rng.choices(TOKENS, weights=probabilidades(linha, temperatura))[0]
        texto += token
    return texto

if __name__ == "__main__":
    for modo in ("guloso", "amostra"):
        saidas = [gerar("a", 8, modo, s) for s in range(32)]
        print(modo, "seed=0:", saidas[0], "distintas em 32:", len(set(saidas)))
