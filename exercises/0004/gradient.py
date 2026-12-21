"""Dois tokens possíveis: y=1 ('sim'), y=0 ('não'); logits [0, w]."""
from math import exp, log1p

def prob_sim(w):
    if w >= 0:
        return 1 / (1 + exp(-w))
    e = exp(w)
    return e / (1 + e)

def perda(w, y):
    if y not in (0, 1):
        raise ValueError("alvo binário")
    # -log p(alvo), sem tomar log(0) mesmo para logits extremos.
    z = w if y == 0 else -w
    return max(z, 0) + log1p(exp(-abs(z)))

def derivada(w, y):
    return prob_sim(w) - y

def numerica(w, y, h=1e-5):
    if h <= 0:
        raise ValueError("h positivo")
    return (perda(w+h, y) - perda(w-h, y)) / (2*h)

def passo(w, y, taxa):
    return w - taxa * derivada(w, y)

if __name__ == "__main__":
    w, y = 0., 1
    novo = passo(w, y, .4)
    print(f"grad={derivada(w,y):.6f} finita={numerica(w,y):.6f} w={novo:.3f}")
    print(f"NLL: {perda(w,y):.6f} -> {perda(novo,y):.6f}")
