"""Gráficos das pílulas 5c, 5d, 10c e 10d. Rode na raiz do código (llm_lab) com o checkpoint do capítulo 10:
PYTHONPATH=.:<pasta desta ferramenta>:<repo das aulas>/exercises/0005c python cap05_10.py"""
import json
import random
from math import cos, pi

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.ticker import FuncFormatter

from comum import AZUL, CINZA, LARANJA, TINTA, VERDE, VERMELHO, duas_linguas, num
from otimizadores import SGD, AdamW, Momento, cronograma, otimizar, perda, gradiente


def virgula(ax, lang, eixo="y", casas=1):
    if lang != "pt":
        return
    f = FuncFormatter(lambda v, _: f"{v:.{casas}f}".replace(".", ","))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def caminho(classe, taxa, passos, aquecimento=None):
    o, w, pts = classe(), [1., 1.], [(1., 1.)]
    for t in range(passos):
        eta = taxa if aquecimento is None else cronograma(t, passos, taxa, aquecimento)
        w = o.passo(w, gradiente(w), eta)
        pts.append(tuple(w))
    return np.array(pts)


def f05c_vale(lang, T):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axs[0]
    a, b = np.meshgrid(np.linspace(-.2, 1.1, 200), np.linspace(-1.2, 1.2, 200))
    ax.contour(a, b, .5 * (a ** 2 + 100 * b ** 2), levels=[.5, 2, 8, 20, 50], colors=CINZA, linewidths=.7)
    for classe, taxa, cor, rot in ((SGD, .019, VERDE, T("SGD, η = 0,019", "SGD, η = 0.019")),
                                   (Momento, .005, LARANJA, T("momento, η = 0,005", "momentum, η = 0.005"))):
        p = caminho(classe, taxa, 40)
        ax.plot(p[:, 0], p[:, 1], "o-", ms=2.5, lw=1, color=cor, label=rot)
    ax.plot(0, 0, "*", color=TINTA, ms=10)
    ax.set_xlabel("$w_1$ " + T("(chão, curva 1)", "(floor, curvature 1)"))
    ax.set_ylabel("$w_2$ " + T("(parede, curva 100)", "(wall, curvature 100)"))
    ax.set_title(T("Os 40 primeiros passos no vale", "The first 40 steps in the valley"), fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    virgula(ax, lang)
    virgula(ax, lang, "x")
    ax = axs[1]
    for classe, taxa, cor, rot in ((SGD, .019, VERDE, "SGD 0,019"), (SGD, .02, CINZA, "SGD 0,02"), (SGD, .021, VERMELHO, "SGD 0,021"),
                                   (Momento, .005, LARANJA, T("momento 0,005", "momentum 0.005"))):
        _, h = otimizar(classe(), 100, taxa)
        ax.semilogy(h, color=cor, label=rot if lang == "pt" else rot.replace(",", "."))
    ax.set_ylim(1e-5, 1e4)
    ax.set_xlabel(T("passo", "step"))
    ax.set_ylabel(T("multa (escala log)", "penalty (log scale)"))
    ax.set_title(T("A multa em 100 passos", "The penalty over 100 steps"), fontsize=11)
    ax.legend(fontsize=9)
    return fig


def f05c_teto(lang, T):
    eta = np.linspace(0, .045, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(eta, np.abs(1 - eta * 1), label=T("chão: |1 − η·1|", "floor: |1 − η·1|"), color=VERDE)
    ax.plot(eta, np.abs(1 - eta * 100), label=T("parede: |1 − η·100|", "wall: |1 − η·100|"), color=VERMELHO)
    ax.axhline(1, color=TINTA, lw=.8, ls=":")
    ax.axvline(.02, color=VERMELHO, lw=.8, ls="--")
    ax.axvline(.038, color=LARANJA, lw=.8, ls="--")
    ax.text(.0205, 2.6, T("teto do SGD\n2/100 = 0,02", "SGD ceiling\n2/100 = 0.02"), fontsize=9, color=VERMELHO)
    ax.text(.0385, 2.6, T("teto do momento\n2(1+β)/100 = 0,038", "momentum ceiling\n2(1+β)/100 = 0.038"), fontsize=9, color=LARANJA)
    ax.set_ylim(0, 3.5)
    ax.set_xlabel(T("taxa η", "learning rate η"))
    ax.set_ylabel(T("fator por passo", "factor per step"))
    ax.set_title(T("Acima de 1, a direção explode; abaixo, encolhe", "Above 1, the direction explodes; below, it shrinks"), fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    virgula(ax, lang, "x", 2)
    virgula(ax, lang)
    return fig


def cientifico(x, lang):
    m, e = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m.replace('.', ',') if lang == 'pt' else m}·10{str(int(e)).translate(sup)}"


def f05d_placar(lang, T):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for classe, taxa, aq, cor, rot in ((SGD, .019, None, VERDE, T("SGD 0,019", "SGD 0.019")),
                                       (Momento, .005, None, LARANJA, T("momento 0,005", "momentum 0.005")),
                                       (AdamW, .1, None, AZUL, T("AdamW 0,1", "AdamW 0.1")),
                                       (AdamW, .1, 10, TINTA, T("AdamW, aquecimento + cosseno", "AdamW, warmup + cosine"))):
        _, h = otimizar(classe(), 100, taxa, aquecimento=aq)
        ax.semilogy(h, color=cor, label=f"{rot}: {num(h[-1], lang, 3) if h[-1] > .001 else cientifico(h[-1], lang)}")
    ax.set_xlabel(T("passo", "step"))
    ax.set_ylabel(T("multa (escala log)", "penalty (log scale)"))
    ax.set_title(T("O placar no vale, 100 passos", "The scoreboard in the valley, 100 steps"), fontsize=11)
    ax.legend(fontsize=9)
    return fig


def f05d_cronograma(lang, T):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
    ax = axs[0]
    ax.plot([cronograma(t, 100, .1, 10) for t in range(100)], color=VERDE)
    ax.axvline(10, color=CINZA, ls=":")
    ax.set_xlabel(T("passo t", "step t"))
    ax.set_ylabel(r"$\eta_t$")
    ax.set_title(T("Aquecimento de 10 passos e descida em cosseno", "10-step warmup and cosine decay"), fontsize=11)
    virgula(ax, lang, casas=2)
    ax = axs[1]
    t = np.unique(np.logspace(0, 3.7, 60).astype(int))
    sem = (1 - .9 ** t) / np.sqrt(1 - .999 ** t)
    ax.plot(t, sem, "o-", ms=3, color=VERMELHO, label=T("sem correção", "without correction"))
    ax.plot(t, np.ones_like(t), "s-", ms=3, color=VERDE, label=T("com correção", "with correction"))
    ax.set_xscale("log")
    ax.set_xlabel(T("passo t (escala log)", "step t (log scale)"))
    ax.set_ylabel(T("passo ÷ η, gradiente constante", "step ÷ η, constant gradient"))
    ax.set_title(T("A correção de viés do Adam", "Adam’s bias correction"), fontsize=11)
    ax.legend(fontsize=9)
    virgula(ax, lang)
    return fig


def gradiente_real():
    from llm_lab.mini_gpt import MODEL, TRAIN, setup, windows
    from llm_lab.transformer import TinyGPT
    setup(41)
    model = TinyGPT(**MODEL)
    train = [r for r in windows(TRAIN, 64, 4) if len(r[1]) == 64]
    rows = random.Random(41).choices(train, k=4)
    x, y = (torch.tensor(z) for z in zip(*rows))
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return model.blocks[0].mlp[0].weight.grad.detach().clone()


def ns(g, passos=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / g.norm()
    alto = x.size(0) > x.size(1)
    if alto:
        x = x.T
    for _ in range(passos):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return x.T if alto else x


def f10c_volumes(lang, T):
    g = gradiente_real()
    antes = torch.linalg.svdvals(g / g.norm()).numpy()
    depois = torch.linalg.svdvals(ns(g)).numpy()
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5), sharex=True)
    axs[0].bar(range(31), antes[:31], color=LARANJA)
    axs[0].bar([31], [antes[31]], color=CINZA)
    axs[0].set_yscale("log")
    axs[0].set_title(T(f"gradiente dividido pelo tamanho total: o maior é {antes[0] / antes[30]:.0f} vezes o 31º (escala log)",
                       f"gradient divided by its total size: the largest is {antes[0] / antes[30]:.0f} times the 31st (log scale)"), fontsize=10)
    axs[1].bar(range(31), depois[:31], color=VERDE)
    axs[1].bar([31], [depois[31]], color=CINZA)
    axs[1].axhline(1, color=TINTA, ls=":", lw=.8)
    axs[1].set_title(T(f"depois de 5 passos: {num(depois[:31].min(), lang)} a {num(depois.max(), lang)}",
                       f"after 5 steps: {num(depois[:31].min(), lang)} to {num(depois.max(), lang)}"), fontsize=10)
    virgula(axs[1], lang)
    for ax in axs:
        ax.set_xticks([0, 7, 15, 23, 31], ["1", "8", "16", "24", "32"])
        ax.set_xlabel(T("valores singulares, do 1º (maior) ao 32º", "singular values, from the 1st (largest) to the 32nd"))
    fig.suptitle(T("Os 32 volumes do gradiente da matriz do MLP (bloco 1), no primeiro passo; o 32º, em cinza, é zero",
                   "The 32 volumes of the MLP matrix’s gradient (block 1), at the first step; the 32nd, in gray, is zero"),
                 fontsize=11, y=1.04)
    return fig


def f10c_polinomio(lang, T):
    a, b, c = 3.4445, -4.7750, 2.0315
    s = np.linspace(0, 1.05, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = s.copy()
    for k in range(1, 6):
        x = a * x + b * x ** 3 + c * x ** 5
        if k in (1, 2, 5):
            ax.plot(s, x, label=T(f"depois de {k} passo{'s' if k > 1 else ''}", f"after {k} step{'s' if k > 1 else ''}"),
                    color={1: LARANJA, 2: AZUL, 5: VERDE}[k])
    ax.plot(s, s, ":", color=CINZA, label=T("sem mudar", "unchanged"))
    ax.axhline(1, color=TINTA, lw=.6)
    ax.set_xlabel(T("volume antes", "volume before"))
    ax.set_ylabel(T("volume depois", "volume after"))
    ax.set_title(T(r"$p(\sigma) = 3{,}4445\,\sigma - 4{,}7750\,\sigma^3 + 2{,}0315\,\sigma^5$",
                   r"$p(\sigma) = 3.4445\,\sigma - 4.7750\,\sigma^3 + 2.0315\,\sigma^5$"), fontsize=11)
    ax.legend(fontsize=9)
    virgula(ax, lang)
    virgula(ax, lang, "x")
    return fig


def f10d_grade(lang, T):
    rodadas = json.load(open("experiments/0010c-muon/evidencia.json"))["rodadas"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    marcas = [.001, .003, .01, .03, .1]
    for ax, d in zip(axs, rodadas):
        for nome, linhas, cor in ((T("AdamW sozinho", "AdamW alone"), d["adamw_sozinho"], AZUL),
                                  (T("Muon nos blocos + AdamW", "Muon on the blocks + AdamW"), d["muon_mais_adamw"]["grade"], VERDE)):
            tx = [r["taxa"] for r in linhas]
            ax.plot(tx, [r["mediana"] for r in linhas], "o-", color=cor, label=nome)
            for r in linhas:
                ax.plot([r["taxa"]] * 3, r["nll"], ".", color=cor, alpha=.45)
            melhor = min(linhas, key=lambda r: r["mediana"])
            ax.plot(melhor["taxa"], melhor["mediana"], "*", color=cor, ms=16, mec=TINTA, mew=.6)
        ax.set_xscale("log")
        ax.set_xticks(marcas, [num(m, lang, 3) for m in marcas])
        ax.minorticks_off()
        ax.set_xlabel(T("taxa η (escala log)", "learning rate η (log scale)"))
        ax.set_title(T(f"{d['passos']} passos, 3 sementes (estrela: o melhor de cada um)",
                       f"{d['passos']} steps, 3 seeds (star: each one’s best)"), fontsize=10)
        virgula(ax, lang)
    axs[0].set_ylabel(T("multa na validação", "validation penalty"))
    axs[1].set_ylim(2.8, 4.4)
    axs[0].legend(fontsize=9)
    return fig


if __name__ == "__main__":
    for nome, f in [("f05c-vale", f05c_vale), ("f05c-teto", f05c_teto), ("f05d-placar", f05d_placar),
                    ("f05d-cronograma", f05d_cronograma), ("f10c-volumes", f10c_volumes), ("f10c-polinomio", f10c_polinomio),
                    ("f10d-grade", f10d_grade)]:
        duas_linguas(f, nome)
        print("ok", nome, flush=True)
