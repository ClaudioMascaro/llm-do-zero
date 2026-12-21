"""Gráficos dos capítulos 7 a 11. Rode na raiz do código (com llm_lab) e o checkpoint do capítulo 10:
PYTHONPATH=.:/mnt/project-files/llm-do-zero/tools/figuras python cap07_11.py"""
import json
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from comum import AZUL, CINZA, LARANJA, TINTA, VERDE, VERMELHO, duas_linguas, num
from llm_lab.mini_gpt import MODEL, TRAIN, VALID, load_own_checkpoint, nll, setup, windows
from llm_lab.transformer import TinyGPT

CK = "/tmp/llm-curso-base.pt"


def virgula(ax, lang, eixo="y", casas=1):
    if lang != "pt":
        return
    f = FuncFormatter(lambda v, _: f"{v:.{casas}f}".replace(".", ","))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def caixa(ax, x, y, txt, cor, w=.9, h=.9, alpha=.18):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=cor, ec=cor, alpha=alpha))
    ax.text(x, y, txt, ha="center", va="center", fontsize=13, family="monospace")


def f07a(lang, T):
    texto = "banana"
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.axis("off")
    for j, ch in enumerate(texto):
        caixa(ax, j, 3, ch, CINZA, alpha=.25)
        ax.text(j, 3.62, str(j), ha="center", fontsize=9, color=CINZA)
    for k in range(3):
        y = 1.9 - k * 0.95
        for j in range(3):
            caixa(ax, k + j - .17, y, texto[k + j], VERDE, w=.42, h=.62)
            caixa(ax, k + j + 1 + .17 - 1 + .0 + .0, y, "", "white", w=0.001, h=0.001, alpha=0)
        for j in range(3):
            caixa(ax, k + j + 1 - .17 + .34 - .34 + .17 - .17 + .0, y, texto[k + j + 1], LARANJA, w=.42, h=.62)
        ax.text(-1.3, y, T(f"janela {k + 1}", f"window {k + 1}"), va="center", fontsize=10)
    ax.text(6.4, 1.9, T("x: entrada", "x: input"), color=VERDE, va="center", fontsize=10)
    ax.text(6.4, 1.45, T("y: respostas", "y: targets"), color=LARANJA, va="center", fontsize=10)
    ax.set_xlim(-1.5, 8)
    ax.set_ylim(-.4, 3.9)
    ax.set_title(T("T = 3, passo 1: y é x deslocada uma casa", "T = 3, stride 1: y is x shifted by one"), fontsize=11)
    return fig


def f07a_v2(lang, T):
    texto = "banana"
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.axis("off")
    for j, ch in enumerate(texto):
        caixa(ax, j, 3.2, ch, CINZA, alpha=.25)
        ax.text(j, 3.82, f"$x_{j}$", ha="center", fontsize=10, color=CINZA)
    for k in range(3):
        y = 2.0 - k * 1.0
        for j in range(3):
            caixa(ax, k + j, y + .2, texto[k + j], VERDE, w=.8, h=.38)
            caixa(ax, k + j + 1, y - .22, texto[k + j + 1], LARANJA, w=.8, h=.38)
        ax.text(-1.45, y, T(f"janela {k + 1}", f"window {k + 1}"), va="center", fontsize=10)
    ax.text(6.0, 2.2, T("entrada x", "input x"), color=VERDE, va="center", fontsize=10)
    ax.text(6.0, 1.78, T("respostas y", "targets y"), color=LARANJA, va="center", fontsize=10)
    ax.set_xlim(-1.6, 7.6)
    ax.set_ylim(-.6, 4.1)
    ax.set_title(T("T = 3, passo 1: cada resposta é o ID logo à direita", "T = 3, stride 1: each target is the ID just to the right"),
                 fontsize=11)
    return fig


def f07b(lang, T):
    a, b = "gato.", "sol."
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.axis("off")
    junto = a + b
    for j, ch in enumerate(junto):
        caixa(ax, j, 2, ch, VERDE if j < len(a) else AZUL, w=.85, h=.7, alpha=.22)
    ax.axvline(len(a) - .5, ymin=.35, ymax=.95, color=TINTA, lw=1, ls=":")
    ax.text(len(a) - .5, 2.75, T("fronteira", "boundary"), ha="center", fontsize=9)
    ax.annotate("", xy=(len(a) + .45, 1.05), xytext=(len(a) - 3.45, 1.05),
                arrowprops=dict(arrowstyle="<->", color=VERMELHO, lw=1.6))
    ax.text(len(a) - .5, .6, T("janela que cruza (T = 3): entrada “to.”, respostas “o.s” → adivinhar “s” depois do ponto",
                               "window that crosses (T = 3): input “to.”, targets “o.s” → guess “s” after the period"),
            ha="center", color=VERMELHO, fontsize=10)
    ax.annotate("", xy=(len(a) - .6, -.15), xytext=(-.4, -.15), arrowprops=dict(arrowstyle="<->", color=VERDE, lw=1.6))
    ax.annotate("", xy=(len(junto) - .6, -.15), xytext=(len(a) - .4, -.15), arrowprops=dict(arrowstyle="<->", color=AZUL, lw=1.6))
    ax.text(len(a) - .5, -.55, T("texto 1 / texto 2: toda janela certa cabe dentro de uma destas setas", "text 1 / text 2: every right window fits inside one of these arrows"),
            ha="center", fontsize=10)
    ax.set_xlim(-1, len(junto))
    ax.set_ylim(-.9, 3)
    return fig


def f08a(lang, T):
    t = 6
    w = np.tril(np.ones((t, t)))
    w = w / w.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(np.where(w > 0, w, np.nan), cmap="Greens", vmin=0, vmax=1.1)
    ax.grid(False)
    for i in range(t):
        for j in range(t):
            if w[i, j] > 0:
                ax.text(j, i, f"1/{i + 1}", ha="center", va="center", fontsize=10)
            else:
                ax.text(j, i, "0", ha="center", va="center", fontsize=10, color=CINZA)
    letras = list("banana")
    ax.set_xticks(range(t), [f"{j}:{c}" for j, c in enumerate(letras)])
    ax.set_yticks(range(t), [f"{j}:{c}" for j, c in enumerate(letras)])
    ax.set_xlabel(T("posição lida (s)", "position read (s)"))
    ax.set_ylabel(T("posição que pergunta (t)", "position asking (t)"))
    ax.set_title(T("Pesos da média do passado: $w_{ts}$", "Weights of the average of the past: $w_{ts}$"), fontsize=11)
    return fig


def pesos_reais(texto):
    model, _ = load_own_checkpoint(CK)
    ids = torch.tensor([list(texto.encode())])
    g = model
    x = g.token(ids) + g.pos(torch.arange(ids.size(1)))
    pesos = []
    with torch.no_grad():
        for bloco in g.blocks:
            h = bloco.norm_a(x)
            att = bloco.attn
            b, t, c = h.shape
            d = c // att.heads
            q, k, v = (z.reshape(b, t, att.heads, d).transpose(1, 2) for z in att.qkv(h).chunk(3, dim=-1))
            s = (q @ k.transpose(-2, -1)) / math.sqrt(d)
            s = s.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))
            pesos.append(s.softmax(-1)[0].numpy())
            x = bloco(x)
    return pesos


TEXTO = "Lia leva a cesta"


def f08b(lang, T):
    w = pesos_reais(TEXTO)[0][0]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(np.where(np.tril(np.ones_like(w)) > 0, w, np.nan), cmap="Greens", vmin=0, vmax=1)
    ax.grid(False)
    rot = [c if c != " " else "␣" for c in TEXTO]
    ax.set_xticks(range(len(rot)), rot)
    ax.set_yticks(range(len(rot)), rot)
    ax.set_xlabel(T("chave: posição lida", "key: position read"))
    ax.set_ylabel(T("consulta: posição que pergunta", "query: position asking"))
    fig.colorbar(ax.images[0], ax=ax, fraction=.046, pad=.04, label=T("peso", "weight"))
    ax.set_title(T("Pesos de atenção aprendidos (bloco 1, cabeça 1)", "Learned attention weights (block 1, head 1)"), fontsize=11)
    return fig


def f08c_escala(lang, T):
    g = torch.Generator().manual_seed(0)
    ds = [1, 2, 4, 8, 16, 32, 64, 128]
    sem, com = [], []
    for d in ds:
        q = torch.randn(20000, d, generator=g)
        k = torch.randn(20000, d, generator=g)
        p = (q * k).sum(1)
        sem.append(float(p.std()))
        com.append(float((p / math.sqrt(d)).std()))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(ds, sem, "o-", label=T(r"$q\cdot k$ sem divisão", r"$q\cdot k$ without scaling"))
    ax.plot(ds, com, "s-", label=T(r"$q\cdot k/\sqrt{d}$", r"$q\cdot k/\sqrt{d}$"))
    ax.plot(ds, [math.sqrt(d) for d in ds], ":", color=CINZA, label=r"$\sqrt{d}$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds, [str(d) for d in ds])
    ax.set_xlabel(T("tamanho d de cada vetor (cada marca dobra o d)", "size d of each vector (each mark doubles d)"))
    ax.set_ylabel(T("desvio padrão das notas", "standard deviation of the scores"))
    ax.set_title(T("Notas com entradas sorteadas de variância 1", "Scores for random inputs with variance 1"), fontsize=11)
    ax.legend()
    virgula(ax, lang)
    return fig


def f08c_cabecas(lang, T):
    w = pesos_reais(TEXTO)[1]
    fig, axs = plt.subplots(1, 4, figsize=(10, 3.0))
    rot = [c if c != " " else "␣" for c in TEXTO]
    for h, ax in enumerate(axs):
        ax.imshow(np.where(np.tril(np.ones_like(w[h])) > 0, w[h], np.nan), cmap="Greens", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(rot)), rot, fontsize=8)
        ax.set_yticks([])
        ax.set_title(T(f"cabeça {h + 1}", f"head {h + 1}"), fontsize=10)
    axs[0].set_yticks(range(len(rot)), rot, fontsize=8)
    fig.colorbar(axs[-1].images[0], ax=list(axs), fraction=.012, pad=.02, label=T("peso", "weight"))
    fig.suptitle(T("As 4 cabeças do bloco 2 olham para lugares diferentes", "The 4 heads of block 2 look at different places"),
                 fontsize=11)
    return fig


def f09a_gelu(lang, T):
    x = np.linspace(-4, 4, 400)
    gelu = 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(x, np.maximum(0, x), label="ReLU: max(0, x)", color=CINZA, ls="--")
    ax.plot(x, gelu, label=r"GELU: $x\,\Phi(x)$", lw=2.2)
    ax.axhline(0, color=TINTA, lw=.6)
    ax.axvline(0, color=TINTA, lw=.6)
    ax.set_xlabel("x")
    ax.set_title(T("A curva do MLP: negativos quase somem, positivos passam", "The MLP's curve: negatives almost vanish, positives pass"),
                 fontsize=11)
    ax.legend()
    return fig


def f09a_norma(lang, T):
    model, _ = load_own_checkpoint(CK)
    ids = torch.tensor([list(TEXTO.encode())])
    with torch.no_grad():
        x = model.token(ids) + model.pos(torch.arange(ids.size(1)))
        x = model.blocks[0](x)
        v = x[0, -1].numpy()
        n = model.blocks[1].norm_a(x)[0, -1].numpy()
        z = (v - v.mean()) / v.std()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), sharey=False)
    axs[0].bar(range(32), v, color=LARANJA)
    axs[0].set_title(T(f"antes: média {num(v.mean(), lang)}, desvio {num(v.std(), lang)}",
                       f"before: mean {num(v.mean(), lang)}, std {num(v.std(), lang)}"), fontsize=10)
    axs[1].bar(range(32), z, color=VERDE)
    axs[1].set_title(T("depois de centrar e escalar: média 0, desvio 1", "after centering and scaling: mean 0, std 1"), fontsize=10)
    for ax in axs:
        ax.set_xlabel(T("os 32 números de uma posição", "the 32 numbers of one position"))
        virgula(ax, lang)
    return fig


def f09b_param(lang, T):
    model = TinyGPT(**MODEL)
    partes = [(T("embedding de byte", "byte embedding"), model.token.weight.numel()),
              (T("embedding de posição", "position embedding"), model.pos.weight.numel()),
              (T("atenção (2 blocos)", "attention (2 blocks)"), sum(p.numel() for b in model.blocks for p in b.attn.parameters())),
              (T("MLP (2 blocos)", "MLP (2 blocks)"), sum(p.numel() for b in model.blocks for p in b.mlp.parameters())),
              (T("normalizações", "normalizations"), sum(p.numel() for n, p in model.named_parameters() if "norm" in n)),
              (T("tabela de saída", "output table"), model.head.weight.numel())]
    total = sum(v for _, v in partes)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    nomes = [p for p, _ in partes][::-1]
    vals = [v for _, v in partes][::-1]
    ax.barh(nomes, vals, color=VERDE)
    for i, v in enumerate(vals):
        ax.text(v + 200, i, f"{v:,}".replace(",", "." if lang == "pt" else ","), va="center", fontsize=10)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title(T(f"Onde estão os {total:,} parâmetros".replace(",", "."), f"Where the {total:,} parameters are"), fontsize=11)
    ax.grid(axis="y", visible=False)
    return fig


def curva10():
    setup(41)
    model = TinyGPT(**MODEL)
    t = MODEL["context_len"]
    train = [r for r in windows(TRAIN, t, 4) if len(r[1]) == t]
    valid = windows(VALID, t, t)
    rng = random.Random(41)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    perdas, val = [], [(0, nll(model, valid)[0])]
    for passo in range(150):
        rows = rng.choices(train, k=4)
        x, y = (torch.tensor(z) for z in zip(*rows))
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        opt.step()
        perdas.append(float(loss))
        if (passo + 1) % 6 == 0:
            val.append((passo + 1, nll(model, valid)[0]))
    return perdas, val


CURVA = None


def f10a(lang, T):
    global CURVA
    CURVA = CURVA or curva10()
    perdas, val = CURVA
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(range(1, 151), perdas, color=CINZA, lw=1, label=T("multa no lote de treino", "penalty on the training batch"))
    ax.plot(*zip(*val), "o-", color=VERDE, ms=3.5, label=T("multa na validação", "penalty on validation"))
    ax.axhline(3.506, color=LARANJA, ls="--", label=T("bigrama (3,51)", "bigram (3.51)"))
    ax.axvline(36, color=TINTA, ls=":", lw=1)
    ax.text(37, 5.2, T("36 passos:\nvalidação 2,93", "36 steps:\nvalidation 2.93"), fontsize=9)
    ax.set_xlabel(T("passo de treino", "training step"))
    ax.set_ylabel(T("nats por byte", "nats per byte"))
    ax.set_ylim(0, 6)
    ax.legend(loc="upper right")
    ax.set_title(T("Treino desce sem parar; a validação desce e depois sobe", "Training keeps going down; validation goes down, then up"),
                 fontsize=11)
    virgula(ax, lang)
    return fig


def f10b(lang, T):
    model, _ = load_own_checkpoint(CK)
    ids = list("A a a a ".encode())
    with torch.no_grad():
        z = model(torch.tensor([ids]))[0, -1]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, tau in zip(axs, (.5, 1., 2.)):
        p = torch.softmax(z / tau, -1)
        top = torch.topk(p, 6)
        rot = [chr(i) if chr(i) != " " else "␣" for i in top.indices.tolist()]
        ax.bar(rot, top.values.numpy(), color=VERDE if tau == 1 else (AZUL if tau < 1 else LARANJA))
        ax.set_title(T(f"temperatura τ = {num(tau, lang, 1)}", f"temperature τ = {num(tau, lang, 1)}"), fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.axhline(1 / 256, color=CINZA, ls=":", lw=.9)
        virgula(ax, lang)
    axs[0].set_ylabel(T("chance do próximo byte", "probability of the next byte"))
    axs[2].text(5.4, 1 / 256 + .012, "1/256", ha="right", fontsize=8, color=CINZA)
    fig.suptitle(T("Depois de “A a a a ”: as 6 maiores chances", "After “A a a a ”: the 6 largest probabilities"), fontsize=11, y=1.1)
    return fig


def f11a(lang, T):
    nomes = [T("original", "original"), T("só prosa", "prose only"), T("só código", "code only")]
    vals = [2.960, 2.726, 3.221]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.bar(nomes, vals, color=[CINZA, VERDE, LARANJA])
    for i, v in enumerate(vals):
        ax.text(i, v + .03, num(v, lang), ha="center")
    ax.set_ylim(0, 3.6)
    ax.set_ylabel(T("multa na prosa (nats por byte)", "penalty on prose (nats per byte)"))
    ax.grid(axis="x", visible=False)
    ax.set_title(T("Ler só código fez o modelo esquecer prosa", "Reading only code made the model forget prose"), fontsize=11)
    virgula(ax, lang)
    return fig


def f11b(lang, T):
    nomes = [T("inválido", "invalid"), T("fora do\nformato", "wrong\nformat"), T("sem\nreturn", "no\nreturn"), T("forma com\nreturn", "shape with\nreturn")]
    vals = [114, 0, 6, 0]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.bar(nomes, vals, color=[VERMELHO, CINZA, LARANJA, VERDE])
    for i, v in enumerate(vals):
        ax.text(i, v + 2, str(v), ha="center")
    ax.set_ylabel(T("respostas (de 120)", "answers (out of 120)"))
    ax.grid(axis="x", visible=False)
    ax.set_title(T("Carimbos do verificador de sintaxe", "The syntax checker's stamps"), fontsize=11)
    return fig


if __name__ == "__main__":
    for nome, f in [("f07a-janelas", f07a_v2), ("f07b-fronteiras", f07b), ("f08a-media", f08a), ("f08b-atencao", f08b),
                    ("f08c-escala", f08c_escala), ("f08c-cabecas", f08c_cabecas), ("f09a-gelu", f09a_gelu),
                    ("f09a-norma", f09a_norma), ("f09b-parametros", f09b_param), ("f10a-curva", f10a),
                    ("f10b-temperatura", f10b), ("f11a-placar", f11a), ("f11b-carimbos", f11b)]:
        duas_linguas(f, nome)
        print("ok", nome, flush=True)
