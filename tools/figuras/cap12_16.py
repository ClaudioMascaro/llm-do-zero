"""Gráficos dos capítulos 12 a 16, a partir das evidências dos experimentos. Rode na raiz do código:
PYTHONPATH=.:<pasta desta ferramenta> python cap12_16.py"""
import json
import sys
import math
import statistics as st

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from comum import AZUL, CINZA, LARANJA, TINTA, VERDE, VERMELHO, duas_linguas, num


def virgula(ax, lang, eixo="y", casas=1):
    if lang != "pt":
        return
    f = FuncFormatter(lambda v, _: f"{v:.{casas}f}".replace(".", ","))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def ev(nome):
    return json.load(open(f"experiments/{nome}/evidencia.json"))


def f12a_mascara(lang, T):
    ids = list("P: Quem leva a cesta?\nR: Lia.\n")
    mask = [0] * 24 + [1] * 5
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.axis("off")
    for i, ch in enumerate(ids[1:]):
        cor = LARANJA if mask[i] else CINZA
        ax.add_patch(plt.Rectangle((i, 0), .92, .9, color=cor, alpha=.25 if not mask[i] else .5))
        ax.text(i + .46, .45, {"\n": "⏎", " ": "␣"}.get(ch, ch), ha="center", va="center", fontsize=11, family="monospace")
        ax.text(i + .46, -.35, str(mask[i]), ha="center", fontsize=10, color=LARANJA if mask[i] else CINZA)
    ax.text(-1.2, .45, T("previsto:", "predicted:"), ha="right", va="center", fontsize=10)
    ax.text(-1.2, -.35, T("máscara:", "mask:"), ha="right", va="center", fontsize=10)
    ax.set_xlim(-6, 30)
    ax.set_ylim(-.8, 1.3)
    ax.set_title(T("Os 29 bytes previstos de um exemplo: 24 da pergunta (0) e 5 da resposta (1)",
                   "The 29 predicted bytes of one example: 24 from the question (0) and 5 from the answer (1)"), fontsize=11)
    return fig


def f12b_troca(lang, T):
    d = ev("0012-sft-lora")
    pts = []
    for r in d["receitas"]:
        if not r["multa_so_na_resposta"]:
            continue
        m = r["mediana"]
        rot = (T(f"completo · taxa {num(r['taxa'], lang, 3)}", f"full · rate {r['taxa']}") if r["metodo"] == "completo"
               else T(f"LoRA r={r['posto']} · taxa {num(r['taxa'], lang, 2)}", f"LoRA r={r['posto']} · rate {r['taxa']}"))
        pts.append((m["multa_prosa"], m["acertos_treino"], rot, VERDE if r["metodo"] == "completo" else LARANJA))
    desloc = {0: (6, 5), 1: (6, -15), 2: (-60, 8), 3: (6, 5), 4: (-96, 8), 5: (-80, -16), 6: (6, 5)}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, (x, y, rot, cor) in enumerate(pts):
        ax.plot(x, y, "o", color=cor, ms=8)
        ax.annotate(rot, (x, y), textcoords="offset points", xytext=desloc.get(i, (6, 5)), fontsize=8.5)
    ax.axvline(d["base"]["multa_prosa"], color=CINZA, ls=":")
    ax.text(d["base"]["multa_prosa"] + .03, .3, T("prosa do\ncapítulo 10", "chapter 10\nprose"), fontsize=8.5, color=CINZA)
    ax.set_xlabel(T("multa na prosa (esquecimento →)", "penalty on prose (forgetting →)"))
    ax.set_ylabel(T("respostas certas no treino (de 6)", "right answers on training (out of 6)"))
    ax.set_title(T("Aprender contra esquecer: medianas de 3 sementes", "Learning versus forgetting: medians of 3 seeds"), fontsize=11)
    ax.set_xlim(2.8, 5.4)
    ax.set_ylim(-.5, 6.8)
    virgula(ax, lang, "x")
    return fig


def f13a_sigmoide(lang, T):
    m = np.linspace(-6, 8, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(m, np.log1p(np.exp(-m)), color=VERDE, lw=2, label=T(r"multa $-\ln\sigma(m)$", r"penalty $-\ln\sigma(m)$"))
    ax.plot(m, 1 / (1 + np.exp(m)), color=LARANJA, lw=2, label=T(r"força do empurrão $\sigma(-m)$", r"strength of the push $\sigma(-m)$"))
    for x in (0, 2, 6):
        ax.plot([x], [1 / (1 + math.exp(x))], "o", color=LARANJA, ms=5)
    for x in (0, 2):
        y = math.log1p(math.exp(-x))
        ax.plot([x], [y], "o", color=VERDE, ms=5)
        ax.annotate(num(y, lang, 2), (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color=VERDE)
    ax.set_ylabel(T("valor", "value"))
    ax.axvline(0, color=TINTA, lw=.6)
    ax.set_xlabel(T("margem m", "margin m"))
    ax.set_ylim(0, 3)
    ax.set_title(T("Quando a margem cresce, a multa e o empurrão somem", "As the margin grows, the penalty and the push fade"), fontsize=11)
    ax.legend(fontsize=9)
    virgula(ax, lang)
    return fig


def f13b_mudancas(lang, T):
    d = ev("0013-dpo")
    p = d["partida"]["treino"]
    nomes, pref, rej, fim = [T("início", "start")], [p["multa_preferida"]], [p["multa_rejeitada"]], [p["chance_fim_de_linha"]]
    for r in d["receitas"]:
        if r["receita"] == "sft_preferida" and r["taxa"] != .002:
            continue
        rot = {"sft_preferida": "SFT", "dpo": "DPO", "dpo_mais_sft": "DPO+SFT"}[r["receita"]]
        if r["beta"]:
            rot += f"\nβ {num(r['beta'], lang, 1)}"
        nomes.append(rot)
        pref.append(r["treino"]["multa_preferida"])
        rej.append(r["treino"]["multa_rejeitada"])
        fim.append(r["treino"]["chance_fim_de_linha"])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.7))
    x = np.arange(len(nomes))
    axs[0].bar(x - .2, pref, .4, color=VERDE, label=T("preferida (frase inteira)", "chosen (full sentence)"))
    axs[0].bar(x + .2, rej, .4, color=LARANJA, label=T("rejeitada (curta)", "rejected (short)"))
    axs[0].set_xticks(x, nomes, fontsize=8.5)
    axs[0].set_ylabel(T("multa por byte", "penalty per byte"))
    axs[0].legend(fontsize=8.5)
    axs[0].set_title(T("Com o DPO puro, a multa da rejeitada dispara", "With DPO alone, the rejected answer’s penalty shoots up"), fontsize=10)
    axs[1].bar(x, fim, color=[VERDE if f > .9 else (VERMELHO if f < .6 else CINZA) for f in fim])
    axs[1].set_xticks(x, nomes, fontsize=8.5)
    axs[1].set_ylim(0, 1.05)
    axs[1].set_ylabel(T("chance de parar depois da frase", "probability of stopping after the sentence"))
    axs[1].set_title(T("E o sinal de parar vai junto", "And the stop signal goes with it"), fontsize=10)
    for ax in axs:
        ax.grid(axis="x", visible=False)
        virgula(ax, lang)
    return fig


def f14a_grupo(lang, T):
    p = np.linspace(0, .5, 300)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for g, cor in ((2, VERMELHO), (8, AZUL), (16, VERDE)):
        axs[0].plot(p, 1 - (1 - p) ** g - p ** g, color=cor, label=f"G = {g}")
    axs[0].set_xlabel(T("acerto da pergunta, p", "success rate of the question, p"))
    axs[0].set_ylabel(T("chance de o grupo ter sinal", "probability the group has a signal"))
    axs[0].set_title(T(r"Grupo com acerto e erro: $1 - (1-p)^G - p^G$", r"Group with a hit and a miss: $1 - (1-p)^G - p^G$"), fontsize=10)
    axs[0].legend(fontsize=9)
    virgula(axs[0], lang)
    virgula(axs[0], lang, "x")
    r = np.array([1., 0, 0, 0])
    a = (r - r.mean()) / r.std()
    axs[1].bar(["Lia.", "Lio.", "Ana.", "Li a."], a, color=[VERDE, LARANJA, LARANJA, LARANJA])
    for i, v in enumerate(a):
        axs[1].text(i, v + .06 if v > 0 else v / 2, num(v, lang), ha="center", va="bottom" if v > 0 else "center",
                    color=TINTA if v > 0 else "white")
    axs[1].axhline(0, color=TINTA, lw=.6)
    axs[1].set_ylabel(T("vantagem", "advantage"))
    axs[1].set_title(T("Um grupo de 4 com uma certa", "A group of 4 with one right answer"), fontsize=10)
    axs[1].grid(axis="x", visible=False)
    virgula(axs[1], lang)
    return fig


def f14b_trajetorias(lang, T):
    d = ev("0014-grpo")
    rec = next(r for r in d["receitas"] if r["grupo"] == 8)
    perguntas = list(rec["rodadas"][0]["historia"][0]["acerto_sorteado"])[:6]
    passos = [h["passo"] for h in rec["rodadas"][0]["historia"]]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    cores = [VERDE, AZUL, LARANJA, VERMELHO, CINZA, TINTA]
    for q, cor in zip(perguntas, cores):
        med = [st.median(r["historia"][i]["acerto_sorteado"][q] for r in rec["rodadas"]) for i in range(len(passos))]
        ax.plot(passos, med, "o-", color=cor, ms=4, label=q)
    ax.set_xlabel(T("passo do GRPO", "GRPO step"))
    ax.set_ylabel(T("acerto em 32 sorteios (mediana)", "success over 32 samples (median)"))
    ax.set_title(T("G = 8: as que acertavam às vezes sobem; as raras e a canoa vão a zero", "G = 8: the sometimes-right ones rise; the rare ones and the canoe go to zero"),
                 fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    ax.set_ylim(-.03, 1.05)
    virgula(ax, lang)
    return fig


def f15a_pareto(lang, T):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    pts = {"A": (2 / 3, 0), "B": (1, 0), "C": (0, 1)}
    for k, (x, y) in pts.items():
        cor = CINZA if k == "A" else VERDE
        ax.plot(x, y, "o", ms=12, color=cor)
        ax.annotate(k, (x, y), textcoords="offset points", xytext=(9, 6), fontsize=12)
    ax.annotate("", xy=(.97, 0), xytext=(2 / 3 + .03, 0), arrowprops=dict(arrowstyle="->", color=CINZA))
    ax.set_xlabel(T("fração certa nas tarefas 1 a 3", "share right on tasks 1 to 3"))
    ax.set_ylabel(T("acerto na tarefa 4", "success on task 4"))
    ax.set_xlim(-.1, 1.15)
    ax.set_ylim(-.2, 1.25)
    ax.set_title(T("Frente de Pareto: B e C ficam; A é superado por B", "Pareto front: B and C stay; A is beaten by B"), fontsize=10.5)
    virgula(ax, lang, "x", 2)
    virgula(ax, lang)
    return fig


def f15b_barras(lang, T):
    d = ev("0015-contexto")
    nomes = [T("modelo base", "base model")]
    vals = [d["multa_treino_base"]]
    for r in d["prompt_suave"]:
        nomes.append(T(f"suave k={r['k']}\n{r['passos']} passos", f"soft k={r['k']}\n{r['passos']} steps"))
        vals.append(r["multa_treino"])
    nomes.append(T("LoRA r=1\n60 passos", "LoRA r=1\n60 steps"))
    vals.append(d["lora_posto_1"]["multa_treino"])
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.bar(nomes, vals, color=[CINZA] + [AZUL] * 4 + [LARANJA])
    for i, v in enumerate(vals):
        ax.text(i, v + .05, num(v, lang), ha="center", fontsize=9)
    ax.set_ylabel(T("multa nas respostas", "penalty on the answers"))
    ax.set_ylim(0, 4.6)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_title(T("Com os pesos congelados, a multa quase não sai do lugar", "With the weights frozen, the penalty barely moves"), fontsize=11)
    virgula(ax, lang)
    return fig


def f16b_curvas(lang, T):
    d = ev("0016-objetivos")
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for peso, cor, dx in ((0., CINZA, -4), (.5, AZUL, 0), (1., VERDE, 4)):
        linhas = sorted((r for r in d["receitas"] if r["peso"] == peso), key=lambda r: r["passos"])
        x = [r["passos"] + dx for r in linhas]
        ax.plot(x, [r["mediana_proximo"] for r in linhas], "o--", color=cor,
                label=T(f"peso {num(peso, lang, 1)}", f"weight {peso}") + (T(" (capítulo 10)", " (chapter 10)") if peso == 0 else ""))
        for r in linhas:
            ax.plot([r["passos"] + dx] * 3, [x["multa_proximo"] for x in r["rodadas"]], "_", color=cor, ms=9, mew=1.5)
    ax.set_xticks([36, 72, 150])
    ax.set_xlabel(T("passos de treino (só 3 orçamentos medidos)", "training steps (only 3 budgets measured)"))
    ax.set_ylabel(T("multa do próximo byte (validação)", "next-byte penalty (validation)"))
    ax.set_title(T("A cabeça a mais segura o modelo quando ele começa a decorar", "The extra head holds the model back when it starts memorizing"),
                 fontsize=10)
    ax.legend(fontsize=9)
    virgula(ax, lang)
    return fig


def f16a_jepa(lang, T):
    rng = np.random.default_rng(3)
    textos = [T("Lia leva a cesta", "Lia leva a cesta"), T("O gato entra", "O gato entra"), T("A canoa passa", "A canoa passa"),
              T("Beto seca a porta", "Beto seca a porta")]
    centros = np.array([[1, 0], [0, 1], [-1, .2], [.3, -.9]])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True, sharey=True)
    for i, (c, t, cor) in enumerate(zip(centros, textos, [VERDE, AZUL, LARANJA, VERMELHO])):
        prev = np.array([.9, .1]) if i == 0 else c + rng.normal(0, .08, 2)
        axs[0].plot(*c, "o", color=cor, ms=10)
        axs[0].plot(*prev, "x", color=cor, ms=9, mew=2)
        axs[0].annotate(t, c, textcoords="offset points", xytext=(8, 6), fontsize=8.5)
        axs[1].plot(0, 0, "o", color=cor, ms=10, alpha=.5)
    axs[1].plot(0, 0, "x", color=TINTA, ms=10, mew=2)
    axs[1].annotate(T("todos os alvos em [0; 0]\no chute [0; 0] acerta todos", "every target at [0; 0]\nthe guess [0; 0] hits them all"),
                    (0, 0), textcoords="offset points", xytext=(12, -34), fontsize=9)
    axs[0].set_title(T("Alvos espalhados: o preditor precisa entender", "Spread-out targets: the predictor must understand"), fontsize=10)
    axs[1].set_title(T("Colapso: multa zero, nada aprendido", "Collapse: zero penalty, nothing learned"), fontsize=10)
    for ax in axs:
        ax.set_xlim(-1.6, 1.9)
        ax.set_ylim(-1.4, 1.5)
        ax.set_aspect("equal")
        virgula(ax, lang)
        virgula(ax, lang, "x")
    axs[0].plot([], [], "o", color=CINZA, label=T("alvo", "target"))
    axs[0].plot([], [], "x", color=CINZA, mew=2, label=T("previsão", "prediction"))
    axs[0].legend(fontsize=8.5, loc="lower left")
    return fig


if __name__ == "__main__" and len(sys.argv) > 1:
    duas_linguas(globals()[sys.argv[1]], sys.argv[2])


if __name__ == "__main__" and len(sys.argv) == 1:
    for nome, f in [("f12a-mascara", f12a_mascara), ("f12b-troca", f12b_troca), ("f13a-sigmoide", f13a_sigmoide),
                    ("f13b-mudancas", f13b_mudancas), ("f14a-grupo", f14a_grupo), ("f14b-trajetorias", f14b_trajetorias),
                    ("f15a-pareto", f15a_pareto), ("f15b-barras", f15b_barras), ("f16a-jepa", f16a_jepa), ("f16b-curvas", f16b_curvas)]:
        duas_linguas(f, nome)
        print("ok", nome, flush=True)
