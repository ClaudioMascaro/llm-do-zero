"""Estilo comum dos gráficos do curso e gravação em PT e EN (SVG, texto como texto)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SAIDA = Path(__file__).resolve().parents[2] / "assets" / "fig"
PAPEL, TINTA, VERDE, LARANJA, AZUL, CINZA, VERMELHO = "#fbf8f0", "#182328", "#005d56", "#c2611f", "#2f5d9e", "#8a958f", "#b23a3a"
plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "sans-serif", "font.size": 11,
    "figure.facecolor": PAPEL, "axes.facecolor": PAPEL, "savefig.facecolor": PAPEL,
    "axes.edgecolor": TINTA, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TINTA, "ytick.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=[VERDE, LARANJA, AZUL, CINZA, VERMELHO]),
    "legend.frameon": False, "axes.grid": True, "grid.color": "#e3ded0", "grid.linewidth": .7,
})


def num(x, lang, casas=2):
    s = f"{x:.{casas}f}"
    return s.replace(".", ",") if lang == "pt" else s


def salvar(fig, nome, lang):
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / f"{nome}.{lang}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def duas_linguas(desenhar, nome):
    """desenhar(lang, T) devolve a figura; T(pt, en) escolhe o texto."""
    for lang in ("pt", "en"):
        fig = desenhar(lang, lambda pt, en: pt if lang == "pt" else en)
        salvar(fig, nome, lang)
