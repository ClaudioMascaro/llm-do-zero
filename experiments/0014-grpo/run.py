"""GRPO em CPU: recompensa verificável (a resposta confere com o texto), partindo de um SFT fraco."""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch

from llm_lab.grpo import amostrar, logprob_amostra, texto, vantagens
from llm_lab.mini_gpt import VALID, load_own_checkpoint, nll, setup, windows

_spec = importlib.util.spec_from_file_location("sft12", Path(__file__).resolve().parents[1] / "0012-sft-lora" / "run.py")
sft12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft12)
TREINO, RESERVADO, multa, responder = sft12.TREINO, sft12.RESERVADO, sft12.multa, sft12.responder

TEMPERATURA = .5
SEEDS = (41, 42, 43)


def verificar(resposta, certa):
    """A recompensa: 1 se a resposta é exatamente a do texto, 0 se não. Um programa confere; ninguém julga."""
    return float(resposta == certa)


def sft_fraco(checkpoint, passos=60, taxa=.001):
    """Ponto de partida: o SFT do capítulo 12 com taxa 0,001, que acerta 2 de 6 no modo guloso."""
    setup(41)
    model, _ = load_own_checkpoint(checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=taxa, weight_decay=.01)
    model.train()
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        multa(model, TREINO).backward()
        opt.step()
    return model.eval()


def medir(model, gerador, sorteios=32):
    taxa = {}
    for p, r in TREINO + RESERVADO:
        taxa[p] = sum(verificar(texto(amostrar(model, p, TEMPERATURA, gerador)), r) for _ in range(sorteios)) / sorteios
    with torch.no_grad():
        return dict(gulosas_treino=sum(responder(model, p) == r for p, r in TREINO),
                    gulosas_reservado=sum(responder(model, p) == r for p, r in RESERVADO),
                    acerto_sorteado=taxa, multa_prosa=nll(model, windows(VALID, 64, 64))[0])


def treinar(checkpoint, grupo, passos, taxa, seed):
    model = sft_fraco(checkpoint)
    gerador = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=taxa, weight_decay=.01)
    historia, sem_sinal = [], 0
    for passo in range(passos):
        if passo % 10 == 0:
            historia.append(dict(passo=passo, **medir(model.eval(), torch.Generator().manual_seed(1000 + passo))))
        model.train()
        opt.zero_grad(set_to_none=True)
        total, n = 0., 0
        for p, r in TREINO:
            saidas = [amostrar(model, p, TEMPERATURA, gerador) for _ in range(grupo)]
            recompensas = [verificar(texto(s), r) for s in saidas]
            a = vantagens(recompensas)
            if not a.any():
                sem_sinal += 1
                continue
            for s, ai in zip(saidas, a):
                total = total - ai * logprob_amostra(model, p, s, TEMPERATURA) / len(s)
                n += 1
        if n:
            (total / n).backward()
            opt.step()
    historia.append(dict(passo=passos, **medir(model.eval(), torch.Generator().manual_seed(1000 + passos))))
    return dict(historia=historia, grupos_sem_sinal=sem_sinal, grupos_total=passos * len(TREINO))


def run(checkpoint, passos):
    resultado = dict(passos=passos, temperatura=TEMPERATURA, seeds=SEEDS, torch=str(torch.__version__), receitas=[])
    for grupo, taxa in ((2, .001), (8, .001), (16, .001)):
        rodadas = [treinar(checkpoint, grupo, passos, taxa, s) for s in SEEDS]
        final = [r["historia"][-1] for r in rodadas]
        resultado["receitas"].append(dict(
            grupo=grupo, taxa=taxa,
            mediana=dict(gulosas_treino=statistics.median(f["gulosas_treino"] for f in final),
                         multa_prosa=statistics.median(f["multa_prosa"] for f in final),
                         grupos_sem_sinal=statistics.median(r["grupos_sem_sinal"] for r in rodadas)),
            rodadas=rodadas))
    return resultado


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    cli.add_argument("--passos", type=int, default=40)
    a = cli.parse_args()
    print(json.dumps(run(a.checkpoint, a.passos), ensure_ascii=False, indent=2))
