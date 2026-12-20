"""Comparação justa em CPU: AdamW sozinho contra Muon nas matrizes dos blocos + AdamW no resto."""
import argparse
import json
import random
import statistics

import torch

from llm_lab.mini_gpt import MODEL, TRAIN, VALID, nll, setup, train_step, windows
from llm_lab.muon import Muon, dividir_parametros
from llm_lab.transformer import TinyGPT

TAXAS_ADAMW = (.001, .003, .01, .03)
TAXAS_MUON = (.005, .01, .02, .05, .1)
SEEDS = (41, 42, 43)


class Dupla:
    """Dois otimizadores que andam juntos, com a mesma interface de um só."""
    def __init__(self, *otimizadores):
        self.otimizadores = otimizadores

    def zero_grad(self, set_to_none=True):
        for o in self.otimizadores:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.otimizadores:
            o.step()


def treinar(receita, taxa_adamw, taxa_muon, seed, passos):
    setup(seed)
    model = TinyGPT(**MODEL)
    t = MODEL["context_len"]
    train = [r for r in windows(TRAIN, t, 4) if len(r[1]) == t]
    valid = windows(VALID, t, t)
    if receita == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=taxa_adamw, weight_decay=.01)
    else:
        matrizes, resto = dividir_parametros(model)
        opt = Dupla(Muon(matrizes, lr=taxa_muon),
                    torch.optim.AdamW(resto, lr=taxa_adamw, weight_decay=.01))
    rng = random.Random(seed)  # mesma ordem de lotes nas duas receitas
    for _ in range(passos):
        train_step(model, opt, rng.choices(train, k=4))
    return nll(model, valid)[0]


def grade(receita, taxas, fixa, passos, chave):
    linhas = []
    for taxa in taxas:
        kw = dict(taxa_adamw=taxa, taxa_muon=None) if chave == "adamw" else dict(taxa_adamw=fixa, taxa_muon=taxa)
        valores = [treinar(receita, seed=s, passos=passos, **kw) for s in SEEDS]
        linhas.append(dict(taxa=taxa, nll=valores, mediana=statistics.median(valores)))
    return linhas


def run(passos):
    adamw = grade("adamw", TAXAS_ADAMW, None, passos, "adamw")
    melhor = min(adamw, key=lambda l: l["mediana"])
    muon = grade("muon", TAXAS_MUON, melhor["taxa"], passos, "muon")
    return dict(passos=passos, seeds=SEEDS, lote="4 janelas x 64", torch=str(torch.__version__),
                unidade="nats por byte de validação", adamw_sozinho=adamw,
                muon_mais_adamw=dict(taxa_adamw_no_resto=melhor["taxa"], grade=muon))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--passos", type=int, default=150)
    print(json.dumps(run(cli.parse_args().passos), ensure_ascii=False, indent=2))
