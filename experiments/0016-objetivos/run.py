"""Prever dois bytes à frente no mini-GPT do capítulo 10: mesma receita, mesma prova, um objetivo a mais."""
import argparse
import json
import random
import statistics

import torch
import torch.nn.functional as F

from llm_lab.mini_gpt import MODEL, TRAIN, VALID, setup, windows
from llm_lab.multi_token import DoisAFrente, multa_dois_a_frente

SEEDS = (41, 42, 43)


@torch.no_grad()
def provas(model, rows):
    """Multa por byte da cabeça de sempre (próximo byte) e da cabeça nova (byte depois do próximo)."""
    model.eval()
    t1 = t2 = n1 = n2 = 0.
    for x, y in rows:
        l1, l2 = model(torch.tensor([x]))
        t1 += float(F.cross_entropy(l1[0], torch.tensor(y), reduction="sum"))
        n1 += len(y)
        if len(y) > 1:
            t2 += float(F.cross_entropy(l2[0, :-1], torch.tensor(y[1:]), reduction="sum"))
            n2 += len(y) - 1
    return t1 / n1, t2 / n2


def treinar(seed, passos, peso):
    """A receita do capítulo 10: AdamW 0,003, lotes de 4 janelas de 64, sorteadas com a mesma semente."""
    setup(seed)
    model = DoisAFrente(**MODEL)
    t = MODEL["context_len"]
    train = [r for r in windows(TRAIN, t, 4) if len(r[1]) == t]
    valid = windows(VALID, t, t)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    for _ in range(passos):
        rows = rng.choices(train, k=4)
        x, y = (torch.tensor(z) for z in zip(*rows))
        model.train()
        opt.zero_grad(set_to_none=True)
        multa_dois_a_frente(model, x, y, peso)[0].backward()
        opt.step()
    proximo, seguinte = provas(model, valid)
    return dict(seed=seed, multa_proximo=proximo, multa_seguinte=seguinte)


def run(passos_lista):
    resultado = dict(torch=str(torch.__version__), seeds=SEEDS, receitas=[])
    for passos in passos_lista:
        for peso in (0., .5, 1.):
            rodadas = [treinar(s, passos, peso) for s in SEEDS]
            resultado["receitas"].append(dict(
                passos=passos, peso=peso, rodadas=rodadas,
                mediana_proximo=statistics.median(r["multa_proximo"] for r in rodadas),
                mediana_seguinte=statistics.median(r["multa_seguinte"] for r in rodadas)))
    return resultado


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--passos", type=int, nargs="+", default=[36, 72, 150])
    a = cli.parse_args()
    print(json.dumps(run(a.passos), ensure_ascii=False, indent=2))
