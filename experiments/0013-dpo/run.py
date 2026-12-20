"""DPO em CPU: ensinar o mini-GPT a preferir respostas em frase completa, partindo do SFT do capítulo 12."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from llm_lab.dpo import logprob_resposta, perda_dpo
from llm_lab.mini_gpt import VALID, nll, setup, windows

from llm_lab.mini_gpt import load_own_checkpoint

_spec = importlib.util.spec_from_file_location("sft12", Path(__file__).resolve().parents[1] / "0012-sft-lora" / "run.py")
sft12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft12)
TREINO, multa = sft12.TREINO, sft12.multa

# (pergunta, preferida, rejeitada): a casa prefere responder com a frase inteira.
PARES = [
    ("Quem leva a cesta?", "Lia leva a cesta.", "Lia."),
    ("Quem seca a porta?", "Beto seca a porta.", "Beto."),
    ("Quem olha pela janela?", "Ana olha pela janela.", "Ana."),
    ("Quem prepara o chá?", "O pai prepara o chá.", "O pai."),
    ("Onde o gato entra?", "O gato entra em casa.", "Em casa."),
    ("Onde a canoa passa?", "A canoa passa no rio.", "No rio."),
]
RESERVADO = [
    ("Quem guarda o livro?", "A avó guarda o livro.", "A avó."),
    ("Onde a feira abre?", "A feira abre na praça.", "Na praça."),
]


@torch.no_grad()
def responder(model, pergunta, maximo=40):
    ids = list(f"P: {pergunta}\nR: ".encode())
    saida = []
    for _ in range(maximo):
        i = int(model(torch.tensor([ids[-64:]]))[0, -1].argmax())
        if i == 10:
            break
        ids.append(i)
        saida.append(i)
    return bytes(saida).decode(errors="replace")


def sft(checkpoint, passos=60, taxa=.002):
    """O ponto de partida: o ajuste completo do capítulo 12 (determinístico)."""
    setup(41)
    model, _ = load_own_checkpoint(checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=taxa, weight_decay=.01)
    model.train()
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        multa(model, TREINO).backward()
        opt.step()
    return model.eval()


def fim_de_linha(model, pergunta, frase):
    """Chance de pôr a quebra de linha logo depois da frase preferida: é o sinal de parar."""
    ids = list(f"P: {pergunta}\nR: {frase}".encode())
    return float(torch.softmax(model(torch.tensor([ids]))[0, -1], -1)[10])


def logprobs(model, pares):
    return [(float(logprob_resposta(model, p, w)), float(logprob_resposta(model, p, l))) for p, w, l in pares]


def medir(model, ref):
    with torch.no_grad():
        r = {}
        for nome, pares in (("treino", PARES), ("reservado", RESERVADO)):
            lp, lp_ref = logprobs(model, pares), logprobs(ref, pares)
            respostas = [responder(model, p) for p, _, _ in pares]
            r[nome] = dict(
                respostas=respostas,
                frases_completas=sum(x == w for x, (_, w, _) in zip(respostas, pares)),
                para_no_fim=sum(len(x) < 40 for x in respostas),
                prefere_a_preferida=sum((w - rw) > (l - rl) for (w, l), (rw, rl) in zip(lp, lp_ref)),
                multa_preferida=-sum(w for w, _ in lp) / sum(len(f"{w}\n".encode()) for _, w, _ in pares),
                multa_rejeitada=-sum(l for _, l in lp) / sum(len(f"{l}\n".encode()) for _, _, l in pares),
                chance_fim_de_linha=sum(fim_de_linha(model, p, w) for p, w, _ in pares) / len(pares),
            )
        r["multa_prosa"] = nll(model, windows(VALID, 64, 64))[0]
        return r


def ajustar(base, receita, taxa, passos, beta=None):
    model = copy.deepcopy(base).train()
    ref = base
    with torch.no_grad():
        ref_lp = logprobs(ref, PARES)
    opt = torch.optim.AdamW(model.parameters(), lr=taxa, weight_decay=.01)
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for (p, w, l), (rw, rl) in zip(PARES, ref_lp):
            lp_w, lp_l = logprob_resposta(model, p, w), logprob_resposta(model, p, l)
            if receita == "dpo":
                perda, _ = perda_dpo(lp_w, lp_l, rw, rl, beta)
            elif receita == "dpo_mais_sft":  # DPO com uma âncora a mais: a multa por byte da preferida
                perda = perda_dpo(lp_w, lp_l, rw, rl, beta)[0] - lp_w / len(f"{w}\n".encode())
            else:  # "sft_preferida": SFT só nas respostas preferidas
                perda = -lp_w / len(f"{w}\n".encode())
            total = total + perda / len(PARES)
        total.backward()
        opt.step()
    return medir(model.eval(), ref)


def run(checkpoint, passos):
    base = sft(checkpoint)
    resultado = dict(passos=passos, torch=str(torch.__version__), partida=medir(base, base), receitas=[])
    receitas = [("sft_preferida", .001, None), ("sft_preferida", .002, None),
                ("dpo", .003, .1), ("dpo", .003, .5),
                ("dpo_mais_sft", .002, .1), ("dpo_mais_sft", .002, .5)]
    for receita, taxa, beta in receitas:
        resultado["receitas"].append(dict(receita=receita, taxa=taxa, beta=beta, **ajustar(base, receita, taxa, passos, beta)))
    return resultado


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    cli.add_argument("--passos", type=int, default=100)
    a = cli.parse_args()
    print(json.dumps(run(a.checkpoint, a.passos), ensure_ascii=False, indent=2))
