"""Mexer no contexto sem mexer nos pesos: texto antes da pergunta e prompt suave, no mini-GPT congelado."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

from llm_lab.mini_gpt import VALID, load_own_checkpoint, nll, setup, windows
from llm_lab.prefixo import PromptSuave

_spec = importlib.util.spec_from_file_location("sft12", Path(__file__).resolve().parents[1] / "0012-sft-lora" / "run.py")
sft12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft12)
TREINO, RESERVADO, multa, ajustar = sft12.TREINO, sft12.RESERVADO, sft12.multa, sft12.ajustar

# A frase do texto do capítulo 10 que contém a resposta de cada pergunta.
FRASE = {
    "Quem leva a cesta?": "Lia leva a cesta de casa.",
    "Quem seca a porta?": "Beto seca a porta com um pano.",
    "Quem olha pela janela?": "Ana olha pela janela.",
    "Quem prepara o chá?": "O pai prepara o chá.",
    "Onde o gato entra?": "O gato entra em casa.",
    "Onde a canoa passa?": "A canoa passa no rio.",
    "Quem guarda o livro?": "A avó guarda o livro na sala.",
    "Onde a feira abre?": "A feira abre na praça.",
}
OUTRA = "O vento vira a folha."


@torch.no_grad()
def responder(model, pergunta, contexto="", janela=64):
    """Gulosa. A janela é 64 bytes; com o prompt suave, 48, para caber o prefixo de até 16 vetores."""
    ids = list(f"{contexto}P: {pergunta}\nR: ".encode())
    saida = []
    for _ in range(16):
        i = int(model(torch.tensor([ids[-janela:]]))[0, -1].argmax())
        if i == 10:
            break
        ids.append(i)
        saida.append(i)
    return bytes(saida).decode(errors="replace")


def sft(checkpoint, taxa=.002, passos=60):
    setup(41)
    model, _ = load_own_checkpoint(checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=taxa, weight_decay=.01)
    model.train()
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        multa(model, TREINO).backward()
        opt.step()
    return model.eval()


def texto_no_contexto(checkpoint):
    """O SFT do capítulo 12 com a frase certa, com uma frase sem relação, ou sem nada antes da pergunta."""
    model = sft(checkpoint)
    r = {}
    for nome, ctx in (("sem_contexto", lambda p: ""), ("frase_certa", lambda p: FRASE[p] + "\n"),
                      ("outra_frase", lambda p: OUTRA + "\n")):
        respostas = {p: responder(model, p, ctx(p)) for p, _ in TREINO + RESERVADO}
        r[nome] = dict(acertos_treino=sum(respostas[p] == c for p, c in TREINO),
                       acertos_reservado=sum(respostas[p] == c for p, c in RESERVADO), respostas=respostas)
    return r


def prompt_suave(checkpoint, k, taxa, passos, seed=41):
    setup(seed)
    base, _ = load_own_checkpoint(checkpoint)
    model = PromptSuave(base, k)
    opt = torch.optim.AdamW([model.prefixo], lr=taxa, weight_decay=0.)
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        multa(model, TREINO).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return dict(k=k, taxa=taxa, passos=passos, treinaveis=model.prefixo.numel(),
                    multa_treino=float(multa(model, TREINO)),
                    acertos_treino=sum(responder(model, p, janela=48) == c for p, c in TREINO),
                    respostas=[responder(model, p, janela=48) for p, _ in TREINO],
                    multa_prosa_sem_prefixo=nll(base, windows(VALID, 64, 64))[0])


def run(checkpoint):
    with torch.no_grad():
        base, _ = load_own_checkpoint(checkpoint)
        multa_base = float(multa(base, TREINO))
    return dict(
        torch=str(torch.__version__), multa_treino_base=multa_base,
        texto_no_contexto=texto_no_contexto(checkpoint),
        prompt_suave=[prompt_suave(checkpoint, k, .03, passos) for k in (4, 16) for passos in (60, 400)],
        lora_posto_1=ajustar(checkpoint, "lora", .03, 41, 60, True, 1),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    a = cli.parse_args()
    print(json.dumps(run(a.checkpoint), ensure_ascii=False, indent=2))
