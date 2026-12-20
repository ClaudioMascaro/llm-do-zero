"""SFT em CPU: ajuste completo contra LoRA, com a multa só na resposta."""
import argparse
import json
import statistics

import torch
import torch.nn.functional as F

from llm_lab.lora import aplicar_lora, treinaveis
from llm_lab.mini_gpt import VALID, load_own_checkpoint, nll, setup, windows

TREINO = [
    ("Quem leva a cesta?", "Lia."),
    ("Quem seca a porta?", "Beto."),
    ("Quem olha pela janela?", "Ana."),
    ("Quem prepara o chá?", "O pai."),
    ("Onde o gato entra?", "Em casa."),
    ("Onde a canoa passa?", "No rio."),
]
RESERVADO = [("Quem guarda o livro?", "A avó."), ("Onde a feira abre?", "Na praça.")]
SEEDS = (41, 42, 43)


def exemplo(pergunta, resposta):
    """Bytes de 'P: ...\\nR: ...\\n' e a máscara: 1 só nos bytes da resposta."""
    pedido = f"P: {pergunta}\nR: ".encode()
    alvo = f"{resposta}\n".encode()
    ids = list(pedido + alvo)
    mascara = [0] * (len(pedido) - 1) + [1] * len(alvo)  # alinhada aos alvos ids[1:]
    return ids, mascara


def multa(model, pares, so_resposta=True):
    total, n = 0., 0
    for p, r in pares:
        ids, mascara = exemplo(p, r)
        logits = model(torch.tensor([ids[:-1]]))[0]
        perdas = F.cross_entropy(logits, torch.tensor(ids[1:]), reduction="none")
        peso = torch.tensor(mascara, dtype=perdas.dtype) if so_resposta else torch.ones_like(perdas)
        total = total + (perdas * peso).sum()
        n += int(peso.sum())
    return total / n


@torch.no_grad()
def responder(model, pergunta, maximo=16):
    ids = list(f"P: {pergunta}\nR: ".encode())
    saida = []
    for _ in range(maximo):
        i = int(model(torch.tensor([ids[-64:]]))[0, -1].argmax())
        if i == 10:
            break
        ids.append(i)
        saida.append(i)
    return bytes(saida).decode(errors="replace")


def ajustar(checkpoint, metodo, taxa, seed, passos, so_resposta=True, posto=2):
    setup(seed)
    model, _ = load_own_checkpoint(checkpoint)
    if metodo == "lora":
        aplicar_lora(model, posto)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=taxa, weight_decay=.01)
    model.train()
    for _ in range(passos):
        opt.zero_grad(set_to_none=True)
        multa(model, TREINO, so_resposta).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acertos = sum(responder(model, p) == r for p, r in TREINO)
        return dict(treinaveis=treinaveis(model), multa_treino=float(multa(model, TREINO)),
                    multa_reservado=float(multa(model, RESERVADO)), acertos_treino=acertos,
                    multa_prosa=nll(model, windows(VALID, 64, 64))[0],
                    respostas_reservado=[responder(model, p) for p, _ in RESERVADO])


def run(checkpoint, passos):
    base, _ = load_own_checkpoint(checkpoint)
    with torch.no_grad():
        resultado = dict(passos=passos, seeds=SEEDS, torch=str(torch.__version__),
                         base=dict(multa_treino=float(multa(base, TREINO)), multa_reservado=float(multa(base, RESERVADO)),
                                   multa_prosa=nll(base, windows(VALID, 64, 64))[0],
                                   acertos_treino=sum(responder(base, p) == r for p, r in TREINO)))
    receitas = [("completo", t, True, None) for t in (.001, .002, .003)]
    receitas += [("lora", .03, True, 2)] + [("lora", t, True, 8) for t in (.01, .03, .1)]
    receitas += [("completo", .002, False, None)]  # multa em todos os bytes, pergunta inclusive
    resultado["receitas"] = []
    for metodo, taxa, so_resposta, posto in receitas:
        rodadas = [ajustar(checkpoint, metodo, taxa, s, passos, so_resposta, posto or 2) for s in SEEDS]
        resumo = {k: statistics.median(r[k] for r in rodadas)
                  for k in ("treinaveis", "multa_treino", "multa_reservado", "acertos_treino", "multa_prosa")}
        resultado["receitas"].append(dict(metodo=metodo, taxa=taxa, posto=posto, multa_so_na_resposta=so_resposta,
                                          mediana=resumo, rodadas=rodadas))
    return resultado


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    cli.add_argument("--passos", type=int, default=60)
    a = cli.parse_args()
    print(json.dumps(run(a.checkpoint, a.passos), ensure_ascii=False, indent=2))
