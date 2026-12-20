"""DPO: aprender de pares (preferida, rejeitada) sem modelo de recompensa, ancorado num modelo de referência congelado."""
import torch
import torch.nn.functional as F


def logprob_resposta(model, pergunta, resposta):
    """Soma de ln(chance) dos bytes da resposta, dado 'P: pergunta\\nR: '."""
    pedido = list(f"P: {pergunta}\nR: ".encode())
    alvo = list(f"{resposta}\n".encode())
    ids = pedido + alvo
    logits = model(torch.tensor([ids[:-1]]))[0]
    lp = F.log_softmax(logits, -1).gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
    return lp[len(pedido) - 1:].sum()


def recompensa_implicita(lp, lp_ref, beta):
    """beta · ln(π/π_ref): quanto o modelo subiu (ou desceu) uma resposta em relação à referência."""
    return beta * (lp - lp_ref)


def perda_dpo(lp_w, lp_l, ref_w, ref_l, beta):
    """−ln σ(margem): a margem é a recompensa da preferida menos a da rejeitada."""
    margem = recompensa_implicita(lp_w, ref_w, beta) - recompensa_implicita(lp_l, ref_l, beta)
    return -F.logsigmoid(margem), margem
