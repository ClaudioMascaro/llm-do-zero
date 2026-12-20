"""GRPO: amostrar um grupo de respostas por pergunta, conferir cada uma e empurrar as que ficaram acima da média do grupo."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def amostrar(model, pergunta, temperatura, gerador, maximo=16):
    """Bytes sorteados depois de 'P: pergunta\\nR: '; inclui a quebra de linha (10) quando o modelo para."""
    ids = list(f"P: {pergunta}\nR: ".encode())
    saida = []
    for _ in range(maximo):
        chances = torch.softmax(model(torch.tensor([ids[-64:]]))[0, -1] / temperatura, -1)
        i = int(torch.multinomial(chances, 1, generator=gerador))
        saida.append(i)
        if i == 10:
            break
        ids.append(i)
    return saida


def texto(saida):
    return bytes(b for b in saida if b != 10).decode(errors="replace")


def logprob_amostra(model, pergunta, saida, temperatura):
    """Soma de ln(chance) dos bytes sorteados, na mesma temperatura do sorteio."""
    pedido = list(f"P: {pergunta}\nR: ".encode())
    ids = pedido + saida
    logits = model(torch.tensor([ids[:-1]]))[0] / temperatura
    lp = F.log_softmax(logits, -1).gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
    return lp[len(pedido) - 1:].sum()


def vantagens(recompensas, eps=1e-6):
    """(r − média do grupo) / desvio do grupo. Grupo todo igual: tudo zero, nada a aprender."""
    r = torch.tensor(recompensas, dtype=torch.float32)
    desvio = r.std(unbiased=False)
    if desvio < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / desvio
