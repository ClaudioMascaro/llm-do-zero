"""Small, original fixtures. No retrieval, training downloads or user records."""
from dataclasses import dataclass
from hashlib import sha256
import json


PROSE = {
    "horta": "No quintal, Rita colhe o manjericão. Ela lava as folhas e deixa um ramo para o vizinho.",
    "costura": "A máquina de costura parou no meio da bainha. Celina troca a linha e termina a saia azul.",
    "ônibus": "O ônibus para na esquina do mercado. O motorista espera a senhora fechar o guarda-chuva.",
    "pão": "O cheiro de pão atravessa o corredor. Na cozinha, Rui cobre a massa e espera ela crescer.",
    "carta": "Dentro do envelope há um desenho feito a lápis. A menina reconhece a casa pelo portão.",
    "rádio": "Pelo rádio da cozinha, a notícia chega bem cedo. A família diminui o volume para conversar.",
}
PROSE_EVAL = {
    "valid": ["Na oficina de barro, o artesão gira a roda e recomeça o vaso torto.",
              "A mochila rasgou na trilha. A guia achou uma fita e prendeu as alças."],
    "test": ["Na sessão de cinema a luz apaga. Na última fila alguém encontra o seu ingresso.",
             "A campainha toca de manhã. Ao abrir o pacote, Caio vê uma bússola de metal."],
}
OPS = {"soma": ("Some {k} ao número.", "+"), "produto": ("Multiplique por {k}.", "*"),
       "diferença": ("Subtraia {k} do número.", "-")}
# Families intentionally differ semantically between train/validation/test.
# (input examples, expected results) are NEVER included in prompts/training.
VALIDATORS = {
    "tamanho": ("O tamanho de x é maior que {k}?", lambda k: [([], False), ([0]*k, False), ([1]*(k+1), True), ([9]*(k+3), True)]),
    "repetir": ("Repita a string x {k} vezes.", lambda k: [("", ""), ("a", "a"*k), ("xy", "xy"*k)]),
}
HELD = {
    "contagem": ("Conte as ocorrências de {k} em x.", lambda k: [([], 0), ([9], 0), ([0,k], 1), ([k,0,k], 2), ([k,k,k,0], 3)]),
    "prefixo": ("x começa com a string '{k}'?", lambda k: [("", False), ("az"+str(k), False), (str(k)+"az", True), (str(k), True)]),
    "fatia": ("Retorne os primeiros {k} itens de x.", lambda k: [([], []), ([88], [88]), ([7,1,8,2,9,3,5], [7,1,8,2,9,3,5][:k])]),
    "membro": ("O inteiro {k} pertence à lista x?", lambda k: [([], False), ([8,9], False), ([k], True), ([8,k], True)]),
    "palavras": ("Em x, filtre palavras: tamanho > {k}.", lambda k: [([], []), (["a"*k], []), (["b"*(k+1), "a"*k, "b"*(k+1)], ["b"*(k+1)]*2), (["a","brasileira"], ["brasileira"])]),
}


@dataclass(frozen=True)
class Task:
    family: str
    k: int
    request: str

    def prompt(self, form):
        if form == "pedido":
            return "# " + self.request + "\ndef f(x):\n    "
        if form == "continuação":
            return 'def f(x):\n    """' + self.request + '"""\n    '
        raise ValueError(form)


def tasks(split):
    table = {"valid": VALIDATORS, "test": HELD}[split]
    return [Task(f, k, prompt.format(k=k)) for f, (prompt, _) in table.items() for k in range(1, 7)]


def train_docs():
    code, paired = [], []
    for name, (request, op) in OPS.items():
        for k in range(1, 7):
            # Each document is one synthetic worksheet of three related problems.
            # The first complete instruction + solution always fits in a 65-byte window.
            ks = [k, k%6+1, (k+1)%6+1]
            bodies = [f"def f(x):\n    return x {op} {i}\n" for i in ks]
            pairs = ["# " + request.format(k=i) + "\n" + body for i, body in zip(ks, bodies)]
            assert len(pairs[0].encode()) <= 65
            code.append("\n".join(bodies))
            paired.append("\n".join(pairs))
    return {"prosa": list(PROSE.values()), "código": code, "par": paired}


def manifest():
    corp = train_docs()
    assert set(OPS).isdisjoint(HELD) and set(VALIDATORS).isdisjoint(HELD)
    assert set(OPS).isdisjoint(VALIDATORS)
    assert all(len(t.encode()) > 64 for pool in corp.values() for t in pool)
    training = {t for pool in corp.values() for t in pool}
    assert all(t not in training for split in PROSE_EVAL.values() for t in split)
    assert all(task.request not in text for split in ("valid", "test")
               for task in tasks(split) for text in training)
    assert len({task.request for task in tasks("test")}) == 30
    assert max(len(task.prompt(form).encode()) for split in ("valid","test")
               for task in tasks(split) for form in ("continuação","pedido")) <= 64
    payload = {"treino": corp, "prosa_avaliacao": PROSE_EVAL,
               "tarefas": {s: [(t.family, t.k, t.request,
                     (VALIDATORS if s == "valid" else HELD)[t.family][1](t.k))
                    for t in tasks(s)] for s in ("valid","test")}}
    return dict(sha256=sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                origem="Fixtures sintéticas originais do capítulo; sem corpus de terceiros.",
                documentos_treino={kind: len(values) for kind, values in corp.items()},
                familias={s: list(table) for s, table in [("treino", OPS), ("valid", VALIDATORS), ("teste", HELD)]},
                n_tarefas_validacao=len(tasks("valid")), n_tarefas_teste=len(tasks("test")),
                formatos=["pedido", "continuação"], funcional="não executado")
