# 0015 · Mexer no contexto sem mexer nos pesos

[Pílula 15a](../../lessons/0015-contexto.html) · [Pílula 15b](../../lessons/0015b-contexto-na-pratica.html) · [Prompt suave](../../llm_lab/prefixo.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** o GEPA, o DSPy e o “prompt tuning” melhoram modelos grandes sem mudar nenhum peso, só o que vai no contexto. Isso funciona no mini-GPT de 43 mil parâmetros?

Duas sondas, sem sorteio (uma rodada):

1. **Texto no contexto.** O SFT do capítulo 12 (ajuste completo, taxa 0,002) responde as 6 perguntas de treino. Colocamos antes da pergunta (a) nada, (b) a frase do texto que contém a resposta, (c) uma frase sem relação. As 2 perguntas reservadas também têm a sua frase.
2. **Prompt suave.** No modelo base congelado do capítulo 10, treinamos só k vetores colados antes dos bytes (k = 4 e 16, ou 128 e 512 números), com a multa só na resposta, taxa 0,03, 60 e 400 passos. Para comparar, uma LoRA de posto 1 (1.024 números) com a mesma receita do capítulo 12.

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
PYTHONPATH=. python experiments/0015-contexto/run.py --checkpoint /tmp/llm-curso-base.pt
python -m unittest tests.test_prefixo -v
```

O que a evidência mostra: o texto no contexto piora o modelo (6 de 6 sem contexto; 0 de 6 com a frase certa e 0 de 6 com uma frase sem relação; as reservadas continuam em 0 de 2), porque ele nunca leu nada antes de “P:” no treino e não sabe ler contexto. O prompt suave quase não move a multa nas respostas (3,99 → 3,65 com k = 16 e 400 passos; 0 de 6), enquanto a LoRA de posto 1 vai a 2,02 em 60 passos (ainda 0 de 6). Com o prefixo desligado, a prosa fica exatamente igual (2,929), porque nenhum peso muda.

A resposta gulosa olha os últimos 64 bytes; com o prompt suave, os últimos 48, para caber o prefixo.

Limitações: o GEPA e o DSPy não rodam aqui: eles precisam de um modelo grande que leia instruções e de outro (ou o mesmo) que escreva a reflexão. A pílula 15a explica o laço com um exemplo ilustrativo, não executado. O prompt suave e a LoRA de posto 1 não têm o mesmo número de parâmetros (512 contra 1.024): o contexto de 64 bytes não comporta um prefixo maior. Python 3.13 e torch 2.8.0 (build cu128 em CPU).
