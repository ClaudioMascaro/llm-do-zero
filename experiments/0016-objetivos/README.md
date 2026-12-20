# 0016 · Outros objetivos de treino: prever dois bytes à frente

[Pílula 16a](../../lessons/0016-objetivos.html) · [Pílula 16b](../../lessons/0016b-dois-a-frente.html) · [Modelo](../../llm_lab/multi_token.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** se o mini-GPT do capítulo 10 também for cobrado pelo byte depois do próximo, ele prevê melhor o próximo?

O mesmo tronco do capítulo 10 com uma cabeça a mais (uma camada linear de 32 para 256) que prevê o byte depois do próximo. A multa de treino é a do próximo byte mais peso × a do byte seguinte, com peso 0 (o capítulo 10), 0,5 e 1. A receita é a do capítulo 10: AdamW com taxa 0,003, lotes de 4 janelas de 64 bytes, sorteadas com a mesma semente; 36, 72 e 150 passos; seeds 41, 42 e 43. A prova é a mesma: a multa por byte do **próximo** byte na validação, só com a cabeça de sempre. Com peso 0, os números repetem o capítulo 10 (2,929 em 36 passos).

```sh
PYTHONPATH=. python experiments/0016-objetivos/run.py
python -m unittest tests.test_multi_token -v
```

O que a evidência mostra (medianas): com 36 e 72 passos, o peso 0,5 dá 2,907 e 2,849, contra 2,929 e 2,872 sem a cabeça a mais; as sementes se sobrepõem, então é só uma pista. Com 150 passos, quando o modelo decora o treino e piora na validação (4,333 sem a cabeça a mais), o objetivo a mais segura: 3,979 com peso 0,5 e 3,773 com peso 1, e todas as sementes com a cabeça a mais ficam abaixo de todas as sem ela.

Limitações: um corpus de seis textos curtos, um modelo de 43 mil parâmetros, uma cabeça linear que soma 8.192 parâmetros usados só no treino (o artigo usa uma camada de transformer por cabeça), dois pesos e três orçamentos. O LLM-JEPA não roda aqui; a pílula 16a explica a ideia. Python 3.13 e torch 2.8.0 (build cu128 em CPU).
