# 0010c · Muon e a comparação justa

[Pílula 10c](../../lessons/0010c-muon.html) · [Pílula 10d](../../lessons/0010d-comparacao-justa.html) · [Código do Muon](../../llm_lab/muon.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** trocar o AdamW pelo Muon nas matrizes dos blocos melhora o mini-GPT do capítulo 10, quando cada receita recebe a sua melhor taxa?

Receitas, no mesmo checkpoint inicial, nos mesmos dados e na mesma ordem de lotes:

- **AdamW sozinho:** todos os parâmetros, decaimento 0,01, taxas 0,001 · 0,003 · 0,01 · 0,03.
- **Muon + AdamW:** as 8 matrizes dos blocos (qkv, projeção e as duas da MLP, em cada bloco) com Muon (momento 0,95, Nesterov, 5 passos de Newton–Schulz), taxas 0,005 · 0,01 · 0,02 · 0,05 · 0,1; embeddings, cabeça, normalizações e vieses com AdamW na melhor taxa do AdamW sozinho.

Cada combinação roda com as seeds 41, 42 e 43; o placar usa a mediana da NLL de validação (nats por byte, 147 alvos, como no capítulo 10). Rodadas com 36 e 72 passos de 4 janelas × 64.

```sh
PYTHONPATH=. python experiments/0010c-muon/run.py --passos 36
python -m unittest tests.test_muon -v
```

Limitações: dados de brinquedo (16 janelas de treino), 3 seeds, grade curta de taxas e taxa constante, sem cronograma. Com mais passos o modelo decora o treino e a validação piora (150 passos com AdamW 0,003 dão mediana 4,33 nas três seeds). O resultado não diz qual otimizador vence num modelo grande; diz quanto a resposta depende do ajuste e do orçamento. Python 3.13 e torch 2.8.0 (build cu128 rodando em CPU); a NLL do capítulo 10 foi reproduzida até a 7ª casa nesse ambiente.
