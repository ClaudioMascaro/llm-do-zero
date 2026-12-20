# 0012 · SFT e LoRA

[Pílula 12a](../../lessons/0012-sft.html) · [Pílula 12b](../../lessons/0012b-lora.html) · [LoRA](../../llm_lab/lora.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** ajustar o mini-GPT do capítulo 10 para responder perguntas curtas. O que muda entre ajustar todos os pesos e ajustar só uma correção LoRA, e entre a multa em todos os bytes e a multa só na resposta?

Seis pares de treino no formato `P: pergunta\nR: resposta\n`, sobre os textos de treino do capítulo 10, e dois pares reservados. 60 passos de AdamW (decaimento 0,01), cada passo com os seis pares; seeds 41, 42 e 43 (o ajuste completo é determinístico; no LoRA a seed muda o começo de A). Medidas: multa por byte de resposta (treino e reservado), respostas gulosas certas no treino (de 6) e a multa na prosa de validação do capítulo 10, para medir o esquecimento.

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
PYTHONPATH=. python experiments/0012-sft-lora/run.py --checkpoint /tmp/llm-curso-base.pt
python -m unittest tests.test_lora -v
```

Limitações: seis exemplos ensinam o modelo a decorar respostas, não a entender perguntas; nos pares reservados, todas as receitas erram e costumam repetir uma resposta do treino. O LoRA aqui cobre só as 4 matrizes de cada bloco, com alfa igual ao posto (escala 1). Grade curta de taxas. Python 3.13 e torch 2.8.0 (build cu128 em CPU).
