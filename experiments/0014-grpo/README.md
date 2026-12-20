# 0014 · GRPO com recompensa verificável

[Pílula 14a](../../lessons/0014-grpo.html) · [Pílula 14b](../../lessons/0014b-grpo-na-pratica.html) · [GRPO](../../llm_lab/grpo.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** partindo de um SFT fraco (o ajuste completo do capítulo 12 com taxa 0,001), dá para melhorar o mini-GPT só sorteando respostas e conferindo cada uma com um programa? Em que perguntas isso funciona, e o que o tamanho do grupo muda?

Seis perguntas de treino e duas reservadas, do capítulo 12. A cada passo, para cada pergunta, o modelo sorteia um grupo de G respostas (temperatura 0,5, até 16 bytes); a recompensa é 1 se a resposta é exatamente a do texto e 0 se não; a vantagem de cada resposta é (recompensa − média do grupo) / desvio do grupo; a multa é −vantagem × ln(chance da resposta) / tamanho. Uma atualização por lote de sorteios, então não há razão de importância, recorte nem multa de KL. 40 passos de AdamW (taxa 0,001, decaimento 0,01), G = 2, 8 e 16, seeds 41, 42 e 43. Medidas a cada 10 passos: taxa de acerto em 32 sorteios por pergunta (temperatura 0,5), respostas gulosas certas e a multa na prosa de validação do capítulo 10. `grupos_sem_sinal` conta os grupos em que todas as respostas tiveram a mesma recompensa.

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
PYTHONPATH=. python experiments/0014-grpo/run.py --checkpoint /tmp/llm-curso-base.pt
python -m unittest tests.test_grpo -v
```

O que a evidência mostra: as três perguntas que o modelo às vezes acertava (0,19, 0,28 e 0,28 nos sorteios) sobem para 0,91–1,00 com G = 8 e 0,84–0,97 com G = 16 (medianas); com G = 2, a do chá fica em 0,56. As que ele quase nunca acertava (0,03 e 0,06) só melhoram com G = 16, em parte das seeds; a que ele nunca acertava (“Onde a canoa passa?”, 0,00) e as duas reservadas ficam em zero em todas as rodadas. Grupos sem sinal (mediana): 184, 130 e 83 de 240 para G = 2, 8 e 16.

Limitações: seis perguntas, uma recompensa exata (sem crédito parcial), um modelo de 43 mil parâmetros, 40 passos e uma taxa só. O GRPO completo tem recorte da razão de importância e uma multa de KL contra a referência; aqui, com uma atualização por lote, a razão vale 1 e o recorte não age. Python 3.13 e torch 2.8.0 (build cu128 em CPU).
