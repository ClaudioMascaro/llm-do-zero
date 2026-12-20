# 0013 · DPO

[Pílula 13a](../../lessons/0013-preferencias.html) · [Pílula 13b](../../lessons/0013b-dpo-na-pratica.html) · [DPO](../../llm_lab/dpo.py) · [Experimento](run.py) · [Evidência](evidencia.json)

**Pergunta:** partindo do SFT do capítulo 12 (que responde “Lia.”), dá para ensinar o mini-GPT a preferir a frase inteira (“Lia leva a cesta.”) só com pares (preferida, rejeitada)? O que muda entre DPO puro, DPO com uma multa de SFT na preferida, e SFT direto na preferida?

Seis pares de treino e dois reservados, sobre os textos de treino do capítulo 10. A referência é o modelo do SFT (ajuste completo, taxa 0,002, 60 passos), congelado. 100 passos de AdamW (decaimento 0,01), cada passo com os seis pares. Tudo é determinístico: não há sorteio, então uma rodada basta. Medidas: frases completas gulosas (de 6), respostas que param antes de 40 bytes, quantos pares o modelo prefere em relação à referência, multa por byte da preferida e da rejeitada, chance da quebra de linha logo depois da frase preferida (o sinal de parar) e a multa na prosa de validação do capítulo 10.

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
PYTHONPATH=. python experiments/0013-dpo/run.py --checkpoint /tmp/llm-curso-base.pt
python -m unittest tests.test_dpo -v
```

O que a evidência mostra: o DPO puro acerta a preferência nos 6 pares de treino e nos 2 reservados, mas as respostas gulosas viram lixo e a chance de parar depois da frase cai de 0,83 para 0,49 (β 0,1) ou 0,53 (β 0,5). O DPO com a multa de SFT na preferida dá 6 de 6 frases completas, como o SFT direto, com menos esquecimento na mesma taxa (prosa 4,60 com β 0,5, contra 5,26).

Limitações: oito pares, um modelo de 43 mil parâmetros e respostas preferidas escritas à mão, que o modelo nunca diria sozinho (dados fora da política). Não há modelo de recompensa nem PPO aqui; o RLHF clássico aparece só como conceito. Grade curta de taxas e de β. Python 3.13 e torch 2.8.0 (build cu128 em CPU).
