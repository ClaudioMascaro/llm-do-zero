# Treino em uma GPU: orçamento e piloto

A arquitetura de referência é um decoder causal estilo GPT-2: embeddings + posição, blocos pre-norm com residual, atenção multi-head mascarada, MLP e projeção para o vocabulário. Em treino, comparamos os logits aos próximos tokens reais com cross-entropy. Em geração, amostramos um token de cada vez, com temperatura/top-k/top-p se desejado.

Preços anunciados em 05/12/2026, em USD por hora, Community a Secure, sujeitos a disponibilidade:
- [RTX 4090](https://www.runpod.io/gpu-models/rtx-4090), 24 GB: US$0,34–0,89.
- [RTX 5090](https://www.runpod.io/gpu-models/rtx-5090), 32 GB: US$0,69–1,39.
- [H100](https://www.runpod.io/gpu-models/h100), 80 GB: US$1,99–2,89.

São cenários de planejamento para uma GPU por execução, não benchmarks do nosso código:

| Modelo | Tokens processados | GPU | Hipótese de tokens/s | Horas | GPU apenas |
|---|---:|---|---:|---:|---:|
| ~20M | 100M | 4090 | 20k–50k | 0,56–1,39 | US$0,19–1,24 |
| 124M, porte GPT-2 Small | 1B | 4090 | 10k–30k | 9,3–27,8 | US$3,15–24,72 |
| 1B | 20B | H100 | 15k–40k | 138,9–370,4 | US$276–1.071 |

Tempo = tokens processados / tokens por segundo / 3600. Custo = tempo × tarifa efetiva. Os intervalos combinam o extremo rápido e barato com o lento e caro. Armazenamento, preparação, avaliação adicional, repetição de runs e tributos não entram. Tokens processados incluem repetições; não significam tokens únicos. Igualar o tamanho do GPT-2 não iguala seus dados nem sua qualidade. O GPT-3 original de 175B é outra escala.

## Primeiro piloto depois da lição 0010

1. Use 6 camadas, dimensão 512, 8 cabeças, janela 256 e BPE de 4.096 tokens, com embeddings de entrada e saída compartilhados. Isso dá cerca de 21M parâmetros com MLP 4×. [TinyStories](https://arxiv.org/abs/2305.07759) serve como corpus focado em inglês; verifique termos antes de redistribuir dados. Mantenha a validação separada.
2. Comece com teto operacional de US$5; não alugue nada antes de treinar localmente e demonstrar que o modelo memoriza um lote. Na GPU use BF16, PyTorch SDPA e microbatch ajustado à memória.
3. Rode 5–10 minutos, descartando o aquecimento; registre tokens/s, pico de VRAM, perda em validação, GPU exata, janela, microbatch e tarifa. Projete o custo com a vazão medida, adicione folga e só então decida se vale executar os 100M tokens.
4. Salve checkpoint e log fora do disco efêmero e encerre a instância ao terminar. Não publique dados sem direito de redistribuição.

Para escala: [GPT-2](https://openai.com/index/gpt-2-1-5b-release/) · [GPT-3](https://openai.com/index/language-models-are-few-shot-learners/) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [nanochat](https://github.com/karpathy/nanochat). O tempo do speedrun do nanochat depende do benchmark, do pipeline otimizado e da configuração multi-GPU; não é uma estimativa para este laboratório.
