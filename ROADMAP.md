# Trilha de aprendizado

Este é o índice da trilha. Os PRs ficam empilhados, um por capítulo; avance no seu ritmo. Cada linha termina em algo demonstrável na revisão.

| Lição | Conceito | Experimento e evidência na revisão |
|---|---|---|
| 0001 | [Próximo token](lessons/0001-proximo-token.html) | Contar e normalizar bigramas; explicar por que dois prefixos com o mesmo último caractere produzem a mesma previsão. |
| 0002a | [Treino e prova](lessons/0002a-treino-e-prova.html) | Separar os textos antes de contar; transformar uma palavra da prova em várias perguntas. |
| 0002b | [A multa (NLL)](lessons/0002b-a-multa.html) | Transformar chances em multas e tirar a média por resposta; ler a perplexidade. |
| 0002c | [O zero e a ficha extra](lessons/0002c-o-zero-e-a-ficha-extra.html) | Provocar um zero, aplicar a suavização de Laplace e comparar unigrama e bigrama na mesma prova. |
| 0003a | [Gerar é prever de novo](lessons/0003-amostragem.html) | Gerar em laço com seed e comparar escolha gulosa com sorteio; medir variedade sem confundir com qualidade. |
| 0003b | [Logit, softmax e temperatura](lessons/0003b-logit-softmax-temperatura.html) | Transformar pontuações em chances e ver a temperatura mudar a confiança sem mudar a ordem. |
| 0004a | [Um botão e uma ladeira](lessons/0004-gradiente.html) | Ver a multa como ladeira, medir a inclinação com um passinho e dar um passo de aprendizado. |
| 0004b | [A regra p − y](lessons/0004b-a-regra-p-menos-y.html) | Conferir o atalho p − y contra a diferença finita e testar o sinal do passo. |
| 0005a | [Uma tabela de notas](lessons/0005-bigramas-neurais.html) | Guardar logits em vez de chances e prever pegando uma linha da tabela. |
| 0005b | [A tabela aprende](lessons/0005b-a-tabela-aprende.html) | Treinar a tabela por gradiente em lote e comparar com a contagem nos mesmos alvos; ver o mesmo treino com autograd do PyTorch. |
| 0005c | [Descer um vale comprido](lessons/0005c-descer-o-vale.html) | O teto da taxa vem da direção mais íngreme (2 / curva); o momento acumula velocidade na direção plana. Código em Python puro em `exercises/0005c`. |
| 0005d | [AdamW e o cronograma da taxa](lessons/0005d-adamw-e-cronograma.html) | Adam com correção de viés, decaimento separado (AdamW), aquecimento e descida em cosseno; placar no mesmo vale. |
| 0006a | [Letras viram números](lessons/0006-tokenizacao-bpe.html) | Ver o texto como bytes UTF-8: 256 IDs básicos escrevem qualquer texto, sem caixa de desconhecido. |
| 0006b | [Juntar o par mais frequente](lessons/0006b-juntar-pares.html) | Implementar as fusões de BPE em bytes e testar o round-trip, inclusive para acentos; não comparar multa por token entre tokenizadores diferentes. |
| 0007a | [A resposta está uma casa à direita](lessons/0007-lotes-e-janelas.html) | Montar entrada e alvo como a mesma janela deslocada; contar janelas com T e passo; empilhar janelas em lote [B, T]. |
| 0007b | [Não invente fronteiras](lessons/0007b-fronteiras.html) | Cortar cada texto sozinho, sem transição entre documentos; separar treino e prova por texto inteiro antes do BPE e das janelas. |
| 0008a | [A média do que já passou](lessons/0008-atencao-causal.html) | Ver cada posição como vetor e a atenção como média do passado com máscara causal; testar com controle negativo. |
| 0008b | [Quem presta atenção em quem](lessons/0008b-quem-olha-para-quem.html) | Consulta, chave e valor; notas por produto escalar, softmax sobre posições e −∞ no futuro. |
| 0008c | [Várias cabeças](lessons/0008c-varias-cabecas.html) | Dividir por √d, repartir a largura entre cabeças, colar e projetar; revisar o PR da atenção causal. |
| 0009a | [O bloco: conversar e depois pensar](lessons/0009-bloco-transformer.html) | Atenção e MLP com atalho residual e normalização antes de cada passo; zerar os ramos devolve a entrada. |
| 0009b | [Do ID às notas](lessons/0009b-mini-gpt.html) | Embeddings de token e de posição até os logits [B, T, V]; cross-entropy a partir dos logits; decorar um lote não é generalizar. |
| 0010a | [Uma corrida justa](lessons/0010-mini-gpt-reproduzivel.html) | Comparar mini-GPT e bigrama com os mesmos dados, a mesma prova separada antes e a mesma unidade (nats por byte), contando cada pergunta uma vez. |
| 0010b | [O que o placar não diz](lessons/0010b-o-que-o-placar-nao-diz.html) | Multa menor não é texto bom (o guloso escreve “a a a”); checkpoint para prever não é retomar o treino. |
| 0010c | [Muon](lessons/0010c-muon.html) | Igualar os volumes (valores singulares) do gradiente de cada matriz dos blocos; Newton–Schulz; resto no AdamW. Código no PR #15. |
| 0010d | [Uma comparação justa de otimizadores](lessons/0010d-comparacao-justa.html) | Cada otimizador na sua melhor taxa, 3 seeds, 36 e 72 passos: o Muon ganha por pouco e depois empata. |
| 0011a | [O modelo vira o que ele lê](lessons/0011-portugues-e-codigo.html) | Continuar o treino com só prosa ou só código, com o mesmo orçamento, e medir a multa na prosa e a forma do Python. |
| 0011b | [Parecer Python não é acertar](lessons/0011b-parecer-nao-e-acertar.html) | Forma não é comportamento; pass@1 só com execução isolada; guardar o teste para o fim. Laboratório opcional com as misturas. |
| 0012a | [Ensinar a responder: o ajuste supervisionado](lessons/0012-sft.html) | Pré-treino × SFT; formato P:/R:; máscara de resposta (6 de 6 contra 3 de 6); decorar respostas; esquecimento. |
| 0012b | [LoRA: uma correção pequena por cima](lessons/0012b-lora.html) | W congelada + B·A de posto r; B começa em zero; r × 1.024 parâmetros; aprende menos e esquece menos; fundir. |
| 0013a | [Aprender com comparações: preferências e DPO](lessons/0013-preferencias.html) | Pares de preferência; RLHF como conceito; da nota para a chance com σ; recompensa implícita, margem e a multa −ln σ; conta à mão; o freio. |
| 0013b | [DPO na prática](lessons/0013b-dpo-na-pratica.html) | DPO puro acerta a comparação e perde a resposta; o sinal de parar cai; DPO + SFT; cuidados nas receitas reais. |
| 0014a | [Tentar, conferir, reforçar: o GRPO](lessons/0014-grpo.html) | Recompensa verificável; sortear um grupo; vantagem pela média do grupo (conta à mão); grupo todo igual não ensina; GRPO × PPO. |
| 0014b | [GRPO na prática](lessons/0014b-grpo-na-pratica.html) | Afia o que às vezes acerta (0,19 → 0,91), não cria o que nunca acerta; grupos sem sinal; tamanho do grupo; o que o DeepSeek-R1 e os estudos seguintes mostraram. |
| 0015a | [Mudar o contexto, não os pesos: prompts e GEPA](lessons/0015-contexto.html) | Contexto e prompt; DSPy; o laço do GEPA com um exemplo ilustrativo; a frente de Pareto com uma tabela; GEPA × GRPO. |
| 0015b | [Contexto no mini-GPT](lessons/0015b-contexto-na-pratica.html) | A frase certa antes da pergunta derruba o SFT (6 → 0); prompt suave mal se mexe (3,99 → 3,65) contra LoRA de posto 1 (2,02); o contexto é um poder que vem com a escala. |
| 0016a | [Outros objetivos: prever mais longe e prever o sentido](lessons/0016-objetivos.html) | O objetivo de treino; tronco, resumo e cabeça de saída; previsão de vários tokens com conta à mão; JEPA, distância entre vetores e colapso (só conceito); LLM-JEPA. |
| 0016b | [Dois bytes à frente no mini-GPT](lessons/0016b-dois-a-frente.html) | Peso 0 repete o capítulo 10; treino curto: só uma pista (2,907 × 2,929); treino longo: freio contra decorar (3,77–3,98 × 4,33). |

**Ritmo sugerido:** leitura curta → quiz sem consulta → revisão do PR preparado pelo tutor → retomada na lição seguinte. As ações da tabela descrevem o trabalho implementado pelo tutor e a evidência para o aprendiz revisar, não tarefas de programação para o aprendiz.

**Regra experimental:** mude uma variável de cada vez. O aprendiz faz a previsão antes de ler os resultados. O tutor guarda comando, seed quando houver, métrica e interpretação no PR. Reserve os dados de teste final para depois de ajustar as escolhas em validação.

**Depois da lição 0010:** [piloto de treino em GPU remota e orçamento](reference/treino-remoto.md).

## Capítulos de métodos atuais

As lições de 0005c em diante trazem métodos atuais, em quatro grupos: como os pesos andam (otimizadores: 0005c, 0005d, 0010c, 0010d), ajuste depois do pré-treino (SFT e LoRA: 0012; DPO: 0013; GRPO: 0014), ajuste do contexto sem mexer nos pesos (GEPA e prompt suave: 0015) e o que o modelo tenta prever (vários tokens e JEPA: 0016). Cada uma tem um PR de código próprio para revisão.
