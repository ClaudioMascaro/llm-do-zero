# Trilha de aprendizado

Este é o índice da trilha. Os PRs ficam empilhados, um por capítulo; avance no seu ritmo. Cada linha termina em algo demonstrável na revisão.

| Lição | Conceito | Experimento e evidência na revisão |
|---|---|---|
| 0001 | [Próximo token](lessons/0001-proximo-token.html) | Contar e normalizar bigramas; explicar por que dois prefixos com o mesmo último caractere produzem a mesma previsão. |
| 0002 | [Validação](lessons/0002-validacao-e-perplexidade.html) | Separar exemplos antes de ajustar o modelo; comparar unigramas e bigramas no mesmo conjunto via log-loss e perplexidade; provocar um zero e justificar a suavização. |
| 0003 | [Amostragem](lessons/0003-amostragem.html) | Gerar em loop com seed e comparar escolha gulosa com amostragem; medir diversidade sem confundir com qualidade. |
| 0004 | [Gradiente](lessons/0004-gradiente.html) | Derivar e checar por diferença finita o gradiente de um parâmetro num preditor simples. |
| 0005 | [Bigramas neurais](lessons/0005-bigramas-neurais.html) | Treinar uma tabela de logits em PyTorch e comparar com o baseline de contagem, mantendo dados e vocabulário. |
| 0006 | [Tokenização](lessons/0006-tokenizacao-bpe.html) | Implementar os primeiros merges de BPE em bytes e testar round-trip, inclusive para acentos; não comparar perplexidade por token entre tokenizers distintos. |
| 0007 | [Lotes e janelas](lessons/0007-lotes-e-janelas.html) | Construir pares deslocados em um token e testar shapes e fronteiras do split; usar IDs de bytes UTF-8 no comparativo principal. |
| 0008 | [Atenção causal](lessons/0008-atencao-causal.html) | Implementar atenção multi-head causal e testar que mudar tokens futuros não muda a saída do prefixo. |
| 0009 | [Bloco Transformer](lessons/0009-bloco-transformer.html) | Compor embeddings posicionais, atenção, MLP, residual e normalização; provar que um lote minúsculo pode ser memorizado. |
| 0010 | [Mini-GPT reproduzível](lessons/0010-mini-gpt-reproduzivel.html) | Treinar pipeline CPU em corpus pequeno; comparar baseline e Transformer no mesmo split/tokenizer e registrar loss, amostras, seed, parâmetros e limitações. |
| 0011 | [Projeto final: PT-BR + Python](lessons/0011-portugues-e-codigo.html) | Comparar prosa, código e mistura com o mesmo orçamento de treino; medir perda e estrutura em validação; reservar acerto funcional para uma rodada isolada. |

**Ritmo sugerido:** leitura curta → quiz sem consulta → revisão do PR preparado pelo tutor → retomada na lição seguinte. As ações da tabela descrevem o trabalho implementado pelo tutor e a evidência para o aprendiz revisar, não tarefas de programação para o aprendiz.

**Regra experimental:** mude uma variável de cada vez. O aprendiz faz a previsão antes de ler os resultados. O tutor guarda comando, seed quando houver, métrica e interpretação no PR. Reserve os dados de teste final para depois de ajustar as escolhas em validação.

**Depois da lição 0010:** [piloto de treino em GPU remota e orçamento](reference/treino-remoto.md).
