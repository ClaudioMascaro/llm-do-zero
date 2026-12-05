# Trilha de aprendizado

Esta é a sequência inicial, não um compromisso de publicar lições antes de validar o passo anterior. Cada linha termina em algo demonstrável no PR.

| Lição | Conceito | Experimento e evidência na revisão |
|---|---|---|
| 0001 | [Próximo token](lessons/0001-proximo-token.html) | Contar e normalizar bigramas; explicar por que dois prefixos com o mesmo último caractere produzem a mesma previsão. |
| 0002 | Validação | Separar exemplos antes de ajustar o modelo; comparar unigramas e bigramas no mesmo conjunto via log-loss e perplexidade; provocar um zero e justificar a suavização. |
| 0003 | Amostragem | Gerar em loop com seed e comparar escolha gulosa com amostragem; medir diversidade sem confundir com qualidade. |
| 0004 | Gradiente | Derivar e checar por diferença finita o gradiente de um parâmetro num preditor simples. |
| 0005 | Bigramas neurais | Treinar uma tabela de logits em PyTorch e comparar com o baseline de contagem, mantendo dados e vocabulário. |
| 0006 | Tokenização | Implementar os primeiros merges de BPE em bytes e testar round-trip, inclusive para acentos; não comparar perplexidade por token entre tokenizers distintos. |
| 0007 | Lotes e janelas | Construir pares deslocados em um token e testar shapes e fronteiras do split; usar tokenizer de caracteres no comparativo principal. |
| 0008 | Atenção causal | Implementar uma cabeça de atenção e testar que mudar tokens futuros não muda a saída do prefixo. |
| 0009 | Bloco Transformer | Compor embeddings posicionais, atenção, MLP, residual e normalização; provar que um lote minúsculo pode ser memorizado. |
| 0010 | Mini-GPT reproduzível | Treinar pipeline CPU em corpus pequeno; comparar baseline e Transformer no mesmo split/tokenizer e registrar loss, amostras, seed, parâmetros e limitações. |

| 0011 | [Projeto final: PT-BR + Python](lessons/0011-portugues-e-codigo.html) | Comparar prosa, código e mistura com o mesmo orçamento de treino; medir acertos em tarefas reservadas. |

**Ritmo sugerido:** leitura curta → quiz sem consulta → revisão do PR preparado pelo tutor → retomada na lição seguinte. As ações da tabela descrevem o trabalho implementado pelo tutor e a evidência para o aprendiz revisar, não tarefas de programação para o aprendiz.

**Regra experimental:** mude uma variável de cada vez. O aprendiz faz a previsão antes de ler os resultados. O tutor guarda comando, seed quando houver, métrica e interpretação no PR. Reserve os dados de teste final para depois de ajustar as escolhas em validação.

**Depois da lição 0010:** [piloto de treino em GPU remota e orçamento](reference/treino-remoto.md).
