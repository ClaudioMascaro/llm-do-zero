# Experimento 0011: PT-BR + Python simples

A pergunta é se um decoder pequeno aprende a atender pedidos de código em português quando vê exemplos que unem instrução e implementação. **Não é uma tentativa de criar um assistente de programação generalista.**

O tutor implementa e executa este protocolo no PR final. O aprendiz responde ao quiz da lição e avalia a validade da comparação; não precisa implementar nem rodar o experimento.

## Dados

- **PT-BR:** micro-histórias, diálogos e instruções cotidianas autorais ou sintéticas, com frases curtas, acentuação preservada e texto revisado. Mantenha proveniência e licença no manifesto.
- **Python:** funções puras, determinísticas e curtas; sem rede, disco, dependências externas ou shell. Exemplos: normalizar texto, filtrar listas, contar ocorrências, agrupar dicionários e validar entradas.
- **Pares:** enunciado PT-BR + assinatura + solução de referência; para a avaliação, reserve testes não mostrados ao modelo. Use os mesmos bancos de soluções em B e C, dentro das proporções de cada braço.
- **Split:** separe por famílias de enunciados e funções antes de gerar variações. Para teste, inclua combinações e famílias reservadas, não só nomes/valores trocados. Reserve validação separada para ajustar e teste final para uma rodada após congelar o protocolo. Verifique duplicatas exatas e próximas. O tokenizer aprende só com a união dos dados de treino, uma vez.

## Matriz

Todos partem do mesmo checkpoint do nosso decoder (cerca de 20M parâmetros), com tokenizer comum. Se for necessário retreinar o tokenizer, ele precisa ser comum **desde** o treino do checkpoint-base. Mantenha arquitetura, janela, número de tokens efetivamente usados na loss, batch efetivo, schedule, processamento e avaliação fixos. Use as mesmas seeds; faça réplica com segunda seed antes de interpretar diferenças pequenas.

| Braço | Treino adicional | Primeira rodada |
|---|---|---:|
| Base | Sem treino adicional; referência | 0 |
| A | 100% prosa PT-BR | 10M tokens |
| B | 100% código Python | 10M tokens |
| C | 50% prosa PT-BR, 50% pares de instrução e solução | 10M tokens |
| D (opcional) | 50% prosa PT-BR, 50% código sem instrução, com as mesmas soluções do braço C | 10M tokens |

As proporções são por tokens, não documentos. Use a mesma loss causal sobre tokens válidos nos braços principais. Se quiser testar SFT com loss só no código-resposta, trate como um experimento adicional: muda outro fator. Sem prometer um resultado, suba para 30M tokens por braço só se o piloto mostrar custo e qualidade de dados aceitáveis.

## Avaliação

1. **Prosa:** perda em validação PT-BR com tokenizer fixo; para amostras, pontue coerência, respeito ao pedido e fluência em uma lista fixa de prompts, com saídas embaralhadas se possível.
2. **Código:** reserve 30 tarefas pequenas e avalie as mesmas em dois formatos: assinatura com docstring (continuação) e pedido PT-BR com assinatura (instrução). Para cada tarefa/variante, gere uma única resposta com a mesma configuração, sem tentativas ou correção manual. O percentual de tarefas que passam todos os testes na primeira resposta é a medida principal. Reporte erros de sintaxe e formato separadamente.
3. **Execução:** saídas do modelo são código não confiável. Não rode no host. Se não houver ambiente descartável, sem rede, sem segredos, sem montagem do host e com limites de tempo e recursos, registre só checks estáticos e marque a etapa funcional como pendente.
4. **Registro:** guarde versões de dados, modelo e código, seed, comandos, tokens, duração, custo, métricas, exemplos e limites. No PR, mostre resultados comparáveis e faça uma hipótese falsificável para uma mudança por vez. Não apresente um empate ou resultado ruim como sucesso do modelo: documentá-lo é o objetivo do laboratório.

[Voltar à lição](../../lessons/0011-portugues-e-codigo.html) · [Referência de avaliação funcional](https://arxiv.org/abs/2107.03374)
