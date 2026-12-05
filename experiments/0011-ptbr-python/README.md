# 0011 · Português brasileiro + Python

[Leitura e quiz](../../lessons/0011-portugues-e-codigo.html) · [Dados](corpus.py) · [Experimento](run.py) · [Resultados do smoke](evidencia-validacao.json) · [Amostras sem seleção por qualidade](amostras-validacao.json)

**Pergunta:** qual receita muda a previsão de prosa e a forma de uma resposta Python? O aprendiz lê, responde e revisa o PR. As instruções de execução abaixo são para o tutor. Não há programação nem aluguel de GPU pelo aprendiz.

## Rodada executada (CPU), a partir do mini-GPT

Na raiz do repositório e no ambiente do capítulo 10:

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
PYTHONPATH=. python experiments/0011-ptbr-python/run.py --manifest
PYTHONPATH=. python experiments/0011-ptbr-python/run.py --checkpoint /tmp/llm-curso-base.pt --samples /tmp/llm-amostras.json
```

Teste de integridade sem dependências: `python -m unittest discover -s experiments/0011-ptbr-python -p test_protocol.py`. O modo manifesto funciona mesmo sem PyTorch. São fixtures autorais sintéticas criadas para o repositório, sem coleta de dados/repositórios externos. O manifesto identifica conteúdo de treino, avaliação e casos por SHA-256. O hash do **arquivo** do checkpoint identifica a execução arquivada, não é um fingerprint portátil dos pesos: a serialização pode incluir o nome local do arquivo. Só carregue o checkpoint que você mesmo gerou. `--samples` exporta os bytes da saída pontuada (hex), sem executá-la.

Quatro cópias do **mesmo** checkpoint real de 43.648 parâmetros; o quinto estado não recebe treino (base). AdamW reiniciado para cada cópia, lr 0,002 e weight decay 0,01, CPU, seed 41, 12 passos de 4 janelas × 64 alvos; todos os alvos válidos entram na loss. Sem padding, sem acumulação, sem máscaras seletivas. O byte UTF-8 tem vocabulário congelado em 256; neste fixture não há tokenizer a ajustar. As proporções são por **alvos processados**, não por documentos ou bytes únicos.

| Receitas | Exposição adicional | NLL em prosa de validação (nats/alvo; menor é melhor) |
|---|---|---:|
| Base | 0 | 2,960 |
| A | 3.072 alvos de prosa | 2,726 |
| B | 3.072 alvos de Python | 3,221 |
| C | 1.536 de prosa + 1.536 de documentos com pedido e solução | 2,842 |
| D | 1.536 de prosa + 1.536 de código sem pedido | 2,891 |

C e D usam **as mesmas janelas de prosa** e o mesmo banco de soluções. No esquema de quatro posições, âncoras comuns no começo dos documentos fazem pelo menos 12 janelas de C mostrar o pedido e a implementação inteiros. As demais podem ser parciais. As receitas não igualam a quantidade de bytes exclusivamente de solução: C gasta parte da sua metade com o pedido. Comparar C e D **não identifica o efeito causal do pareamento**. Para isso, preserve o inventário e embaralhe as correspondências sem pontos fixos, controlando comprimentos, exposição e máscaras.

## Separação e avaliação

- Seis documentos de prosa e 18 folhas de funções aritméticas. As 18 folhas pareadas usam o mesmo banco, com comentários PT-BR. Agrupamos por família **antes** de variar o parâmetro; três famílias aritméticas no treino, duas famílias diferentes na validação, cinco outras no teste. Os dois documentos de prosa usados na validação e os dois de teste são independentes dos seis de treino e do microcorpus do capítulo 10. Os testes do manifesto verificam ausência de duplicatas exatas de prosa e solicitações reservadas no treino; não certificam independência semântica universal.
- Para a prosa, soma da NLL sobre todos os 137 alvos reservados / 137. Não comparar NLLs por token se mudarem os tokenizers. Uma execução com poucos documentos não estima capacidade geral nem resolve diferenças pequenas entre C e D.
- Para código, 12 tarefas de validação × dois formatos × cinco estados = 120 respostas. Uma decodificação gulosa por tarefa/formato, até 96 bytes com contexto deslizante de 64, cortada na primeira linha vazia, sem reparos. A resposta é somente o corpo após a assinatura/indentação fornecidas. Em um formato o mesmo pedido PT-BR vem em comentário antes da função; no outro, em docstring. Não é “português versus ausência de português”; o template de comentário é familiar a C.
- A checagem faz parsing de uma definição com o corpo retornado e sinaliza se há um `return` diretamente no corpo. Um retorno condicional aninhado não recebe essa etiqueta; um retorno incorreto pode recebê-la. Das 120 respostas, nenhuma exibiu `return` direto segundo a regra. Isso descreve o detector e o smoke, **não** mede pass@1. O arquivo de evidências separa invalidade de ausência de retorno direto.
- Os casos de comportamento e resultados esperados estão no conjunto de avaliação e nunca entram no prompt, tokenizer ou loader de treino. O repositório é público: “reservado” significa separado do fluxo de treino, não secreto para o leitor. Não ajustamos nada usando resultados das 30 tarefas finais. O modo `--final` usa o teste uma vez após congelamento; seis valores em cada uma de cinco famílias não formam 30 habilidades independentes. Não use a opção para escolher prompts, seeds ou checkpoints.
- **Nenhuma execução de código gerado.** O pipeline não importa as respostas e não invoca interpretador nem shell para avaliá-las. Avaliação funcional futura exige sandbox descartável adequada, sem rede, segredos ou montagens do host, com limites de tempo e recursos. Só então contabilize a fração de primeiras respostas que passam **todos** os casos previstos; registre por família/formato. Hoje o indicador é `null`, não 0%.

## Próxima escala (protocolo; não executado)

A proposta original de ~20M parâmetros e 10M alvos por braço continua como **piloto futuro**, não como descrição do checkpoint acima. Exigiria uma base/tokenizer comuns, corpus bem maior com origem/licença revisadas, deduplicação exata e aproximada por famílias e alternativas de avaliação; não escale repetindo estas seis histórias. Use réplicas com seeds distintas, rubrica cega de fluência/coerência e de atendimento ao pedido, e reporte NLL, comportamento por família e intervalos/variação. Só considere 30M alvos por braço após aferir qualidade e custo. Alterar loss para apenas respostas (SFT) constitui outro experimento. Não alugamos GPU nem estimamos qualidade a partir de pico teórico. [Planejamento de hardware](../../reference/treino-remoto.md) · [Chen et al., avaliação funcional](https://arxiv.org/abs/2107.03374)
