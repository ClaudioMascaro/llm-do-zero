# Mission: Construir um modelo de linguagem do zero

## Why
Conseguir ler e explicar a mecânica de uma LLM sem depender de uma API pronta, e reproduzir os fundamentos em um laboratório público de experimentos pequenos e revisáveis.

## Success looks like
- Escrever um modelo de contagem e um modelo neural que preveem o próximo token e saber explicar a diferença.
- Treinar um Transformer causal pequeno, gerar texto e demonstrar com um teste que a máscara não deixa o modelo ver o futuro.
- Comparar o Transformer e um baseline no mesmo conjunto de validação, com tokenizer fixo, e reproduzir as métricas a partir de comandos registrados.
- Defender nos PRs o que foi medido, o que o resultado sustenta e o que ainda não sustenta.

## Constraints
- Uma lição, um conceito principal e um PR por vez. HTML curto e prática com feedback rápido.
- CPU primeiro. Dados sintéticos ou de licença verificada. Sem dados internos ou pessoais.
- O aprendiz implementa os algoritmos; o tutor prepara lições, testes e pistas, e adapta o passo seguinte a partir da revisão.

## Out of scope
Treino em escala, scraping, fine-tuning de modelos comerciais, alinhamento, serving e RAG.
