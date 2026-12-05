# LLM do zero

Um laboratório público para construir, explicar e medir um modelo de linguagem pequeno, da contagem de bigramas ao Transformer causal. O objetivo não é competir com uma LLM comercial: é entender o mecanismo treinando um modelo nosso.

## Comece aqui

1. Leia [a missão](MISSION.md) e [a trilha](ROADMAP.md).
2. Abra [a lição 0001](lessons/0001-proximo-token.html) no navegador. Se o GitHub mostrar o código HTML, baixe o repositório e abra a página localmente.
3. Responda ao quiz sem consultar o gabarito. Depois revise o PR do capítulo e compare o diff com a sua previsão.

## Como cada capítulo funciona

**Ler → responder ao quiz → revisar o PR → registrar o que aprendeu.**

- **Tutor:** escreve a lição, implementa o código, roda os testes e abre um PR por capítulo com o diff, os resultados e um roteiro curto de revisão.
- **Aprendiz:** lê, responde ao quiz e revisa o PR. Não precisa escrever código, rodar comandos nem abrir PRs. O foco é testar se a implementação corresponde ao conceito e ao que os testes demonstram.
- **Fechamento:** compartilhe as respostas e a revisão. O tutor devolve feedback, registra o aprendizado e adapta o próximo capítulo. O aprendiz decide quando mesclar. Não é necessário publicar respostas pessoais: elas também podem ficar no chat.

A primeira etapa usa só Python padrão e dados sintéticos. PyTorch entra depois; GPU não é pré-requisito.

- [Projeto final: PT-BR + Python](lessons/0011-portugues-e-codigo.html) · [Orçamento de treino em GPU](reference/treino-remoto.md)
- [Fontes primárias](RESOURCES.md) · [Referência de bolso](reference/glossario.html) · [Registros de aprendizado](learning-records/README.md)
- Método de ensino: [`/teach`, de Matt Pocock](https://www.aihero.dev/skills-teach).
