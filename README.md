# LLM do zero

Um laboratório público para construir, explicar e medir um modelo de linguagem pequeno, da contagem de bigramas ao Transformer causal. O objetivo não é competir com uma LLM comercial: é entender o mecanismo treinando um modelo nosso.

## Comece aqui

1. Leia [a missão](MISSION.md) e [a trilha](ROADMAP.md).
2. Clone o repositório, abra [a lição 0001](lessons/0001-proximo-token.html) no navegador e faça o exercício de previsão antes de programar. No GitHub a página pode aparecer como código HTML; abra o arquivo localmente.
3. Implemente o exercício em uma branch e abra um PR. Não há gabarito na main.

```sh
git switch -c lesson/0001-bigram
python3 --version  # 3.10+
python3 -m unittest discover -s exercises/0001 -v
```

Os testes do exercício começam vermelhos de propósito. Não altere os testes para fazê-los passar. A primeira etapa usa só Python padrão e dados sintéticos. PyTorch entra depois; uma GPU não é pré-requisito.

## Como cada ciclo funciona

**Ler → prever → implementar → medir → revisar → registrar.** Um PR por lição. Use a descrição do PR para explicar a previsão, a evidência e uma limitação. Na revisão, priorizamos correção conceitual, testes e interpretação. Damos pistas antes de mostrar código. Uma lição conta como concluída depois que o código está verde e você explica o resultado sem consultar a lição. Envie o link do PR no chat para pedir a revisão. Você decide quando mesclar.

- [Projeto final: PT-BR + Python](lessons/0011-portugues-e-codigo.html) · [Orçamento de treino em GPU](reference/treino-remoto.md)
- [Fontes primárias](RESOURCES.md) · [Referência de bolso](reference/glossario.html) · [Registros de aprendizado](learning-records/README.md)
- Método de ensino: [`/teach`, de Matt Pocock](https://www.aihero.dev/skills-teach).
