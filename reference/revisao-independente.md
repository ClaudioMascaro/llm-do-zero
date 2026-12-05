# O que a revisão independente mudou

## Rigor experimental

- **Causalidade:** alteramos só o sufixo. Com a máscara ligada, a saída do prefixo permaneceu idêntica; desligá-la fez o teste falhar. A revisão independente repetiu essa mutação em memória tanto na atenção isolada quanto no mini-GPT.
- **Comparação justa:** a revisão conferiu as perdas do mini-GPT e do baseline sobre os mesmos 147 alvos reservados. Isso verifica o piloto, não capacidade geral de geração.
- **PT-BR + Python:** foi detectado um enunciado que não cabia na janela e um orçamento de bytes que não chegava ao `return`. O capítulo passou a verificar o tamanho dos pedidos e a cobertura de instruções com soluções completas. As variantes comparam receitas, sem alegação de isolar causalmente o pareamento.
- **Próxima comparação causal, não executada:** compare pares corretos com uma permutação sem pontos fixos das instruções dentro de grupos de mesmo comprimento. Mantenha o mesmo inventário de instruções e soluções, as mesmas posições, a mesma máscara de perdas e a mesma exposição por token; só a ligação deve mudar. Não use o resultado atual de C vs. D como substituto desse controle.
- **Limite da evidência:** executar treino em CPU e analisar saídas com um parser não mede acerto funcional. O piloto deixa pass@1 sem valor; não executa código gerado nem usa o conjunto final de teste.

## Ensino

- Os quizzes pedem uma previsão em exemplo diferente do explicado, justificativa antes do feedback e revisão de uma linha ou teste identificável.
- O Site mantém o progresso na própria instância do navegador e não publica as respostas. Abrir uma página ou revelar feedback não marca um PR como revisado.
- Os PRs trazem comandos e evidência do tutor. O aluno não precisa implementar nem executar código.
