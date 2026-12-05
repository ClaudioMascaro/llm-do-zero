# 0010 · Um treino auditável em CPU

[Leitura e quiz](../../lessons/0010-mini-gpt-reproduzivel.html) · [Evidência congelada](evidencia.json) · [Código](../../llm_lab/mini_gpt.py)

**Revisor:** leia e critique o resultado; não há tarefa de implementação. **Tutor:** na raiz do repositório com a dependência do capítulo 9 (execução de referência: Python 3.12.16, torch 2.8.0+cpu), rode:

```sh
python -m llm_lab.mini_gpt --checkpoint /tmp/llm-curso-base.pt
```

O checkpoint é gerado localmente para o próximo capítulo, não vem do GitHub. Dados sintéticos originais: seis documentos de treino e dois de validação definidos no módulo, sem downloads. A função mede a NLL nas transições internas dos dois documentos; não há alvo antes do primeiro byte de cada documento. Baseline com suavização aditiva α=0,1, ajustada nos mesmos pares que o GPT viu. O comparativo testa uma receita fixa e não procura o melhor hiperparâmetro de cada classe.

A loss inicial e a final estão em nats por alvo UTF-8. O número de alvos *processados*, com janelas sobrepostas, não é o número de bytes únicos de corpus. A igualdade dos logits antes/depois da leitura foi verificada no mesmo ambiente e não promete exatidão bit a bit entre versões, dispositivos ou kernels. A geração é gulosa. A amostra «a a a ...» é um resultado do experimento, não um erro a ser escondido. Aqui não se mediram tempo, preço ou capacidade de GPU, nem se treinou um modelo de milhões de parâmetros.
