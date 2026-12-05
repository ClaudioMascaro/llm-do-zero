# Modelos de linguagem: recursos

## Knowledge

- [Jurafsky & Martin, *Speech and Language Processing*, capítulo 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf): bigramas, validação, amostragem, perplexidade e suavização. Comece pela seção 3.1.
- [PyTorch: Automatic Differentiation](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html): ligação entre a derivação manual e os gradientes no treino.
- [Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*](https://aclanthology.org/P16-1162/): fonte primária para merges de BPE. Nosso exercício em bytes é uma adaptação, não uma reprodução do pré-processamento do artigo.
- [Vaswani et al., *Attention Is All You Need*](https://arxiv.org/abs/1706.03762): produto escalar escalado e máscara no decoder; o mini-GPT não reproduz a arquitetura encoder-decoder do artigo.
- [Karpathy, minGPT](https://github.com/karpathy/minGPT): implementação pedagógica de referência. Consulte só depois de tentar seu próprio bloco.

- [Eldan & Li, TinyStories](https://arxiv.org/abs/2305.07759): inspiração para dados de prosa simples; não é fonte de textos em português.
- [Chen et al., *Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374): como avaliar geração de código por testes funcionais.

## Wisdom

- [PyTorch Forums](https://discuss.pytorch.org/): compare interpretações e investigue casos mínimos reproduzíveis depois de formular uma hipótese. Não compartilhe dados privados.
