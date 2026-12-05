"""Pares de treino sem transição inventada entre documentos."""


def split_documents(documents, n_validation):
    """Split por documento; a ordem já deve ser a ordem do plano de avaliação."""
    docs = list(documents)
    if not 0 < n_validation < len(docs):
        raise ValueError("reserve pelo menos um documento em cada lado")
    return docs[:-n_validation], docs[-n_validation:]


def shifted_windows(documents, context, stride=1):
    if context < 1 or stride < 1:
        raise ValueError("context e stride devem ser positivos")
    for doc in documents:
        for i in range(0, len(doc) - context, stride):
            yield list(doc[i:i+context]), list(doc[i+1:i+context+1])
