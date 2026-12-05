"""BPE didático: bytes UTF-8, sem normalização nem tokens especiais."""
from collections import Counter


def _merge(seq, pair, new_id):
    result, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result


class ByteBPE:
    def __init__(self, merges):
        self.merges = tuple(merges)
        self._pieces = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self._pieces.append(self._pieces[a] + self._pieces[b])

    @classmethod
    def train(cls, documents, max_merges=8):
        if max_merges < 0:
            raise ValueError("max_merges deve ser não negativo")
        seqs = [list(s.encode("utf-8")) for s in documents]
        merges = []
        for _ in range(max_merges):
            counts = Counter(pair for s in seqs for pair in zip(s, s[1:]))
            if not counts or max(counts.values()) < 2:
                break
            # Menor par de IDs resolve empates; o resultado não depende da ordem dos docs.
            pair = min(counts, key=lambda p: (-counts[p], p))
            seqs = [_merge(s, pair, 256 + len(merges)) for s in seqs]
            merges.append(pair)
        return cls(merges)

    @property
    def vocab_size(self):
        return len(self._pieces)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for i, pair in enumerate(self.merges, 256):
            ids = _merge(ids, pair, i)
        return ids

    def decode(self, ids):
        ids = list(ids)
        if any(not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("ID fora do vocabulário")
        return b"".join(self._pieces[i] for i in ids).decode("utf-8")
