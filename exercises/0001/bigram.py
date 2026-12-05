"""Chapter 0001: predict the next character without a neural network."""
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import pairwise

Counts = dict[tuple[str, str], int]


def count_bigrams(lines: Iterable[str]) -> Counts:
    """Count adjacent characters within each line, never across lines."""
    counts: Counter[tuple[str, str]] = Counter()
    for line in lines:
        counts.update(pairwise(line))
    return dict(counts)


def next_distribution(counts: Mapping[tuple[str, str], int], prefix: str) -> dict[str, float]:
    """Normalize outgoing counts for prefix[-1]. Empty or unseen: return {}."""
    if not prefix:
        return {}

    last_token = prefix[-1]
    outgoing = {successor: count for (token, successor), count in counts.items()
                if token == last_token}
    total = sum(outgoing.values())
    if total == 0:
        return {}
    return {successor: count / total for successor, count in outgoing.items()}
