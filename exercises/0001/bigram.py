"""Exercise 0001: predict the next character without a neural network."""
from collections.abc import Iterable, Mapping

Counts = dict[tuple[str, str], int]


def count_bigrams(lines: Iterable[str]) -> Counts:
    """Count adjacent characters within each line, never across lines."""
    raise NotImplementedError("Exercise: count adjacent pairs")


def next_distribution(counts: Mapping[tuple[str, str], int], prefix: str) -> dict[str, float]:
    """Normalize outgoing counts for prefix[-1]. Empty or unseen: return {}."""
    raise NotImplementedError("Exercise: normalize next character counts")
