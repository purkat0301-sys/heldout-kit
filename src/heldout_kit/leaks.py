"""Find test items that also occur in the training data, exactly or nearly."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .textnorm import jaccard, shingles, units


@dataclass(frozen=True)
class Leak:
    test_index: int
    train_index: int
    similarity: float
    kind: str  # "exact" or "near"


def find_leaks(train_texts: list[str], test_texts: list[str], k: int = 3, threshold: float = 0.8,
               unit: str = "word") -> list[Leak]:
    """Every (test, train) pair whose normalised text is identical, or whose k-unit shingle sets have
    Jaccard similarity >= threshold. unit="word" compares word tokens; unit="char" compares characters
    with spaces and punctuation removed, for languages written without spaces. Texts with fewer than k
    units are compared on identical normalised units only. Exact: no sampling and no hashing trade-offs,
    at the price of speed on huge, repetitive sets.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if k < 1:
        raise ValueError("k must be at least 1")
    train_tok = [units(t, unit) for t in train_texts]
    train_sh = [shingles(t, k) for t in train_tok]
    by_text: dict[tuple[str, ...], list[int]] = defaultdict(list)
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, (tk, sh) in enumerate(zip(train_tok, train_sh)):
        by_text[tuple(tk)].append(i)
        for s in sh:
            index[s].append(i)
    out: list[Leak] = []
    for j, text in enumerate(test_texts):
        tk = units(text, unit)
        sh = shingles(tk, k)
        seen: set[int] = set()
        for i in by_text.get(tuple(tk), []):
            out.append(Leak(j, i, 1.0, "exact"))
            seen.add(i)
        if sh:
            counts: dict[int, int] = defaultdict(int)
            for s in sh:
                for i in index.get(s, ()):
                    counts[i] += 1
            for i, inter in counts.items():
                if i in seen:
                    continue
                sim = inter / (len(sh) + len(train_sh[i]) - inter)
                if sim >= threshold:
                    out.append(Leak(j, i, sim, "near"))
    out.sort(key=lambda x: (x.test_index, -x.similarity, x.train_index))
    return out


def naive_leaks(train_texts: list[str], test_texts: list[str], k: int, threshold: float,
                unit: str = "word") -> set[tuple[int, int]]:
    """Reference all-pairs version, used by tests."""
    ts = [shingles(units(t, unit), k) for t in train_texts]
    es = [shingles(units(t, unit), k) for t in test_texts]
    tt = [tuple(units(t, unit)) for t in train_texts]
    et = [tuple(units(t, unit)) for t in test_texts]
    res = set()
    for j in range(len(test_texts)):
        for i in range(len(train_texts)):
            if et[j] == tt[i] or (es[j] and ts[i] and jaccard(es[j], ts[i]) >= threshold):
                res.add((j, i))
    return res
