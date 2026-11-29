"""Normalisation and shingling used to compare texts."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    """NFKC, casefold, then runs of letters, digits and underscores."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def shingles(toks: list[str], k: int) -> frozenset[tuple[str, ...]]:
    """All k-token windows. A text shorter than k tokens has no shingles."""
    return frozenset(tuple(toks[i:i + k]) for i in range(len(toks) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)
