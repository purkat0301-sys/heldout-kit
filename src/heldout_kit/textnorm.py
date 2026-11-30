"""Normalisation and shingling used to compare texts."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    """NFKC, casefold, then runs of letters, digits and underscores."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


# scripts usually written without spaces between words
_NO_SPACE = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
DEFAULT_K = {"word": 3, "char": 4}


def chars(text: str) -> list[str]:
    """NFKC, casefold, keep letters, digits and underscores; spaces and punctuation are dropped."""
    return list("".join(tokens(text)))


def units(text: str, unit: str) -> list[str]:
    """Comparison units of a text: word tokens or characters."""
    if unit == "word":
        return tokens(text)
    if unit == "char":
        return chars(text)
    raise ValueError(f"unknown unit {unit!r}")


def no_space_share(texts) -> float:
    """Share of letters and digits that belong to scripts written without spaces (Chinese, Japanese, Thai, ...)."""
    total = hits = 0
    for t in texts:
        c = "".join(tokens(t))
        total += len(c)
        hits += len(_NO_SPACE.findall(c))
    return hits / total if total else 0.0


def choose_unit(texts, cutoff: float = 0.3) -> str:
    """'char' when at least `cutoff` of the letters are in no-space scripts, else 'word'."""
    return "char" if no_space_share(texts) >= cutoff else "word"


def shingles(toks: list[str], k: int) -> frozenset[tuple[str, ...]]:
    """All k-unit windows (tokens or characters). A text shorter than k units has no shingles."""
    return frozenset(tuple(toks[i:i + k]) for i in range(len(toks) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)
