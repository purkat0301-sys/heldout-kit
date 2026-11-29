"""Deterministic split by hash of a group key, so adding rows never moves old ones."""

from __future__ import annotations

import hashlib


def fraction(key: str, seed: str) -> float:
    """A number in [0, 1) that depends only on the seed and the key."""
    h = hashlib.sha256(f"{seed}\x1f{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign(key: str, seed: str, test: float, dev: float) -> str:
    if not (0 <= test < 1 and 0 <= dev < 1 and test + dev < 1):
        raise ValueError("test and dev fractions must be in [0, 1) and add up to less than 1")
    f = fraction(key, seed)
    if f < test:
        return "test"
    if f < test + dev:
        return "dev"
    return "train"
