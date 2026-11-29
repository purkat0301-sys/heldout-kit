"""Classification metrics and a seeded percentile bootstrap. Matches scikit-learn's definitions with zero_division=0."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class ClassRow:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class Report:
    labels: list[str]
    rows: list[ClassRow]
    accuracy: float
    macro: tuple[float, float, float]
    weighted: tuple[float, float, float]
    n: int


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _counts(gold: list[int], pred: list[int], k: int):
    tp = [0] * k
    pc = [0] * k
    gc = [0] * k
    for g, p in zip(gold, pred):
        gc[g] += 1
        pc[p] += 1
        if g == p:
            tp[g] += 1
    return tp, pc, gc


def _prf(tp: list[int], pc: list[int], gc: list[int]):
    rows = []
    for t, p, g in zip(tp, pc, gc):
        pr, rc = _div(t, p), _div(t, g)
        rows.append((pr, rc, _div(2 * pr * rc, pr + rc), g))
    return rows


def _summary(rows, n: int, tp: list[int]):
    k = len(rows)
    macro = tuple(sum(r[i] for r in rows) / k for i in range(3))
    weighted = tuple(_div(sum(r[i] * r[3] for r in rows), n) for i in range(3))
    return macro, weighted, _div(sum(tp), n)


def encode(gold: list[str], pred: list[str]):
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold labels but {len(pred)} predictions")
    if not gold:
        raise ValueError("no rows to score")
    labels = sorted(set(gold) | set(pred))
    ix = {l: i for i, l in enumerate(labels)}
    return labels, [ix[g] for g in gold], [ix[p] for p in pred]


def report(gold: list[str], pred: list[str]) -> Report:
    labels, g, p = encode(gold, pred)
    tp, pc, gc = _counts(g, p, len(labels))
    rows = _prf(tp, pc, gc)
    macro, weighted, acc = _summary(rows, len(g), tp)
    return Report(labels, [ClassRow(l, *r[:3], r[3]) for l, r in zip(labels, rows)], acc, macro, weighted, len(g))


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _stat(g: list[int], p: list[int], k: int) -> tuple[float, float]:
    tp, pc, gc = _counts(g, p, k)
    macro, _, acc = _summary(_prf(tp, pc, gc), len(g), tp)
    return acc, macro[2]


def bootstrap(gold: list[str], pred: list[str], resamples: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile intervals for accuracy and macro-F1 over rows resampled with replacement."""
    labels, g, p = encode(gold, pred)
    k, n = len(labels), len(g)
    rnd = random.Random(seed)
    accs, f1s = [], []
    for _ in range(resamples):
        idx = rnd.choices(range(n), k=n)
        a, f = _stat([g[i] for i in idx], [p[i] for i in idx], k)
        accs.append(a)
        f1s.append(f)
    accs.sort()
    f1s.sort()
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return (_percentile(accs, lo), _percentile(accs, hi)), (_percentile(f1s, lo), _percentile(f1s, hi))


def paired_bootstrap(gold: list[str], pred_a: list[str], pred_b: list[str], resamples: int = 2000, seed: int = 0, level: float = 0.95):
    """B minus A on the same resampled rows: (accuracy diff, macro-F1 diff), each as (mean, low, high, share of resamples where B > A)."""
    labels = sorted(set(gold) | set(pred_a) | set(pred_b))
    ix = {l: i for i, l in enumerate(labels)}
    if not (len(gold) == len(pred_a) == len(pred_b)) or not gold:
        raise ValueError("gold and both prediction lists must have the same non-zero length")
    g = [ix[x] for x in gold]
    a = [ix[x] for x in pred_a]
    b = [ix[x] for x in pred_b]
    k, n = len(labels), len(g)
    rnd = random.Random(seed)
    da, df = [], []
    for _ in range(resamples):
        idx = rnd.choices(range(n), k=n)
        gg = [g[i] for i in idx]
        xa, fa = _stat(gg, [a[i] for i in idx], k)
        xb, fb = _stat(gg, [b[i] for i in idx], k)
        da.append(xb - xa)
        df.append(fb - fa)
    out = []
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    for vals in (da, df):
        vals.sort()
        out.append((sum(vals) / len(vals), _percentile(vals, lo), _percentile(vals, hi), sum(1 for v in vals if v > 0) / len(vals)))
    return out[0], out[1]
