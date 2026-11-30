"""Check heldout-kit against scikit-learn and SciPy (not dependencies of the tool; install them to run this).

  python eval/run_eval.py metrics   --seed 1 --n 3000   per-class precision/recall/F1/support, macro, weighted, accuracy vs sklearn
  python eval/run_eval.py leaks     --seed 1 --n 300    near-duplicate pairs vs a sparse-matrix Jaccard built with sklearn's CountVectorizer
  python eval/run_eval.py leaks-char --seed 1 --n 300   the same in character mode (Chinese / Japanese text) vs CountVectorizer(analyzer="char")
  python eval/run_eval.py bootstrap --seed 1 --n 30     95% intervals vs scipy.stats.bootstrap (statistical tolerance)
  python eval/run_eval.py split     --seed 1 --n 300    invariants only (no outside oracle exists for this one)

Only counts are printed.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from heldout_kit.leaks import find_leaks  # noqa: E402
from heldout_kit.score import bootstrap, report  # noqa: E402
from heldout_kit.split import assign  # noqa: E402

WORDS = ("the model agent tool call returns json error retry timeout user asks about invoice payment account refund order shipping "
         "weather summary translate code python bug fix test paris berlin tokyo café über naïve résumé 2024 42 3.14 gpt claude").split()


def metrics(seed: int, n: int) -> int:
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    rnd = random.Random(seed)
    bad = cells = 0
    for _ in range(n):
        k = rnd.randint(1, 8)
        labels = [f"c{i}" for i in range(k + rnd.randint(0, 2))]
        size = rnd.randint(1, 300)
        gold = [rnd.choice(labels[:k]) for _ in range(size)]
        noise = rnd.random()
        pred = [g if rnd.random() > noise else rnd.choice(labels) for g in gold]
        r = report(gold, pred)
        ls = sorted(set(gold) | set(pred))
        p, rc, f, s = precision_recall_fscore_support(gold, pred, labels=ls, zero_division=0)
        mine = np.array([[c.precision, c.recall, c.f1, c.support] for c in r.rows])
        theirs = np.stack([p, rc, f, s], axis=1)
        cells += mine.size
        if not np.allclose(mine, theirs, atol=1e-12, rtol=0):
            bad += 1
            continue
        mp, mr, mf, _ = precision_recall_fscore_support(gold, pred, labels=ls, average="macro", zero_division=0)
        wp, wr, wf, _ = precision_recall_fscore_support(gold, pred, labels=ls, average="weighted", zero_division=0)
        ok = np.allclose(r.macro, (mp, mr, mf), atol=1e-12) and np.allclose(r.weighted, (wp, wr, wf), atol=1e-12) and abs(r.accuracy - accuracy_score(gold, pred)) < 1e-12
        bad += 0 if ok else 1
    print(f"datasets: {n} (seed {seed}); table cells compared: {cells}; datasets with any difference: {bad}")
    return 1 if bad else 0


def _mutate(rnd: random.Random, text: str) -> str:
    w = text.split()
    for _ in range(rnd.randint(0, 3)):
        op = rnd.choice(["drop", "swap", "add", "case", "punct"])
        if op == "drop" and len(w) > 6:
            w.pop(rnd.randrange(len(w)))
        elif op == "swap":
            w[rnd.randrange(len(w))] = rnd.choice(WORDS)
        elif op == "add":
            w.insert(rnd.randrange(len(w) + 1), rnd.choice(WORDS))
        elif op == "case":
            i = rnd.randrange(len(w))
            w[i] = w[i].upper()
        else:
            w[rnd.randrange(len(w))] += rnd.choice([",", ".", "!", ")"])
    return " ".join(w)


def leaks(seed: int, n: int) -> int:
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    rnd = random.Random(seed)
    pairs_total = pairs_diff = corpora_diff = planted = planted_found = 0
    for _ in range(n):
        k = rnd.choice([1, 2, 3, 3, 4, 5])
        thr = rnd.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        train = [" ".join(rnd.choice(WORDS) for _ in range(rnd.randint(1, 30))) for _ in range(rnd.randint(1, 40))]
        test = []
        for _ in range(rnd.randint(1, 30)):
            if rnd.random() < 0.5:
                test.append(_mutate(rnd, rnd.choice(train)))
                planted += 1
            else:
                test.append(" ".join(rnd.choice(WORDS) for _ in range(rnd.randint(1, 30))))
        mine = {(x.test_index, x.train_index) for x in find_leaks(train, test, k, thr)}
        cv = CountVectorizer(token_pattern=r"(?u)\w+", ngram_range=(k, k), binary=True, lowercase=True)
        cv.fit(train + test)
        a, b = cv.transform(test), cv.transform(train)
        inter = (a @ b.T).toarray()
        sa = np.asarray(a.sum(axis=1)).ravel()
        sb = np.asarray(b.sum(axis=1)).ravel()
        union = sa[:, None] + sb[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        ok = (sa[:, None] > 0) & (sb[None, :] > 0)
        theirs = {(int(i), int(j)) for i, j in zip(*np.nonzero((jac >= thr) & ok))}
        an = CountVectorizer(token_pattern=r"(?u)\w+", lowercase=True).build_analyzer()
        tt, bt = [tuple(an(t)) for t in test], [tuple(an(t)) for t in train]
        theirs |= {(j, i) for j, x in enumerate(tt) for i, y in enumerate(bt) if x == y}
        pairs_total += len(theirs)
        planted_found += len({j for j, _ in mine})
        if mine != theirs:
            corpora_diff += 1
            pairs_diff += len(mine ^ theirs)
    print(f"corpora: {n} (seed {seed}); reference pairs: {pairs_total}; test rows with a match found: {planted_found} (planted copies: {planted}); "
          f"corpora with a different pair set: {corpora_diff}; differing pairs: {pairs_diff}")
    return 1 if corpora_diff else 0


# CJK characters plus kana; generated text, not taken from any corpus
CJK = [chr(c) for c in range(0x4e00, 0x4e00 + 120)] + [chr(c) for c in range(0x3042, 0x3042 + 30)]
CJK_PUNCT = ["\u3002", "\uff0c", "\u3001", "\uff1f", " ", "!", ","]


def _mutate_chars(rnd: random.Random, text: str) -> str:
    c = list(text)
    for _ in range(rnd.randint(0, 3)):
        op = rnd.choice(["drop", "swap", "add", "punct", "latin"])
        if op == "drop" and len(c) > 6:
            c.pop(rnd.randrange(len(c)))
        elif op == "swap":
            c[rnd.randrange(len(c))] = rnd.choice(CJK)
        elif op == "add":
            c.insert(rnd.randrange(len(c) + 1), rnd.choice(CJK))
        elif op == "punct":
            c.insert(rnd.randrange(len(c) + 1), rnd.choice(CJK_PUNCT))
        else:
            c.insert(rnd.randrange(len(c) + 1), rnd.choice(["A", "b", "7"]))
    return "".join(c)


def leaks_char(seed: int, n: int) -> int:
    import re

    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    # sklearn's char analyzer keeps spaces and punctuation; strip them in its preprocessor so both sides compare letters and digits
    strip = lambda t: re.sub(r"\W+", "", t.lower())
    rnd = random.Random(seed)
    pairs_total = pairs_diff = corpora_diff = planted = planted_found = 0
    for _ in range(n):
        k = rnd.choice([1, 2, 3, 4, 4, 5, 6])
        thr = rnd.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        make = lambda: "".join(rnd.choice(CJK + CJK_PUNCT[:2]) for _ in range(rnd.randint(1, 40)))
        train = [make() for _ in range(rnd.randint(1, 40))]
        test = []
        for _ in range(rnd.randint(1, 30)):
            if rnd.random() < 0.5:
                test.append(_mutate_chars(rnd, rnd.choice(train)))
                planted += 1
            else:
                test.append(make())
        mine = {(x.test_index, x.train_index) for x in find_leaks(train, test, k, thr, "char")}
        cv = CountVectorizer(analyzer="char", preprocessor=strip, ngram_range=(k, k), binary=True)
        cv.fit(train + test)
        a, b = cv.transform(test), cv.transform(train)
        inter = (a @ b.T).toarray()
        sa = np.asarray(a.sum(axis=1)).ravel()
        sb = np.asarray(b.sum(axis=1)).ravel()
        union = sa[:, None] + sb[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        ok = (sa[:, None] > 0) & (sb[None, :] > 0)
        theirs = {(int(i), int(j)) for i, j in zip(*np.nonzero((jac >= thr) & ok))}
        tt, bt = [strip(t) for t in test], [strip(t) for t in train]
        theirs |= {(j, i) for j, x in enumerate(tt) for i, y in enumerate(bt) if x == y}
        pairs_total += len(theirs)
        planted_found += len({j for j, _ in mine})
        if mine != theirs:
            corpora_diff += 1
            pairs_diff += len(mine ^ theirs)
    print(f"corpora: {n} (seed {seed}); reference pairs: {pairs_total}; test rows with a match found: {planted_found} (planted copies: {planted}); "
          f"corpora with a different pair set: {corpora_diff}; differing pairs: {pairs_diff}")
    return 1 if corpora_diff else 0


def boot(seed: int, n: int) -> int:
    import numpy as np
    from scipy.stats import bootstrap as sp_boot
    from sklearn.metrics import accuracy_score, f1_score

    rnd = random.Random(seed)
    worst_acc = worst_f1 = 0.0
    for _ in range(n):
        k = rnd.randint(2, 5)
        labels = [f"c{i}" for i in range(k)]
        size = rnd.randint(60, 300)
        gold = [rnd.choice(labels) for _ in range(size)]
        noise = rnd.uniform(0.05, 0.5)
        pred = [g if rnd.random() > noise else rnd.choice(labels) for g in gold]
        (alo, ahi), (flo, fhi) = bootstrap(gold, pred, resamples=4000, seed=rnd.randint(0, 10**6))
        g, p = np.array(gold), np.array(pred)
        idx = np.arange(size)
        ra = sp_boot((idx,), lambda i: accuracy_score(g[i], p[i]), vectorized=False, n_resamples=4000, method="percentile", random_state=rnd.randint(0, 10**6), confidence_level=0.95)
        rf = sp_boot((idx,), lambda i: f1_score(g[i], p[i], average="macro", labels=labels, zero_division=0), vectorized=False, n_resamples=4000, method="percentile", random_state=rnd.randint(0, 10**6), confidence_level=0.95)
        worst_acc = max(worst_acc, abs(alo - ra.confidence_interval.low), abs(ahi - ra.confidence_interval.high))
        worst_f1 = max(worst_f1, abs(flo - rf.confidence_interval.low), abs(fhi - rf.confidence_interval.high))
    print(f"datasets: {n} (seed {seed}); 4000 resamples each; largest interval-endpoint difference: accuracy {worst_acc:.4f}, macro-F1 {worst_f1:.4f}")
    return 1 if max(worst_acc, worst_f1) > 0.03 else 0


def split(seed: int, n: int) -> int:
    rnd = random.Random(seed)
    straddle = unstable = off = 0
    for t in range(n):
        groups = [f"g{rnd.randint(0, 10**9)}" for _ in range(rnd.randint(50, 800))]
        rows = [rnd.choice(groups) for _ in range(rnd.randint(100, 3000))]
        test, dev = rnd.choice([(0.1, 0.0), (0.2, 0.1), (0.3, 0.2)])
        s = str(seed * 1000 + t)
        where: dict[str, set] = {}
        for g in rows:
            where.setdefault(g, set()).add(assign(g, s, test, dev))
        straddle += sum(1 for v in where.values() if len(v) > 1)
        again = {g: assign(g, s, test, dev) for g in rows}
        more = {g: assign(g, s, test, dev) for g in rows + [f"new{i}" for i in range(50)]}
        unstable += sum(1 for g in again if again[g] != more[g])
        ug = list(where)
        share = sum(1 for g in ug if assign(g, s, test, dev) == "test") / len(ug)
        sigma = (test * (1 - test) / len(ug)) ** 0.5
        off += abs(share - test) > 4 * sigma
    print(f"splits: {n} (seed {seed}); groups in more than one part: {straddle}; groups that moved when rows were added: {unstable}; test share beyond 4 sigma: {off}")
    return 1 if straddle or unstable or off else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["metrics", "leaks", "leaks-char", "bootstrap", "split"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    return {"metrics": metrics, "leaks": leaks, "leaks-char": leaks_char, "bootstrap": boot, "split": split}[a.what](a.seed, a.n)


if __name__ == "__main__":
    sys.exit(main())
