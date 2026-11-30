"""Command line: ``heldout-kit leaks``, ``split`` and ``score``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .leaks import find_leaks
from .textnorm import DEFAULT_K, choose_unit, no_space_share
from .records import InputError, get, read_records, text_of, write_jsonl
from .score import bootstrap, paired_bootstrap, report
from .split import assign


def _unit(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a number") from None
    if not 0 <= v < 1:
        raise argparse.ArgumentTypeError("must be at least 0 and below 1")
    return v


def _pos(s: str) -> int:
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a whole number") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return v


def _sim(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a number") from None
    if not 0 < v <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return v


def cmd_leaks(a: argparse.Namespace) -> int:
    train, test = read_records(a.train), read_records(a.test)
    fields = a.field or ["text"]
    tt = [text_of(r, fields) for r in train]
    et = [text_of(r, fields) for r in test]
    if not any(et) or not any(tt):
        raise InputError(f"no text found in field(s) {', '.join(fields)}")
    unit = a.unit
    if unit == "auto":
        share = no_space_share(tt + et)
        unit = choose_unit(tt + et)
        if unit == "char":  # word mode is the long-standing behaviour; only announce the switch
            print(f"unit: char (auto: {share:.0%} of letters are in scripts written without spaces; --unit word to override)", file=sys.stderr)
    k = a.k or DEFAULT_K[unit]
    leaks = find_leaks(tt, et, k, a.threshold, unit)
    hit = {x.test_index for x in leaks}
    exact = {x.test_index for x in leaks if x.kind == "exact"}
    if a.format == "json":
        print(json.dumps([{"test": x.test_index, "train": x.train_index, "similarity": round(x.similarity, 4), "kind": x.kind} for x in leaks], indent=1))
    else:
        for x in leaks[: a.limit]:
            print(f"test[{x.test_index}] ~ train[{x.train_index}]  {x.kind}  {x.similarity:.2f}")
        if len(leaks) > a.limit:
            print(f"... {len(leaks) - a.limit} more pairs (use --limit or --format json)")
    print(f"{len(hit)} of {len(test)} test rows match the training data ({len(exact)} with an identical text); {len(leaks)} pairs", file=sys.stderr)
    if a.clean_out:
        write_jsonl(a.clean_out, [r for i, r in enumerate(test) if i not in hit])
        print(f"{len(test) - len(hit)} clean test rows written to {a.clean_out}", file=sys.stderr)
    return 1 if hit else 0


def cmd_split(a: argparse.Namespace) -> int:
    rows = read_records(a.data)
    if not rows:
        raise InputError("no rows")
    parts: dict[str, list] = {"train": [], "dev": [], "test": []}
    groups: dict[str, set] = {"train": set(), "dev": set(), "test": set()}
    for n, r in enumerate(rows, 1):
        vals = [get(r, f) for f in a.group_by]
        if any(v is None or v == "" for v in vals):
            raise InputError(f"row {n}: missing value for group field(s) {', '.join(a.group_by)}")
        key = json.dumps(vals, ensure_ascii=False)
        part = assign(key, a.seed, a.test, a.dev)
        parts[part].append(r)
        groups[part].add(key)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in parts.items():
        if name == "dev" and not a.dev:
            continue
        write_jsonl(out / f"{name}.jsonl", rs)
        print(f"{name}: {len(rs)} rows, {len(groups[name])} groups", file=sys.stderr)
    return 0


def _labels(path: str, field: str, ident: str | None):
    recs = read_records(path)
    vals: list = []
    for n, r in enumerate(recs, 1):
        v = get(r, field)
        if v is None:
            raise InputError(f"{path}: row {n} has no field {field!r}")
        vals.append(str(v))
    ids = None
    if ident:
        ids = []
        for n, r in enumerate(recs, 1):
            i = get(r, ident)
            if i is None:
                raise InputError(f"{path}: row {n} has no field {ident!r}")
            ids.append(str(i))
        if len(set(ids)) != len(ids):
            raise InputError(f"{path}: duplicate values in {ident!r}")
    return vals, ids


def _align(gold, gids, pred, pids, name):
    if gids is None:
        if len(gold) != len(pred):
            raise InputError(f"{name}: {len(pred)} rows but the gold file has {len(gold)}; use --id to join on a key")
        return pred
    pos = dict(zip(pids, pred))
    missing = [i for i in gids if i not in pos]
    if missing:
        raise InputError(f"{name}: {len(missing)} gold id(s) have no prediction (first: {missing[0]})")
    return [pos[i] for i in gids]


def _f(x: float) -> str:
    return f"{x:.3f}"


def cmd_score(a: argparse.Namespace) -> int:
    gold, gids = _labels(a.gold, a.gold_field, a.id)
    pf = a.pred_field or a.gold_field
    p1v, p1i = _labels(a.pred, pf, a.id)
    p1 = _align(gold, gids, p1v, p1i, a.pred)
    r = report(gold, p1)
    acc_ci, f1_ci = bootstrap(gold, p1, a.resamples, a.seed)
    result: dict = {
        "n": r.n, "accuracy": r.accuracy, "accuracy_ci": acc_ci, "macro_f1": r.macro[2], "macro_f1_ci": f1_ci,
        "macro": dict(zip(("precision", "recall", "f1"), r.macro)), "weighted": dict(zip(("precision", "recall", "f1"), r.weighted)),
        "classes": {c.label: {"precision": c.precision, "recall": c.recall, "f1": c.f1, "support": c.support} for c in r.rows},
    }
    if a.compare:
        p2v, p2i = _labels(a.compare, pf, a.id)
        p2 = _align(gold, gids, p2v, p2i, a.compare)
        d_acc, d_f1 = paired_bootstrap(gold, p1, p2, a.resamples, a.seed)
        result["compare"] = {"file": a.compare, "accuracy_diff": d_acc, "macro_f1_diff": d_f1}
    if a.format == "json":
        print(json.dumps(result, indent=1))
        return 0
    w = max(5, max(len(c.label) for c in r.rows))
    print(f"{'class':<{w}}  precision  recall     f1  support")
    for c in r.rows:
        print(f"{c.label:<{w}}  {_f(c.precision):>9}  {_f(c.recall):>6}  {_f(c.f1):>5}  {c.support:>7}")
    print(f"{'macro':<{w}}  {_f(r.macro[0]):>9}  {_f(r.macro[1]):>6}  {_f(r.macro[2]):>5}  {r.n:>7}")
    print(f"{'weighted':<{w}}  {_f(r.weighted[0]):>9}  {_f(r.weighted[1]):>6}  {_f(r.weighted[2]):>5}  {r.n:>7}")
    print(f"\naccuracy {_f(r.accuracy)}  95% interval [{_f(acc_ci[0])}, {_f(acc_ci[1])}]  ({a.resamples} resamples, seed {a.seed}, n={r.n})")
    print(f"macro-F1 {_f(r.macro[2])}  95% interval [{_f(f1_ci[0])}, {_f(f1_ci[1])}]")
    if a.compare:
        for name, d in (("accuracy", d_acc), ("macro-F1", d_f1)):
            print(f"{a.compare} minus {a.pred}: {name} {d[0]:+.3f}  95% interval [{d[1]:+.3f}, {d[2]:+.3f}]  better in {d[3]:.0%} of resamples")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="heldout-kit", description="Keep an evaluation set clean and score it honestly.")
    ap.add_argument("--version", action="version", version=f"heldout-kit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lk = sub.add_parser("leaks", help="test rows that also appear (exactly or nearly) in the training data")
    lk.add_argument("train")
    lk.add_argument("test")
    lk.add_argument("--field", action="append", help="text field (dotted path); repeat to join several (default: text)")
    lk.add_argument("--unit", choices=["auto", "word", "char"], default="auto",
                    help="compare word tokens, or characters for Chinese / Japanese / Thai text (default auto: char when at least 30%% of letters are in such scripts)")
    lk.add_argument("--k", type=_pos, default=None, help="shingle size: tokens in word mode (default 3), characters in char mode (default 4)")
    lk.add_argument("--threshold", type=_sim, default=0.8, help="Jaccard similarity that counts as a near-duplicate (default 0.8)")
    lk.add_argument("--format", choices=["text", "json"], default="text")
    lk.add_argument("--limit", type=_pos, default=50, help="pairs to print in text mode")
    lk.add_argument("--clean-out", help="write the test rows without any match to this JSONL file")
    sp = sub.add_parser("split", help="train/dev/test split that keeps each group together and never moves old rows")
    sp.add_argument("data")
    sp.add_argument("--group-by", action="append", required=True, help="field whose value must not be split across files; repeat for a compound key")
    sp.add_argument("--test", type=_unit, default=0.2)
    sp.add_argument("--dev", type=_unit, default=0.0)
    sp.add_argument("--seed", default="0")
    sp.add_argument("-o", "--out-dir", default=".")
    sc = sub.add_parser("score", help="precision, recall and F1 per class, with bootstrap intervals")
    sc.add_argument("gold")
    sc.add_argument("pred")
    sc.add_argument("--gold-field", default="label")
    sc.add_argument("--pred-field", help="label field in the prediction files (default: same as --gold-field)")
    sc.add_argument("--id", help="field that joins the files (default: same row order)")
    sc.add_argument("--compare", help="a second prediction file: paired bootstrap of its difference from the first")
    sc.add_argument("--resamples", type=_pos, default=2000)
    sc.add_argument("--seed", type=int, default=0)
    sc.add_argument("--format", choices=["text", "json"], default="text")
    a = ap.parse_args(argv)
    try:
        return {"leaks": cmd_leaks, "split": cmd_split, "score": cmd_score}[a.cmd](a)
    except (InputError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
