> **Is your test set really held out? Is your agent really better than the last version?**
> heldout-kit finds test rows that also appear in your training or prompt data, splits datasets by group so related rows stay together, and scores predictions with bootstrap intervals and a paired comparison of two systems. Zero dependencies.

<div align="center">

# heldout-kit

**Keep an evaluation set clean, and report the result with its uncertainty.**

[![CI](https://github.com/purkat0301-sys/heldout-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/purkat0301-sys/heldout-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

<img src="docs/score.svg" alt="heldout-kit score printing a per-class table, intervals and a paired comparison of two systems" width="900">

<sub>Real output on the made-up files in <a href="examples">examples/</a>, made with <a href="https://github.com/purkat0301-sys/readme-shots">readme-shots</a>.</sub>

</div>

---

## Why

Evaluation numbers for classifiers, prompts and agents are only worth reading if the test rows were not in the training or few-shot data, and if a difference between two versions is bigger than the noise of a small test set. Both are easy to get wrong with a spreadsheet of 80 rows and a file of 5,000 examples.

## Quick start

```bash
pip install git+https://github.com/purkat0301-sys/heldout-kit

heldout-kit leaks train.jsonl test.jsonl --field text            # exit 1 if any test row has a match
heldout-kit leaks train.jsonl test.jsonl --clean-out clean.jsonl # keep only rows without a match
heldout-kit split tickets.jsonl --group-by thread --test 0.2 --dev 0.1 --seed v1 -o data/
heldout-kit score gold.jsonl pred.jsonl --id id --compare pred_new.jsonl
```

Input is JSONL, a JSON list, CSV or TSV (by file extension). Fields are dotted paths such as `input.question`; repeat `--field` to join several.

## What it does

- **leaks**: a test row is flagged if its normalised tokens (Unicode NFKC, case-folded, letters and digits) are identical to a training row, or if the Jaccard similarity of their 3-token shingles is at least 0.8 (`--k`, `--threshold`). The search is exact, not sampled. Exit code 1 when something matches.
- **Chinese, Japanese, Thai**: these are written without spaces, so word tokens do not work. `--unit auto` (the default) switches to **character 4-grams** when at least 30% of the letters are in such scripts; `--unit char` or `--unit word` forces a mode. In character mode, spaces and punctuation are ignored.
- **split**: a row goes to train, dev or test by hashing its group key with the seed, so rows of one group (a thread, a document, a customer) never straddle the split, and rows added later never move earlier ones.
- **score**: per-class precision, recall, F1 and support, macro and weighted averages and accuracy, as scikit-learn defines them (a class that is never predicted scores 0). Percentile bootstrap intervals for accuracy and macro-F1 (2,000 resamples, seeded). `--compare` resamples the same rows for two systems and reports the difference with its interval and the share of resamples where the second is better.

<div align="center"><img src="docs/leaks.svg" alt="heldout-kit leaks listing one identical and one near-duplicate test question" width="900"></div>

## What was measured

[docs/EVAL.md](docs/EVAL.md) has the numbers, produced against scikit-learn and SciPy.

- Per-class table, macro, weighted and accuracy: **0 of 3,000** random label sets differ from scikit-learn (64,300 numbers).
- Near-duplicate pairs: **0 of 300** random corpora differ from a sparse-matrix Jaccard built with scikit-learn's vectorizer, in word mode and again in character mode (generated CJK and kana text).
- Bootstrap intervals agree with `scipy.stats.bootstrap` to within 0.015 on accuracy and 0.006 on macro-F1 over 30 datasets (both are random, so not identical).
- The split has no outside oracle; only invariants were checked (no group in two parts, stable when rows are added, right proportion).
- The harness is not blind: deliberate bugs were flagged (27 of 300 corpora in word mode and 24 of 300 in character mode, 2,773 and 1,923 of 3,000 datasets). 57 unit tests, on Python 3.10 to 3.13.

## Limits

- Token or character overlap only. A paraphrase or a translation of a training row is **not** found at the default threshold; in the example the question about Sweden is a rewording of one about Norway and is not flagged. It is a floor for contamination, not proof that a test set is clean, and it says nothing about what a language model saw in pre-training.
- The 30% switch and the default of 4 characters are reasoned defaults, not tuned on labelled data; check with `--unit` and `--k` on your own data. Korean uses spaces and stays in word mode.
- It is exact but not fast on very repetitive text (a shingle in most training rows makes each test row compare with most of them).
- The bootstrap treats rows as independent. If rows come in groups, split by group first and be careful reading intervals from correlated rows.
- Binary and multi-class labels. No multi-label, no regression metrics, no ranking metrics.

## Compared with other options

- scikit-learn computes the same metrics and is what this was checked against; it does not do the leak search or the paired comparison. Not run as an alternative.
- A GitHub search on 2026-11-29 for benchmark contamination and train/test leakage found a handful of small projects (n-gram scanners, a tabular leakage checker); I did not run them and make no claim about them.

## Develop

```bash
python -m pip install -r requirements-dev.txt -e .
python -m pytest
```

`eval/` needs scikit-learn and SciPy (not dependencies of the tool) and is not run in CI. Dependencies are pinned in `requirements-dev.txt`, and the workflow actions are pinned to commit SHAs. Plan: [ROADMAP.md](ROADMAP.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE). The example data was written for this repository.
