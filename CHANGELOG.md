# Changelog

Dates are Asia/Shanghai.

## [0.2.0] - 2026-11-30
- `leaks --unit auto|word|char`: character n-gram mode for languages written without spaces (Chinese, Japanese, Thai and similar). Spaces and punctuation are ignored in this mode, and `--k` counts characters (default 4). `auto` (the new default) picks character mode when at least 30% of the letters are in such scripts and says so on stderr; English and other spaced text gives exactly the same output as before.
- `eval/run_eval.py leaks-char`: character mode checked against scikit-learn's character vectorizer, 0 of 300 random corpora differ (docs/EVAL.md, section 2b). 11 new tests (57 in total).

## [0.1.0] - 2026-11-29
- `leaks`: exact and near-duplicate test rows against the training data (token shingles, Jaccard).
- `split`: group-aware, seed-stable train/dev/test split.
- `score`: per-class metrics, bootstrap intervals, paired comparison of two systems.
- Checked against scikit-learn and SciPy in docs/EVAL.md.
