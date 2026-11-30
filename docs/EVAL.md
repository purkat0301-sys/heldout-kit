# What was measured

Run on 2026-11-29 with `eval/run_eval.py`, using scikit-learn 1.9.1 and SciPy 1.18.1 as the outside engines (they are not dependencies of the tool). Random data is generated; only counts are printed.

## 1. Precision, recall, F1, support, accuracy vs scikit-learn

Random multi-class label sets (1 to 8 classes, some classes appearing only in the predictions, 1 to 300 rows, accuracy from about 50% to 100%). For each, the per-class table, the macro and weighted averages and the accuracy are compared with `precision_recall_fscore_support(..., zero_division=0)` and `accuracy_score`, tolerance 1e-12.

```
datasets: 3000 (seed 1); table cells compared: 64300; datasets with any difference: 0
```

## 2. Near-duplicate pairs vs a sparse-matrix Jaccard

For each random corpus (1 to 40 training texts, 1 to 30 test texts, half of the test texts being a copy of a training text with 0 to 3 edits: a word dropped, swapped, added, upper-cased or followed by punctuation), shingle size k from 1 to 5 and a threshold from 0.5 to 1.0, the set of (test, train) pairs is compared with one built from `CountVectorizer(ngram_range=(k, k), binary=True)`, a sparse product for the intersections and Jaccard from the row sums. Identical token sequences (needed for texts shorter than k tokens) come from the same vectorizer's analyzer.

```
corpora: 300 (seed 1); reference pairs: 1368; test rows with a match found: 1365 (planted copies: 2240); corpora with a different pair set: 0; differing pairs: 0
```

"Planted copies" are all mutated copies, and most of them fall below the threshold by construction, so the second number is not a recall figure; the pair-set comparison is the check.

Both implementations lower-case and split on `\w+`. They differ in two respects that the generated text avoids: this tool also applies Unicode NFKC and `casefold()` (so full-width letters and `ß` normalise), scikit-learn does not. Texts are the same in both, so these cases are not compared.

## 2b. Character mode vs a character-level sparse-matrix Jaccard

Added 2026-11-30. Same design as section 2 in `--unit char` mode: random corpora of generated text from 120 CJK characters and 30 kana (1 to 40 training texts, 1 to 30 test texts, half of the test texts being a copy of a training text with 0 to 3 edits: a character dropped, swapped or added, punctuation or a space inserted, a Latin letter or digit inserted), character shingle size k from 1 to 6, threshold from 0.5 to 1.0. The reference is `CountVectorizer(analyzer="char", ngram_range=(k, k), binary=True)` with a preprocessor that lower-cases and drops everything that is not a letter, digit or underscore, so both sides compare the same characters.

```
corpora: 300 (seed 1); reference pairs: 1259; test rows with a match found: 1259 (planted copies: 2235); corpora with a different pair set: 0; differing pairs: 0
```

As in section 2, this checks the shingling, the inverted index and the Jaccard arithmetic against an independent implementation; it is not a recall figure. Making the threshold exclusive (`>` instead of `>=`) changes the pair set in 24 of the 300 corpora (26 pairs), so the comparison would catch that bug. The rule that picks character mode automatically (30% of letters in scripts written without spaces) has no outside oracle and was not measured.

## 3. Bootstrap intervals vs scipy.stats.bootstrap

30 random label sets (2 to 5 classes, 60 to 300 rows), 4000 resamples for each side, percentile method, 95%. The interval endpoints of accuracy and macro-F1 are compared with SciPy's (which uses `f1_score`). Resampling is random on both sides, so the numbers cannot match exactly; the tolerance is 0.03.

```
datasets: 30 (seed 1); 4000 resamples each; largest interval-endpoint difference: accuracy 0.0152, macro-F1 0.0058
```

The accuracy difference is larger because accuracy moves in steps of 1/n (1/60 = 0.017 at the smallest size), so one step of difference at an endpoint is the sampling noise of the two runs.

## 4. Split invariants (no outside oracle)

No library gives the same split, so only properties are checked, on 300 random datasets with 50 to 800 groups: no group ends up in two parts; assignments do not change when rows and new groups are appended; the share of test groups is within four standard deviations of the requested fraction.

```
splits: 300 (seed 1); groups in more than one part: 0; groups that moved when rows were added: 0; test share beyond 4 sigma: 0
```

## Does the harness detect a wrong rule?

Three deliberate bugs, each reverted afterwards:

```
leaks: the inclusive threshold (>=) made exclusive (>):   27 of 300 corpora differ (33 pairs)
metrics: precision and recall swapped:                    2773 of 3000 datasets differ
metrics: 0/0 counted as 1 instead of 0:                   1923 of 3000 datasets differ
```

## What this does not show

- Near-duplicates here means token overlap. A paraphrase ("Do you ship to Norway" vs "Do you deliver to Sweden") is not found at the default threshold, and neither are translations. This is a floor for contamination, not a detector for a model that has seen a benchmark.
- The leak check is exact but not fast on very repetitive data: a shingle that occurs in most training rows makes every test row compare with most of them.
- Nothing here measures how often real leaks occur in real datasets.
- The tool and the oracle in part 2 both tokenise on `\w+` after lower-casing; a flaw in that choice would not show up.
