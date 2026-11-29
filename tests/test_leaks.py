import random

import pytest

from heldout_kit.leaks import find_leaks, naive_leaks
from heldout_kit.textnorm import jaccard, shingles, tokens


def test_tokens_normalise_case_punctuation_and_width():
    assert tokens("Hello, WORLD! ＡＢＣ 42") == ["hello", "world", "abc", "42"]
    assert tokens("") == []


def test_shingles_and_short_texts():
    assert shingles(["a", "b", "c", "d"], 3) == {("a", "b", "c"), ("b", "c", "d")}
    assert shingles(["a", "b"], 3) == frozenset()


def test_jaccard():
    assert jaccard(frozenset({1, 2, 3}), frozenset({2, 3, 4})) == 0.5
    assert jaccard(frozenset(), frozenset()) == 1.0


def test_exact_after_normalisation():
    got = find_leaks(["What is the capital of France?"], ["what is the CAPITAL of france"], k=3)
    assert [(x.test_index, x.train_index, x.kind, x.similarity) for x in got] == [(0, 0, "exact", 1.0)]


def test_near_duplicate_found_and_threshold_respected():
    train = ["please summarise the following article about solar panels in germany"]
    test = ["please summarise the following article about solar panels in france"]
    assert find_leaks(train, test, k=3, threshold=0.6)[0].kind == "near"
    assert find_leaks(train, test, k=3, threshold=0.9) == []


def test_threshold_is_inclusive():
    # shingles {abc,bcd} vs {bcd,cde}: inter 1, union 3 -> 1/3
    got = find_leaks(["a b c d"], ["b c d e"], k=3, threshold=1 / 3)
    assert len(got) == 1 and got[0].similarity == pytest.approx(1 / 3)


def test_short_texts_match_only_when_identical():
    assert find_leaks(["yes"], ["Yes."], k=3)[0].kind == "exact"
    assert find_leaks(["yes please"], ["yes thanks"], k=3, threshold=0.1) == []


def test_empty_text_equals_empty_text_only():
    assert [x.kind for x in find_leaks([""], [""], k=3)] == ["exact"]
    assert find_leaks(["a b c d"], [""], k=3) == []


def test_nothing_in_common():
    assert find_leaks(["alpha beta gamma delta"], ["one two three four"], k=2, threshold=0.1) == []


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_bad_threshold(bad):
    with pytest.raises(ValueError):
        find_leaks(["a"], ["a"], threshold=bad)


def test_bad_k():
    with pytest.raises(ValueError):
        find_leaks(["a"], ["a"], k=0)


def test_matches_all_pairs_reference_on_random_corpora():
    rnd = random.Random(5)
    vocab = "a b c d e f g h".split()
    for _ in range(60):
        train = [" ".join(rnd.choice(vocab) for _ in range(rnd.randint(0, 9))) for _ in range(rnd.randint(1, 12))]
        test = [" ".join(rnd.choice(vocab) for _ in range(rnd.randint(0, 9))) for _ in range(rnd.randint(1, 12))]
        k, thr = rnd.choice([1, 2, 3]), rnd.choice([0.3, 0.5, 0.8, 1.0])
        assert {(x.test_index, x.train_index) for x in find_leaks(train, test, k, thr)} == naive_leaks(train, test, k, thr)


def test_results_sorted_and_best_match_first():
    train = ["a b c d e f", "a b c d e x", "q"]
    got = find_leaks(train, ["a b c d e f"], k=2, threshold=0.5)
    assert [x.train_index for x in got] == [0, 1] and got[0].similarity >= got[1].similarity
