import pytest

from heldout_kit.score import bootstrap, paired_bootstrap, report


def test_hand_checked_binary_case():
    gold = ["pos", "pos", "pos", "neg", "neg"]
    pred = ["pos", "pos", "neg", "neg", "pos"]
    r = report(gold, pred)
    pos = next(c for c in r.rows if c.label == "pos")
    assert (pos.precision, pos.recall, pos.support) == (pytest.approx(2 / 3), pytest.approx(2 / 3), 3)
    assert r.accuracy == pytest.approx(3 / 5)
    assert r.macro[2] == pytest.approx((2 / 3 + 1 / 2) / 2)  # neg: precision 1/2, recall 1/2


def test_class_never_predicted_has_zero_not_error():
    r = report(["a", "b"], ["a", "a"])
    b = next(c for c in r.rows if c.label == "b")
    assert (b.precision, b.recall, b.f1) == (0.0, 0.0, 0.0)


def test_label_only_in_predictions_counts_as_class():
    r = report(["a", "a"], ["a", "z"])
    assert [c.label for c in r.rows] == ["a", "z"] and r.rows[1].support == 0


def test_perfect_and_weighted():
    r = report(["a", "a", "b"], ["a", "a", "b"])
    assert r.accuracy == 1.0 and r.macro == (1.0, 1.0, 1.0) and r.weighted == (1.0, 1.0, 1.0)


def test_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        report(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        report([], [])


def test_bootstrap_is_seeded_and_brackets_the_point_estimate():
    gold = ["a", "b"] * 100
    pred = [g if i % 5 else ("b" if g == "a" else "a") for i, g in enumerate(gold)]
    one = bootstrap(gold, pred, 500, seed=3)
    assert one == bootstrap(gold, pred, 500, seed=3)
    assert one != bootstrap(gold, pred, 500, seed=4)
    (alo, ahi), (flo, fhi) = one
    r = report(gold, pred)
    assert alo <= r.accuracy <= ahi and flo <= r.macro[2] <= fhi


def test_bootstrap_of_perfect_predictions_is_a_point():
    (alo, ahi), _ = bootstrap(["a", "b"] * 10, ["a", "b"] * 10, 200)
    assert alo == ahi == 1.0


def test_more_data_gives_a_narrower_interval():
    def width(n):
        gold = ["a", "b"] * (n // 2)
        pred = [g if i % 4 else ("b" if g == "a" else "a") for i, g in enumerate(gold)]
        (lo, hi), _ = bootstrap(gold, pred, 800, seed=1)
        return hi - lo
    assert width(400) < width(40)


def test_paired_bootstrap_detects_a_clearly_better_system():
    gold = ["a", "b", "c"] * 60
    worse = [g if i % 2 else "a" for i, g in enumerate(gold)]
    better = list(gold)
    d_acc, d_f1 = paired_bootstrap(gold, worse, better, 500, seed=2)
    assert d_acc[1] > 0 and d_f1[1] > 0 and d_acc[3] == 1.0


def test_paired_bootstrap_of_identical_systems_is_zero():
    gold = ["a", "b"] * 20
    d_acc, d_f1 = paired_bootstrap(gold, gold, gold, 200)
    assert d_acc[:3] == (0.0, 0.0, 0.0) and d_acc[3] == 0.0


def test_paired_bootstrap_length_check():
    with pytest.raises(ValueError):
        paired_bootstrap(["a"], ["a"], ["a", "b"])
