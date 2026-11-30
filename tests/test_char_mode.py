import json
import random

import pytest

from heldout_kit.cli import main
from heldout_kit.leaks import find_leaks, naive_leaks
from heldout_kit.textnorm import chars, choose_unit, no_space_share, units

# "how do I reset my password" / "how can I reset my password" / "today the weather is very good" (Chinese)
Q1 = "\u5982\u4f55\u91cd\u7f6e\u6211\u7684\u5bc6\u7801\uff1f"
Q2 = "\u600e\u6837\u91cd\u7f6e\u6211\u7684\u5bc6\u7801"
OTHER = "\u4eca\u5929\u5929\u6c14\u5f88\u597d"
JA = "\u30d1\u30b9\u30ef\u30fc\u30c9\u3092\u30ea\u30bb\u30c3\u30c8\u3059\u308b\u65b9\u6cd5"  # Japanese, katakana + kana


def test_chars_drop_spaces_and_punctuation_and_normalise_width():
    assert chars("A b\uff0c\uff23 1") == ["a", "b", "c", "1"]
    assert chars(Q1) == list(Q1[:-1])  # full-width question mark dropped


def test_word_mode_sees_a_chinese_sentence_as_one_token():
    assert units(Q1, "word") == [Q1[:-1]]
    assert find_leaks([Q1], [Q2], k=3, threshold=0.4, unit="word") == []


def test_char_mode_finds_the_paraphrase():
    got = find_leaks([Q1, OTHER], [Q2], k=2, threshold=0.5, unit="char")
    assert [(x.train_index, x.kind) for x in got] == [(0, "near")]
    assert find_leaks([Q1], [Q1.replace("\uff1f", " ")], k=4, unit="char")[0].kind == "exact"


def test_unit_choice():
    assert choose_unit(["plain english text", "more words"]) == "word"
    assert choose_unit([Q1, JA, "a few words"]) == "char"
    assert no_space_share([]) == 0.0
    with pytest.raises(ValueError):
        units("x", "syllable")


@pytest.mark.parametrize("seed", range(5))
def test_char_index_matches_all_pairs_reference(seed):
    rnd = random.Random(seed)
    alphabet = [chr(c) for c in range(0x4e00, 0x4e00 + 40)]
    train = ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 25))) for _ in range(30)]
    test = []
    for _ in range(25):
        t = list(rnd.choice(train))
        for _ in range(rnd.randint(0, 3)):
            t.insert(rnd.randrange(len(t) + 1), rnd.choice(alphabet + ["\u3002", " "]))
        test.append("".join(t))
    for k in (1, 2, 3, 4):
        for thr in (0.5, 0.8, 1.0):
            got = {(x.test_index, x.train_index) for x in find_leaks(train, test, k, thr, "char")}
            assert got == naive_leaks(train, test, k, thr, "char")


def _jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")


def test_cli_auto_picks_char_for_chinese(tmp_path, capsys):
    _jsonl(tmp_path / "train.jsonl", [Q1, OTHER])
    _jsonl(tmp_path / "test.jsonl", [Q1 + "\u3002", "\u660e\u5929\u89c1"])
    assert main(["leaks", str(tmp_path / "train.jsonl"), str(tmp_path / "test.jsonl")]) == 1
    cap = capsys.readouterr()
    assert "unit: char (auto" in cap.err and "test[0] ~ train[0]  exact" in cap.out
    assert main(["leaks", str(tmp_path / "train.jsonl"), str(tmp_path / "test.jsonl"), "--unit", "word"]) == 1
    assert "unit: char" not in capsys.readouterr().err


def test_cli_word_mode_output_is_unchanged_for_spaced_text(tmp_path, capsys):
    _jsonl(tmp_path / "train.jsonl", ["what is the capital of france"])
    _jsonl(tmp_path / "test.jsonl", ["What is the capital of France?"])
    assert main(["leaks", str(tmp_path / "train.jsonl"), str(tmp_path / "test.jsonl")]) == 1
    assert "unit:" not in capsys.readouterr().err
