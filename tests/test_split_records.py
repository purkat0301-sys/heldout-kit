import json

import pytest

from heldout_kit.records import InputError, get, read_records, text_of
from heldout_kit.split import assign, fraction


def test_fraction_is_stable_and_seed_dependent():
    assert fraction("k", "1") == fraction("k", "1")
    assert fraction("k", "1") != fraction("k", "2")
    assert 0 <= fraction("anything", "s") < 1


def test_assign_never_splits_a_key_and_is_stable():
    got = {k: assign(k, "s", 0.2, 0.1) for k in map(str, range(2000))}
    assert got == {k: assign(k, "s", 0.2, 0.1) for k in reversed(list(map(str, range(2000))))}
    share = sum(v == "test" for v in got.values()) / 2000
    assert 0.17 < share < 0.23
    assert 0.07 < sum(v == "dev" for v in got.values()) / 2000 < 0.13


def test_assign_rejects_bad_fractions():
    for t, d in [(1.0, 0), (0.6, 0.5), (-0.1, 0)]:
        with pytest.raises(ValueError):
            assign("k", "s", t, d)


def test_rows_added_later_do_not_move_old_rows():
    old = {str(i): assign(str(i), "s", 0.3, 0) for i in range(500)}
    new = {str(i): assign(str(i), "s", 0.3, 0) for i in range(1000)}
    assert all(new[k] == v for k, v in old.items())


def test_dotted_get_and_text_of():
    r = {"a": {"b": "x"}, "n": 3, "l": [1, 2]}
    assert get(r, "a.b") == "x" and get(r, "a.c") is None and get(r, "n.q") is None
    assert text_of(r, ["a.b", "n", "missing"]) == "x\n3"
    assert text_of(r, ["l"]) == "[1, 2]"


def test_read_jsonl_csv_json(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"x": 1}\n\n{"x": 2}\n', encoding="utf-8")
    (tmp_path / "b.csv").write_text("x,y\n1,a\n2,b\n", encoding="utf-8")
    (tmp_path / "c.json").write_text('[{"x": 1}]', encoding="utf-8")
    (tmp_path / "d.tsv").write_text("x\ty\n1\ta\n", encoding="utf-8")
    assert [r["x"] for r in read_records(tmp_path / "a.jsonl")] == [1, 2]
    assert read_records(tmp_path / "b.csv")[1] == {"x": "2", "y": "b"}
    assert read_records(tmp_path / "c.json") == [{"x": 1}]
    assert read_records(tmp_path / "d.tsv")[0]["y"] == "a"


def test_read_errors(tmp_path):
    (tmp_path / "bad.jsonl").write_text('{"x": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(InputError, match="bad.jsonl:2"):
        read_records(tmp_path / "bad.jsonl")
    (tmp_path / "arr.jsonl").write_text("[1]\n", encoding="utf-8")
    with pytest.raises(InputError, match="JSON object"):
        read_records(tmp_path / "arr.jsonl")
    (tmp_path / "bin.jsonl").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(InputError, match="UTF-8"):
        read_records(tmp_path / "bin.jsonl")
    with pytest.raises(InputError):
        read_records(tmp_path / "nope.jsonl")
    (tmp_path / "o.json").write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(InputError, match="list of objects"):
        read_records(tmp_path / "o.json")


def test_bom_is_ignored(tmp_path):
    (tmp_path / "a.jsonl").write_bytes(b'\xef\xbb\xbf{"x": 1}\n')
    assert read_records(tmp_path / "a.jsonl") == [{"x": 1}]
    assert json.dumps(read_records(tmp_path / "a.jsonl"))
