import json

from conftest import jl

from heldout_kit.cli import main
from heldout_kit.records import read_records


def test_leaks_exit_codes_and_clean_out(tmp_path, capsys):
    train = jl(tmp_path / "train.jsonl", [{"text": "how do i reset my password on the portal"}, {"text": "what is the weather in paris today"}])
    test = jl(tmp_path / "test.jsonl", [{"text": "How do I reset my password on the portal?"}, {"text": "a completely different question about tax"}])
    out = tmp_path / "clean.jsonl"
    assert main(["leaks", train, test, "--clean-out", str(out)]) == 1
    cap = capsys.readouterr()
    assert "test[0] ~ train[0]  exact" in cap.out and "1 of 2 test rows" in cap.err
    assert read_records(out) == [{"text": "a completely different question about tax"}]
    assert main(["leaks", train, str(out)]) == 0


def test_leaks_json_and_fields(tmp_path, capsys):
    train = jl(tmp_path / "a.jsonl", [{"q": {"t": "one two three four five"}, "a": "x"}])
    test = jl(tmp_path / "b.jsonl", [{"q": {"t": "one two three four six"}, "a": "x"}])
    assert main(["leaks", train, test, "--field", "q.t", "--field", "a", "--threshold", "0.3", "--format", "json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data[0]["kind"] == "near" and 0.3 <= data[0]["similarity"] < 1


def test_leaks_missing_field_is_an_error(tmp_path, capsys):
    f = jl(tmp_path / "a.jsonl", [{"other": "x"}])
    assert main(["leaks", f, f]) == 2
    assert "no text found" in capsys.readouterr().err


def test_split_keeps_groups_together(tmp_path, capsys):
    rows = [{"id": i, "doc": f"d{i % 40}"} for i in range(400)]
    f = jl(tmp_path / "all.jsonl", rows)
    assert main(["split", f, "--group-by", "doc", "--test", "0.25", "--dev", "0.25", "--seed", "7", "-o", str(tmp_path / "o")]) == 0
    parts = {n: read_records(tmp_path / "o" / f"{n}.jsonl") for n in ("train", "dev", "test")}
    assert sum(len(v) for v in parts.values()) == 400
    owners = {}
    for n, rs in parts.items():
        for r in rs:
            owners.setdefault(r["doc"], set()).add(n)
    assert all(len(v) == 1 for v in owners.values())
    assert "test:" in capsys.readouterr().err


def test_split_without_dev_writes_two_files(tmp_path):
    f = jl(tmp_path / "all.jsonl", [{"g": i} for i in range(50)])
    main(["split", f, "--group-by", "g", "-o", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "dev.jsonl").exists() and (tmp_path / "o" / "test.jsonl").exists()


def test_split_missing_group_value(tmp_path, capsys):
    f = jl(tmp_path / "all.jsonl", [{"g": 1}, {"h": 2}])
    assert main(["split", f, "--group-by", "g", "-o", str(tmp_path / "o")]) == 2
    assert "row 2" in capsys.readouterr().err


def test_split_compound_key_and_bad_fraction(tmp_path, capsys):
    f = jl(tmp_path / "all.jsonl", [{"a": 1, "b": 1}, {"a": 1, "b": 2}])
    assert main(["split", f, "--group-by", "a", "--group-by", "b", "-o", str(tmp_path / "o")]) == 0
    try:
        main(["split", f, "--group-by", "a", "--test", "1.5"])
    except SystemExit as e:
        assert e.code == 2


def test_score_text_and_json(tmp_path, capsys):
    gold = jl(tmp_path / "g.jsonl", [{"id": i, "label": "a" if i % 2 else "b"} for i in range(40)])
    pred = jl(tmp_path / "p.jsonl", [{"id": i, "label": "a" if i % 4 else "b"} for i in range(40)])
    assert main(["score", gold, pred, "--id", "id", "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert "precision" in out and "accuracy" in out and "95% interval" in out
    assert main(["score", gold, pred, "--format", "json", "--resamples", "100"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 40 and set(data["classes"]) == {"a", "b"} and len(data["accuracy_ci"]) == 2


def test_score_joins_on_id_regardless_of_order(tmp_path, capsys):
    gold = jl(tmp_path / "g.jsonl", [{"id": "x", "label": "a"}, {"id": "y", "label": "b"}])
    pred = jl(tmp_path / "p.jsonl", [{"id": "y", "label": "b"}, {"id": "x", "label": "a"}])
    main(["score", gold, pred, "--id", "id", "--format", "json", "--resamples", "50"])
    assert json.loads(capsys.readouterr().out)["accuracy"] == 1.0


def test_score_errors(tmp_path, capsys):
    gold = jl(tmp_path / "g.jsonl", [{"id": 1, "label": "a"}, {"id": 2, "label": "b"}])
    short = jl(tmp_path / "s.jsonl", [{"id": 1, "label": "a"}])
    assert main(["score", gold, short]) == 2 and "use --id" in capsys.readouterr().err
    assert main(["score", gold, short, "--id", "id"]) == 2 and "no prediction" in capsys.readouterr().err
    nofield = jl(tmp_path / "n.jsonl", [{"id": 1}, {"id": 2}])
    assert main(["score", gold, nofield]) == 2 and "no field 'label'" in capsys.readouterr().err
    dup = jl(tmp_path / "d.jsonl", [{"id": 1, "label": "a"}, {"id": 1, "label": "b"}])
    assert main(["score", dup, dup, "--id", "id"]) == 2 and "duplicate" in capsys.readouterr().err


def test_score_compare(tmp_path, capsys):
    gold = jl(tmp_path / "g.jsonl", [{"label": "a" if i % 2 else "b"} for i in range(60)])
    weak = jl(tmp_path / "w.jsonl", [{"label": "a"} for i in range(60)])
    strong = jl(tmp_path / "s.jsonl", [{"label": "a" if i % 2 else "b"} for i in range(60)])
    assert main(["score", gold, weak, "--compare", strong, "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert "better in 100% of resamples" in out
    main(["score", gold, weak, "--compare", strong, "--resamples", "100", "--format", "json"])
    assert json.loads(capsys.readouterr().out)["compare"]["accuracy_diff"][0] > 0


def test_score_pred_field(tmp_path, capsys):
    gold = jl(tmp_path / "g.jsonl", [{"label": "a"}, {"label": "b"}])
    pred = jl(tmp_path / "p.jsonl", [{"output": {"cls": "a"}}, {"output": {"cls": "b"}}])
    main(["score", gold, pred, "--pred-field", "output.cls", "--format", "json", "--resamples", "20"])
    assert json.loads(capsys.readouterr().out)["accuracy"] == 1.0
