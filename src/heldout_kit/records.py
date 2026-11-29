"""Read JSONL / CSV records and pick a field by dotted path."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

MAX_BYTES = 500 * 1024 * 1024


class InputError(ValueError):
    pass


def read_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise InputError(f"{p}: {exc.strerror or exc}") from None
    if size > MAX_BYTES:
        raise InputError(f"{p}: larger than 500 MB")
    suffix = p.suffix.lower()
    try:
        with p.open(encoding="utf-8-sig", newline="") as f:
            if suffix in (".csv", ".tsv"):
                delim = "\t" if suffix == ".tsv" else ","
                return [dict(r) for r in csv.DictReader(f, delimiter=delim)]
            out: list[dict[str, Any]] = []
            text = f.read()
    except UnicodeDecodeError:
        raise InputError(f"{p}: not UTF-8 text") from None
    except OSError as exc:
        raise InputError(f"{p}: {exc.strerror or exc}") from None
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputError(f"{p}: invalid JSON: {exc}") from None
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise InputError(f"{p}: a .json file must hold a list of objects")
        return data
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{p}:{n}: invalid JSON: {exc.msg}") from None
        if not isinstance(obj, dict):
            raise InputError(f"{p}:{n}: each line must be a JSON object")
        out.append(obj)
    return out


def get(rec: dict[str, Any], path: str) -> Any:
    cur: Any = rec
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def text_of(rec: dict[str, Any], fields: list[str]) -> str:
    parts: list[str] = []
    for f in fields:
        v = get(rec, f)
        if v is None:
            continue
        parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
