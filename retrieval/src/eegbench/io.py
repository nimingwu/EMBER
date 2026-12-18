"""Small, explicit artifact formats: JSON metadata, JSONL rows, and NumPy arrays."""

from __future__ import annotations
import json
from pathlib import Path


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def read_rows(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path: str | Path, rows: list[dict]):
    with Path(path).open("w", encoding="utf-8") as stream:
        stream.writelines(
            (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
        )
