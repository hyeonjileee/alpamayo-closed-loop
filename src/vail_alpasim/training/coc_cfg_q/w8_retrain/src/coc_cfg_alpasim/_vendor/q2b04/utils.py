"""Small, dependency-light package utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_scene_ids(path: str | Path) -> list[str]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = load_json(source)
        if isinstance(payload, dict):
            return [f"{segment}_{int(frame):06d}" for segment, frame in payload.items()]
        if isinstance(payload, list):
            return [str(value) for value in payload]
        raise ValueError(f"Unsupported scene-id JSON in {source}")
    values = [line.strip() for line in source.read_text(encoding="utf-8").splitlines()]
    return [value for value in values if value and not value.startswith("#")]


def batched(values: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]
