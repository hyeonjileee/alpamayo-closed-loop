# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Verify the bundled TorchAO wheel contents against its signed-style RECORD."""

from __future__ import annotations

import base64
import csv
import hashlib
from pathlib import Path, PurePosixPath
from typing import Any

TORCHAO_DIST_INFO = "torchao-0.14.1.dist-info"
EXPECTED_TORCHAO_RECORD_SHA256 = (
    "e7017b932e7eaa8e1e7d4c7d2fb870725ef70a4197fbf3f7854178d0358c774b"
)


def _sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.digest()


def _safe_member(root: Path, relative: str) -> Path:
    pure_path = PurePosixPath(relative)
    if pure_path.is_absolute() or not pure_path.parts or ".." in pure_path.parts:
        raise RuntimeError(f"unsafe TorchAO RECORD path: {relative!r}")
    unresolved = root / Path(*pure_path.parts)
    if unresolved.is_symlink():
        raise RuntimeError(f"TorchAO RECORD member is a symlink: {relative}")
    resolved = unresolved.resolve()
    if not resolved.is_relative_to(root):
        raise RuntimeError(f"TorchAO RECORD member escapes vendor root: {relative}")
    return resolved


def verify_torchao_vendor(vendor_path: str | Path) -> dict[str, Any]:
    """Hash every installed TorchAO file before importing the package."""
    root = Path(vendor_path).expanduser().resolve()
    record = root / TORCHAO_DIST_INFO / "RECORD"
    if not record.is_file() or record.is_symlink():
        raise RuntimeError(f"bundled TorchAO RECORD is missing: {record}")
    record_digest = hashlib.sha256(record.read_bytes()).hexdigest()
    if record_digest != EXPECTED_TORCHAO_RECORD_SHA256:
        raise RuntimeError(
            "bundled TorchAO RECORD digest mismatch: "
            f"observed={record_digest} expected={EXPECTED_TORCHAO_RECORD_SHA256}"
        )

    declared = {f"{TORCHAO_DIST_INFO}/RECORD"}
    verified = 0
    total_bytes = 0
    with record.open(newline="", encoding="utf-8") as stream:
        for relative, hash_spec, size_text in csv.reader(stream):
            declared.add(relative)
            path = _safe_member(root, relative)
            if not path.is_file():
                raise RuntimeError(f"bundled TorchAO file is missing: {relative}")
            if not hash_spec:
                if relative != f"{TORCHAO_DIST_INFO}/RECORD":
                    raise RuntimeError(f"TorchAO file has no RECORD hash: {relative}")
                continue
            if not hash_spec.startswith("sha256=") or not size_text:
                raise RuntimeError(f"invalid TorchAO RECORD entry: {relative}")
            expected_size = int(size_text)
            observed_size = path.stat().st_size
            if observed_size != expected_size:
                raise RuntimeError(
                    f"TorchAO file size mismatch: {relative}; "
                    f"observed={observed_size} expected={expected_size}"
                )
            expected_digest = hash_spec.removeprefix("sha256=")
            observed_digest = (
                base64.urlsafe_b64encode(_sha256_file(path)).decode("ascii").rstrip("=")
            )
            if observed_digest != expected_digest:
                raise RuntimeError(f"TorchAO file SHA256 mismatch: {relative}")
            verified += 1
            total_bytes += observed_size

    actual = {
        path.relative_to(root).as_posix()
        for directory in (root / "torchao", root / TORCHAO_DIST_INFO)
        for path in directory.rglob("*")
        if path.is_file() and path.suffix != ".pyc" and "__pycache__" not in path.parts
    }
    if actual != declared:
        raise RuntimeError(
            "bundled TorchAO inventory mismatch: "
            f"missing={sorted(declared - actual)}, "
            f"unexpected={sorted(actual - declared)}"
        )
    return {
        "status": "pass",
        "record_sha256": record_digest,
        "verified_file_count": verified,
        "verified_bytes": total_bytes,
    }
