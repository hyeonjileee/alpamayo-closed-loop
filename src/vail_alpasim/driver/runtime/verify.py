#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Verify the A1.5 release artifact without loading it into CUDA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent
import_roots = [BUNDLE_ROOT / "vendor"]
if not __package__:
    import_roots.insert(0, BUNDLE_ROOT)
for import_root in import_roots:
    import_path = str(import_root)
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

if __package__:
    from .alpamayo15_runtime.loader import (
        EXPECTED_MANIFEST_SHA256,
        package_versions,
        verify_artifact,
    )
    from .alpamayo15_runtime.vendor import verify_torchao_vendor
else:
    from alpamayo15_runtime.loader import (
        EXPECTED_MANIFEST_SHA256,
        package_versions,
        verify_artifact,
    )
    from alpamayo15_runtime.vendor import verify_torchao_vendor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifact",
        nargs="?",
        default=str(BUNDLE_ROOT / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"),
    )
    parser.add_argument(
        "--sizes-only",
        action="store_true",
        help="skip per-file SHA256 checks (not recommended before first use)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = verify_artifact(
        args.artifact,
        verify_hashes=not args.sizes_only,
        strict_versions=True,
    )
    vendor = verify_torchao_vendor(BUNDLE_ROOT / "vendor")
    result = {
        "status": "pass",
        "artifact": str(Path(args.artifact).expanduser().resolve()),
        "manifest_sha256": manifest["verified_manifest_sha256"],
        "expected_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "file_count": manifest["verified_file_count"],
        "all_file_hashes_verified": manifest["verified_hashes"],
        "environment": package_versions(),
        "torchao_vendor": vendor,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
