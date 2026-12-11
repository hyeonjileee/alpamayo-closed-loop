"""Read-only integrity checks for the portable Q-head release."""

from __future__ import annotations

import hashlib
import json

from .settings import PACKAGE_ROOT, RELEASE_ROOT


def verify_release() -> dict:
    manifest_path = RELEASE_ROOT / "provenance" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = 0
    for row in manifest["files"]:
        root = PACKAGE_ROOT if row.get("root") == "package" else RELEASE_ROOT
        path = root / row["path"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid release-relative path: {row['path']}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["sha256"]:
            raise RuntimeError(f"Release hash mismatch: {row['path']}")
        checked += 1
    # CPU-load the 16 Q heads as well: strict state_dict/model-config validation.
    from .policy import load_policy

    members = sum(len(load_policy(stage).members) for stage in ("q1", "q2", "q3", "q4"))
    result = {
        "status": "valid",
        "files_checked": checked,
        "q_members_loaded": members,
        "alpamayo_loaded": False,
        "release": str(RELEASE_ROOT),
    }
    print(json.dumps(result, indent=2))
    return result
