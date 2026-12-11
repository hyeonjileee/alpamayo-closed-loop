#!/usr/bin/env python3
"""Check a prequantized W8 Alpamayo 1.5 artifact folder against environment/w8_artifact_files.tsv (29 files).

    python3 src/vail_alpasim/training/quantization/check_artifact.py ARTIFACT_DIR [--quick]

--quick compares sizes only (the full check reads 15.25 GB).
The weight shards are bit-reproducible only with the same software (torch 2.8.0+cu128, torchao 0.14.1,
transformers 4.57.1) and source snapshot (nvidia/Alpamayo-1.5-10B @ 7aba8293...). If only the shards differ, the
runtime still loads the artifact, but the run is no longer the submitted model bit for bit.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def main() -> int:
    art = Path(sys.argv[1])
    quick = "--quick" in sys.argv[2:]
    bad = []
    rows = list(csv.DictReader(open(ROOT / "environment/w8_artifact_files.tsv"), delimiter="\t"))
    for r in rows:
        p = art / r["path"]
        if not p.exists():
            bad.append(f"missing {r['path']}")
            continue
        if p.stat().st_size != int(r["bytes"]):
            bad.append(f"size {r['path']}")
            continue
        if not quick:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            if h.hexdigest() != r["sha256"]:
                bad.append(f"sha256 {r['path']}")
    print(f"{art}: {len(rows) - len(bad)}/{len(rows)} files match" + (" (sizes only)" if quick else ""))
    for b in bad:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
