#!/usr/bin/env python3
"""Check a W8 Alpamayo 1.5 artifact folder against the submitted one, and make it loadable by the driver.

    python3 src/vail_alpasim/training/quantization/check_artifact.py ARTIFACT_DIR [--quick] [--install-submitted-manifest]

1. The 29 listed files (environment/w8_artifact_files.tsv: weights, index, config, bundled metadata) are compared
   with the submitted artifact by size and SHA-256 (--quick: sizes only; the full check reads 15.25 GB).
2. The manifest. The driver accepts the submitted manifest (SHA-256 d14a050f...) and the released copy of it
   (environment/w8_manifest.json: the same file with the exporting machine's path, GPU id and kernel replaced), see
   src/vail_alpasim/driver/runtime/alpamayo15_runtime/loader.py. The manifest also records when and where it was
   exported, so a new export never reproduces it, even when every listed file is identical.
   - All 29 files identical: --install-submitted-manifest copies environment/w8_manifest.json into the folder.
     The weights are then those of the submitted artifact byte for byte, and the driver loads them unchanged.
   - Some files differ (for example other software versions than environment/requirements-driver.lock): the artifact
     is not the submitted one. It can still be run by passing its own manifest checksum to the driver container,
     ALPAMAYO15_W8_MANIFEST_SHA256=<printed value> (scripts/run_eval.sh and environment/build_images.sh pass it on);
     results may then differ from the reported ones.
run_export.py runs this with --install-submitted-manifest after an export.
Exit code 0: identical to the submitted artifact (after the manifest step). 1: anything else.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = "prequantized_w8_manifest.json"
SUBMITTED_MANIFEST_SHA256 = "d14a050fd8b8190d1b9020121393bae89dd7653d110e9ea66c7fa40a187ef89c"
RELEASED_MANIFEST_SHA256 = "e92973749a7f588f840d2306b3d6735568ef433b591e0698e1f9c01f8f01e702"  # environment/w8_manifest.json
APPROVED = (SUBMITTED_MANIFEST_SHA256, RELEASED_MANIFEST_SHA256)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(art: Path, quick: bool = False, install: bool = False) -> int:
    rows = list(csv.DictReader(open(ROOT / "environment/w8_artifact_files.tsv"), delimiter="\t"))
    bad = []
    for r in rows:
        p = art / r["path"]
        if not p.is_file():
            bad.append(f"missing {r['path']}")
        elif p.stat().st_size != int(r["bytes"]):
            bad.append(f"size    {r['path']}")
        elif not quick and sha256(p) != r["sha256"]:
            bad.append(f"sha256  {r['path']}")
    print(f"{art}: {len(rows) - len(bad)}/{len(rows)} listed files match the submitted artifact"
          + (" (sizes only)" if quick else ""))
    for b in bad:
        print("   ", b)

    manifest = art / MANIFEST
    current = sha256(manifest) if manifest.is_file() else None
    if current in APPROVED:
        print("manifest: the " + ("submitted" if current == SUBMITTED_MANIFEST_SHA256 else "released") + " one")
    elif not bad and not quick and install:
        submitted = ROOT / "environment/w8_manifest.json"
        if not submitted.is_file() or sha256(submitted) != RELEASED_MANIFEST_SHA256:
            print(f"manifest: {submitted.relative_to(ROOT)} is missing or changed; cannot restore the submitted one")
        else:
            shutil.copyfile(submitted, manifest)
            current = sha256(manifest)
            print("manifest: replaced by the released one (all listed files are identical)")
    elif not bad and not quick:
        print("manifest: not an approved one; all listed files are identical, so rerun with "
              "--install-submitted-manifest")
    else:
        print(f"manifest: not an approved one (sha256 {current})")

    if not bad and current in APPROVED:
        print("=> the submitted artifact (weights identical; the driver loads it)" + (" (sizes only)" if quick else ""))
        return 0
    if bad and current:
        print("=> NOT the submitted artifact. To run it anyway, give the driver this artifact's own manifest:\n"
              f"   export ALPAMAYO15_W8_MANIFEST_SHA256={current}")
    return 1


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    return check(Path(args[0]), quick="--quick" in sys.argv, install="--install-submitted-manifest" in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
