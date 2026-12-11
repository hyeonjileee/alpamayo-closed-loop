#!/usr/bin/env python3
"""Compare the /app trees inside a built driver image with environment/layouts/<image>.tsv (needs docker, no GPU).

    python3 environment/verify_image.py v2 vail/v2:20261031                # an image built from this repository
    python3 environment/verify_image.py v1 <submitted image> --submitted   # an original submitted image

Lists every file under /app/jm_fixed32, /app/jm_b858q3 and /app/jm_sft (no __pycache__) with sha256 and reports
files that are missing, extra or different. Base-layer files (kind=base) are not checked. An image built from this
repository carries the repository copies, so the few files edited for this release are compared with
`repo_sha256_if_changed`: internal paths and comments removed, Korean comments translated to English, and in alpamayo15_runtime/loader.py the opt-in
ALPAMAYO15_W8_MANIFEST_SHA256 (unset = the submitted behaviour). --submitted compares with the submitted image's
sha256 instead.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = ["app/jm_fixed32", "app/jm_b858q3", "app/jm_sft"]


def main() -> int:
    image, tag = sys.argv[1], sys.argv[2]
    submitted = "--submitted" in sys.argv[3:]
    want = {r["image_path"].lstrip("/"): r["sha256"] if submitted else (r.get("repo_sha256_if_changed") or r["sha256"])
            for r in csv.DictReader(open(ROOT / f"environment/layouts/{image}.tsv"), delimiter="\t")
            if r["kind"] != "base" and any(r["image_path"].lstrip("/").startswith(t + "/") for t in TREES)}
    cmd = ["docker", "run", "--rm", "--network", "none", "--entrypoint", "sh", tag, "-c",
           "cd / && for d in " + " ".join(TREES) + "; do [ -d $d ] && find $d -type f ! -path '*/__pycache__/*'; "
           "done | sort | xargs -d '\\n' sha256sum"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    got = {line[66:]: line[:64] for line in out.splitlines()}
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    diff = sorted(p for p in set(want) & set(got) if want[p] != got[p])
    print(f"{tag}: {len(got)} files, layout {len(want)} ({'submitted' if submitted else 'repository'} sha256); "
          f"missing {len(missing)}, extra {len(extra)}, different {len(diff)}")
    for title, items in (("missing", missing), ("extra", extra), ("different", diff)):
        for p in items[:30]:
            print(f"  {title}: /{p}")
    return 0 if not (missing or extra or diff) else 1


if __name__ == "__main__":
    sys.exit(main())
