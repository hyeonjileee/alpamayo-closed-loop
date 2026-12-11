#!/usr/bin/env python3
"""Assemble the /app trees of a driver image from this repository + downloaded files, checking every sha256.

    python3 environment/assemble.py v2 --out build/ctx_v2 [--weights weights] [--third-party build/third_party]

environment/layouts/<image>.tsv lists every file under /app of the submitted image (except the W8 artifact, which
has its own list, environment/w8_artifact_files.tsv) with bytes, sha256, kind and source:
  code      a file of this repository (src/vail_alpasim/...)            -> copied
  license   a file of LICENSES/                                          -> copied
  weight    a trained or public weight (scripts/download_weights.sh)     -> found in --weights by sha256
  fetch     third-party code: the torchao 0.14.1 wheel, DINOv3          -> --third-party/{vendor,dinov3_repo}/...
            (environment/fetch_third_party.sh)
  base      files of the team's base layer that neither final entrypoint uses -> skipped
Some files differ from the submitted image; for those the layout gives the release copy's sha256 in
`repo_sha256_if_changed`, and that is checked:
  - code files with internal paths and chat quotes removed from comments, and the checksum constants in
    alpamayo15_runtime/loader.py and coc_cfg/jm_b858q3_runtime/model.py (see the notes there);
  - 8 weight files whose stored training record had server paths replaced by placeholders (numbers unchanged).
    Those are looked up at weights/<path below /app> (where scripts/download_weights.sh puts them).
Writes OUT/app/<tree>/... for the COPY lines of environment/Dockerfile.{v1,v2}.
Exit 1 if a file is missing or its sha256 differs (--allow-fetch-drift only warns for third-party files whose
packaging metadata may differ, e.g. torchao's INSTALLER / RECORD written by another installer).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def index_by_hash(d: Path, wanted: set[str], sizes: set[int]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not d.is_dir():
        return out
    for p in d.rglob("*"):
        if p.is_file() and p.stat().st_size in sizes:
            h = sha256(p)
            if h in wanted:
                out.setdefault(h, p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", choices=["v1", "v2"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights", help="folder with the weights (any layout)")
    ap.add_argument("--third-party", type=Path, default=ROOT / "build/third_party",
                    help="output of environment/fetch_third_party.sh")
    ap.add_argument("--allow-fetch-drift", action="store_true")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(ROOT / f"environment/layouts/{a.image}.tsv"), delimiter="\t"))
    wts = [r for r in rows if r["kind"] == "weight"]
    want = {id(r): r.get("repo_sha256_if_changed") or r["sha256"] for r in wts}
    found = index_by_hash(a.weights, set(want.values()),
                          {int(r["bytes"]) for r in wts if not r.get("repo_sha256_if_changed")})
    for r in wts:  # release copies of changed weights: their size is not in the layout, so look at their usual place
        p = a.weights / r["image_path"].lstrip("/").removeprefix("app/")
        if r.get("repo_sha256_if_changed") and want[id(r)] not in found and p.is_file() and sha256(p) == want[id(r)]:
            found[want[id(r)]] = p
    if a.out.exists():
        shutil.rmtree(a.out)
    missing, bad, drift, n = [], [], [], 0
    for r in rows:
        kind, ip = r["kind"], r["image_path"].lstrip("/")
        if kind == "base":
            continue
        if kind in ("code", "license"):
            src = ROOT / r["source"]
        elif kind == "weight":
            src = found.get(want[id(r)])
        else:  # fetch
            sub = next(s for s in ("vendor", "dinov3_repo") if f"/{s}/" in ip)
            src = a.third_party / sub / ip.split(f"/{sub}/", 1)[1]
        if src is None or not src.exists():
            missing.append(f"{kind:8s} {r['image_path']}  ({r['source']})")
            continue
        if sha256(src) != (r.get("repo_sha256_if_changed") or r["sha256"]):
            (drift if kind == "fetch" else bad).append(f"{kind:8s} {r['image_path']}")
            if kind != "fetch" or not a.allow_fetch_drift:
                continue
        dst = a.out / ip
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        n += 1
    print(f"{a.image}: {n} files written to {a.out}")
    for title, items in (("MISSING", missing), ("SHA256 MISMATCH", bad), ("THIRD-PARTY DRIFT", drift)):
        if items:
            print(f"{title} ({len(items)}):", *items[:40], sep="\n  ")
    if missing:
        print("weights: scripts/download_weights.sh --all; third-party code: environment/fetch_third_party.sh")
    if missing or bad or (drift and not a.allow_fetch_drift):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
