#!/usr/bin/env python3
"""DAgger: the CoC the driver actually used at every inference tick of a closed-loop run, from its logs (no GPU).

At an inference tick the training input must carry the CoC and perplexity the driver generated there (DAGGER.md 7).
Three logs of a chunk hold it, joined per session (= rollout folder name):

  driver/adaptive-cache.jsonl   source=inference rows: session_uuid, plan_generation (1, 2, ...), sim_time_us
                                (= the drive request time of the fresh plan, checked 10-08: 12/12 equal to the
                                ASL's driver responses with 65 poses)
  driver/b858-q3-audit.jsonl    event=inference rows: session_uuid, coc_sha256, raw_perplexity, prompt.nav_text,
                                status. call_index counts over the whole driver (sessions interleave), so rows are
                                matched to the cache by order within the session, with created_at within 0.5 s of
                                the cache's timestamp_utc
  driver/driver-container.log   "Chain-of-Causation: <text>" lines; sha256(text) = coc_sha256

    python coc_from_rollout.py --roots <SFT_ROOT>/closedloop_off ... --out <SFT_ROOT>/dagger/coc/r0

Writes <out>/<session_uuid>.npz (t0_us, coc, ppl, nav, coc_sha256; pred_xyz NaN for data.coc_table compatibility)
and <out>/index.parquet (scene_id, session_uuid, run_dir, n, matched, problems).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

COC = re.compile(r"Chain-of-Causation: (.*)$")


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def chunk_cocs(run_dir: str) -> dict[str, list[dict]]:
    d = Path(run_dir) / "driver"
    texts = {}
    with open(d / "driver-container.log", errors="replace") as f:
        for line in f:
            m = COC.search(line.rstrip("\n"))
            if m:
                texts[hashlib.sha256(m.group(1).encode()).hexdigest()] = m.group(1)
    audit = defaultdict(list)
    with open(d / "b858-q3-audit.jsonl") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "inference":
                audit[r.get("session_uuid")].append(r)
    cache = defaultdict(list)
    with open(d / "adaptive-cache.jsonl") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("source") == "inference":
                cache[r.get("session_uuid")].append(r)
    out = {}
    for su, cs in cache.items():
        cs = sorted(cs, key=lambda r: int(r["plan_generation"]))
        au = sorted(audit.get(su, []), key=lambda r: _ts(r["created_at"]))
        rows = []
        for k, c in enumerate(cs):
            a = au[k] if k < len(au) else None
            prob = None
            if a is None:
                prob = "no_audit_row"
            elif abs(_ts(a["created_at"]) - _ts(c["timestamp_utc"])) > 0.5:
                prob = "time_mismatch"
            elif a.get("status") != "complete":
                prob = f"status_{a.get('status')}"
            elif a.get("coc_sha256") not in texts:
                prob = "coc_text_missing"
            rows.append({"t0_us": int(c["sim_time_us"]), "plan_generation": int(c["plan_generation"]),
                         "coc": texts.get(a.get("coc_sha256"), "") if a else "",
                         "ppl": float(a["raw_perplexity"]) if a and a.get("raw_perplexity") is not None else np.nan,
                         "nav": (a.get("prompt") or {}).get("nav_text", "") if a else "",
                         "coc_sha256": a.get("coc_sha256", "") if a else "", "problem": prob})
        out[su] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for root in args.roots:
        for cm in sorted(glob.glob(f"{root}/c*/chunk-manifest.json")):
            run_dir = str(Path(cm).parent)
            if not (Path(run_dir) / "driver" / "adaptive-cache.jsonl").exists():
                continue
            per = chunk_cocs(run_dir)
            for asl in sorted(glob.glob(f"{run_dir}/rollouts/*/*/rollout.asl")):
                scene, su = Path(asl).parts[-3], Path(asl).parts[-2]
                rows = per.get(su, [])
                ok = [r for r in rows if r["problem"] is None]
                index.append({"scene_id": scene, "session_uuid": su, "run_dir": run_dir, "asl": asl, "n": len(rows),
                              "matched": len(ok), "problems": json.dumps(pd.Series([r["problem"] for r in rows if r["problem"]]).value_counts().to_dict())})
                if rows:
                    np.savez(out / f"{su}.npz", t0_us=np.array([r["t0_us"] for r in rows], np.int64),
                             coc=np.array([r["coc"] for r in rows]), ppl=np.array([r["ppl"] for r in rows], np.float64),
                             nav=np.array([r["nav"] for r in rows]), coc_sha256=np.array([r["coc_sha256"] for r in rows]),
                             ok=np.array([r["problem"] is None for r in rows]),
                             pred_xyz=np.full((len(rows), 64, 3), np.nan, np.float32))
    idx = pd.DataFrame(index)
    idx.to_parquet(out / "index.parquet")
    print(f"rollouts {len(idx)}, inference ticks {int(idx.n.sum())}, matched {int(idx.matched.sum())} "
          f"({idx.matched.sum() / max(1, idx.n.sum()):.4f}); rollouts with any problem {int((idx.matched < idx.n).sum())}")


if __name__ == "__main__":
    main()
