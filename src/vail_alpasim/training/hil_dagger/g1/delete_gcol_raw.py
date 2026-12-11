#!/usr/bin/env python3
"""Delete the G1 collection's raw rollout.asl after slimming. Only files whose sibling rollout_slim.npz loads (slim_rollouts.valid) are removed; the 9 infra-failed partial
runs without an EGO track (no slim possible, their scenes were re-driven in *_rerun) are kept. Packs, states, guard logs, driver
logs and metrics are not touched.   python -I delete_gcol_raw.py"""
import glob, os, shutil, sys
from pathlib import Path
sys.path.insert(0, "<HOME>/jm/SFT/sft")
import slim_rollouts as SL
roots = sorted(glob.glob("<SFT_ROOT>/gcol_v1/gv1b0*") + glob.glob("<HOME>/sft_ssd/gcol_v1/gv1b0*"))
asls = [Path(a) for r in roots for a in glob.glob(f"{r}/c*/rollouts/*/*/rollout.asl")]
before = {d: shutil.disk_usage(d).free for d in ("<DATA_ROOT>", "<HOME>/sft_ssd")}
deleted, kept, freed = 0, [], 0
for a in asls:
    if SL.valid(a.with_name("rollout_slim.npz")):
        freed += a.stat().st_size; a.unlink(); deleted += 1
    else:
        kept.append(str(a))
after = {d: shutil.disk_usage(d).free for d in before}
print(f"raw rollout.asl {len(asls)}: deleted {deleted} ({freed / 1e9:.1f} GB), kept {len(kept)} (no valid slim)")
for d in before: print(f"  {d}: free {before[d] / 1e9:.0f} -> {after[d] / 1e9:.0f} GB")
for k in kept: print("  kept", k)
