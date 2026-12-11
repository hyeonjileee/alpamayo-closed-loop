#!/usr/bin/env python3
"""Raw clean-up for the G1 441 while it runs (passed scenes only, after slimming; failures and partials < 80 % keep
their raw). Every 10 min: for each finished chunk (chunk-manifest.json with results) of <out> and <out>_rerun, slim its rollouts, then
delete rollout.asl of scenes with status pass and score >= 0.8 whose rollout_slim.npz loads. Stops when the runner log has G_DONE
(after one last pass).   python -I clean441.py <out root> <runner log>"""
import json, shutil, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, "<HOME>/jm/SFT/sft")
import slim_rollouts as SL
out, runner_log = Path(sys.argv[1]), Path(sys.argv[2])


def say(m): print(f"{datetime.now():%m-%d %H:%M} {m}", flush=True)


def one_pass():
    slimmed = deleted = kept = 0
    for root in (out, Path(str(out) + "_rerun")):
        for ch in sorted(root.glob("c*/")):
            m = ch / "chunk-manifest.json"
            if not m.exists(): continue
            try: res = json.load(open(m)).get("results") or []
            except (OSError, ValueError): continue
            for row in res:
                s = row.get("clipgt_id") or row.get("scene_id")
                for rd in sorted(ch.glob(f"rollouts/{s}/*/")):
                    asl, npz = rd / "rollout.asl", rd / "rollout_slim.npz"
                    if not asl.exists(): continue
                    if not SL.valid(npz):
                        _, msg = SL.slim_one(str(asl)); slimmed += msg.startswith("ok")
                    ok = (row.get("status") == "pass") and float(row.get("score") or 0) >= 0.8
                    if ok and SL.valid(npz): asl.unlink(); deleted += 1
                    else: kept += 1
    say(f"slimmed {slimmed}, deleted raw of passed (>= 0.8) {deleted}, kept raw {kept}; <DATA_ROOT> free {shutil.disk_usage('<DATA_ROOT>').free / 1e9:.0f} GB")


while True:
    one_pass()
    if runner_log.exists() and "G_DONE" in runner_log.read_text():
        one_pass(); say("runner G_DONE - stop"); break
    time.sleep(600)
