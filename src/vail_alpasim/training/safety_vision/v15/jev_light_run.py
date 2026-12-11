#!/usr/bin/env python3
"""Jev traffic-light labels on the frame set of jev_light_frames.py (JEV_LIGHT_LABELS.md). Same request as
jev_light_label.py (tele 30fov + wide 120fov jpg as image assets, header TypeSafe-Danger-Zone-Images: true, one Choice R / G / Y / N / U,
option order shuffled per frame with a seed from the frame id). Resumable: results go to shards/<model>_<n>.parquet every 1,000 frames;
frames already in a shard are skipped; failures go to shards/errors_<model>.log and are retried by the next run. Rate: --rps requests
per second for this model (both models together stay <= 60 % of the 100K tok/s, 80 req/s account limit at ~1,350 tokens a call).
    TYPESAFE_API_KEY=... nice -n 19 python -I jev_light_run.py --model jev-1.13.0 [--rps 22] [--threads 48] [--limit N]"""
import argparse, glob, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jev_light_label as J  # noqa: E402  (OPTS, Q, ask)

D = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light"


class Bucket:
    def __init__(self, rps):
        self.dt, self.next, self.lock = 1.0 / rps, time.monotonic(), threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic(); t = max(now, self.next); self.next = t + self.dt
        if t > now: time.sleep(t - now)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--rps", type=float, default=22.0)
    ap.add_argument("--threads", type=int, default=48); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    key = os.environ["TYPESAFE_API_KEY"]; F = pd.read_parquet(f"{D}/frames.parquet")
    done = set()
    for f in glob.glob(f"{D}/shards/{a.model}_*.parquet"): done |= set(pd.read_parquet(f, columns=["frame_id"]).frame_id)
    todo = F[~F.frame_id.isin(done)]
    if a.limit: todo = todo.head(a.limit)
    n0 = len(glob.glob(f"{D}/shards/{a.model}_*.parquet")); print(f"{a.model}: done {len(done)}, todo {len(todo)}", flush=True)
    bucket = Bucket(a.rps); buf, k, t0, tok, nerr = [], n0, time.time(), 0, 0; errf = open(f"{D}/shards/errors_{a.model}.log", "a")

    def one(r):
        bucket.wait(); seed = int(hashlib.md5(r.frame_id.encode()).hexdigest()[:8], 16)
        return r, J.ask(key, a.model, r.tele, r.wide, seed), time.time()

    def flush():
        nonlocal buf, k
        if buf: pd.DataFrame(buf).to_parquet(f"{D}/shards/{a.model}_{k:05d}.parquet", index=False); k += 1; buf = []

    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples(index=False)]
        for i, fu in enumerate(as_completed(futs), 1):
            r, res, tt = fu.result(); ans = (res or {}).get("answers", {}).get("light") if isinstance(res, dict) else None
            if not ans or "error" in (res or {}):
                nerr += 1; errf.write(json.dumps(dict(frame_id=r.frame_id, res=res))[:600] + "\n"); errf.flush(); continue
            p = ans.get("probabilities") or {}; tok += (res.get("usage") or {}).get("input_tokens", 0)
            buf.append(dict(frame_id=r.frame_id, choice=ans.get("choice"), conf=ans.get("confidence"),
                            **{f"p_{c}": p.get(c) for c in "RGYNU"}, tokens=(res.get("usage") or {}).get("input_tokens"), model=a.model))
            if len(buf) >= 1000: flush()
            if i % 2000 == 0:
                el = time.time() - t0; print(f"{a.model}: {i}/{len(todo)} in {el / 60:.1f} min ({i / el:.1f}/s), errors {nerr}, tokens {tok / 1e6:.1f} M", flush=True)
    flush(); errf.close()
    print(f"{a.model}: finished {len(todo)} in {(time.time() - t0) / 60:.1f} min, errors {nerr}, tokens {tok / 1e6:.2f} M", flush=True)


if __name__ == "__main__":
    sys.exit(main())
