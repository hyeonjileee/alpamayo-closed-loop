#!/usr/bin/env python3
"""Labeler rows for the value-function data (D314): every decision tick of a closed-loop run, from its CoC index
(dagger/coc_from_rollout.py: t0 = fresh-plan tick, the live CoC / perplexity / nav text) and its 6-camera packs (pack6.py).
Rows keep the drive order (session, t0) so the labels can be read back as consecutive decisions (history).
    python -I build_rows.py --coc <SFT_ROOT>/dagger/coc/w05 --packs <SFT_ROOT>/dagger/packs/w05_vf --coll w05 --out vf/rows_w05.parquet [--shards 8]"""
import argparse, ast, json, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--coc", required=True); ap.add_argument("--packs", required=True); ap.add_argument("--coll", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--shards", type=int, default=8); a = ap.parse_args()
idx = pd.read_parquet(f"{a.coc}/index.parquet"); rows, miss = [], {"no pack": 0, "not ok": 0, "frames missing": 0}
GRID = (0.25, 0.5, 0.75, 1.0, 2.0)


def executed(run_dir, sess, cache={}):
    """the (pair, k) the driver executed at each fresh plan of a session, in order (value-function drivers log vf_pair / vf_k in the
    audit's guidance row 0; other drivers: the default 0.5|0.5, k 1) - the history input of the next decisions"""
    if run_dir not in cache:
        out = {}
        f = f"{run_dir}/driver/b858-q3-audit.jsonl"
        if os.path.exists(f):
            for line in open(f):
                try: x = json.loads(line)
                except Exception: continue
                if x.get("event") != "inference": continue
                g = x.get("guidance")
                if isinstance(g, str):           # the audit stores the guidance rows as a Python repr string
                    try: g = ast.literal_eval(g)
                    except Exception: g = []
                g0 = g[0] if isinstance(g, list) and g and isinstance(g[0], dict) else {}
                w = [float(v) for v in (x.get("selected_weights") or [])]
                near = lambda v: min(GRID, key=lambda q: abs(q - v))
                raw = f"{near(sum(w[:5]) / 5):g}|{near(sum(w[5:]) / 5):g}" if len(w) == 10 else "0.5|0.5"   # nearest pair of the executed weights
                q3l = g0.get("vf_q3") if isinstance(g0.get("vf_q3"), dict) else None      # 10-25 DAgger: Q3's plan as it would have been sent
                q3xy = q3l.get("xy") if q3l else None
                if "vf_pair" in g0 and g0["vf_pair"] != "q3":
                    act = (str(g0["vf_pair"]), float(g0.get("vf_k", 1.0)), str(g0["vf_pair"]))
                elif "vf_pair" in g0 or "gate_pair" not in g0:      # Q3 drivers (G1 225 hyb gv4) or a value function keeping Q3's plan
                    act = ("q3", float(g0.get("vf_k", 1.0)), raw)
                else:            # gate-family fixed-pair drivers (w05 ...): their pair
                    act = (str(g0.get("gate_pair", raw)), float(g0.get("gate_k", 1.0)), str(g0.get("gate_pair", raw)))
                out.setdefault(str(x.get("session_uuid")), []).append(act + (q3xy,))
        cache[run_dir] = out
    return cache[run_dir].get(sess, [])


for r in idx.itertuples():
    pk = f"{a.packs}/{r.session_uuid}"; f = f"{a.coc}/{r.session_uuid}.npz"
    if not os.path.exists(f"{pk}/meta.json") or not os.path.exists(f): miss["no pack"] += int(r.n or 0); continue
    m = json.load(open(f"{pk}/meta.json"))
    if m.get("frames_missing"): miss["frames missing"] += 1
    z = np.load(f); ex = executed(r.run_dir, r.session_uuid)
    for j, (t, c, p, n, ok) in enumerate(zip(z["t0_us"], z["coc"], z["ppl"], z["nav"], z["ok"])):
        if not ok: miss["not ok"] += 1; continue
        ep, ek, er, q3xy = ex[j] if j < len(ex) else ("0.5|0.5", 1.0, "0.5|0.5", None)
        rows.append({"key": f"{r.session_uuid}|{int(t)}", "scene_id": r.scene_id, "session_uuid": r.session_uuid, "t0_us": int(t), "decision": j,
                     "pack": pk, "nav_text": str(n), "coc": str(c), "ppl": float(p), "coll": a.coll, "exec_pair": ep, "exec_k": ek, "exec_raw": er,
                     **({"exec_q3_xy": q3xy} if q3xy is not None else {})})
R = pd.DataFrame(rows).sort_values(["session_uuid", "t0_us"]).reset_index(drop=True); R.to_parquet(a.out, index=False)
sess = R.session_uuid.unique(); base = a.out[:-len(".parquet")]
for i in range(a.shards):   # whole drives per shard (a drive's decisions stay together)
    R[R.session_uuid.isin(sess[i::a.shards])].to_parquet(f"{base}_s{i}.parquet", index=False)
print(f"{len(R)} rows from {len(sess)} drives -> {a.out} (+{a.shards} shards); skipped {miss}")
