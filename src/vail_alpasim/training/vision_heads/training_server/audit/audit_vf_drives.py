#!/usr/bin/env python3
"""Audit 1: do the value function's open-loop labels predict what happens on its OWN
closed-loop drives? On the vfg2b_cd0 val182 run (B_R3, Pareto m0.01, cooldown 0): at every fresh plan (slim dbg entry with the CoC), the sent
plan's label as cand_outcomes.outcome() computes it (3.2 s, logged actors, the human path / corridor), the same plan's corridor distance out
to 6.4 s, and what the car actually did over the next 3.2 s / 6.4 s (max distance of the box centre to the human path; the scorer's corridor
is 4 m). Picks per decision from the driver audit (session, call order). Writes audit/vf_drive_audit.parquet + prints the summary.
    python -I audit_vf_drives.py ROOT [ROOT ...]"""
import glob, json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import cand_outcomes as CO  # noqa: E402
HD = CO.HD


def picks_of(root):
    out = {}
    for f in glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl"):
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if x.get("event") != "inference": continue
            g = x.get("guidance") or [{}]; g = g[0] if isinstance(g, list) else {}
            out.setdefault(x.get("session_uuid", ""), []).append((x.get("call_index", 0), g.get("vf_pair"), float(g.get("vf_k", 1.0) or 1.0)))
    return {s: [p[1:] for p in sorted(v)] for s, v in out.items()}


def box_centres(xy, off):
    hd = np.unwrap(np.arctan2(*np.gradient(xy, axis=0)[:, ::-1].T)); R = np.stack([np.cos(hd), -np.sin(hd), np.sin(hd), np.cos(hd)], -1).reshape(-1, 2, 2)
    return xy + R @ off


def one(args):
    rdir, picks = args
    try:
        sl = np.load(f"{rdir}/rollout_slim.npz", allow_pickle=True)
        m = pd.read_parquet(f"{rdir}/metrics.parquet", columns=["name", "timestamps_us", "values"])
    except Exception as e:
        return []
    mp = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index(); mt = mp.index.values.astype(np.int64)
    col = lambda c, d: mp[c].ffill().fillna(d).to_numpy() if c in mp else np.full(len(mt), d)
    tot_m, full_m = col("progress_rel_to_total", 0.0), col("progress", 0.0); scale = float(tot_m[-1] / full_m[-1]) if full_m[-1] > 0 else 1.0
    ids = sl["act_ids"]; dims = sl["act_dims"].astype(float); ai, at, ax, ay = sl["act_idx"], sl["act_t"].astype(np.int64), sl["act_xyz"][:, :2].astype(float), sl["act_yaw"].astype(float)
    tracks = [(at[ai == j], ax[ai == j], np.unwrap(ay[ai == j]), dims[j]) for j in range(len(ids)) if (ai == j).sum() >= 2]
    tracks = [(t[np.argsort(t)], x[np.argsort(t)], y[np.argsort(t)], d) for t, x, y, d in tracks]
    off = sl["rig_to_aabb"][:2].astype(float) if len(sl["rig_to_aabb"]) else np.zeros(2); ehl, ehw = sl["ego_aabb"][0] / 2, sl["ego_aabb"][1] / 2
    gx = sl["gt_xyz"][:, :2].astype(float); gt_t = sl["gt_t"].astype(np.int64); P, s, u = HD.path_frame(gx); Ltot = float(s[-1])
    gs = np.array([HD.project(q, P, s, u)[0] for q in gx]); endd = CO.end_direction(P)
    et, exy = sl["ego_t"].astype(np.int64), sl["ego_xyz"][:, :2].astype(float); ec = box_centres(exy, off); ecd = CO.corridor_dist(ec, P, endd)
    b = sl["dbg_bytes"].tobytes(); offs = sl["dbg_off"]; rows = []; n = 0
    for i, t in enumerate(sl["plan_now"].astype(np.int64)):
        try: dbg = pickle.loads(b[offs[i]:offs[i + 1]])
        except Exception: dbg = {}
        if "reasoning_text" not in dbg: continue
        pk = picks[n] if n < len(picks) else (None, 1.0); n += 1
        xy = sl["plan_xyz"][i, :, :2].astype(float); tt = sl["plan_t"][i].astype(np.int64)
        nf = int(np.isfinite(xy).all(1).cumprod().sum())      # finite prefix (re-drawn / re-timed plans can end early, NaN-padded)
        if nf < 34: rows.append(dict(scene=str(sl["scene_id"])[7:15], session=os.path.basename(rdir), t=int(t), n=n, pick=pk[0], k=pk[1], short=nf)); continue
        xy, tt = xy[:nf], tt[:nf]
        j0 = int(np.searchsorted(et, t)); pose_xy = exy[min(j0, len(exy) - 1)]
        st0, _, _ = HD.project(pose_xy, P, s, u); tot0 = float(np.interp(t, mt, tot_m)); lag0 = st0 - float(np.interp(t, gt_t, gs))
        try: r = CO.outcome(xy, tt, t, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Ltot / scale, lag0)
        except Exception: continue
        pc = CO.corridor_dist(box_centres(xy, off), P, endd)
        w32, w64 = (et > t) & (et <= t + 3_200_000), (et > t) & (et <= t + 6_400_000)
        rows.append(dict(scene=str(sl["scene_id"])[7:15], session=os.path.basename(rdir), t=int(t), n=n, pick=pk[0], k=pk[1], coc=str(dbg.get("reasoning_text", ""))[:90],
                         label_cexit=int(r["cexit"]), label_cmax=float(r["cmax"]), label_cost=float(r["cost"]), label_plat=float(r["p_lat"]), label_coll=int(r["coll"]),
                         plan_cmax64=float(pc.max()), now_cd=float(ecd[min(j0, len(ecd) - 1)]),
                         act_cmax32=float(ecd[w32].max()) if w32.any() else np.nan, act_cmax64=float(ecd[w64].max()) if w64.any() else np.nan))
    return rows


def main():
    roots = sys.argv[1:]; jobs = []
    for root in roots:
        pk = picks_of(root)
        for d in glob.glob(f"{root}/c*/rollouts/clipgt-*/*/"):
            d = d.rstrip("/")
            if os.path.exists(f"{d}/rollout_slim.npz"): jobs.append((d, pk.get(os.path.basename(d), [])))
    rows = []
    with ProcessPoolExecutor(16) as ex:
        for r in ex.map(one, jobs, chunksize=4): rows += r
    A = pd.DataFrame(rows); print('plans shorter than 3.3 s (not labelled), by pick:', A[A.get('short', pd.Series(np.nan, index=A.index)).notna()].pick.value_counts().to_dict() if 'short' in A else {}); A = A[A['short'].isna()] if 'short' in A else A; A.to_parquet(V + "audit/vf_drive_audit.parquet", index=False)
    print(f"{len(A)} decisions in {A.scene.nunique()} drives")
    A["lk"] = A.pick == "lk"; A["act_exit32"] = A.act_cmax32 >= 4.0; A["act_exit64"] = A.act_cmax64 >= 4.0
    for nm, m in (("lk picks", A.lk), ("Q3 kept", A.pick == "q3"), ("other picks", ~A.lk & (A.pick != "q3"))):
        x = A[m]
        print(f"{nm}: {len(x)}; label says exit within 3.2 s {x.label_cexit.mean():.1%}; actually exits within 3.2 s {x.act_exit32.mean():.1%}, within 6.4 s {x.act_exit64.mean():.1%}; "
              f"of label 'no exit': actual exit within 3.2 s {x.act_exit32[x.label_cexit == 0].mean():.1%}, 6.4 s {x.act_exit64[x.label_cexit == 0].mean():.1%}; plan itself beyond 4 m by 6.4 s {np.mean(x.plan_cmax64 >= 4):.1%}")
    A = A.sort_values(["session", "t"]); A["run"] = A.groupby("session").lk.transform(lambda s_: s_.groupby((~s_).cumsum()).cumsum())
    print("\nby consecutive lk count at the decision (1 = first lk of a run):")
    for k_ in (1, 2, 3, 4, 5):
        x = A[A.lk & (A.run == k_)] if k_ < 5 else A[A.lk & (A.run >= 5)]
        if len(x): print(f"  run {k_ if k_ < 5 else '>=5'}: {len(x)} decisions; distance to the human path now {x.now_cd.median():.2f} m (median); label cmax 3.2 s {x.label_cmax.median():.2f}; "
                         f"label exit {x.label_cexit.mean():.1%}; actual exit within 3.2 s {x.act_exit32.mean():.1%} / 6.4 s {x.act_exit64.mean():.1%}")


if __name__ == "__main__":
    main()
