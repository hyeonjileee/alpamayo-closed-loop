#!/usr/bin/env python3
"""Why do <SRV>-75's head-triggered start / flow rules (cf_heads3.py, variant CD: rear danger C + depart head p > 0.5) create new collisions in
passing scenes? Re-runs cf_exact.run's loop for those scenes with a per-tick trace: rule
firing, the counterfactual car's position vs the logged car (s - s_log), speeds, the true lead / follower gaps, and whether gap keeping
(2 m + 3 m head margin + 1 s x v) cut the speed below the logged one.     python -I trace_newcoll.py"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
M = "<SCRATCH>/micro/"; sys.path.insert(0, M)
import cf_exact as C  # noqa: E402
sig = lambda x: 1 / (1 + np.exp(-x))
TAGS = {"b2": ["cl_vfg_b2", "cl_vfg_b2_rerun"], "gcol": ["cl_vfg_gcol", "cl_vfg_gcol_rerun"], "b1": ["cl_vfg_b1", "cl_vfg_b1e", "cl_vfg_b1e_rerun"]}
HF = {"b2": "<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_{g}_oof.npz", "gcol": "<SFT_ROOT>/vf_frames/dcnx_heads/h_gcol_{g}_oof.npz", "b1": "<SFT_ROOT>/vf_frames/dcnx_heads/h_b1_{g}_oof.npz"}
CASES = {"b2": ["3f4b238e", "62d7d1ea", "c9825ad1"], "b1": ["b1abc3d2"], "gcol": ["ae17d11f"]}


def heads(tag):
    def hd(g):
        z = np.load(HF[tag].format(g=g), allow_pickle=True)
        return pd.DataFrame(z["P7"][:, :7], columns=[f"{g[0]}{i}" for i in range(7)]).assign(session=z["session"].astype(str), t=z["t"].astype(np.int64))
    T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{tag}/truth.parquet").drop_duplicates(["session", "t"])[["session", "t", "ego_speed"]]
    Hd = hd("rear").merge(hd("front"), on=["session", "t"]).merge(T, on=["session", "t"], how="left")
    Rw = pd.read_parquet(C.V + f"rows_{tag}.parquet"); DEC = set(zip(Rw.session_uuid.astype(str), Rw.t0_us.astype(np.int64)))
    Hd = Hd[[k in DEC for k in zip(Hd.session, Hd.t)]].sort_values(["session", "t"])
    DP = pd.read_parquet(f"<SFT_ROOT>/vf_frames/depart_head/preds_{tag}.parquet"); DPD = dict(zip(zip(DP.session.astype(str), DP.t.astype(np.int64)), DP.p_dep))
    CC = {s_: (g.t0_us.to_numpy(np.int64), [str(x).lower() for x in g.coc]) for s_, g in Rw.sort_values("t0_us").groupby("session_uuid")}
    return {s_: g for s_, g in Hd.groupby("session")}, DPD, CC


def head_fn(g, DPD, sid):
    t = g.t.to_numpy(np.int64); ok = np.isfinite(g.r0.to_numpy()) & np.isfinite(g.f0.to_numpy())
    rc, rp = 3 * g.r6.to_numpy(), sig(g.r1.to_numpy()); fg, fc = 10 * g.f5.to_numpy(), 3 * g.f6.to_numpy(); ev = np.nan_to_num(g.ego_speed.to_numpy(), nan=0.0); ls = ev - fc
    rd = rp > 0.8; lg = np.array([DPD.get((sid, int(x)), 0.0) > 0.5 for x in t])
    def f(t_us):
        i = np.searchsorted(t, t_us, side="right") - 1
        if i < 0 or not ok[i]: return None
        return dict(rear_danger=bool(rd[i]), lead_gone=bool(lg[i]), rclose=float(rc[i]), lspeed=float(ls[i]), fgap=float(fg[i]), p_rear=float(rp[i]))
    return f


def trace(et, exy, eyaw, off, ea, tracks, coc, head):
    seg = np.linalg.norm(np.diff(exy, axis=0), axis=1); s_e = np.r_[0.0, np.cumsum(seg)]; t = (et - et[0]) / 1e6; dt = np.r_[np.diff(t), 0.1]
    v_log = np.r_[np.diff(s_e) / np.maximum(np.diff(t), 1e-3), 0.0]
    def pose(s):
        if s <= s_e[-1]: x, y = np.interp(s, s_e, exy[:, 0]), np.interp(s, s_e, exy[:, 1]); h = np.interp(s, s_e, eyaw)
        else: h = eyaw[-1]; x, y = exy[-1, 0] + (s - s_e[-1]) * np.cos(h), exy[-1, 1] + (s - s_e[-1]) * np.sin(h)
        return np.array([x, y]) + np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]]) @ off, h
    def actors(tk):
        out = []
        for at, ax, ay, a in tracks:
            if tk < at[0] or tk > at[-1]: continue
            c = np.array([np.interp(tk, at, ax[:, 0]), np.interp(tk, at, ax[:, 1])]); h = np.interp(tk, at, ay)
            j = min(max(np.searchsorted(at, tk), 1), len(at) - 1); out.append((c, h, a, (ax[j] - ax[j - 1]) / max((at[j] - at[j - 1]) / 1e6, 1e-3)))
        return out
    s, v = 0.0, v_log[0]; pre = None; rows = []; first = None
    for k in range(len(t)):
        c, h = pose(s); hv = np.array([np.cos(h), np.sin(h)]); nv = np.array([-hv[1], hv[0]]); A = actors(et[k]); lead = foll = None
        for (ca, ha, aa, va) in A:
            d = ca - c; dx, dy = float(d @ hv), float(d @ nv)
            if abs(dy) < C.LANE:
                g_ = abs(dx) - ea[0] - aa[0]
                if dx > 0 and (lead is None or g_ < lead[0]): lead = (g_, float(va @ hv))
                if dx < 0 and (foll is None or g_ < foll[0]): foll = (g_, float(va @ hv))
        hit = [C.obb(c, np.array(h), ea, ca, np.array(ha), aa) for (ca, ha, aa, va) in A]
        if pre is None: pre = [bool(x) for x in hit]
        for i_, x in enumerate(hit):
            if x and not (i_ < len(pre) and pre[i_]) and first is None:
                d = A[i_][0] - c; first = (round(t[k], 1), float(d @ hv), float(d @ nv), float(A[i_][3] @ hv))
        tgt, act, rule, cut = v_log[k], False, "", False
        gated = coc is not None and any(w in coc(et[k]) for w in C.GATE); Hh = head(et[k]) if not gated else None
        if Hh is not None:
            if v < 2 and (Hh["lead_gone"] or Hh["rear_danger"]): tgt, act, rule = (Hh["lspeed"] if Hh["lead_gone"] else v + max(Hh["rclose"], 0.0)), True, "START" + ("(lead)" if Hh["lead_gone"] else "(rear)")
            elif v >= 2 and Hh["rear_danger"] and not (Hh["fgap"] < 40 and Hh["lspeed"] < v): tgt, act, rule = min(v + max(Hh["rclose"], 0.0), v + 4.0), True, "FLOW"
        if act: tgt = max(tgt, v_log[k])
        if lead is not None and (act or s > s_e[min(k, len(s_e) - 1)] + 0.05):
            want = 2.0 + 3.0 + 1.0 * v
            if lead[0] < want: t2 = min(tgt, max(lead[1] - (want - lead[0]), 0.0)); cut = t2 < v_log[k] - 0.05; tgt = t2
        rows.append(dict(t=t[k], ds=s - s_e[min(k, len(s_e) - 1)], v=v, v_log=v_log[k], rule=rule, cut=cut, gated=gated, lead_gap=lead[0] if lead else np.nan,
                         lead_v=lead[1] if lead else np.nan, foll_gap=foll[0] if foll else np.nan, foll_v=foll[1] if foll else np.nan))
        if first is not None and t[k] > first[0] + 0.2: break
        if k == len(t) - 1: break
        v = min(tgt, v + 1.5 * dt[k]) if tgt > v else max(tgt, v - 3.0 * dt[k]); s += v * dt[k]
    return pd.DataFrame(rows), first


def main():
    for tag, cases in CASES.items():
        HS, DPD, CC = heads(tag); files = {}
        for r in TAGS[tag]:
            for f in sorted(glob.glob(f"<SFT_ROOT>/{r}/c*/rollouts/*/*/rollout_slim.npz")): files[Path(f).parts[-3]] = f
        for short in cases:
            sc = next(k for k in files if k[7:15] == short); f = files[sc]; sid = Path(f).parts[-2]; d = C.load(f)
            coc = (lambda tt, cc: (lambda t_us: cc[max(np.searchsorted(tt, t_us, side="right") - 1, 0)]))(*CC[sid]) if sid in CC else None
            Tr, first = trace(*d, coc, head_fn(HS[sid], DPD, sid))
            fired = Tr[Tr.rule != ""]
            print(f"\n=== {tag} {short}: collision {first} (t s, actor dx, dy, actor speed along us)")
            print(f"   rules fired at t = {sorted(set(np.round(fired.t, 1)))[:12]} ({sorted(set(fired.rule))}); gap keeping cut below the logged speed in {int(Tr.cut.sum())} ticks")
            w = Tr[Tr.t >= max(0, first[0] - 6)] if first else Tr.tail(40)
            for r in w.iloc[::5].itertuples():
                print(f"   t {r.t:5.1f} | ahead of logged car {r.ds:+6.2f} m | v {r.v:4.1f} (logged {r.v_log:4.1f}) | rule {r.rule:12s} cut {int(r.cut)} gated {int(r.gated)} | lead {r.lead_gap:5.1f} m @ {r.lead_v:4.1f} | follower {r.foll_gap:5.1f} m @ {r.foll_v:4.1f}")


if __name__ == "__main__":
    main()
