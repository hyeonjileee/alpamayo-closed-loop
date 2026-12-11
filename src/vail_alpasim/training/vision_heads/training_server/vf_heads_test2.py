#!/usr/bin/env python3
"""Value function with geometric candidates AND the time-aware rear / front / side heads (D349). On a combined data set (g2 = gcol + b1), out of fold (5 scene folds, 3 seeds), the same folds for:
  A  pairs x 3 k                     B  + lk / go / ts
  C  B + head outputs, time-aware (temporal_heads2.py, 7 frames over 2.4 s, out of fold)
  D  B + head outputs, latest frame only (T = 1)
Head outputs per decision (rear / front / side_left / side_right, 6 each; zeros + a 'missing' flag where a group has no frames, e.g. side
on gcol). Rules: Pareto, lambda 0.02 / 0.05; margins 0.005 / 0.01. Reported, besides realized cost change vs Q3 and the paired difference
to A: (1) the decisions with a vehicle in front / behind within 30 m, (2) SIDE CHECK: with a car beside in the left (right) lane within
10 m, the share of picks that move > 0.3 m toward that side at 3.2 s (vs the Q3 plan), (3) GO CHECK: stopped decisions (go exists) with the
lead within 20 m standing (< 0.5 m/s) vs moving (> 1 m/s): the share of go picks.
    python -I vf_heads_test2.py --tag g2 --geo vf/geo_g2.parquet --heads 'DIR/RESULT_th2_*_oof.npz' --truth DIR1 DIR2 [--seeds 3]"""
import argparse, glob, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T, vf_train_geo as VG  # noqa: E402
GROUPS = ("rear", "front", "side_left", "side_right")
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + f"RESULT_vf_heads2_{TAG[0]}.md", "w").write("\n".join(OUT) + "\n")


TAG = [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--geo", required=True); ap.add_argument("--heads", required=True)
    ap.add_argument("--truth", nargs="+", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=60); a = ap.parse_args()
    TAG[0] = a.tag; torch.set_num_threads(16)
    VG.TAG[0] = a.tag + "_h2"
    d = VG.build_geo(a.tag, a.geo); n = len(d["Y"]); cols = d["cols"]; jd = cols.index(T.DEFAULT); avail = d["avail"]
    keys = [(str(s_), int(t_)) for s_, t_ in zip(d["sess"], d["t0"].astype(np.int64))]
    # head outputs (out of fold) per decision
    HF = {}
    for f in glob.glob(a.heads):
        g = next((x for x in GROUPS if f.endswith(f"_{x}_oof.npz")), None)
        if g is None: continue
        z = np.load(f, allow_pickle=True); p7, p1, ss, tt = z["P7"], z["P1"], z["session"], z["t"]
        HF.setdefault(g, {}).update({(str(s), int(t)): (p7[i], p1[i]) for i, (s, t) in enumerate(zip(ss, tt))})
    H7 = np.zeros((n, 4 * 7), np.float32); H1 = np.zeros((n, 4 * 7), np.float32)
    for gi, g in enumerate(GROUPS):
        for i, k in enumerate(keys):
            v = HF.get(g, {}).get(k)
            if v is None: H7[i, gi * 7 + 6] = H1[i, gi * 7 + 6] = 1.0          # missing flag
            else: H7[i, gi * 7:gi * 7 + 6], H1[i, gi * 7:gi * 7 + 6] = v[0], v[1]
    TR = pd.concat([pd.read_parquet(f"{x}/truth.parquet") for x in a.truth]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    say(f"# Value function + geometric candidates + time-aware heads ({a.tag}: {n} decisions; head coverage " +
        ", ".join(f"{g} {np.mean(H7[:, gi * 7 + 6] == 0):.0%}" for gi, g in enumerate(GROUPS)) + f"; truth for {TR.rear_gap.notna().mean():.0%})")
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
    X = T.inputs(d, P, None); C = X.shape[1]
    D = d["Y"] - d["Y"][:, [jd]]; GTv = d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"]); TGT = np.stack([D, GTv - GTv[:, [jd]]], -1)
    chosen, _, _ = T.choose_pairs(d["Y"][:, :C - 9], cols[:C - 9], d["pairs"][:-3])
    SA = [i for i, c in enumerate(cols) if c[0] in chosen]; SB = SA + [i for i, c in enumerate(cols) if c[0] in VG.TYPES]
    folds = list(T.group_folds(d["scene"], 5)); oofs = {}
    variants = {"A pairs": (X, SA), "B + geometric": (X, SB),
                "C B + heads (time-aware)": (np.concatenate([X, np.repeat(H7[:, None], C, 1)], -1), SB),
                "D B + heads (latest frame)": (np.concatenate([X, np.repeat(H1[:, None], C, 1)], -1), SB)}
    for name, (Xv, S) in variants.items():
        cm = np.zeros(C, bool); cm[S] = True; M = avail & cm; oof = np.zeros(TGT.shape)
        for tr, te in folds:
            oof[te] = np.mean([T.predict(VG.fit_masked(Xv[tr].astype(np.float32), TGT[tr], M[tr], sd, a.epochs), Xv[te].astype(np.float32)) for sd in range(a.seeds)], 0)
        oofs[name] = (oof, S); print("done", name, flush=True)
    r = np.arange(n)
    gy = d["G"][:, :, F.GEO.index(32), 1]; dgy = gy - gy[:, [jd]]           # sideways at 3.2 s vs the Q3 plan (left +)
    lead_in, rear_in = TR.front_gap.to_numpy(float) < 30, TR.rear_gap.to_numpy(float) < 30
    lo = np.abs(TR.left_dx.to_numpy(float)) < 10 if "left_dx" in TR else np.zeros(n, bool); ro = np.abs(TR.right_dx.to_numpy(float)) < 10 if "right_dx" in TR else np.zeros(n, bool)
    go_ok = avail[:, cols.index(("go", 1.0))]; fs = TR.front_speed.to_numpy(float); fg = TR.front_gap.to_numpy(float)
    stand = go_ok & (fg < 20) & (fs < 0.5); moving = go_ok & (fg < 20) & (fs > 1.0)
    say(f"subsets: lead within 30 m {lead_in.sum()}, follower within 30 m {rear_in.sum()}, left lane occupied (10 m) {lo.sum()}, right {ro.sum()}; "
        f"stopped with go: lead standing {stand.sum()}, lead moving {moving.sum()}")
    say(); say("| variant | rule | margin | changed | realized ± SE | vs A ± SE | lead present | follower present | moves toward occupied left / right side | go picked: lead standing / moving | lk / go / ts picks |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in (0.005, 0.01):
        for rule in ("pareto", "lambda 0.02", "lambda 0.05"):
            picks = {}
            for name, (oof, S) in oofs.items():
                pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
                p = np.where((pc < 0) & (pg <= 0), pc, np.inf) if rule == "pareto" else pc + float(rule.split()[1]) * pg
                q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[:, jd] = 0.0
                j = q.argmin(1); j[q.min(1) > -m] = jd; picks[name] = j
            for name, j in picks.items():
                g = D[r, j]; dd = g - D[r, picks["A pairs"]]; typ = np.array([cols[x][0] for x in j])
                tl = np.mean(dgy[lo, :][np.arange(lo.sum()), j[lo]] > 0.3) if lo.any() else np.nan
                trr = np.mean(dgy[ro, :][np.arange(ro.sum()), j[ro]] < -0.3) if ro.any() else np.nan
                gs = np.mean(typ[stand] == "go") if stand.any() else np.nan; gm = np.mean(typ[moving] == "go") if moving.any() else np.nan
                say(f"| {name} | {rule} | {m} | {np.mean(j != jd):.1%} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | {dd.mean():+.4f} ± {dd.std() / np.sqrt(n):.4f} | "
                    f"{g[lead_in].mean():+.4f} | {g[rear_in].mean():+.4f} | {tl:.1%} / {trr:.1%} | {gs:.1%} / {gm:.1%} | {np.sum(typ == 'lk')} / {np.sum(typ == 'go')} / {np.sum(typ == 'ts')} |")


if __name__ == "__main__":
    main()
