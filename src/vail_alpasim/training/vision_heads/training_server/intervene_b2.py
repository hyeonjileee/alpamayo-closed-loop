#!/usr/bin/env python3
"""Value-function redesign test: INTERVENTION policy - keep Q3 unless a failure detector says
Q3's own plan is about to fail (front / side overlap or corridor exit within 3.2 s, or p_rear > 0.3), then let the value function pick.
Holdout b2 showed the deployed value functions gain where Q3 fails (-0.053 / -0.021 per decision) and lose where it is fine (+0.006 /
+0.004). Detector (decision level, runtime inputs only): the 32 head outputs, Q3's guarded plan points and route features, ego speed /
accel, the gate entries (CoC words, perplexity, nav), the value function's own predicted cost of Q3's plan. MLP 64-32 trained on dev
(gcol + b1) with scene folds -> out-of-fold P on dev -> threshold chosen on dev (best dev intervention gain with the dev out-of-fold
value-function picks) -> final detector on all dev -> b2 once.
    python -I intervene_b2.py      -> RESULT_intervene_b2.md"""
import glob, math, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T, holdout_b2_bhx as HB, collision_head as CH  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_intervene_b2.md", "w").write("\n".join(OUT) + "\n")


def main():
    torch.set_num_threads(16)
    d, keys, cols, jd, D, GD = H3.data("g3", ["geo_gcol.parquet", "geo_b1.parquet", "geo_b2.parquet"]); n, C = D.shape; avail = d["avail"]; r = np.arange(n)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1", "b2")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); dev = np.where(setn != "b2")[0]; hold = np.where(setn == "b2")[0]
    files = sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")) + sorted(glob.glob("<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_*_oof.npz"))
    Hm, _ = H3.heads_matrix(keys, files, "P7"); bad = ~np.isfinite(Hm).all(1)
    for gi in range(len(H3.GROUPS)):
        o = gi * (H3.NH + 1); Hm[bad, o:o + H3.NH] = 0.0; Hm[bad, o + H3.NH] = 1.0
    Hm = np.nan_to_num(Hm)
    O = pd.concat([pd.read_parquet(V + f"outcomes_{t}.parquet") for t in ("gcol", "b1", "b2")] + [pd.read_parquet(V + f"geo_{t}.parquet") for t in ("gcol", "b1", "b2")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(d["L"].key)
    qi = pd.MultiIndex.from_tuples([(k, "q3", 1.0) for k in kl])
    ck, cx, pr = O["coll_kind"].reindex(qi).fillna("").to_numpy(object), O["cexit"].reindex(qi).to_numpy(float), O["p_rear"].reindex(qi).to_numpy(float)
    y = (np.isin(ck, ["front", "side"]) | (cx == 1) | (pr > 0.3)).astype(np.float32)
    S = [i for i, c in enumerate(cols) if c[0] in ("q3", "2|2", "0.25|0.25", "0.25|2", "2|0.25", "lk", "go", "ts")]; okS = np.zeros(C, bool); okS[S] = True
    say(f"# Intervention policy (act only when Q3's plan is predicted to fail), dev = gcol + b1 ({len(dev)}), holdout = b2 ({len(hold)})\n")
    say(f"Q3 'fails' (front/side overlap, corridor exit within 3.2 s, or p_rear > 0.3): dev {y[dev].mean():.1%}, b2 {y[hold].mean():.1%}\n")
    for lab, oofname, path, heads in (("B_R3 (vfg2b)", "oof3_g2_B_R3.npz", "vf_model_g2_B_R3.npz", False), ("BHxd_R3 (heads input)", "oof3_g2_BHxd_R3.npz", "vf_model_g2_BHxd_R3.npz", True)):
        # value-function predictions: dev = out-of-fold (g2 runs, keys mapped), b2 = the deployed final model
        zo = np.load(V + oofname, allow_pickle=True); d2keys = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"])[1]
        kpos = {k: i for i, k in enumerate(keys)}; pos2 = np.array([kpos[k] for k in d2keys])
        PRD = np.full((n, C, 2), np.nan); PRD[pos2] = zo["oof"]
        zf, P, members = HB.load_vf(V + path)
        subm = hold; sub = {k: (v[subm] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items() if k not in ("L", "comp", "sit", "mv")}
        sub["L"] = d["L"].iloc[subm].reset_index(drop=True); sub["cols"], sub["pairs"] = d["cols"], d["pairs"]
        X = T.inputs(sub, P, None)
        if heads: X = np.concatenate([X, np.repeat(Hm[subm][:, None], C, 1)], -1)
        PRD[hold] = members(X.reshape(-1, X.shape[-1]).astype(np.float64)).reshape(int(zf["n_models"]), len(hold), C, -1).mean(0)
        pc, pg = PRD[..., 0] - PRD[:, [jd], 0], PRD[..., 1] - PRD[:, [jd], 1]
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~avail] = np.inf; q[:, jd] = 0.0
        jv = q.argmin(1); jv[q.min(1) > -0.01] = jd; real = D[r, jv]             # value-function pick and its realized change, every decision
        # detector features (runtime): heads, Q3 plan points + route features, gate entries, the value function's predicted Q3 cost
        Fd = np.concatenate([Hm, d["G"][:, jd].reshape(n, -1), d["RF"][:, jd], d["gate"], PRD[:, jd, :1]], 1).astype(np.float32); Fd = np.nan_to_num(Fd)
        Pdev = np.full(n, np.nan)
        for tr, te in T.group_folds(d["scene"][dev], 5):
            m_ = CH.fit(Fd[dev[tr]], y[dev[tr]], seed=0, epochs=20); Pdev[dev[te]] = CH.predict(m_, Fd[dev[te]])
        ths = np.quantile(Pdev[dev], [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98])
        gains = [np.mean(np.where(Pdev[dev] > th, real[dev], 0.0)) for th in ths]; tb = int(np.argmin(gains)); th = ths[tb]
        mf = CH.fit(Fd[dev], y[dev], seed=0, epochs=20); Ph = CH.predict(mf, Fd[hold])
        yh, ph = y[hold].astype(bool), Ph; rk = np.argsort(np.argsort(ph)); auc = (rk[yh].sum() - yh.sum() * (yh.sum() - 1) / 2) / (yh.sum() * (~yh).sum())
        act = Ph > th; gh = np.where(act, real[hold], 0.0)
        say(f"## {lab}")
        say(f"- detector out-of-fold on dev, threshold chosen on dev: P > {th:.3f} (acts on {np.mean(Pdev[dev] > th):.1%} of dev decisions, dev gain {gains[tb]:+.5f}); b2 AUC {auc:.3f}")
        say(f"- b2 HOLDOUT: deployed rule (switch whenever the value function wants) {real[hold].mean():+.5f} ± {real[hold].std() / np.sqrt(len(hold)):.5f}, switches {np.mean(jv[hold] != jd):.1%}")
        say(f"- b2 HOLDOUT: intervention policy {gh.mean():+.5f} ± {gh.std() / np.sqrt(len(hold)):.5f}; acts on {act.mean():.1%}, switches {np.mean(act & (jv[hold] != jd)):.1%}; "
            f"of the acted decisions {yh[act].mean():.0%} were true Q3 failures (recall {act[yh].mean():.0%})")
        say(f"- (upper bound with a perfect detector: {np.mean(np.where(yh, real[hold], 0.0)):+.5f})\n")
        for qn, qq in (("top 6.3 % (= dev failure rate)", 1 - y[dev].mean()), ("top 10 %", 0.90)):     # 10-25 12:3x: rates fixed BEFORE looking at b2
            thq = np.quantile(Pdev[dev], qq); actq = Ph > thq; gq = np.where(actq, real[hold], 0.0)
            say(f"- b2 HOLDOUT, a-priori rate {qn}: {gq.mean():+.5f} ± {gq.std() / np.sqrt(len(hold)):.5f}; acts on {actq.mean():.1%}, switches {np.mean(actq & (jv[hold] != jd)):.1%}, "
                f"precision {yh[actq].mean():.0%}, recall {actq[yh].mean():.0%}; dev gain at that rate {np.mean(np.where(Pdev[dev] > thq, real[dev], 0.0)):+.5f}")
        say()


if __name__ == "__main__":
    main()
