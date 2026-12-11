#!/usr/bin/env python3
"""Value-function redesign step 1: learning curve on a HOLDOUT. Train
on 25 / 50 / 100 % of the development scenes (gcol + b1; b2 never used for any choice), 5 seeds each (R3: MLP 128/64, dropout 0.3,
wd 0.01, 20 epochs), score b2 with rules fixed BEFORE looking at b2: (a) mean Pareto m0.01 (as deployed), (b) all 5 members agree,
(c) lower confidence bound: mean - 1 std of the members' cost change < -0.01 and mean GT change <= 0, (d) (b) restricted to
in-distribution states (state vector within the development set's 90th-percentile distance to its 10 nearest development states).
Inputs: heads instead of scene / rear (BHx; dev heads = out-of-fold, b2 heads = final heads) and, for reference, B (scene + rear).
    python -I learning_curve_b2.py      -> RESULT_learning_curve_b2.md"""
import glob, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_learning_curve_b2.md", "w").write("\n".join(OUT) + "\n")


def main():
    torch.set_num_threads(16)
    d, keys, cols, jd, D, GD = H3.data("g3", ["geo_gcol.parquet", "geo_b1.parquet", "geo_b2.parquet"]); n, C = D.shape; avail = d["avail"]
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1", "b2")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); dev = np.where(setn != "b2")[0]; hold = np.where(setn == "b2")[0]
    files = sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")) + sorted(glob.glob("<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_*_oof.npz"))
    Hm, cov = H3.heads_matrix(keys, files, "P7"); bad = ~np.isfinite(Hm).all(1)
    for gi in range(len(H3.GROUPS)):          # missing outputs (first 2.4 s of a drive): zeros + flag, as the driver does
        o = gi * (H3.NH + 1); Hm[bad, o:o + H3.NH] = 0.0; Hm[bad, o + H3.NH] = 1.0
    Hm = np.nan_to_num(Hm)
    chosen = ["q3", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]      # the deployed list (chosen on g2 = dev); subsets() would look at b2 too
    S = [i for i, c in enumerate(cols) if c[0] in chosen or c[0] in ("lk", "go", "ts")]
    TGT = np.stack([D, GD], -1); okS = np.zeros(C, bool); okS[S] = True; M = avail & okS[None]
    scenes = np.unique(d["scene"][dev]); rng = np.random.default_rng(0); perm = rng.permutation(scenes)
    say(f"# Learning curve on the b2 holdout ({len(hold)} decisions; dev = gcol + b1, {len(dev)} decisions in {len(scenes)} scenes)\n")
    say("Realized cost change vs Q3 per b2 decision (lower is better; Q3 mean cost 0.13). Rules fixed before b2 was looked at.\n")
    say("| inputs | dev share | dev decisions | (a) mean m0.01: changed / realized | (b) all 5 agree | (c) LCB 1 sd | (d) agree + in-distribution |")
    say("|---|---|---|---|---|---|---|")
    for inp in ("BHx (heads instead of scene / rear)", "B (scene + rear, as vfg2b)"):
        P = {}
        P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"][dev], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"][dev], 32)
        import vf_features as F
        P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"][dev]]), 32)
        if inp.startswith("BHx"):
            P["scene_p"] = np.zeros_like(P["scene_p"]); P["scene_c"] = np.zeros_like(P["scene_c"]); P["rear"] = np.zeros_like(P["rear"])
        X = T.inputs(d, P, None)
        if inp.startswith("BHx"): X = np.concatenate([X, np.repeat(Hm[:, None], C, 1)], -1)
        X = X.astype(np.float32)
        Sv = X[:, jd, :X.shape[-1]]                          # state part (same for all candidates) for the in-distribution check
        for share in (0.25, 0.5, 1.0):
            use = np.isin(d["scene"], perm[:max(1, int(round(share * len(perm))))]) & (setn != "b2"); tr = np.where(use)[0]
            ms = [H3.fit_reg(X[tr], TGT[tr], M[tr], sd, 20, (128, 64), 0.3, 1e-2) for sd in range(5)]
            Pm = np.stack([T.predict(m_, X[hold]) for m_ in ms])          # (5, nh, C, 2)
            mean = Pm.mean(0); pc, pg = mean[..., 0] - mean[:, [jd], 0], mean[..., 1] - mean[:, [jd], 1]
            cs = Pm[..., 0] - Pm[:, :, [jd], 0]; sdv = cs.std(0)
            agree = np.all((cs < -0.01) & ((Pm[..., 1] - Pm[:, :, [jd], 1]) <= 0), axis=0)
            mu_s, sd_s = Sv[tr].mean(0), Sv[tr].std(0) + 1e-6; Z = (Sv - mu_s) / sd_s
            sub = Z[tr][np.random.default_rng(1).choice(len(tr), min(len(tr), 3000), replace=False)]
            def knn(A):
                out = []
                for b in range(0, len(A), 512):
                    dd = ((A[b:b + 512, None, :] - sub[None]) ** 2).sum(-1); out.append(np.sort(dd, 1)[:, 1:11].mean(1))
                return np.concatenate(out)
            thr = np.percentile(knn(Z[tr][:2000]), 90); ind = knn(Z[hold]) <= thr
            Dh, ah = D[hold], avail[hold]; rh = np.arange(len(hold))
            def score(cond):
                p = np.where((pc < 0) & (pg <= 0) & cond, pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~ah] = np.inf; q[:, jd] = 0.0
                j = q.argmin(1); j[q.min(1) > -0.01] = jd; c = Dh[rh, j]
                return f"{np.mean(j != jd):.1%} / {c.mean():+.5f} ± {c.std() / np.sqrt(len(c)):.5f}"
            say(f"| {inp} | {share:.0%} | {len(tr)} | {score(np.ones_like(agree))} | {score(agree)} | {score((pc + sdv) < -0.01)} | {score(agree & ind[:, None])} |")


if __name__ == "__main__":
    main()
