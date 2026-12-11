#!/usr/bin/env python3
"""How much does the b2 holdout result move between ensembles trained the same way? (10-25 12:3x: the deployed 3-seed B_R3 scored
-0.00003 on b2, a fresh 5-seed B on the same dev data -0.0025.) B inputs (scene + rear PCA fit on dev = gcol + b1), R3, 15 seeds;
b2 scored for the three disjoint 5-seed ensembles (seeds 0-4, 5-9, 10-14), the 15-member ensemble, and each single seed, with the
deployed rule (mean Pareto m0.01) and the all-members-agree rule. Also B + heads (scene kept, rear grid replaced by heads = BHs).
    python -I ensemble_spread_b2.py      -> RESULT_ensemble_spread_b2.md"""
import glob, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_ensemble_spread_b2.md", "w").write("\n".join(OUT) + "\n")


def main():
    torch.set_num_threads(16)
    d, keys, cols, jd, D, GD = H3.data("g3", ["geo_gcol.parquet", "geo_b1.parquet", "geo_b2.parquet"]); n, C = D.shape; avail = d["avail"]
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1", "b2")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); dev = np.where(setn != "b2")[0]; hold = np.where(setn == "b2")[0]
    files = sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")) + sorted(glob.glob("<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_*_oof.npz"))
    Hm, _ = H3.heads_matrix(keys, files, "P7"); bad = ~np.isfinite(Hm).all(1)
    for gi in range(4): o = gi * 8; Hm[bad, o:o + 7] = 0.0; Hm[bad, o + 7] = 1.0
    Hm = np.nan_to_num(Hm)
    chosen = ["q3", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S = [i for i, c in enumerate(cols) if c[0] in chosen or c[0] in ("lk", "go", "ts")]
    okS = np.zeros(C, bool); okS[S] = True; M = avail & okS[None]; TGT = np.stack([D, GD], -1); Dh, ah, rh = D[hold], avail[hold], np.arange(len(hold))
    def score(Pm):
        mean = Pm.mean(0); pc, pg = mean[..., 0] - mean[:, [jd], 0], mean[..., 1] - mean[:, [jd], 1]
        agree = np.all(((Pm[..., 0] - Pm[:, :, [jd], 0]) < -0.01) & ((Pm[..., 1] - Pm[:, :, [jd], 1]) <= 0), axis=0)
        out = []
        for cond in (np.ones_like(agree), agree):
            p = np.where((pc < 0) & (pg <= 0) & cond, pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~ah] = np.inf; q[:, jd] = 0.0
            j = q.argmin(1); j[q.min(1) > -0.01] = jd; c = Dh[rh, j]; out.append((np.mean(j != jd), c.mean(), c.std() / np.sqrt(len(c))))
        return out
    say("# Ensemble-to-ensemble spread of the b2 holdout result (dev = gcol + b1, R3, same recipe)\n")
    for inp in ("B (scene + rear)", "BHs (scene + heads, rear grid replaced)"):
        P = {}
        P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"][dev], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"][dev], 32)
        P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"][dev]]), 32)
        if inp.startswith("BHs"): P["rear"] = np.zeros_like(P["rear"])
        X = T.inputs(d, P, None)
        if inp.startswith("BHs"): X = np.concatenate([X, np.repeat(Hm[:, None], C, 1)], -1)
        X = X.astype(np.float32)
        preds = []
        for sd in range(15):
            m_ = H3.fit_reg(X[dev], TGT[dev], M[dev], sd, 20, (128, 64), 0.3, 1e-2); preds.append(T.predict(m_, X[hold]))
            print(f"{inp}: seed {sd} done", flush=True)
        preds = np.stack(preds)
        say(f"## {inp}\n"); say("| ensemble | mean rule: changed / realized ± SE | all-agree rule: changed / realized ± SE |"); say("|---|---|---|")
        for nm, sel in (("seeds 0-4", range(0, 5)), ("seeds 5-9", range(5, 10)), ("seeds 10-14", range(10, 15)), ("all 15", range(15)), ("seeds 0-2 (3 members, as deployed)", range(0, 3))):
            a, b = score(preds[list(sel)])
            say(f"| {nm} | {a[0]:.1%} / {a[1]:+.5f} ± {a[2]:.5f} | {b[0]:.1%} / {b[1]:+.5f} ± {b[2]:.5f} |")
        singles = [score(preds[[s]])[0][1] for s in range(15)]
        say(f"\nsingle models (mean rule): median {np.median(singles):+.5f}, range {min(singles):+.5f} .. {max(singles):+.5f}\n")


if __name__ == "__main__":
    main()
