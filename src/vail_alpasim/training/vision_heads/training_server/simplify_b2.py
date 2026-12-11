#!/usr/bin/env python3
"""Value-function redesign step 2: simpler inputs, trained on dev (gcol + b1),
10 seeds each (R3), scored ONCE on the b2 holdout with the rules fixed beforehand (mean Pareto m0.01; all members agree). Variants
(blocks dropped = constant 0, which the driver also zeroes, so a final model stays loadable):
  B          scene 32+32 + rear grid 32 + 3-decision history (as vfg2b)
  B-nohist   B without the history block
  S8H        scene 8+8 + heads (no rear grid), no history
  S8H+hist   scene 8+8 + heads, with history
  S32H       scene 32+32 + heads, no history
    python -I simplify_b2.py      -> RESULT_simplify_b2.md"""
import glob, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_simplify_b2.md", "w").write("\n".join(OUT) + "\n")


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
        agree = np.all(((Pm[..., 0] - Pm[:, :, [jd], 0]) < -0.01) & ((Pm[..., 1] - Pm[:, :, [jd], 1]) <= 0), axis=0); out = []
        for cond in (np.ones_like(agree), agree):
            p = np.where((pc < 0) & (pg <= 0) & cond, pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~ah] = np.inf; q[:, jd] = 0.0
            j = q.argmin(1); j[q.min(1) > -0.01] = jd; c = Dh[rh, j]; out.append(f"{np.mean(j != jd):.1%} / {c.mean():+.5f} ± {c.std() / np.sqrt(len(c)):.5f}")
        return out
    # where the history block sits in X = [state, history, candidate]
    P0 = {}; P0["scene_p_mu"], P0["scene_p"], _ = T.pca(d["hid_p"][dev], 32); P0["scene_c_mu"], P0["scene_c"], _ = T.pca(d["hid_c"][dev], 32)
    P0["rear_mu"], P0["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"][dev]]), 32)
    say("# Simpler inputs, trained on dev (gcol + b1), 10 seeds each, scored once on the b2 holdout\n")
    say("| variant | inputs (non-constant) | mean rule: changed / realized ± SE | all-agree: changed / realized ± SE |"); say("|---|---|---|---|")
    for nm, ns, rear, heads, hist in (("B", 32, True, False, True), ("B-nohist", 32, True, False, False), ("S8H", 8, False, True, False),
                                      ("S8H+hist", 8, False, True, True), ("S32H", 32, False, True, False)):
        P = dict(P0)
        if ns != 32:
            P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"][dev], ns); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"][dev], ns)
        if not rear: P["rear"] = np.zeros_like(P["rear"])
        X = T.inputs(d, P, None)
        s0, comp = F.state_vector(d["gate"][0], d["hist"][0], d["hid_p"][0], d["hid_c"][0], d["rear"][0], P)
        npairs = len(d["pairs"]); alen = len(F.action_vector(0, 1.0, npairs)); hlen = F.NHIST * (len(comp) + alen + 1)
        if not hist: X[:, :, len(s0):len(s0) + hlen] = 0.0
        if heads: X = np.concatenate([X, np.repeat(Hm[:, None], C, 1)], -1)
        X = X.astype(np.float32); nvar = int((X[dev].reshape(-1, X.shape[-1]).std(0) > 1e-6).sum())
        preds = np.stack([T.predict(H3.fit_reg(X[dev], TGT[dev], M[dev], sd, 20, (128, 64), 0.3, 1e-2), X[hold]) for sd in range(10)])
        a, b = score(preds)
        say(f"| {nm} | {nvar} | {a} | {b} |")


if __name__ == "__main__":
    main()
