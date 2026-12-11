#!/usr/bin/env python3
"""Holdout test of the heads-input value function on b2 (D366, 10-25 11:4x): the deployed final model BHxd_R3 (trained on all of g2)
with the final DINOv3 heads' outputs on b2 frames (apply_heads_b2.py, heads trained on gcol + b1 -> b2 unseen for both), scored on
b2's open-loop labels. Configurations as in the drivers: vfg2hx (mean, Pareto m0.01, all candidates), vfg3 (+ all members agree +
collision head 0.8 + lk-only cooldown 3), A (vfg3 without pairs), B (vfg3 without pairs and lk). B_R3 (vfg2b) for reference.
    python -I holdout_b2_bhx.py HEADS_DIR     (HEADS_DIR holds h_b2_<group>_oof.npz)"""
import glob, math, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T, collision_head as CH  # noqa: E402
erf = np.vectorize(math.erf)


def load_vf(path):
    z = np.load(path, allow_pickle=True)
    P = {k: z[k].astype(np.float64) for k in ("scene_p_mu", "scene_p", "scene_c_mu", "scene_c", "rear_mu", "rear")}
    def members(X):
        out = []
        for i in range(int(z["n_models"])):
            sd = z[f"m{i}_sd"]; h = (X - z[f"m{i}_mu"]) / sd; h[:, sd <= 1e-5] = 0.0
            for j in range(3):
                h = h @ z[f"m{i}_W{j}"].T.astype(np.float64) + z[f"m{i}_b{j}"]
                if j < 2: h = 0.5 * h * (1 + erf(h / math.sqrt(2)))
            if f"m{i}_scale" in z.files: h = h * z[f"m{i}_scale"]
            out.append(h)
        return np.stack(out)
    return z, P, members


def main():
    hd = sys.argv[1]
    d3, k3, c3, j3, D3, G3 = H3.data("g3", ["geo_gcol.parquet", "geo_b1.parquet", "geo_b2.parquet"]); n3 = len(D3)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1", "b2")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(k3)
    m = np.where(TR["set"].to_numpy(object) == "b2")[0]; n = len(m)
    sub = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == n3 else v) for k, v in d3.items() if k not in ("L", "comp", "sit", "mv")}
    sub["L"] = d3["L"].iloc[m].reset_index(drop=True); sub["cols"], sub["pairs"] = d3["cols"], d3["pairs"]
    keys = [k3[i] for i in m]; D = D3[m]; avail = sub["avail"]; C = D.shape[1]; r = np.arange(n)
    Hm, cov = H3.heads_matrix(keys, sorted(glob.glob(f"{hd}/h_b2_*_oof.npz")), "P7"); print("b2 head coverage", {g: round(v, 3) for g, v in cov.items()})
    O = pd.read_parquet(V + "outcomes_b2.parquet"); Gq = pd.read_parquet(V + "geo_b2.parquet")
    OO = pd.concat([O, Gq], ignore_index=True); OO["k"] = OO.k.astype(float); OO = OO.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(sub["L"].key)
    idx = pd.MultiIndex.from_tuples([(kl[i], c[0], float(c[1])) for i in range(n) for c in c3])
    CK = OO["coll_kind"].reindex(idx).fillna("").to_numpy(object).reshape(n, C); CX = OO["cexit"].reindex(idx).to_numpy(float).reshape(n, C)
    islk = np.array([c[0] == "lk" for c in c3]); order = np.lexsort((sub["t0"], sub["sess"])); sess = sub["sess"]
    cz = np.load(V + "coll_model_g2.npz"); Fc = CH.feats(sub, c3, j3, Hm).reshape(-1, int(cz["n_feat"]))
    h = (Fc - cz["mu"]) / cz["sd"]; h = h @ cz["W0"].T + cz["b0"]; h = 0.5 * h * (1 + erf(h / math.sqrt(2))); h = h @ cz["W1"].T + cz["b1"]; h = 0.5 * h * (1 + erf(h / math.sqrt(2)))
    CP = (1 / (1 + np.exp(-(h @ cz["W2"].T + cz["b2"])[:, 0]))).reshape(n, C)
    res = []
    for lab, path, heads in (("B_R3 (vfg2b)", "vf_model_g2_B_R3.npz", False), ("BHxd_R3 (heads input)", "vf_model_g2_BHxd_R3.npz", True)):
        z, P, members = load_vf(V + path); X = T.inputs(sub, P, None)
        if heads: X = np.concatenate([X, np.repeat(Hm[:, None], C, 1)], -1)
        M = members(X.reshape(-1, X.shape[-1]).astype(np.float64)).reshape(int(z["n_models"]), n, C, -1); mean = M.mean(0)
        chosen = [str(c) for c in z["chosen"]]
        pc, pg = mean[..., 0] - mean[:, [j3], 0], mean[..., 1] - mean[:, [j3], 1]
        agree = np.all((M[..., 0] - M[:, :, [j3], 0] < -0.01) & (M[..., 1] - M[:, :, [j3], 1] <= 0), axis=0)
        cfgs = [("mean, all candidates (vfg2b / vfg2hx)", lambda c: c[0] in chosen, False)]
        if heads: cfgs += [("vfg3: agree + collision + lk cooldown 3", lambda c: c[0] in chosen, True), ("A: vfg3 without pairs", lambda c: c[0] in ("q3", "lk", "go", "ts"), True),
                           ("B: vfg3 without pairs and lk", lambda c: c[0] in ("q3", "go", "ts"), True)]
        for nm, al, st1 in cfgs:
            okS = np.array([al(c) for c in c3])
            p = np.where((pc < 0) & (pg <= 0) & (agree if st1 else True), pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~avail] = np.inf
            if st1: q[CP > 0.8] = np.inf
            q[:, j3] = 0.0; j = np.full(n, j3); cool = 0; prev = None
            for i in order:
                if sess[i] != prev: cool = 0; prev = sess[i]
                qi = q[i].copy()
                if st1 and cool > 0: qi[islk] = np.inf; cool -= 1
                k_ = int(np.argmin(qi)); k_ = k_ if qi[k_] < -0.01 else j3; j[i] = k_
                if st1 and islk[k_]: cool = 3
            c = D[r, j]; sw = j != j3
            res.append(f"| {lab} | {nm} | {sw.mean():.1%} | {np.sum(islk[j] & sw)} | {c.mean():+.5f} ± {c.std() / np.sqrt(n):.5f} | {np.sum(sw & (CK[r, j] != '') & (CK[:, j3] == ''))} | {np.sum(sw & (CX[r, j] == 1) & (CX[:, j3] == 0))} |")
    out = ["# Holdout b2 (4,628 decisions never used to train or design), deployed final models", "",
           "| model | configuration | changed | lk picks | realized vs Q3 ± SE | new overlaps | new corridor exits |", "|---|---|---|---|---|---|---|"] + res
    print("\n".join(out)); open(V + "RESULT_holdout_b2_bhx.md", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
