#!/usr/bin/env python3
"""Front / side camera grids for the value function. Same protocol as simplify_b2.py: trained on dev (gcol + b1), 10 seeds each
(R3), scored ONCE on the b2 holdout with the rules fixed beforehand (mean Pareto m0.01; all members agree), shape + speed candidates.
Camera grids = cam_grid_embed.py (rear_embed's encoding, latest frame): front = front_wide grid (3072) PCA 32, side = cross_left +
cross_right grids (6144) PCA 32, both fit on dev. All variants without the 3-decision history (B-nohist):
  ref      B-nohist: scene 32+32 + rear grid 32
  cam      scene vector -> front + side grids (the user's variant: camera grids only, no VLM hidden), + rear grid
  +cam     B-nohist + front + side grids
  +front   B-nohist + front grid
  +side    B-nohist + side grids
    python -I grids_b2.py      -> RESULT_grids_b2.md"""
import os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_grids_b2.md", "w").write("\n".join(OUT) + "\n")


def cluster_se(x, g):
    """SE of mean(x) with decisions of one scene as one cluster"""
    r = pd.Series(x - x.mean()).groupby(g).sum().to_numpy(); G = len(r)
    return float(np.sqrt((r ** 2).sum() * G / max(G - 1, 1)) / len(x))


def main():
    torch.set_num_threads(int(os.environ.get("NT", "12")))
    d, keys, cols, jd, D, GD = H3.data("g3", ["geo_gcol.parquet", "geo_b1.parquet", "geo_b2.parquet"]); n, C = D.shape; avail = d["avail"]
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1", "b2")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); dev = np.where(setn != "b2")[0]; hold = np.where(setn == "b2")[0]; scene = d["scene"]
    # camera grids, aligned to the decisions by rows key
    Z = [np.load(V + f"fsgrid_{t}.npz", allow_pickle=True) for t in ("gcol", "b1", "b2")]; where = {}
    for zi, z in enumerate(Z):
        for i, (k, o) in enumerate(zip(z["key"], z["ok"])):
            if o: where[k] = (zi, i)
    grids = [z["grid"] for z in Z]; G3 = np.zeros((n, 3, 3072), np.float32); okc = np.zeros(n, bool)      # decompress each file once
    for r, k in enumerate(d["L"].key):
        if k in where: zi, i = where[k]; G3[r] = grids[zi][i]; okc[r] = True
    blocks = {"front": G3[:, 0], "side": G3[:, 1:].reshape(n, -1)}; cam = {}
    for nm, Xb in blocks.items():
        fit = dev[okc[dev]]; mu, Vt, ev = T.pca(Xb[fit].astype(np.float64), 32)
        cam[nm] = np.where(okc[:, None], (Xb - mu) @ Vt.T, 0.0).astype(np.float32)
        print(f"{nm}: PCA 32 explains {ev:.2f} of the dev variance", flush=True)
    chosen = ["q3", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S = [i for i, c in enumerate(cols) if c[0] in chosen or c[0] in ("lk", "go", "ts")]
    okS = np.zeros(C, bool); okS[S] = True; M = avail & okS[None]; TGT = np.stack([D, GD], -1)

    def pick(Pm, rows, rule):
        mean = Pm.mean(0); pc, pg = mean[..., 0] - mean[:, [jd], 0], mean[..., 1] - mean[:, [jd], 1]
        cond = np.ones(pc.shape, bool) if rule == "mean" else np.all(((Pm[..., 0] - Pm[:, :, [jd], 0]) < -0.01) & ((Pm[..., 1] - Pm[:, :, [jd], 1]) <= 0), axis=0)
        p = np.where((pc < 0) & (pg <= 0) & cond, pc, np.inf); q = np.full_like(p, np.inf); q[:, okS] = p[:, okS]; q[~avail[rows]] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -0.01] = jd
        return j, D[rows][np.arange(len(rows)), j]

    def fmt(j, c, rows):
        return f"{np.mean(j != jd):.1%} / {c.mean():+.5f} ± {cluster_se(c, scene[rows]):.5f}"

    P0 = {}; P0["scene_p_mu"], P0["scene_p"], _ = T.pca(d["hid_p"][dev], 32); P0["scene_c_mu"], P0["scene_c"], _ = T.pca(d["hid_c"][dev], 32)
    P0["rear_mu"], P0["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"][dev]]), 32)
    s0, comp = F.state_vector(d["gate"][0], d["hist"][0], d["hid_p"][0], d["hid_c"][0], d["rear"][0], P0)
    hlen = F.NHIST * (len(comp) + len(F.action_vector(0, 1.0, len(d["pairs"]))) + 1)
    base = Y0 = float(np.nanmean(d["Y"][hold, jd]))
    say("# Front / side camera grids in the value function: trained on dev (gcol + b1), 10 seeds each, scored once on the b2 holdout\n")
    say(f"b2: {len(hold)} decisions in {len(set(scene[hold]))} scenes; always keeping Q3 realizes an expected scene-score loss of {base:.4f} per decision "
        f"(the baseline; lower is better). Cells: share of decisions changed / realized change vs Q3 ± SE (scene-clustered). Camera grids found for "
        f"{okc[dev].mean():.1%} of dev and {okc[hold].mean():.1%} of b2 decisions.\n")
    say("| variant | inputs (non-constant) | b2 mean rule | b2 all-agree | b2 vs ref (mean rule, paired) | seeds 0-4 / 5-9 ensembles (b2, mean rule) | dev in-sample (mean rule) |")
    say("|---|---|---|---|---|---|---|")
    ref_c = None; Xs = {}
    for nm, scene_on, add in (("ref", True, ()), ("cam", False, ("front", "side")), ("+cam", True, ("front", "side")),
                              ("+front", True, ("front",)), ("+side", True, ("side",))):
        if scene_on not in Xs:
            P = dict(P0)
            if not scene_on: P["scene_p"] = np.zeros_like(P["scene_p"]); P["scene_c"] = np.zeros_like(P["scene_c"])
            X = T.inputs(d, P, None); X[:, :, len(s0):len(s0) + hlen] = 0.0; Xs[scene_on] = X.astype(np.float32)
        X = Xs[scene_on]
        if add: X = np.concatenate([X] + [np.repeat(cam[b][:, None], C, 1) for b in add], -1)
        nvar = int((X[dev].reshape(-1, X.shape[-1]).std(0) > 1e-6).sum())
        Xd = X[dev]; models = [H3.fit_reg(Xd, TGT[dev], M[dev], sd, 20, (128, 64), 0.3, 1e-2) for sd in range(10)]
        Ph = np.stack([T.predict(m, X[hold]) for m in models]); Pd = np.stack([T.predict(m, Xd) for m in models])
        jm, cm = pick(Ph, hold, "mean"); ja, ca = pick(Ph, hold, "agree")
        if ref_c is None: ref_c = cm
        dlt = cm - ref_c; vs = "—" if nm == "ref" else f"{dlt.mean():+.5f} ± {cluster_se(dlt, scene[hold]):.5f}"
        halves = " / ".join(f"{pick(Ph[s:s + 5], hold, 'mean')[1].mean():+.5f}" for s in (0, 5))
        jd_, cd_ = pick(Pd, dev, "mean")
        say(f"| {nm} | {nvar} | {fmt(jm, cm, hold)} | {fmt(ja, ca, hold)} | {vs} | {halves} | {fmt(jd_, cd_, dev)} |")
        del X, Xd, models, Ph, Pd
    say(f"\nb2 has been scored by many designs today (selection by repeated looks); a winner here needs a second holdout before it counts. Baseline loss {Y0:.4f}.")


if __name__ == "__main__":
    main()
