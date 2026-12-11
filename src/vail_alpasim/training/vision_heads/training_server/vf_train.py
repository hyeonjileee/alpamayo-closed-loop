#!/usr/bin/env python3
"""Value function, round 0 (D312-D314): pick (w pair, k) per decision by the expected scene-score loss of the plan that would be sent.

Data: every decision tick of our own closed-loop drives (w05: G1 225, guard v4, w fixed 0.5|0.5 - the Q3-like control), consecutive
per drive. Per decision and per candidate (25 pairs x k 0.95 / 1.0 / 1.05): cost from cand_outcomes.py (guard applied, logged actor
boxes, event risks fitted on 2,747 G1 drives, score rule). Inputs: vf_features.py (state + history of 3 decisions + guarded candidate).
  1. pair set: starting from the default 0.5|0.5, add the pair that lowers the mean oracle cost most (with the 3 k), up to 5
  2. model: MLP 256-128 (GELU, ensemble of seeds) on cost - cost(default), 5-fold CV grouped by scene (out of fold)
  3. pick: argmin of the predicted change over the 5 pairs x 3 k with the default fixed at 0; switch only when the best predicted change
     is below -margin. Reported per margin: realized cost change (true labels) vs the oracle, how often the pick changes, risk terms
     and in-window overlaps of the picks vs the default, and the same on the states that matter (oracle gain > 0.02)
Writes vf/vf_model.npz (weights, PCA, pair set, k grid, margin) and RESULT_vf.md.
    python -I vf_train.py [--tag w05] [--seeds 5]"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F  # noqa: E402
OUT = []
KS = (0.95, 1.0, 1.05)
# the default pair the value function departs from (D322): vf/DEFAULT_PAIR overrides 0.5|0.5 (val182: w 0.25 fixed 0.8498 vs w 0.5 0.8230)
_DP = os.environ.get("JM_VF_DEFAULT") or (Path(V + "DEFAULT_PAIR").read_text().strip() if Path(V + "DEFAULT_PAIR").exists() else "0.5|0.5")   # env: tests only
DEFAULT = (_DP, 1.0)
USE_ROUTE = os.environ.get("JM_VF_ROUTE", "0") == "1"    # D318: route-relative candidate entries; off by default (w05 CV -0.0013 with vs -0.0020 without)


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_vf.md", "w").write("\n".join(OUT) + "\n")


def group_folds(groups, k, seed=0):
    """k folds of whole scenes (no scene in two folds)"""
    u = np.unique(groups); np.random.default_rng(seed).shuffle(u)
    for part in np.array_split(u, k):
        te = np.isin(groups, part); yield np.where(~te)[0], np.where(te)[0]


def pca(X, n):
    mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu.astype(np.float32), Vt[:n].astype(np.float32), float((S[:n] ** 2).sum() / (S ** 2).sum())


def build(tag):
    L = pd.read_parquet(V + f"label10_{tag}.parquet"); Z = np.load(V + f"label10_{tag}.npz"); pairs = [str(p) for p in Z["pairs"]]
    O = pd.read_parquet(V + f"outcomes_{tag}.parquet"); RE = np.load(V + f"rear_{tag}.npz", allow_pickle=True)
    if (O.pair == "q3").any(): pairs = pairs + ["q3"]          # D325: Q3's own plan as a candidate (G1 225 hyb gv4 drives)
    R = pd.read_parquet(V + f"rows_{tag}.parquet").set_index("key")
    keep = L.key.isin(set(O.key)) & L.key.isin(set(RE["key"][RE["ok"]]))
    idx = np.where(keep)[0]; L = L.iloc[idx].reset_index(drop=True)
    import gate_features as GF
    gate_cols = ["f_" + c for c in F.gate_names(GF._RX.keys())]      # candidate-independent state entries only (vf_features.gate_names)
    rpos = {k: i for i, k in enumerate(RE["key"])}; rear = RE["grid"][[rpos[k] for k in L.key]][:, :, :1].astype(np.float32)   # latest frame grid (vf_features.rear_raw)
    hid_p = Z["hid_prompt_last"][idx].astype(np.float32); hid_c = Z["hid_coc_last"][idx].astype(np.float32); hist = Z["history"][idx]
    cols = [(p, k) for p in pairs for k in KS]; ci = {c: i for i, c in enumerate(cols)}
    O = O[O.key.isin(set(L.key))]; kpos = {k: i for i, k in enumerate(L.key)}
    n, C = len(L), len(cols)
    Y = np.full((n, C), np.nan); G = np.full((n, C, len(F.GEO), 2), np.nan); comp = {c: np.full((n, C), np.nan) for c in ("p_front", "p_rear", "p_lat", "p_partial", "coll", "adv") + (("gt_lat", "gt_lon") if "gt_lat" in O else ())}
    r_i = O.key.map(kpos).to_numpy(); c_i = np.array([ci[(p, float(k))] for p, k in zip(O.pair, O.k)])
    Y[r_i, c_i] = O.cost.to_numpy()
    for j, h in enumerate(F.GEO):
        G[r_i, c_i, j, 0] = O[f"gx_{h}"].to_numpy(); G[r_i, c_i, j, 1] = O[f"gy_{h}"].to_numpy()
    for c in comp: comp[c][r_i, c_i] = O[c].astype(float).to_numpy()
    RFv = np.zeros((n, C, F.NROUTE))                         # D318 route-relative candidate entries (zeros if the outcomes predate them)
    if "rf_0" in O:
        for q_ in range(F.NROUTE): RFv[r_i, c_i, q_] = O[f"rf_{q_}"].to_numpy()
    ok = np.isfinite(Y).all(1)
    sess = R.loc[L.key, "session_uuid"].to_numpy(); t0 = L.t0_us.to_numpy(); scene = L.scene_id.to_numpy()
    ex_p = R.loc[L.key, "exec_pair"].fillna("0.5|0.5").to_numpy() if "exec_pair" in R else np.full(len(L), "0.5|0.5", object)
    ex_k = R.loc[L.key, "exec_k"].fillna(1.0).to_numpy(float) if "exec_k" in R else np.ones(len(L))
    return dict(L=L[ok].reset_index(drop=True), gate=L.loc[ok, gate_cols].to_numpy(np.float64), gate_cols=gate_cols, hist=hist[ok], hid_p=hid_p[ok],
                hid_c=hid_c[ok], rear=rear[ok], Y=Y[ok], G=G[ok], RF=RFv[ok], comp={c: v[ok] for c, v in comp.items()}, cols=cols, pairs=pairs,
                sess=sess[ok], t0=t0[ok], scene=scene[ok], ex_p=ex_p[ok], ex_k=ex_k[ok])


def choose_pairs(Y, cols, pairs, n=5):
    D = Y - Y[:, [cols.index(DEFAULT)]]; chosen = [DEFAULT[0]]; log = []
    pairs = [p for p in pairs if p != "q3" or p == DEFAULT[0]]    # the driver runs Q3's schedule only in block 0 (the default)
    def oracle(ps): return np.min(D[:, [i for i, c in enumerate(cols) if c[0] in ps]], 1).mean()
    log.append((DEFAULT[0], oracle(chosen)))
    while len(chosen) < n:
        best = min((p for p in pairs if p not in chosen), key=lambda p: oracle(chosen + [p])); chosen.append(best); log.append((best, oracle(chosen)))
    return chosen, log, oracle(pairs)


def inputs(d, P, pairs_set):
    n = len(d["Y"]); S, Cp = [], []
    for i in range(n):
        s, c = F.state_vector(d["gate"][i], d["hist"][i], d["hid_p"][i], d["hid_c"][i], d["rear"][i], P); S.append(s); Cp.append(c)
    S = np.array(S); Cp = np.array(Cp)
    npairs = len(d["pairs"])     # history: the action the driver executed at each earlier decision (w05: always the default; vf runs: their pick)
    act = np.array([F.action_vector(d["pairs"].index(p) if p in d["pairs"] else d["pairs"].index("0.5|0.5"), k, npairs) for p, k in zip(d["ex_p"], d["ex_k"])])
    order = np.lexsort((d["t0"], d["sess"])); Hh = np.zeros((n, F.NHIST * (Cp.shape[1] + act.shape[1] + 1)))
    for a, i in enumerate(order):
        prev = []
        for b in range(1, F.NHIST + 1):
            if a - b >= 0 and d["sess"][order[a - b]] == d["sess"][i]: prev.append((Cp[order[a - b]], act[order[a - b]]))
        Hh[i] = F.history_vector(prev, Cp.shape[1], act.shape[1])
    jd = d["cols"].index(DEFAULT); X = []
    for j, (p, k) in enumerate(d["cols"]):
        cv = np.array([F.cand_vector(d["G"][i, j], d["G"][i, jd], S[i, 0], d["pairs"].index(p), k, npairs, d["RF"][i, j] if USE_ROUTE else None) for i in range(n)])   # S[0] = speed (as the driver)
        X.append(np.concatenate([S, Hh, cv], 1))
    return np.stack(X, 1).astype(np.float32)          # n x C x f


DEV = "cuda" if torch.cuda.is_available() else "cpu"     # a free GPU makes the 30 fits take minutes instead of ~40 min on the CPU


def fit(X, D, seed, epochs=60):
    """D (n, C) one target, or (n, C, H) several heads (D325: cost change + GT-return change), each head's loss scaled by its spread"""
    torch.manual_seed(seed); n, C, f = X.shape; H = 1 if D.ndim == 2 else D.shape[-1]
    mu = X.reshape(-1, f).mean(0); sd = X.reshape(-1, f).std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(f, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, H)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Dn = D if D.ndim == 3 else D[..., None]; sc = np.array([1.0] + [float(np.nanstd(Dn[..., h]) / max(np.nanstd(Dn[..., 0]), 1e-9)) for h in range(1, H)])
    Xt = torch.tensor((X - mu) / sd, device=DEV); Dt = torch.tensor(np.nan_to_num(Dn / sc), dtype=torch.float32, device=DEV)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for b in range(0, n, 64):
            ib = perm[b:b + 64]; pred = net(Xt[ib])
            loss = torch.nn.functional.huber_loss(pred, Dt[ib], delta=0.1); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); net.head_scale = sc
    return net.cpu(), mu, sd


def predict(model, X):
    """-> (n, C) for one head, (n, C, H) for several (back on each head's own scale)"""
    net, mu, sd = model
    with torch.no_grad():
        out = net(torch.tensor((X - mu) / sd)).numpy() * net.head_scale
    return out[..., 0] if out.shape[-1] == 1 else out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="w05"); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    torch.set_num_threads(16); d = build(a.tag); n = len(d["Y"]); cols = d["cols"]; jd = cols.index(DEFAULT)
    say(f"# Value function round 0 ({a.tag}, D312-D314)"); say(f"{n} decisions of {len(set(d['sess']))} drives ({len(set(d['scene']))} scenes), {len(cols)} candidates each (25 pairs x k {KS})")
    D = d["Y"] - d["Y"][:, [jd]]
    say(); say(f"## 1. Pair set (oracle = best candidate per decision, mean cost change vs the default {DEFAULT[0]} k 1; < 0 = better)")
    chosen, log, allo = choose_pairs(d["Y"], cols, d["pairs"])
    for p, o in log: say(f"- + {p}: oracle {o:+.4f}")
    say(f"- all pairs: oracle {allo:+.4f}"); S5 = [i for i, c in enumerate(cols) if c[0] in chosen]
    say(); say("default cost components (mean over decisions): " + ", ".join(f"{c} {np.nanmean(v[:, jd]):.4f}" for c, v in d["comp"].items()) + f", cost {np.mean(d['Y'][:, jd]):.4f}")
    P = {}
    P["scene_p_mu"], P["scene_p"], e1 = pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], e2 = pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], e3 = pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
    say(f"PCA explained variance: scene prompt {e1:.2f}, scene CoC {e2:.2f}, rear {e3:.2f}")
    X = inputs(d, P, chosen); say(f"inputs: {X.shape[-1]} per candidate")
    USE_GT = "gt_lat" in d["comp"] and os.environ.get("JM_VF_GT", "1") == "1"
    if USE_GT:   # D325: GT-return head = mean distance to the human path (0.4-3.2 s) + 0.5 x the gated time-matched gap, change vs the default
        GTv = d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"]); D2 = GTv - GTv[:, [jd]]; TGT = np.stack([D, D2], -1)
    else:
        D2, TGT = None, D
    oof = np.zeros(TGT.shape)
    for tr, te in group_folds(d["scene"], 5):
        preds = [predict(fit(X[tr], TGT[tr], s), X[te]) for s in range(a.seeds)]; oof[te] = np.mean(preds, 0)
    r = np.arange(n); orc = D[:, S5].min(1); big = orc < -0.02
    LAMS = (0.0, 0.005, 0.01, 0.02, 0.05) if USE_GT else (0.0,)
    say(); say("## 2. Picks out of fold, within the pair set x 3 k (default fixed at 0; switch when the best score < -margin; score = cost + lambda x GT-return)")
    say("| lambda | margin | picks changed | realized cost change ± SE | GT lateral (cm) | GT gap (cm, gated) | front risk | rear risk | lat risk | partial risk | overlaps (pick / default) | big-gain decisions: realized / oracle (n) |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    table = []
    for lam in LAMS:
        sc_ = oof[..., 0] + lam * oof[..., 1] if USE_GT else oof
        for m in (0.0, 0.005, 0.01, 0.02, 0.04):
            p = sc_[:, S5] - sc_[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd   # relative to the default (as the driver)
            g = D[r, j]; cmp = {c: v[r, j] - v[:, jd] for c, v in d["comp"].items()}
            gl = float(np.nanmean(cmp["gt_lat"]) * 100) if "gt_lat" in cmp else np.nan; gn = float(np.nanmean(cmp["gt_lon"]) * 100) if "gt_lon" in cmp else np.nan
            say(f"| {lam} | {m} | {np.mean(j != jd):.1%} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | {gl:+.2f} | {gn:+.2f} | {np.nanmean(cmp['p_front']):+.4f} | {np.nanmean(cmp['p_rear']):+.4f} | "
                f"{np.nanmean(cmp['p_lat']):+.4f} | {np.nanmean(cmp['p_partial']):+.4f} | {int(np.nansum(d['comp']['coll'][r, j]))} / {int(np.nansum(d['comp']['coll'][:, jd]))} | "
                f"{g[big].mean():+.4f} / {orc[big].mean():+.4f} ({big.sum()}) |")
            table.append({"lambda": lam, "margin": m, "changed": float(np.mean(j != jd)), "realized": float(g.mean()), "oracle": float(orc.mean()),
                          "realized_se": float(g.std() / np.sqrt(n)), "gt_lat_cm": gl, "gt_lon_cm": gn,
                          "overlaps_pick": int(np.nansum(d["comp"]["coll"][r, j])), "overlaps_default": int(np.nansum(d["comp"]["coll"][:, jd]))})
    # lambda: keep at least 80 % of the best significant cost gain, then the most GT-return gain (lateral + gap); the margin rule stays with the runner
    sig = [t for t in table if t["margin"] > 0 and t["realized"] < -2 * t["realized_se"]]
    lam_star = 0.0
    if USE_GT and sig:
        best = min(t["realized"] for t in sig); okl = [t for t in sig if t["realized"] <= 0.8 * best]
        lam_star = min(okl, key=lambda t: np.nan_to_num(t["gt_lat_cm"]) + 0.5 * np.nan_to_num(t["gt_lon_cm"]))["lambda"]
    cv_rows = [t for t in table if t["lambda"] == lam_star]
    say(); say(f"chosen lambda {lam_star} (the runner picks the margin from these rows)")
    json.dump({"tag": a.tag, "n": n, "chosen": chosen, "gt_lambda": lam_star, "cv": cv_rows, "cv_all": table}, open(V + f"vf_cv_{a.tag}.json", "w"), indent=1)
    np.savez(V + f"vf_oof_{a.tag}.npz", key=d["L"].key.to_numpy(), oof=oof, D=D, cols=np.array([f"{p}@{k}" for p, k in cols]), S5=np.array(S5), jd=jd)   # for later checks (ADE/FDE of picks)
    models = [fit(X, TGT, s) for s in range(a.seeds)]
    W = {}
    for i, (net, mu, sd) in enumerate(models):
        W[f"m{i}_mu"], W[f"m{i}_sd"] = mu, sd; W[f"m{i}_scale"] = net.head_scale.astype(np.float32)
        for j, li in enumerate([0, 3, 5]):
            W[f"m{i}_W{j}"] = net[li].weight.detach().numpy(); W[f"m{i}_b{j}"] = net[li].bias.detach().numpy()
    np.savez(V + f"vf_model_{a.tag}.npz", n_models=a.seeds, pairs=np.array(d["pairs"]), chosen=np.array(chosen), kgrid=np.array(KS), gate_cols=np.array(d["gate_cols"]),
             default_pair=DEFAULT[0], n_out=TGT.shape[-1] if TGT.ndim == 3 else 1, gt_lambda=lam_star, **P, **W)
    say(); say(f"wrote vf_model_{a.tag}.npz (pair set {chosen})")


if __name__ == "__main__":
    main()
