#!/usr/bin/env python3
"""Stage-1 collision head for the value function (proposal: P(candidate
overlaps another car within 3.2 s) from the front / rear / side head outputs + the candidate's trajectory + ego state; candidates above
a threshold are removed before the value function scores). Target = the candidate's 3.2 s plan overlaps a logged box, front or side kind
(cand_outcomes / geo_outcomes coll_kind; rear overlaps come from being slower than a log-replayed follower and are left to the value
function). Inputs per (decision, candidate): DINOv3 head outputs (out-of-fold, 32), candidate GEO points and their offset from Q3's,
point speeds, route features (12), k and candidate type, ego speed / accel. MLP 64-32, BCE with pos_weight, 5 scene folds (the value
function's folds); the threshold is chosen INSIDE each training split (an inner scene fold) as the one giving the lowest realized cost
of the value function's Pareto picks there, then applied to the held-out scenes. Out-of-fold report: overlaps, avoided of the avoidable,
new overlaps, corridor exits, realized cost, for B_R3 and BHxd_R3 picks. Writes collision_oof_g2.npz, RESULT_collision_head_g2.md.
    python -I collision_head.py"""
import glob, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_collision_head_g2.md", "w").write("\n".join(OUT) + "\n")


def feats(d, cols, jd, H):
    n, C = d["G"].shape[:2]; G = d["G"].reshape(n, C, -1); dG = (d["G"] - d["G"][:, [jd]]).reshape(n, C, -1)
    sp = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, C, 1, 2)), d["G"]], 2), axis=2), axis=-1)           # step lengths between GEO points (from the car)
    RF = d["RF"].reshape(n, C, -1); gc = list(d["gate_cols"]); ego = d["gate"][:, [gc.index("speed"), gc.index("accel")]] if "speed" in gc else d["gate"][:, :2]
    typ = np.array([[c[0] == t for t in ("q3", "lk", "go", "ts")] + [c[0] not in ("q3", "lk", "go", "ts"), float(c[1])] for c in cols], np.float32)
    X = np.concatenate([G, dG, sp, RF, np.repeat(typ[None], n, 0), np.repeat(ego[:, None], C, 1), np.repeat(H[:, None], C, 1)], -1)
    return np.nan_to_num(X.astype(np.float32))


def fit(X, y, seed=0, epochs=12):
    torch.manual_seed(seed); mu, sd = X.mean(0), X.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); pw = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], dtype=torch.float32)
    Xt, yt = torch.tensor((X - mu) / sd), torch.tensor(y, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 4096):
            i = perm[b:b + 4096]; loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[i])[:, 0], yt[i], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net, mu, sd


def predict(m, X):
    net, mu, sd = m
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor((X - mu) / sd))[:, 0]).numpy()


def main():
    torch.set_num_threads(8)
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n, C = D.shape; r = np.arange(n); avail = d["avail"]
    Hm, cov = H3.heads_matrix(keys, sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")), "P7")
    O = pd.concat([pd.read_parquet(V + "outcomes_g2.parquet"), pd.read_parquet(V + "geo_g2.parquet")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(d["L"].key)
    idx = pd.MultiIndex.from_tuples([(kl[i], c[0], float(c[1])) for i in range(n) for c in cols])
    CK = O["coll_kind"].reindex(idx).fillna("").to_numpy(object).reshape(n, C); CX = O["cexit"].reindex(idx).to_numpy(float).reshape(n, C)
    Y = np.isin(CK, ["front", "side"]).astype(np.float32); X = feats(d, cols, jd, Hm)
    vfo = {lab: np.load(V + f"oof3_g2_{lab}.npz", allow_pickle=True) for lab in ("B_R3", "BHxd_R3")}
    def picks(lab, veto, rows=None):
        z = vfo[lab]; oof, S = z["oof"], list(z["S"]); pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[veto] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -0.01] = jd; return j
    S_all = sorted(set(list(vfo["B_R3"]["S"])) | set(list(vfo["BHxd_R3"]["S"])))
    m_all = np.zeros((n, C), bool); m_all[:, S_all] = True; m_all &= avail
    P = np.full((n, C), np.nan, np.float32); thr = {}
    THS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
    folds = list(T.group_folds(d["scene"], 5))
    for fi, (tr, te) in enumerate(folds):
        # inner split of the training scenes: fit on 4/5, pick the threshold on the held-out 1/5 (scene-grouped), then refit on all of tr
        itr, iva = next(T.group_folds(d["scene"][tr], 5, seed=fi + 1)); itr, iva = tr[itr], tr[iva]
        mi = fit(X[itr][m_all[itr]], Y[itr][m_all[itr]], seed=fi)
        Pi = np.full((len(iva), C), np.nan, np.float32); Pi[m_all[iva]] = predict(mi, X[iva][m_all[iva]])
        best = None
        for th in THS:
            veto = np.zeros((n, C), bool); veto[iva] = np.nan_to_num(Pi, nan=0) > th
            score = np.mean([D[iva, picks(lab, veto)[iva]].mean() for lab in vfo])
            if best is None or score < best[0]: best = (score, th)
        thr[fi] = best[1]
        mo = fit(X[tr][m_all[tr]], Y[tr][m_all[tr]], seed=fi)
        Pt = np.full((len(te), C), np.nan, np.float32); Pt[m_all[te]] = predict(mo, X[te][m_all[te]]); P[te] = Pt
        say(f"fold {fi}: threshold chosen on inner scenes {best[1]} (inner realized {best[0]:+.5f})")
    np.savez(V + "collision_oof_g2.npz", P=P, thr=np.array([thr[i] for i in range(5)]))
    TH = np.zeros(n); 
    for fi, (tr, te) in enumerate(folds): TH[te] = thr[fi]
    pos = Y[m_all].astype(bool); pp = P[m_all]
    from math import isnan
    order = np.argsort(-pp); tp = np.cumsum(pos[order]); auc_ = None
    try:
        rk = np.argsort(np.argsort(pp)); auc_ = (rk[pos].sum() - pos.sum() * (pos.sum() - 1) / 2) / (pos.sum() * (~pos).sum())
    except Exception: pass
    say(f"\ncandidates {m_all.sum()}, overlapping front / side {int(pos.sum())} ({pos.mean():.2%}); out-of-fold AUC {auc_:.3f}")
    q3o = CK[:, jd] != ""; okS = np.zeros(C, bool); okS[S_all] = True
    avoidable = q3o & ((CK == "") & avail & okS[None]).any(1)
    say(f"Q3 overlaps {q3o.sum()} decisions, avoidable {avoidable.sum()}\n")
    say("| value function | stage 1 | changed | overlaps total | avoided of avoidable | new overlaps | new corridor exits | realized cost vs Q3 ± SE |"); say("|---|---|---|---|---|---|---|---|")
    for lab in vfo:
        for nm, veto in (("none", np.zeros((n, C), bool)), ("collision head (threshold from inner scenes)", np.nan_to_num(P, nan=0) > TH[:, None]),
                         ("perfect filter (upper bound)", np.isin(CK, ["front", "side"]))):
            j = picks(lab, veto); kp = CK[r, j]; sw = j != jd; c = D[r, j]
            say(f"| {lab} | {nm} | {sw.mean():.1%} | {np.sum(kp != '')} | {np.sum(avoidable & (kp == ''))} of {avoidable.sum()} | {np.sum(sw & (kp != '') & ~q3o)} | "
                f"{np.sum(sw & (CX[r, j] == 1) & (CX[:, jd] == 0))} | {c.mean():+.5f} ± {c.std() / np.sqrt(n):.5f} |")


if __name__ == "__main__":
    main()
