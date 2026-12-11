#!/usr/bin/env python3
"""Rear + front heads as value-function inputs (D339 proposal 1):
on g1 (gcol), the latest-frame heads (rear: ResNet18 grid of both rear cameras -> follower < 15 m, closing follower, gap, closing speed;
front: front_wide grid -> lead < 20 m, closing lead, gap, closing speed, lead moving) are trained NESTED in the value function's scene folds
(the test fold's rows get a head trained on the other folds; the training rows get inner out-of-fold head outputs), and their 9 outputs
are appended to every candidate's inputs. Value function as vf_train.py (2 heads), trained and scored on the pair set x 3 k only
(CPU), 3 seeds, the same folds and seeds with and without the head outputs. Reported: realized cost change vs Q3 for the lambda rules and
the Pareto rule, and the paired difference (with heads - without).
    CUDA_VISIBLE_DEVICES= python -I vf_heads_test.py -> RESULT_vf_heads_g1.md"""
import sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_vf_heads_g1.md", "w").write("\n".join(OUT) + "\n")


def head_fit(X, Y, M, seed, epochs=30):
    """MLP X -> Y with per-target loss kinds; Y columns: logits first (nb), then regressions; M mask (n, k) for regressions"""
    torch.manual_seed(seed); mu = X.mean(0); sd = X.std(0) + 1e-3; nb = HEAD_NB[0]
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 64), torch.nn.GELU(), torch.nn.Linear(64, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Y, dtype=torch.float32); Mt = torch.tensor(M, dtype=torch.float32)
    pw = torch.tensor([(1 - Y[:, i].mean()) / max(Y[:, i].mean(), 1e-3) for i in range(nb)]).clamp(max=20)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 128):
            ib = perm[b:b + 128]; o = net(Xt[ib])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(o[:, :nb], Yt[ib, :nb], pos_weight=pw) \
                + ((torch.nn.functional.huber_loss(o[:, nb:], Yt[ib, nb:], reduction="none", delta=0.25) * Mt[ib]).sum() / Mt[ib].sum().clamp(min=1))
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return lambda Z: net(torch.tensor((Z - mu) / sd, dtype=torch.float32)).detach().numpy()


HEAD_NB = [0]


def head_outputs(X, Y, M, nb, scene, tr, te):
    """nested: te rows from a head on all tr rows; tr rows from inner scene folds within tr"""
    HEAD_NB[0] = nb; out = np.zeros((len(X), Y.shape[1]))
    out[te] = head_fit(X[tr], Y[tr], M[tr], 0)(X[te])
    u = np.unique(scene[tr]); np.random.default_rng(1).shuffle(u)
    for part in np.array_split(u, 5):
        ti = tr[np.isin(scene[tr], part)]; to = tr[~np.isin(scene[tr], part)]
        out[ti] = head_fit(X[to], Y[to], M[to], 0)(X[ti])
    return out


def main():
    torch.set_num_threads(16)
    d = T.build("g1"); n = len(d["Y"]); cols = d["cols"]; jd = cols.index(T.DEFAULT)
    chosen = ["q3", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S = [i for i, c in enumerate(cols) if c[0] in chosen]; js = S.index(jd)
    keys = d["L"].key.to_numpy(); sess, t0 = d["sess"], d["t0"]
    TR = pd.read_parquet("<SFT_ROOT>/vf_frames/gcol/truth.parquet").drop_duplicates(["session", "t"]).set_index(["session", "t"])
    tz = TR.reindex(list(zip(sess, t0.astype(np.int64))))
    FG = np.load(V + "front_gcol.npz"); fpos = {k: i for i, k in enumerate(FG["key"])}
    front = FG["grid"][[fpos[k] for k in keys]].astype(np.float32); rear = np.array([F.rear_raw(r) for r in d["rear"]], np.float32)
    rg, rc = tz.rear_gap.to_numpy(float), tz.rear_close.to_numpy(float); fg, fc, fs = tz.front_gap.to_numpy(float), tz.front_close.to_numpy(float), tz.front_speed.to_numpy(float)
    okt = np.isfinite(rg)
    Yr = np.c_[rg < 15, (rg < 99) & (rc > 0.1) & (rg / np.maximum(rc, 0.1) < 6), np.clip(rg, 0, 40) / 10, np.where(rg < 40, np.clip(rc, -10, 10), 0) / 3].astype(np.float32)
    Mr = np.c_[np.ones(n), rg < 40].astype(np.float32)
    Yf = np.c_[fg < 20, (fg < 99) & (fc > 0.1) & (fg / np.maximum(fc, 0.1) < 4), (fg < 30) & (fs > 1.0), np.clip(fg, 0, 60) / 15, np.where(fg < 60, np.clip(fc, -15, 15), 0) / 4].astype(np.float32)
    Mf = np.c_[np.ones(n), fg < 60].astype(np.float32)
    say(f"# Rear + front heads as value-function inputs (g1: {n} decisions, truth for {okt.mean():.1%}; pair set {chosen} x 3 k, CPU, 3 seeds)")
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(rear.astype(np.float64), 32)
    X = T.inputs(d, P, chosen)[:, S]; D = (d["Y"] - d["Y"][:, [jd]])[:, S]
    GTv = d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"]); D2 = (GTv - GTv[:, [jd]])[:, S]; TGT = np.stack([D, D2], -1)
    comp = {c: (v - v[:, [jd]])[:, S] for c, v in d["comp"].items()}
    folds = list(T.group_folds(d["scene"], 5)); H = np.zeros((n, 9))
    for tr, te in folds:
        hr = head_outputs(rear, Yr, Mr, 2, d["scene"], tr, te); hf = head_outputs(front, Yf, Mf, 3, d["scene"], tr, te)
        for idx in (tr, te): pass
        H[te] = np.c_[hr[te], hf[te]]          # the test rows' head outputs (from heads that never saw them)
        Htr = np.c_[hr[tr], hf[tr]]            # the training rows' inner out-of-fold outputs, for this fold's value function
        FOLD_H[id(tr)] = (tr, Htr)
    say("head outputs: rear [near, closing logits; gap/10, speed/3], front [near, closing, moving logits; gap/15, speed/4] (nested out of fold)")
    oofs = {"without heads": np.zeros(TGT.shape), "with heads": np.zeros(TGT.shape)}
    for tr, te in folds:
        _, Htr = FOLD_H[id(tr)]
        for name in oofs:
            if name == "without heads":
                Xtr, Xte = X[tr], X[te]
            else:
                Xtr = np.concatenate([X[tr], np.repeat(Htr[:, None], len(S), 1)], -1); Xte = np.concatenate([X[te], np.repeat(H[te][:, None], len(S), 1)], -1)
            oofs[name][te] = np.mean([T.predict(T.fit(Xtr.astype(np.float32), TGT[tr], sd), Xte.astype(np.float32)) for sd in range(3)], 0)
        print("fold done", flush=True)
    r = np.arange(n)
    say("| inputs | rule | margin | changed | realized ± SE | with - without (paired) ± SE | GT lateral (cm) | GT gap (cm) | front risk | rear risk | partial risk |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    picks = {}
    for m in (0.005, 0.01, 0.02):
        for rule in ("lambda 0.02", "lambda 0.05", "pareto"):
            for name, oof in oofs.items():
                pc, pg = oof[..., 0] - oof[:, [js], 0], oof[..., 1] - oof[:, [js], 1]
                if rule == "pareto":
                    p = np.where((pc < 0) & (pg <= 0), pc, np.inf)
                else:
                    p = pc + float(rule.split()[1]) * pg
                p = p.copy(); p[:, js] = 0.0; j = p.argmin(1); j[p.min(1) > -m] = js; picks[(name, rule, m)] = j
            for name in oofs:
                j = picks[(name, rule, m)]; g = D[r, j]; gw = D[r, picks[("without heads", rule, m)]]; dd = g - gw
                cm = {c: v[r, j] for c, v in comp.items()}
                say(f"| {name} | {rule} | {m} | {np.mean(j != js):.1%} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | {dd.mean():+.4f} ± {dd.std() / np.sqrt(n):.4f} | "
                    f"{np.nanmean(cm['gt_lat']) * 100:+.2f} | {np.nanmean(cm['gt_lon']) * 100:+.2f} | {np.nanmean(cm['p_front']):+.4f} | {np.nanmean(cm['p_rear']):+.4f} | {np.nanmean(cm['p_partial']):+.4f} |")


FOLD_H = {}

if __name__ == "__main__":
    main()
