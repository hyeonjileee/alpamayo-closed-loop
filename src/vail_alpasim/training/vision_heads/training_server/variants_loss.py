#!/usr/bin/env python3
"""Loss variants for the value function (<SRV>-f5, after D319): the picks depend on the order of the candidates within a decision, the
Huber fit on cost - cost(default) only indirectly. Adds a within-decision pairwise logistic ranking term (pairs of the 15 deployable
candidates whose true costs differ by > 0.005), same data / folds / 5-seed ensemble as vf_train.py, on the CPU (the GPUs run other
closed loops). Realized cost change of the picks (out of fold), margins 0.005 / 0.01 / 0.02.   python -I variants_loss.py -> RESULT_variants_loss.md"""
import sys
import numpy as np, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_variants_loss.md", "w").write("\n".join(OUT) + "\n")


def fit_rank(X, D, S5, seed, lam, epochs=60):
    torch.manual_seed(seed); n, C, f = X.shape
    mu = X.reshape(-1, f).mean(0); sd = X.reshape(-1, f).std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(f, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor((X - mu) / sd); Dt = torch.tensor(D, dtype=torch.float32); s5 = torch.tensor(S5)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for b in range(0, n, 64):
            ib = perm[b:b + 64]; pred = net(Xt[ib]).squeeze(-1)
            loss = torch.nn.functional.huber_loss(pred, Dt[ib], delta=0.1)
            if lam > 0:
                p5, d5 = pred[:, s5], Dt[ib][:, s5]; dd = d5[:, :, None] - d5[:, None, :]; dp = p5[:, :, None] - p5[:, None, :]
                m = (dd.abs() > 0.005).float()
                loss = loss + lam * (torch.nn.functional.softplus(-torch.sign(dd) * dp * 50.0) * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net, mu, sd


def main():
    torch.set_num_threads(8); d = T.build("w05"); cols = d["cols"]; jd = cols.index(T.DEFAULT); D = d["Y"] - d["Y"][:, [jd]]
    chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]; folds = list(T.group_folds(d["scene"], 5))
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
    X = T.inputs(d, P, chosen)
    say("# Loss variants (w05, 5-seed ensemble, 5 scene-grouped folds; realized cost change of picks ± SE, share changed)")
    say(); say("| loss | margin 0.005 | margin 0.01 | margin 0.02 |"); say("|---|---|---|---|")
    for name, lam in (("Huber (as vf_train)", 0.0), ("Huber + pairwise rank 0.05", 0.05), ("Huber + pairwise rank 0.2", 0.2)):
        oof = np.zeros_like(D)
        for tr, te in folds:
            oof[te] = np.mean([T.predict(fit_rank(X[tr], D[tr], S5, sd, lam), X[te]) for sd in range(5)], 0)
        out = []
        for m in (0.005, 0.01, 0.02):
            p = oof[:, S5] - oof[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd
            g = D[np.arange(len(D)), j]; out.append(f"{g.mean():+.4f} ± {g.std() / np.sqrt(len(g)):.4f} ({np.mean(j != jd):.0%})")
        say(f"| {name} | " + " | ".join(out) + " |")


if __name__ == "__main__":
    main()
