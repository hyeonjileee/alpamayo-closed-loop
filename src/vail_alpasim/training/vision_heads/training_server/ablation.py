#!/usr/bin/env python3
"""Which inputs does the value function use? (D317 follow-up)
Same data, folds and model as vf_train.py (w05, 4,582 decisions, 5-seed ensemble), with one input block zeroed at a time (train and test):
  rear (the rear-camera PCA, now and in the history), scene (the VLM hidden PCA, now and in the history), history (all 3 earlier
  decisions), gate (speed / accel, perplexity, nav, CoC words, step-0 velocity fields) and kinematics, candidate geometry (only the
  pair one-hot and k remain). Reported: realized cost change of the picks at margins 0 and 0.01 (out of fold) and the within-decision
  correlation of predicted and true cost changes.
    CUDA_VISIBLE_DEVICES= python -I ablation.py [--tag w05] -> RESULT_ablation.md"""
import argparse, sys
import numpy as np, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_ablation.md", "w").write("\n".join(OUT) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="w05"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    torch.set_num_threads(a.threads); d = T.build(a.tag); n = len(d["Y"]); cols = d["cols"]; jd = cols.index(T.DEFAULT)
    D = d["Y"] - d["Y"][:, [jd]]; chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
    X = T.inputs(d, P, chosen); f = X.shape[-1]
    ng = len(d["gate_cols"]); s_end = ng + 7 + 96; nc = 97; na = len(d["pairs"]) + 1; hb = nc + na + 1; h_end = s_end + F.NHIST * hb
    blocks = {"gate + kinematics": list(range(0, ng + 7)),
              "scene": list(range(ng + 7, ng + 7 + 64)) + [s_end + i * hb + j for i in range(F.NHIST) for j in range(0, 64)],
              "rear": list(range(ng + 7 + 64, s_end)) + [s_end + i * hb + j for i in range(F.NHIST) for j in range(64, 96)],
              "history": list(range(s_end, h_end)),
              "candidate geometry": list(range(h_end, h_end + 26))}
    say(f"# Input ablation ({a.tag}, {n} decisions, {f} inputs per candidate; {a.seeds}-seed ensemble, 5 scene-grouped folds, picks within the 5 pairs x 3 k)")
    say(); say("| inputs | realized change, margin 0 | margin 0.01 (changed) | within-decision corr | vs full |"); say("|---|---|---|---|---|")
    folds = list(T.group_folds(d["scene"], 5)); r = np.arange(n); base = None
    for name, zero in [("full", [])] + [(f"without {k}", v) for k, v in blocks.items()]:
        Xv = X.copy(); Xv[:, :, zero] = 0.0; oof = np.zeros_like(D)
        for tr, te in folds:
            oof[te] = np.mean([T.predict(T.fit(Xv[tr], D[tr], sd), Xv[te]) for sd in range(a.seeds)], 0)   # seed ensemble as vf_train (1 seed is too noisy)
        res = []
        for m in (0.0, 0.01):
            p = oof[:, S5] - oof[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd; res.append((D[r, j].mean(), np.mean(j != jd)))
        yc = D[:, S5] - D[:, S5].mean(1, keepdims=True); pc = oof[:, S5] - oof[:, S5].mean(1, keepdims=True); corr = np.corrcoef(yc.ravel(), pc.ravel())[0, 1]
        base = res[1][0] if base is None else base
        say(f"| {name} | {res[0][0]:+.4f} | {res[1][0]:+.4f} ({res[1][1]:.0%}) | {corr:+.3f} | {res[1][0] - base:+.4f} |")


if __name__ == "__main__":
    main()
