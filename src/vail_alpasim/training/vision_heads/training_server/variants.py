#!/usr/bin/env python3
"""Quick input variants for the value function (D319 follow-up): history length and PCA sizes, same data / folds / 5-seed ensemble
as vf_train.py; realized cost change of the picks at margin 0.01 (out of fold).   python -I variants.py -> RESULT_variants.md"""
import sys
import numpy as np, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_variants.md", "w").write("\n".join(OUT) + "\n")


def run(d, nh, n_rear, n_scene, folds, S5, jd, D):
    F.NHIST = nh; P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], n_scene); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], n_scene)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), n_rear)
    X = T.inputs(d, P, None); oof = np.zeros_like(D)
    for tr, te in folds:
        oof[te] = np.mean([T.predict(T.fit(X[tr], D[tr], sd), X[te]) for sd in range(5)], 0)
    out = []
    for m in (0.005, 0.01, 0.02):
        p = oof[:, S5] - oof[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd
        g = D[np.arange(len(D)), j]; out.append(f"{g.mean():+.4f} ± {g.std() / np.sqrt(len(g)):.4f} ({np.mean(j != jd):.0%})")
    return X.shape[-1], out


def main():
    torch.set_num_threads(4); d = T.build("w05"); cols = d["cols"]; jd = cols.index(T.DEFAULT); D = d["Y"] - d["Y"][:, [jd]]
    chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]; folds = list(T.group_folds(d["scene"], 5))
    say("# Value-function input variants (w05, 5-seed ensemble, 5 scene-grouped folds; realized cost change of picks, ± SE, share changed)")
    say(); say("| history | rear PCA | scene PCA (each) | inputs | margin 0.005 | margin 0.01 | margin 0.02 |"); say("|---|---|---|---|---|---|---|")
    for nh, nr, ns in ((3, 32, 32), (5, 32, 32), (3, 64, 32), (5, 64, 32)):
        f, out = run(d, nh, nr, ns, folds, S5, jd, D); say(f"| {nh} | {nr} | {ns} | {f} | " + " | ".join(out) + " |")


if __name__ == "__main__":
    main()
