#!/usr/bin/env python3
"""Front / side camera CNN features instead of the VLM hidden? (D324 test). Same data / folds / 5-seed ensemble as
vf_train.py (w05). The scene block (64 inputs now and in the history) is filled with:
  A  VLM hidden: prompt end PCA 32 + CoC end PCA 32 (vf0)
  B  front / side cameras: ResNet18 2 x 3 grid of the latest frame of the 4 VLM cameras, PCA 64 (split in the two 32 slots)
  C  VLM prompt end PCA 32 + front / side cameras PCA 32 (the CoC-end hidden barely varies: its PCA 32 explains 100 %)
Realized cost change of the picks (out of fold) at margins 0.005 / 0.01 / 0.02.   python -I front_test.py -> RESULT_front_test.md"""
import sys
import numpy as np, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_front_test.md", "w").write("\n".join(OUT) + "\n")


def main():
    torch.set_num_threads(4); d = T.build("w05"); cols = d["cols"]; jd = cols.index(T.DEFAULT); D = d["Y"] - d["Y"][:, [jd]]
    chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]
    FR = np.load(V + "front_w05.npz", allow_pickle=True); pos = {k: i for i, k in enumerate(FR["key"])}
    front = FR["grid"][[pos[k] for k in d["L"].key]][:, :, 0].reshape(len(d["L"]), -1).astype(np.float32)   # 4 cams x 3072
    print("front ok", FR["ok"][[pos[k] for k in d["L"].key]].mean(), front.shape, flush=True)
    folds = list(T.group_folds(d["scene"], 5)); hp, hc = d["hid_p"], d["hid_c"]
    say("# Scene inputs: VLM hidden vs front / side camera CNN (w05, 5-seed ensemble, 5 scene-grouped folds; realized cost change ± SE, share changed)")
    say(); say("| scene block | margin 0.005 | margin 0.01 | margin 0.02 |"); say("|---|---|---|---|")
    for name in ("A VLM hidden (prompt + CoC end)", "B front / side CNN PCA 64", "C VLM prompt end + front / side CNN"):
        P = {}; P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
        if name.startswith("A"):
            d["hid_p"], d["hid_c"] = hp, hc
            P["scene_p_mu"], P["scene_p"], _ = T.pca(hp, 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(hc, 32)
        elif name.startswith("B"):
            mu, comp, ev = T.pca(front, 64); d["hid_p"], d["hid_c"] = front, front
            P["scene_p_mu"], P["scene_p"] = mu, comp[:32]; P["scene_c_mu"], P["scene_c"] = mu, comp[32:64]; print("front PCA 64 explains", round(ev, 3), flush=True)
        else:
            d["hid_p"], d["hid_c"] = hp, front
            P["scene_p_mu"], P["scene_p"], _ = T.pca(hp, 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(front, 32)
        X = T.inputs(d, P, None); oof = np.zeros_like(D)
        for tr, te in folds:
            oof[te] = np.mean([T.predict(T.fit(X[tr], D[tr], sd), X[te]) for sd in range(5)], 0)
        out = []
        for m in (0.005, 0.01, 0.02):
            p = oof[:, S5] - oof[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd
            g = D[np.arange(len(D)), j]; out.append(f"{g.mean():+.4f} ± {g.std() / np.sqrt(len(g)):.4f} ({np.mean(j != jd):.0%})")
        say(f"| {name} | " + " | ".join(out) + " |")


if __name__ == "__main__":
    main()
