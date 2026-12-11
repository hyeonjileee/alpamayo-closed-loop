#!/usr/bin/env python3
"""Clean traffic-light evaluation set (JEV_LIGHT_LABELS.md): Claude's (the agent's) visual labels of the 160 sheet frames of
jev_light_eval_sample.py, given BLIND to the Jev answers, from <labels.txt> (one line per sheet position: "<pos> <R|G|Y|N|U> <note>").
label = Claude's label where reviewed, else the Jev consensus (the 124 consensus frames not shown). Accuracy of the Jev consensus and of
each model vs Claude on the reviewed frames, with 90 % scene-cluster bootstrap intervals (2,000 resamples of scenes).
    python -I jev_light_eval.py <labels.txt>   -> jev_light/eval_light.parquet"""
import sys
import numpy as np, pandas as pd

D = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light"


def ci(df, f, n=2000):
    sc = df.scene.unique(); g = {s: x for s, x in df.groupby("scene")}; rng = np.random.default_rng(0); v = []
    for _ in range(n):
        x = pd.concat([g[s] for s in rng.choice(sc, len(sc))]); v.append(f(x))
    return f(df), np.quantile(v, 0.05), np.quantile(v, 0.95)


def main():
    lab = {}
    for line in open(sys.argv[1]):
        p = line.strip().split(" ", 2)
        if len(p) >= 2: lab[int(p[0])] = (p[1], p[2] if len(p) > 2 else "")
    S = pd.read_parquet(f"{D}/eval_sample.parquet")
    S["claude"] = [lab[int(p)][0] if p == p else None for p in S.sheet_pos]; S["note"] = [lab[int(p)][1] if p == p else None for p in S.sheet_pos]
    assert S.review.sum() == len(lab), (S.review.sum(), len(lab))
    S["label"] = np.where(S.review, S.claude, S.hard); S["labeller"] = np.where(S.review, "claude", "jev-consensus")
    S.to_parquet(f"{D}/eval_light.parquet", index=False)
    R = S[S.review].copy(); acc = lambda x, c: (x[c] == x.claude).mean()
    print(f"reviewed {len(R)} frames in {R.scene.nunique()} scenes; Claude labels {R.claude.value_counts().to_dict()}\n")
    for grp, x in (("consensus frames", R[R.consensus]), ("disagreement frames", R[~R.consensus])):
        print(f"## {grp} (n {len(x)}, scenes {x.scene.nunique()})")
        print(pd.crosstab(x.claude, x.hard.fillna("-") if grp.startswith("cons") else x.c13.fillna("-"), rownames=["claude"], colnames=["jev consensus" if grp.startswith("cons") else "jev 1.13"]).to_string())
        if grp.startswith("cons"):
            for nm, f in (("all", lambda z: (z.hard == z.claude).mean()), ("Claude U dropped", lambda z: (z[z.claude != "U"].hard == z[z.claude != "U"].claude).mean())):
                a, lo, hi = ci(x, f); print(f"  consensus = Claude ({nm}): {a:.3f} [{lo:.3f}, {hi:.3f}]")
            for c in "RGNY":
                y = x[x.hard == c]
                if len(y): print(f"  consensus {c}: n {len(y)}, Claude agrees {(y.claude == c).mean():.2f} (Claude says {y.claude.value_counts().to_dict()})")
        else:
            print(pd.crosstab(x.claude, x.c14.fillna("-"), rownames=["claude"], colnames=["jev 1.14"]).to_string())
            print(f"  1.13 = Claude {acc(x, 'c13'):.2f}, 1.14 = Claude {acc(x, 'c14'):.2f}; Claude U share {(x.claude == 'U').mean():.2f}")
        print()
    for m in ("c13", "c14"):
        a, lo, hi = ci(R[R.claude != "U"], lambda z: (z[m] == z.claude).mean()); print(f"{m} alone = Claude on all reviewed frames without Claude-U: {a:.3f} [{lo:.3f}, {hi:.3f}]")
    # precision of a consensus red / green as a training label, over everything reviewed
    for c in "RG":
        y = R[R.hard == c]; a, lo, hi = ci(y, lambda z: (z.claude == c).mean()); print(f"consensus {c} precision vs Claude: {a:.3f} [{lo:.3f}, {hi:.3f}] (n {len(y)})")


if __name__ == "__main__":
    main()
