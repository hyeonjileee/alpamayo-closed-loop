#!/usr/bin/env python3
"""ADE / FDE of the value function's picks against the human:
the picks are chosen by the expected scene-score loss (D314), not by closeness to the human, so this checks how far they move the plan
from the human's path compared with the default 0.5|0.5 k 1 - per margin, out of fold (vf_train.py's vf_oof_<tag>.npz), on the decisions
with a full human future; also the cost oracle's pick. Positions of k != 1 candidates are the re-timed plans (entrypoint time_scale).
    python -I pick_exec_check.py [--tag w05] -> RESULT_pick_exec.md"""
import argparse, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_pick_exec.md", "w").write("\n".join(OUT) + "\n")


def retime(P, k):
    """P (..., 64, 2) at 0.1 s steps -> point j at time k (j + 1) x 0.1 s (origin at 0), as the driver's time_scale"""
    if k == 1.0: return P
    n = P.shape[-2]; xy0 = np.concatenate([np.zeros(P.shape[:-2] + (1, 2)), P], -2); t = np.arange(n + 1, dtype=float)
    ti = np.minimum(k * np.arange(1, n + 1), n)
    lo = np.floor(ti).astype(int); hi = np.minimum(lo + 1, n); w = (ti - lo)[:, None]
    return xy0[..., lo, :] * (1 - w) + xy0[..., hi, :] * w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="w05"); a = ap.parse_args()
    Z = np.load(V + f"vf_oof_{a.tag}.npz", allow_pickle=True); key = Z["key"]; oof, D, S5, jd = Z["oof"], Z["D"], Z["S5"], int(Z["jd"])
    cols = [(c.split("@")[0], float(c.split("@")[1])) for c in Z["cols"]]
    L = pd.read_parquet(V + f"label10_{a.tag}.parquet"); LZ = np.load(V + f"label10_{a.tag}.npz"); pairs = [str(p) for p in LZ["pairs"]]
    pos = {k: i for i, k in enumerate(L.key)}; idx = np.array([pos[k] for k in key])
    P = LZ["plans"][idx][..., :2].astype(np.float64); F = LZ["future_xyz"][idx][..., :2].astype(np.float64)
    ok = np.isfinite(F).all((1, 2)); n = len(key)
    X = np.stack([retime(P[:, pairs.index(p)], k) for p, k in cols], 1)              # n x C x 64 x 2
    err = np.linalg.norm(X - F[:, None], axis=-1)                                     # n x C x 64
    met = {}
    for T in (0.8, 1.6, 2.4, 3.2):
        kk = int(round(T * 10)); met[f"ADE {T}"] = err[:, :, :kk].mean(-1); met[f"FDE {T}"] = err[:, :, kk - 1]
    say(f"# Picks vs the human path ({a.tag}, out of fold): {ok.sum()} of {n} decisions with a full 6.4 s human future; cm, change vs the default")
    say(); say("| pick | changed | " + " | ".join(met) + " |"); say("|---|---|" + "---|" * len(met))
    r = np.arange(n)
    def row(name, j):
        say(f"| {name} | {np.mean(j[ok] != jd):.0%} | " + " | ".join(f"{(v[r, j] - v[:, jd])[ok].mean() * 100:+.2f}" for v in met.values()) + " |")
    say("| default error (absolute) | — | " + " | ".join(f"{v[ok, jd].mean() * 100:.1f}" for v in met.values()) + " |")
    for m in (0.005, 0.01, 0.02):
        p = oof[:, S5] - oof[:, [jd]]; p[:, list(S5).index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd
        row(f"value function, margin {m}", j)
    row("cost oracle (5 pairs x 3 k)", np.array(S5)[D[:, S5].argmin(1)])
    say(); say("Positive = further from the human than the default. The value function trades closeness for lower expected loss where it helps.")


if __name__ == "__main__":
    main()
