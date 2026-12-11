#!/usr/bin/env python3
"""Harmonizer off vs on for the time-aware heads (<SRV>-75 / D356:
validate first). Heads trained on gcol only (harmonizer off, temporal_heads3 --final, the D357 encoder DINOv3 ConvNeXt-T), run on the same 40
b1 scenes rendered off and on (<SRV>-75's b1harm: same session / cam / t keys, 0.4 s x 7 frames per decision). AUCs at decision times (near,
fast vs slow, approaching vs receding, lead moving) off vs on, with the rule fixed beforehand: a drop > 0.05 in rear or front 'approaching vs
receding' or 'fast vs slow' -> mix harmonizer-on frames into training before the final container (10-31); else off only.
    python harm_check.py --off DIR --on DIR --heads rear=PT front=PT --weights W --out RESULT.md"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temporal_heads3 as TH, heads_common as HC  # noqa: E402


def run(d, g, ck, weights):
    cams, ages = ck["cams"], [int(round(a * 10)) for a in ck["ages"]]
    fr = pd.read_parquet(f"{d}/frames.parquet"); fr["path"] = [os.path.join(d, x) for x in fr.file]; fr = fr[fr.cam.isin(cams)].reset_index(drop=True)
    tr = pd.read_parquet(f"{d}/truth.parquet").drop_duplicates(["session", "t"]); de = pd.read_parquet(f"{d}/decisions.parquet")
    tpos = tr.set_index(["session", "t"]); fpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(fr.session, fr.cam, fr.t))}
    seq, keys = [], []
    for s, t in zip(de.session, de.t0.astype(np.int64)):
        ids = [[fpos.get((s, c, int(t) - k * 100_000)) for k in ages] for c in cams]
        if any(x is None for r in ids for x in r): continue
        seq.append(ids); keys.append((s, int(t)))
    seq = np.array(seq); used, inv = np.unique(seq, return_inverse=True); seq = inv.reshape(seq.shape)
    F = TH.encode(list(fr.path.iloc[used]), weights, ck["layer"], ck.get("enc", "resnet18"))
    m = TH.STHead(len(cams), ck["nout"], ncell=ck["ncell"], nch=ck["nch"]).to(TH.DEV); m.load_state_dict(ck["state"]); m.eval()
    P = []
    with torch.no_grad():
        for b in range(0, len(seq), 64):
            f = F[torch.from_numpy(seq[b:b + 64].reshape(-1)).to(TH.DEV)].reshape(len(seq[b:b + 64]), len(cams), len(ages), ck["ncell"], ck["nch"])
            P.append(m(f, torch.tensor(ck["ages"], device=TH.DEV))[0].cpu().numpy())
    T = HC.targets(g, tpos.loc[keys], tpos, keys, ages)
    return keys, np.concatenate(P), T


def aucs(T, P, rows):
    Y = T["Y"]; o = {"near": TH.auc(Y[rows, 0], P[rows, 0])}
    ar = rows & (T["appr"] | T["rece"]); o["appr_rec"] = TH.auc(T["appr"][ar], P[ar, 4])
    if "fast" in T:
        fs = rows & (T["fast"] | T["slow"]); o["fast_slow"] = TH.auc(T["fast"][fs], P[fs, 2]); o["n_fast_slow"] = int(fs.sum())
        if T["g"] == "front": w = rows & T["in30"]; o["lead_moving"] = TH.auc(T["mv"][w], P[w, 3])
    o["n_appr_rec"] = int(ar.sum())
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--off", required=True); ap.add_argument("--on", required=True); ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    say = lambda s="": TH.say(a.out, s); drops = []
    say(f"# Harmonizer off vs on, gcol-only heads on 40 b1 scenes ({a.off} vs {a.on}), decision times")
    say("| group | set | near | fast vs slow (n) | approaching vs receding (n) | lead moving |"); say("|---|---|---|---|---|---|")
    for spec in a.heads:
        g, pt = spec.split("="); ck = torch.load(pt, map_location="cpu"); res = {}
        for nm, d in (("off", a.off), ("on", a.on)):
            keys, P, T = run(d, g, ck, a.weights); rows = np.ones(len(keys), bool); res[nm] = aucs(T, P, rows)
            o = res[nm]; say(f"| {g} | {nm} | {o['near']:.3f} | {o.get('fast_slow', float('nan')):.3f} ({o.get('n_fast_slow', 0)}) | {o['appr_rec']:.3f} ({o['n_appr_rec']}) | {o.get('lead_moving', float('nan')):.3f} |")
        for k in ("fast_slow", "appr_rec"):
            if k in res["off"]:
                dd = res["off"][k] - res["on"][k]; drops.append((g, k, dd))
    big = [(g, k, d) for g, k, d in drops if d > 0.05]
    say(); say("drops off - on: " + ", ".join(f"{g} {k} {d:+.3f}" for g, k, d in drops))
    say("RULE: " + ("drop > 0.05 in " + ", ".join(f"{g} {k}" for g, k, _ in big) + " -> mix harmonizer-on frames into training before the final container" if big else "no drop > 0.05 -> harmonizer-off training only"))


if __name__ == "__main__":
    main()
