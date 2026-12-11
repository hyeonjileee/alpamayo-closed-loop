#!/usr/bin/env python3
"""Head triggers as the closed-loop driver would use them: only at the drives' real decision times (fresh plans, ~1.6 s apart; gcol / b1 head outputs exist every
0.4 s, so the row at each decision time is taken), each firing holds its action until the next decision. Truth and triggers as
<SRV>-75's head_trigger_acc.py: rear TTC < 4 s (A gap / closing from heads [5] [6], B TTC<6 head p > 0.5, C p > 0.8), lead gone while the ego
is below 2 m/s (A gap 8-40 m + lead speed = ego - closing > 2 m/s, B gap 8-30 m + lead-moving head p > 0.5). Per trigger: per decision
precision / recall; per scene false firings (each = one 1.6 s forced action) and the share of scenes with at least one; true episodes
(consecutive true decisions) caught at their first decision, later in the episode, or missed; and the same with a 2-in-a-row confirmation.
b2 = the deployed heads on new data (closest to deployment); gcol / b1 = cross-validated outputs.
    python -I trigger_cadence.py      -> RESULT_trigger_cadence.md"""
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; OUT = []
sig = lambda x: 1 / (1 + np.exp(-x))
FILES = {"b2": "<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_{g}_oof.npz", "gcol": "<SFT_ROOT>/vf_frames/dcnx_heads/h_gcol_{g}_oof.npz", "b1": "<SFT_ROOT>/vf_frames/dcnx_heads/h_b1_{g}_oof.npz"}


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_trigger_cadence.md", "w").write("\n".join(OUT) + "\n")


def heads(pool, g):
    z = np.load(FILES[pool].format(g=g), allow_pickle=True)
    return pd.DataFrame(z["P7"][:, :7], columns=[f"{g}{i}" for i in range(7)]).assign(session=z["session"].astype(str), t=z["t"].astype(np.int64))


def asof(left, right, by="session", on="t", tol=400_000):
    """for each left row, the latest right row of the same session at or before it (within tol us)"""
    out = []
    for s, l in left.groupby(by):
        r = right[right[by] == s]
        if not len(r): continue
        out.append(pd.merge_asof(l.sort_values(on), r.sort_values(on).drop(columns=[by]), on=on, direction="backward", tolerance=tol))
    return pd.concat(out, ignore_index=True)


def episodes(truth, fire, sess):
    """true episodes = runs of consecutive true decisions per session: caught at the first decision / later in the run / missed"""
    on = late = miss = 0
    for s in np.unique(sess):
        m = sess == s; t, f = truth[m], fire[m]; i = 0
        while i < len(t):
            if not t[i]: i += 1; continue
            j = i
            while j + 1 < len(t) and t[j + 1]: j += 1
            if f[i]: on += 1
            elif f[i:j + 1].any(): late += 1
            else: miss += 1
            i = j + 1
    return on, late, miss


def report(name, truth, fire, sess, dec_n):
    tp = int((truth & fire).sum()); fp = int((~truth & fire).sum()); fn = int((truth & ~fire).sum())
    fs = pd.Series(~truth & fire).groupby(sess).sum(); n_sc = len(fs); sc1 = int((fs > 0).sum())
    on, late, miss = episodes(truth, fire, sess)
    return (f"| {name} | {tp / max(tp + fp, 1):.0%} | {tp / max(tp + fn, 1):.0%} | {fp} ({fp / dec_n:.1%}) | {sc1} / {n_sc} ({sc1 / max(n_sc, 1):.0%}) | "
            f"{fp * 1.6 / max(n_sc, 1):.1f} | {on} / {late} / {miss} |")


def confirm2(fire, sess):
    prev = pd.Series(fire).groupby(sess).shift(1).fillna(False).astype(bool).to_numpy()
    return fire & prev


def main():
    say("# Head triggers at the real decision times (closed-loop-like, every ~1.6 s; a firing holds 1.6 s)\n")
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us"]].rename(columns={"session_uuid": "session", "t0_us": "t"})
        R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates()
        H = heads(pool, "rear").merge(heads(pool, "front"), on=["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        D = asof(asof(R, H), T, tol=200_000).sort_values(["session", "t"])
        D = D[np.isfinite(D.rear0) & np.isfinite(D.front0) & np.isfinite(D.ego_speed)].reset_index(drop=True)
        sess = D.session.to_numpy(); n = len(D)
        say(f"## {pool}: {n} decisions with heads and truth in {D.session.nunique()} scenes (median {D.groupby('session').t.diff().median() / 1e6:.1f} s apart)\n")
        say("| trigger | precision | recall | false firings (share of decisions) | scenes with >= 1 false firing | forced-wrong seconds per scene | true episodes caught on time / late / missed |")
        say("|---|---|---|---|---|---|---|")
        tr = ((D.rear_gap < 30) & (D.rear_close > 0.1) & (D.rear_gap / np.maximum(D.rear_close, 0.1) < 4)).to_numpy()
        g, c = 10 * D.rear5, 3 * D.rear6
        trig = {"rear A gap / closing": ((g < 30) & (c > 0.1) & (g / np.maximum(c, 0.1) < 4)).to_numpy(),
                "rear B TTC<6 head p > 0.5": (sig(D.rear1) > 0.5).to_numpy(), "rear C TTC<6 head p > 0.8": (sig(D.rear1) > 0.8).to_numpy()}
        for k, f in trig.items():
            say(report(f"{k} (rear TTC < 4 s, {int(tr.sum())} true)", tr, f, sess, n))
            say(report(f"{k}, 2 in a row", tr, confirm2(f, sess), sess, n))
        s = (D.ego_speed < 2.0).to_numpy(); Ds = D[s]; ss = sess[s]
        tl = ((Ds.front_gap > 8) & (Ds.front_gap < 40) & (Ds.front_speed > 2)).to_numpy()
        gf = 10 * Ds.front5; lv = Ds.ego_speed - 3 * Ds.front6
        trig = {"lead A gap + speed": ((gf > 8) & (gf < 40) & (lv > 2)).to_numpy(), "lead B gap + lead-moving head": ((gf > 8) & (gf < 30) & (sig(Ds.front3) > 0.5)).to_numpy()}
        for k, f in trig.items():
            say(report(f"{k} (lead gone while stopped, {int(tl.sum())} true of {len(Ds)})", tl, f, ss, n))
            say(report(f"{k}, 2 in a row", tl, confirm2(f, ss), ss, n))
        say()


if __name__ == "__main__":
    main()
