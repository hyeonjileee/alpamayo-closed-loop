#!/usr/bin/env python3
"""When the lead pulls away from our stopped car (truth: ego < 2 m/s, lead 8-40 m ahead moving > 2 m/s, at the real decision times), what does
the VLM say (CoC) and does the car actually go (logged ego speed 1.6 / 3.2 s later; the drives executed Q3's own plan)? Also the CoC as a
departure detector. gcol / b1 / b2 drives (gv4 / gv5e family).    python -I depart_coc.py      -> appended to RESULT_depart_head.md"""
import re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import trigger_cadence as TC  # noqa: E402
GO = re.compile(r"resum|proceed|accelerat|\bgo\b|\bgoes\b|start|moving|move forward|green|clear", re.I)
STOP = re.compile(r"\bstop|wait|yield|\bred\b|hold|keep distance|remain", re.I)


def main():
    lines = ["\n# Lead pulling away from our stopped car: what the CoC says and whether the car goes (decision times)\n",
             "| pool | departures (decisions) | CoC go-words / stop-words / other | car > 1.5 m/s 1.6 s later | car > 1.5 m/s 3.2 s later | CoC go-words as detector: precision / recall |",
             "|---|---|---|---|---|---|"]
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us", "coc"]].rename(columns={"session_uuid": "session", "t0_us": "t"})
        R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates(["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        D = TC.asof(R, T, tol=200_000)
        for dt, nm in ((1_600_000, "v16"), (3_200_000, "v32")):
            L = R.assign(t=R.t + dt)[["session", "t"]]; Lv = TC.asof(L, T[["session", "t", "ego_speed"]], tol=400_000).rename(columns={"ego_speed": nm})
            D = D.merge(Lv.assign(t=Lv.t - dt), on=["session", "t"], how="left")
        D = D[np.isfinite(D.ego_speed)]; S = D[D.ego_speed < 2.0]
        dep = ((S.front_gap > 8) & (S.front_gap < 40) & (S.front_speed > 2)).to_numpy(); c = S.coc.fillna("").to_numpy()
        go = np.array([bool(GO.search(x)) and not bool(STOP.search(x)) for x in c]); st = np.array([bool(STOP.search(x)) for x in c])
        n = int(dep.sum()); v16 = S.v16.to_numpy(float); v32 = S.v32.to_numpy(float)
        tp = int((go & dep).sum()); fp = int((go & ~dep).sum())
        lines.append(f"| {pool} | {n} | {int((go & dep).sum())} / {int((st & dep).sum())} / {int((~go & ~st & dep).sum())} | {int((v16[dep] > 1.5).sum())} of {int(np.isfinite(v16[dep]).sum())} | "
                     f"{int((v32[dep] > 1.5).sum())} of {int(np.isfinite(v32[dep]).sum())} | {tp / max(tp + fp, 1):.0%} / {tp / max(n, 1):.0%} |")
        ex = [x for x, d in zip(c, dep) if d and STOP.search(x)][:6]
        lines.append(f"|  | stop-words CoCs while the lead pulls away, e.g.: {'; '.join(e[:70] for e in ex)} | | | | |")
    open(V + "RESULT_depart_head.md", "a").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
