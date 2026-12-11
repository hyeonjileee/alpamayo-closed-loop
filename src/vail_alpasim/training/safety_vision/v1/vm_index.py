#!/usr/bin/env python3
"""Vision module v1 (D380): training index. One row per usable end time (all 6 cameras present at ages 0 / 0.4 / 0.8 / 1.6 / 2.4 s),
targets from lane_labels.parquet (lane_labels.py), sampling weight from the A3 flags, split from dg6/split.parquet (+ val_in = 10 % of
the train scenes by md5, the inner validation used to pick checkpoints; H3 and b2hold are only scored at the end).
Clips = 4 consecutive end times 0.4 s apart of one drive (they share 10 frame times, so each image is encoded once per clip).
    python -I vm_index.py [--labels lane_labels2.parquet --out <SFT_ROOT>/vf_frames/vm2]   -> OUT/{ends.parquet, targets.npy, clips.parquet, meta.json}"""
import argparse, hashlib, json, os
import numpy as np, pandas as pd
import vm_spec as SP

FR = "<SFT_ROOT>/vf_frames"; OUT = f"{FR}/vm"; LABELS = "lane_labels.parquet"
FLAGW = {"hn_adj_move_own_stand": 3.0, "hn_adj_move_own_empty": 1.0, "hn_adj_turn": 1.0, "pos_depart": 2.0, "pos_rear_ttc": 2.0, "hn_rear_adj": 0.5}


def ends_for(set_, sess_scene):
    F = pd.read_parquet(f"{FR}/{set_}/frames.parquet") if set_ == "dg6" else pd.concat([pd.read_parquet(f) for f in __import__("glob").glob(f"{FR}/{set_}/parts/*.frames.parquet")])
    F["session"] = F.session.astype(str); F = F[F.session.isin(sess_scene)]
    have = F.groupby(["session", "t"]).cam.nunique(); have = have[have == len(SP.CAMS)].reset_index()[["session", "t"]]
    hs = set(zip(have.session, have.t.astype(np.int64)))
    ok = [all((s, t - int(a * 1e6)) in hs for a in SP.AGES) for s, t in zip(have.session, have.t.astype(np.int64))]
    E = have[ok].copy(); E["t"] = E.t.astype(np.int64); E["set"] = set_
    return E


def main():
    global OUT, LABELS
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default=LABELS); ap.add_argument("--out", default=OUT)
    ap.add_argument("--sets", default="dg6,dg6r"); a = ap.parse_args()
    OUT, LABELS = a.out, a.labels
    os.makedirs(OUT, exist_ok=True)
    split = pd.read_parquet(f"{FR}/dg6/split.parquet").set_index("scene").split
    D = pd.read_parquet(f"{FR}/dg6/drives.parquet")[["session", "scene"]]; sc = dict(zip(D.session.astype(str), D.scene))
    for s_ in a.sets.split(","):
        if s_ != "dg6":
            S = pd.read_parquet(f"{FR}/{s_}/samples.parquet"); S = S[S.note == "ok"]; sc.update(dict(zip(S.sid, S.scene)))
    parts = []
    for set_ in a.sets.split(","):
        E = ends_for(set_, sc)
        L = pd.read_parquet(f"{FR}/{set_}/{LABELS}"); L["session"] = L.session.astype(str)
        A = pd.read_parquet(f"{FR}/{set_}/a3_tags.parquet") if set_ == "dg6" else pd.concat([pd.read_parquet(f) for f in __import__("glob").glob(f"{FR}/{set_}/parts/*.tags.parquet")])
        A["session"] = A.session.astype(str)
        E = E.merge(L, on=["session", "t"], how="inner").merge(A[["session", "t"] + list(FLAGW)], on=["session", "t"], how="left")
        parts.append(E); print(set_, "usable end times", len(E), "drives", E.session.nunique(), flush=True)
    E = pd.concat(parts, ignore_index=True)
    E["scene"] = E.session.map(sc); E["split"] = E.scene.map(split).fillna("none")
    inner = E.scene.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 10 == 0)
    E.loc[(E.split == "train") & inner, "split"] = "val_in"
    w = np.ones(len(E))
    for k, v in FLAGW.items():
        w += v * E[k].fillna(False).astype(float).to_numpy()
    queue = (E.ego_v < 2) & (E.F0_pres == 1) & (E.F0_gap < 15); w += 1.0 * queue.to_numpy()
    w *= np.where(E.set != "dg6", 1.5, 1.0); E["w"] = w
    Y, names = SP.targets(E); np.save(f"{OUT}/targets.npy", Y.astype(np.float32))
    E["row"] = np.arange(len(E))
    E[["set", "session", "scene", "split", "t", "w", "row", "ego_v"]].to_parquet(f"{OUT}/ends.parquet", index=False)
    C = []
    for (set_, s), g in E.groupby(["set", "session"]):
        tt = g.t.to_numpy(); rr = g.row.to_numpy(); o = np.argsort(tt); tt, rr = tt[o], rr[o]; pos = {t: i for i, t in enumerate(tt)}
        for i, t in enumerate(tt):
            js = [pos.get(t - k * 400_000) for k in range(SP.W)]
            if all(j is not None for j in js):
                C.append((set_, s, g.scene.iloc[0], g.split.iloc[0], int(t), *[int(rr[j]) for j in js], float(np.mean(w[rr[js]]))))
    C = pd.DataFrame(C, columns=["set", "session", "scene", "split", "t0"] + [f"r{k}" for k in range(SP.W)] + ["w"])
    C.to_parquet(f"{OUT}/clips.parquet", index=False)
    json.dump({"targets": names, "n_ends": int(len(E)), "n_clips": int(len(C)), "flag_weights": FLAGW}, open(f"{OUT}/meta.json", "w"), indent=1)
    print("ends by split", E.split.value_counts().to_dict()); print("clips by split", C.split.value_counts().to_dict())
    print("targets", Y.shape, "mean weight", round(float(w.mean()), 3), flush=True)


if __name__ == "__main__":
    main()
