#!/usr/bin/env python3
"""Vision module v1 (D380): metrics of vm_eval.py predictions against the lane-relative truth (and the deployed heads with --baseline
predictions). Decision-oriented: gap error by range, over-estimation of the lead gap (the dangerous direction), closing speed error,
80 % interval coverage of the Laplace scale, lane offset / road edge error, next-lane 'departure' false fires, rear TTC < 4 s detection.
    python vm_metrics.py PRED.npz [PRED_drop_tele.npz] [--calib CKPT_cal.pt] [--index <SFT_ROOT>/vf_frames/vm2] > report.md"""
import sys
import numpy as np, pandas as pd
import vm_spec as SP

FR = "<SFT_ROOT>/vf_frames"; IX = f"{FR}/vm"
sig = lambda x: 1 / (1 + np.exp(-x))


def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); m = np.isfinite(p); y, p = y[m], p[m]
    if y.all() or (~y).all():
        return float("nan")
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


CALIB = None
IX_OVERRIDE = None


def load(path):
    z = np.load(path); rows = z["rows"]; SP.match(z["P"].shape[1]); P = SP.apply_calib(z["P"].astype(np.float32), CALIB)
    Y = np.load(f"{IX}/targets.npy", mmap_mode="r")[rows]; E = pd.read_parquet(f"{IX}/ends.parquet").set_index("row").loc[rows].reset_index()
    pred = {}
    for j, (name, kind, sc) in enumerate(SP.TARGETS[:P.shape[1]]):
        if kind == "bce":
            pred[name] = sig(P[:, j, 0])
        else:
            pred[name] = P[:, j, 0] * sc; pred[name + "_b"] = np.exp(np.clip(P[:, j, 1], -5, 4)) * sc
    truth = {name: Y[:, j] for j, (name, _, _) in enumerate(SP.TARGETS[:Y.shape[1]])}
    return z, E, pred, truth


def flags(E):
    A = pd.concat([pd.read_parquet(f"{FR}/dg6/a3_tags.parquet", columns=["session", "t", "hn_adj_move_own_stand", "pos_depart", "hn_rear_adj"]),
                   pd.concat([pd.read_parquet(f, columns=["session", "t", "hn_adj_move_own_stand", "pos_depart", "hn_rear_adj"]) for f in
                              __import__("glob").glob(f"{FR}/dg6r/parts/*.tags.parquet")])])
    A["session"] = A.session.astype(str)
    return E[["session", "t"]].merge(A, on=["session", "t"], how="left").fillna(False)


def gap_table(name, pred, truth, bins, out, base=None):
    y = truth[f"{name}_gap"]; p = pred[f"{name}_gap"]; b = pred[f"{name}_gap_b"]; m0 = truth[f"{name}_pres"] == 1
    out.append(f"| range | n | median abs err | mean abs err | within 1 m | over-estimated > 2 m | under-estimated > 2 m | 80 % interval covers |" +
               (" old heads median | old within 1 m | old over > 2 m |" if base is not None else ""))
    out.append("|---|---|---|---|---|---|---|---|" + ("---|---|---|" if base is not None else ""))
    for lo, hi in bins:
        m = m0 & (y >= lo) & (y < hi) & np.isfinite(p)
        if m.sum() < 10:
            continue
        e = p[m] - y[m]; cov = np.mean(np.abs(e) <= b[m] * np.log(5))
        row = f"| {lo}-{hi} m | {m.sum()} | {np.median(np.abs(e)):.2f} | {np.mean(np.abs(e)):.2f} | {np.mean(np.abs(e) < 1):.0%} | {np.mean(e > 2):.0%} | {np.mean(e < -2):.0%} | {cov:.0%} |"
        if base is not None:
            eb = base[m] - y[m]; row += f" {np.median(np.abs(eb)):.2f} | {np.mean(np.abs(eb) < 1):.0%} | {np.mean(eb > 2):.0%} |"
        out.append(row)


def main():
    global CALIB, IX
    args = sys.argv[1:]
    if "--calib" in args:
        i = args.index("--calib"); import torch; CALIB = torch.load(args[i + 1], map_location="cpu").get("calib"); del args[i:i + 2]
    if "--index" in args:
        i = args.index("--index"); IX = args[i + 1]; del args[i:i + 2]
    sys.argv = [sys.argv[0]] + args
    z, E, pred, truth = load(sys.argv[1]); out = [f"# vision module v1 metrics: {sys.argv[1]}", "", f"end times {len(E)}, drives {E.session.nunique()}, scenes {E.scene.nunique()}", ""]
    has_b = "B_front" in z.files
    if has_b:
        Bf, Br, Bd = z["B_front"], z["B_rear"], z["B_dep"]
    # presence
    out += ["## Presence (is there a vehicle in this lane slot?)", "", "| slot | rate | AUC | mean predicted | accuracy at 0.5 |", "|---|---|---|---|---|"]
    for s in SP.SLOTS:
        y = truth[f"{s}_pres"]; p = pred[f"{s}_pres"]
        out.append(f"| {s} | {y.mean():.1%} | {auc(y == 1, p):.3f} | {p.mean():.1%} | {np.mean((p > 0.5) == (y == 1)):.1%} |")
    for name, bins in (("F0", [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, 80)]), ("R0", [(0, 5), (5, 10), (10, 20), (20, 30), (30, 50)])):
        out += ["", f"## {name} gap (our lane {'front' if name[0] == 'F' else 'rear'}), metres", ""]
        base = (10 * Bf[:, 5] if name == "F0" else 10 * Br[:, 5]) if has_b else None
        gap_table(name, pred, truth, bins, out, base)
    out += ["", "## Speeds of the slot vehicle (present, gap < 40 m)", "", "| slot | n | speed MAE m/s | closing MAE m/s | old heads closing MAE | lateral speed MAE | accel MAE | 1.6 s move MAE m | 3.2 s move MAE m | oncoming AUC |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SP.SLOTS:
        m = (truth[f"{s}_pres"] == 1) & (truth[f"{s}_gap"] < 40)
        if m.sum() < 20:
            continue
        mae = lambda f: np.nanmean(np.abs(pred[f"{s}_{f}"][m] - truth[f"{s}_{f}"][m]))
        old = ""
        if has_b and s in ("F0", "R0"):
            ob = 3 * (Bf[:, 6] if s == "F0" else Br[:, 6]); old = f"{np.nanmean(np.abs(ob[m] - truth[f'{s}_close'][m])):.2f}"
        out.append(f"| {s} | {m.sum()} | {mae('spd'):.2f} | {mae('close'):.2f} | {old} | {mae('vl'):.2f} | {mae('acc'):.2f} | {mae('ds16'):.2f} | {mae('ds32'):.2f} | {auc(truth[f'{s}_onc'][m] == 1, pred[f'{s}_onc'][m]):.3f} |")
    out += ["", "## Ego in lane, road edges, stop line, VRU", "", "| output | n | error | note |", "|---|---|---|---|"]
    for f, unit, k in (("ego_l", "m", 1), ("ego_psi", "deg", 57.2958), ("lane_w", "m", 1)):
        m = np.isfinite(truth[f]); out.append(f"| {f} | {m.sum()} | MAE {np.mean(np.abs(pred[f][m] - truth[f][m])) * k:.3f} {unit} | |")
    for f in ("d_road_left", "d_road_right"):
        m = np.isfinite(truth[f]) & (truth[f] < 10); out.append(f"| {f} (< 10 m) | {m.sum()} | MAE {np.mean(np.abs(pred[f][m] - truth[f][m])):.2f} m | |")
    for f in ("map_ok", "adj_left", "adj_right", "onc_left", "stop_pres", "vru_pres"):
        m = np.isfinite(truth[f]); out.append(f"| {f} | {m.sum()} | AUC {auc(truth[f][m] == 1, pred[f][m]):.3f} | rate {np.nanmean(truth[f]):.1%} |")
    m = truth["stop_pres"] == 1; out.append(f"| stop_dist (present) | {m.sum()} | MAE {np.nanmean(np.abs(pred['stop_dist'][m] - truth['stop_dist'][m])):.2f} m | |")
    m = truth["vru_pres"] == 1; out.append(f"| vru_gap (present) | {m.sum()} | MAE {np.nanmean(np.abs(pred['vru_gap'][m] - truth['vru_gap'][m])):.2f} m | |")
    # decisions
    F = flags(E); stopped = E.ego_v.to_numpy() < 2; moving = ~stopped
    out += ["", "## Guard decisions", ""]
    q = stopped & (truth["F0_pres"] == 1) & (truth["F0_gap"] < 15); e = pred["F0_gap"][q] - truth["F0_gap"][q]
    out.append(f"- Queue (stopped, lead in our lane < 15 m, n {q.sum()}): new within 1 m {np.mean(np.abs(e) < 1):.0%}, over-estimated > 2 m {np.mean(e > 2):.0%}"
               + (f"; old heads {np.mean(np.abs(10 * Bf[q, 5] - truth['F0_gap'][q]) < 1):.0%} / {np.mean(10 * Bf[q, 5] - truth['F0_gap'][q] > 2):.0%}" if has_b else ""))
    lead_mv_new = (pred["F0_pres"] > 0.5) & (pred["F0_spd"] > 1.0) & (pred["F0_gap"] < 40)
    hn = stopped & F.hn_adj_move_own_stand.to_numpy().astype(bool); pos = stopped & (truth["F0_pres"] == 1) & (truth["F0_gap"] < 40) & (truth["F0_spd"] > 1.0)
    neg = stopped & (truth["F0_pres"] == 1) & (truth["F0_gap"] < 40) & (truth["F0_spd"] < 0.5)
    out.append(f"- Lead departure ('our lead moves > 1 m/s', stopped ego): positives {pos.sum()}, standing-lead negatives {neg.sum()}, of them next lane moving {hn.sum()}")
    out.append(f"  - new (lead present & speed > 1 m/s): recall {lead_mv_new[pos].mean():.0%}, false fires on standing leads {lead_mv_new[neg].mean():.1%}, on the next-lane-mover cases {lead_mv_new[hn].mean():.1%}")
    if has_b:
        dep = sig(Bd[:, 0]) > 0.9
        out.append(f"  - deployed departure head v2 (p > 0.9): recall {dep[pos].mean():.0%}, false fires on standing leads {dep[neg].mean():.1%}, on the next-lane-mover cases {dep[hn].mean():.1%}")
    ttc_t = (truth["R0_pres"] == 1) & (truth["R0_close"] > 0.5) & (truth["R0_gap"] / np.maximum(truth["R0_close"], 0.1) < 4) & moving
    ttc_n = (pred["R0_pres"] > 0.5) & (pred["R0_close"] > 0.5) & (pred["R0_gap"] / np.maximum(pred["R0_close"], 0.1) < 4) & moving
    out.append(f"- Rear TTC < 4 s in our lane while moving (n true {ttc_t.sum()} of {moving.sum()}): new precision {ttc_t[ttc_n].mean():.0%}, recall {ttc_n[ttc_t].mean():.0%}, fires {ttc_n.mean():.1%}")
    if has_b:
        c = (sig(Br[:, 1]) > 0.8) & moving
        out.append(f"  - deployed rear head (TTC logit p > 0.8, rule C): precision {ttc_t[c].mean():.0%}, recall {c[ttc_t].mean():.0%}, fires {c.mean():.1%}")
    m = (truth["R0_pres"] == 1) & (truth["R0_gap"] < 30) & (truth["R0_close"] > 1)
    out.append(f"- Follower closing faster than 1 m/s within 30 m (n {m.sum()}): true mean {truth['R0_close'][m].mean():.2f} m/s, new mean {pred['R0_close'][m].mean():.2f}"
               + (f", deployed rear head {3 * Br[m, 6].mean():.2f}" if has_b else ""))
    if len(sys.argv) > 2:
        z2, E2, p2, t2 = load(sys.argv[2]); out += ["", f"## Robustness: {sys.argv[2]}", ""]
        gap_table("F0", p2, t2, [(0, 10), (10, 20), (20, 40), (40, 80)], out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
