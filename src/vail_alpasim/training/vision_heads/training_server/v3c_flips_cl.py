#!/usr/bin/env python3
"""v3c val182 closed loop vs gv5e: for every scene where v3c lost a pass, gained one, or newly went off road, the v3c drive is identical
to gv5e's until its first k != 1 pick (the VF driver samples only Q3's block). Per scene: the failure and its time, where the two drives
first separate (ego > 0.1 m apart), and every k != 1 pick before the failure with its rule (vf_krule: 1 rear danger, 2 slow-down zone,
3 approaching lead, 4 near lead, 5 safe), forced or learned, speed, Q3 plan bend, nav. Fresh-plan ticks come from rollout_slim's per-tick
debug (no temporal-cache record), matched in order to the session's audit inference rows and checked by the CoC sha256.
    python -I v3c_flips_cl.py      -> RESULT_v3c_flips_cl.md"""
import glob, hashlib, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<HOME>/jm/SFT/sft")
import pcs441 as pc  # noqa: E402
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; OUT = []
V3C = [Path("<SFT_ROOT>/remote_runs/hyb_g1s225_gon5e_vfv3c_cd0_val182")]
GON5E = [Path(p) for p in ("<SFT_ROOT>/eval182_g1s225_gon4", "<SFT_ROOT>/eval182_g1s225_gon4_rerun", "<SFT_ROOT>/eval623_g1s225_gon5e")]
FAILM = ("offroad", "left_corridor_laterally", "collision_at_fault", "collision_rear", "collision_front", "collision_lateral")


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_v3c_flips_cl.md", "w").write("\n".join(OUT) + "\n")


def rdir(roots, scene, rid):
    for root in reversed(roots):
        f = glob.glob(str(root / f"c*/rollouts/{scene}/{rid}"))
        if f: return Path(f[0])
    return None


def drive(roots, scene, r):
    d = rdir(roots, scene, r["rollout_id"]); z = np.load(d / "rollout_slim.npz", allow_pickle=True)
    t0 = int(z["ego_t"][0]); b, o = z["dbg_bytes"], z["dbg_off"]; fresh, coc = [], []
    for i in range(len(o) - 1):
        try: g = pickle.loads(bytes(b[o[i]:o[i + 1]]))
        except Exception: continue
        if isinstance(g, dict) and "jm_adaptive_cache" not in g:
            fresh.append((int(z["plan_now"][i]) - t0) / 1e6); coc.append(g.get("reasoning_text") or "")
    m = pd.read_parquet(d / "metrics.parquet", columns=["name", "timestamps_us", "values"])
    p = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index(); tt = (p.index.values - t0) / 1e6
    tf = {k: float(tt[np.argmax(p[k].values > 0)]) for k in FAILM if k in p and (p[k].values > 0).any()}
    return dict(dir=d, t0=t0, ego_t=(z["ego_t"].astype(np.int64) - t0) / 1e6, ego=z["ego_xyz"][:, :2], fresh=fresh, coc=coc, tfail=tf,
                end=float(tt[-1]), speed=p["dist_traveled_m"].diff().values / np.diff(np.r_[tt[0] - 0.1, tt]) if "dist_traveled_m" in p else None, tt=tt)


def audit(d, rid):
    rows = [json.loads(l) for l in open(d.parent.parent.parent / "driver/b858-q3-audit.jsonl")]
    return sorted([r for r in rows if r.get("event") == "inference" and r.get("session_uuid") == rid], key=lambda r: r["call_index"])


def main():
    A, B = pc.rollouts_of(V3C), pc.rollouts_of(GON5E); common = sorted(set(A) & set(B))
    off = lambda r: r.get("failure_reason") == "offroad" or float((r.get("metrics") or {}).get("offroad") or 0) > 0
    lost = [s for s in common if B[s][0]["passed"] and not A[s][0]["passed"]]; gain = [s for s in common if A[s][0]["passed"] and not B[s][0]["passed"]]
    newoff = [s for s in common if off(A[s][0]) and not off(B[s][0])]; goneoff = [s for s in common if off(B[s][0]) and not off(A[s][0])]
    say("# v3c val182 closed loop: lost / gained passes and new off-road failures vs gv5e (rules before the failure)\n")
    say(f"{len(common)} scenes valid in both. v3c lost {len(lost)} passes, gained {len(gain)}; off road in v3c only {len(newoff)}, in gv5e only {len(goneoff)}.\n")
    for tag, S in (("lost pass", lost), ("new off road", [s for s in newoff if s not in lost]), ("gained pass", gain), ("off road in gv5e only", [s for s in goneoff if s not in gain])):
        for s in S:
            ra, rb = A[s][0], B[s][0]; da, db = drive(V3C, s, ra), drive(GON5E, s, rb); au = audit(da["dir"], ra["rollout_id"])
            ok = len(au) == len(da["fresh"]) and all(hashlib.sha256(c.encode()).hexdigest() == a.get("coc_sha256") for c, a in zip(da["coc"], au))
            n = min(len(da["ego"]), len(db["ego"])); sep = np.hypot(*(da["ego"][:n] - db["ego"][:n]).T); i_sep = int(np.argmax(sep > 0.1)) if (sep > 0.1).any() else None
            t_sep = float(da["ego_t"][i_sep]) if i_sep is not None else None
            tf = min(da["tfail"].values()) if da["tfail"] else da["end"]
            say(f"## {tag}: {s[7:15]} — v3c {ra.get('failure_reason') or 'pass'} (score {ra['score']:.2f}), gv5e {rb.get('failure_reason') or 'pass'} (score {rb['score']:.2f})")
            say(f"- v3c failure metrics first on at: " + (", ".join(f"{k} {v:.1f} s" for k, v in sorted(da['tfail'].items(), key=lambda x: x[1])) or "none") +
                f"; drive end {da['end']:.1f} s. gv5e: " + (", ".join(f"{k} {v:.1f} s" for k, v in sorted(db['tfail'].items(), key=lambda x: x[1])) or "none") + f", end {db['end']:.1f} s")
            say(f"- drives separate (> 0.1 m) at {t_sep if t_sep is None else round(t_sep, 1)} s; audit rows {len(au)} = fresh plans {len(da['fresh'])}, CoC sha match {ok}")
            say("- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):")
            first = None
            for t, a in zip(da["fresh"], au):
                g = (a.get("guidance") or [{}])[0]; k = g.get("vf_k"); kr = g.get("vf_krule") or {}
                if k is None or abs(float(k) - 1.0) < 1e-9: continue
                first = first if first is not None else t
                st = ",".join(x for x in ("r_danger", "zone", "f_appr", "f_near", "free") if kr.get(x))
                say(f"  - {t:5.1f}: k {k}, rule {kr.get('rule')}, {'forced' if kr.get('forced') is not None else 'learned'}, v {kr.get('speed')}, bend {kr.get('heading')}, "
                    f"nav {kr.get('nav_m')}, gap {kr.get('gap')}, [{st}]{'  <- after the failure' if t > tf else ''}")
            last = [(t, a) for t, a in zip(da["fresh"], au) if t <= tf][-3:]
            say("- last 3 decisions before the failure: " + "; ".join(f"{t:.1f} s k {(a.get('guidance') or [{}])[0].get('vf_k')} rule {((a.get('guidance') or [{}])[0].get('vf_krule') or {}).get('rule')}" for t, a in last))
            cl = [(t, a) for t, a in zip(da["fresh"], au) if t <= tf and tf - t <= 3.2]
            say(f"- CoC at the last decision before the failure: {(da['coc'][len(last) and da['fresh'].index(last[-1][0])] if last else '')[:160]}")
            say()


if __name__ == "__main__":
    main()
