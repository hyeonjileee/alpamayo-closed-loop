#!/usr/bin/env python3
"""DAgger collection smoke check (10-25 12:5x): every inference of a JM_VF_LOG_Q3=1 driver run carries vf_q3 (65 world poses), and on the
decisions where the value function kept Q3 (vf_pair q3, k 1) the logged plan equals the plan the driver actually sent at that fresh tick
(rollout_slim plan_xyz; the log is guard_full = the sent plan's guard on a copy of the session state). Prints LOGQ3_OK when all logged
and the kept-Q3 plans agree within 2 cm (the log is rounded to 1 mm).
    python -I check_logq3.py ROOT [ROOT ...]     (rollouts already slimmed)"""
import ast, glob, json, os, pickle, sys
import numpy as np
n_inf = n_log = n_cmp = 0; worst = 0.0; bad = 0
for root in sys.argv[1:]:
    s2d = {os.path.basename(d): d for d in glob.glob(f"{root}/c*/rollouts/clipgt-*/*")}
    for f in glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl"):
        per = {}
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if x.get("event") != "inference": continue
            g = x.get("guidance") or [{}]
            if isinstance(g, str): g = ast.literal_eval(g)
            per.setdefault(x.get("session_uuid"), []).append((x.get("call_index", 0), g[0] if g else {}))
        for sess, rows in per.items():
            rows = [g for _, g in sorted(rows, key=lambda r: r[0])]; n_inf += len(rows); n_log += sum(isinstance(g.get("vf_q3"), dict) for g in rows)
            d = s2d.get(sess)
            if d is None or not os.path.exists(f"{d}/rollout_slim.npz"): continue
            sl = np.load(f"{d}/rollout_slim.npz", allow_pickle=True); b = sl["dbg_bytes"].tobytes(); off = sl["dbg_off"]; j = 0
            for i in range(len(sl["plan_now"])):
                try: dbg = pickle.loads(b[off[i]:off[i + 1]])
                except Exception: continue
                if "reasoning_text" not in dbg: continue
                if j < len(rows):
                    g = rows[j]; q = g.get("vf_q3")
                    if isinstance(q, dict) and g.get("vf_pair") == "q3" and float(g.get("vf_k", 1.0) or 1.0) == 1.0:
                        lx = np.asarray(q["xy"], float).reshape(-1, 2)[:65]; sx = sl["plan_xyz"][i, :65, :2].astype(float); ok = np.isfinite(sx).all(1) & np.isfinite(lx).all(1)
                        dmax = float(np.abs(lx[ok] - sx[ok]).max()) if ok.any() else np.nan; n_cmp += 1; worst = max(worst, dmax if np.isfinite(dmax) else 0.0); bad += int(not (dmax <= 0.02))
                j += 1
print(f"inferences {n_inf}, with vf_q3 {n_log}; kept-Q3 decisions compared {n_cmp}, worst |logged - sent| {worst:.4f} m, over 2 cm {bad}")
print("LOGQ3_OK" if (n_inf > 0 and n_log == n_inf and n_cmp > 0 and bad == 0) else "LOGQ3_FAIL")
