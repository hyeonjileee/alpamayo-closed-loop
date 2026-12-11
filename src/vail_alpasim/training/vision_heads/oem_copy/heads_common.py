"""Targets and report of the time-aware heads, shared by temporal_heads4.py (the same definitions as temporal_heads3.py, which keeps its
own copy because it was already running on the remote when this was split out, 10-25 00:3x)."""
import numpy as np
import temporal_heads3 as TH


def targets(g, tz, tpos, keys, allages):
    n = len(keys); T = {"g": g}
    if g in ("rear", "front"):
        gap = tz[f"{g}_gap"].to_numpy(float); close = tz[f"{g}_close"].to_numpy(float); near_m, ttc_m, gclip = (15, 6, 40) if g == "rear" else (20, 4, 60)
        mv = (tz.front_speed.to_numpy(float) > 1.0) if g == "front" else np.zeros(n, bool)
        in30 = gap < 30; fast = in30 & (close > 2); slow = in30 & (close > 0) & (close < 1); appr = in30 & (close > 0.5); rece = in30 & (close < -0.5)
        Y = np.c_[gap < near_m, (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < ttc_m), fast, mv, appr, np.clip(gap, 0, gclip) / 10, np.where(gap < gclip, np.clip(close, -10, 10), 0) / 3].astype(np.float32)
        Mk = np.c_[np.ones(n), np.ones(n), fast | slow, in30 if g == "front" else np.zeros(n), appr | rece, np.ones(n), gap < gclip].astype(np.float32)
        fa = np.stack([tpos[f"{g}_gap"].reindex([(s, t - k * 100_000) for k in allages]).to_numpy(float) for s, t in keys]); fa = np.clip(fa, 0, gclip) / 10
        T.update(gap=gap, close=close, mv=mv, in30=in30, fast=fast, slow=slow, appr=appr, rece=rece, gclip=gclip)
    else:
        side = "left" if g == "side_left" else "right"; dx = tz[f"{side}_dx"].to_numpy(float); rel = tz[f"{side}_rel"].to_numpy(float)
        pres = np.abs(dx) < 10; beside = np.abs(dx) < 5; behind = (dx > -15) & (dx < 0) & (rel > 1.0); in15 = np.abs(dx) < 15
        appr = in15 & (((dx < 0) & (rel > 0.5)) | ((dx >= 0) & (rel < -0.5))); rece = in15 & (((dx < 0) & (rel < -0.5)) | ((dx >= 0) & (rel > 0.5)))
        Y = np.c_[pres, beside, behind, np.zeros(n), appr, np.clip(dx, -15, 15) / 5, np.clip(rel, -10, 10) / 3].astype(np.float32)
        Mk = np.c_[np.ones(n), np.ones(n), np.ones(n), np.zeros(n), appr | rece, pres, pres].astype(np.float32)
        fa = np.stack([tpos[f"{side}_dx"].reindex([(s, t - k * 100_000) for k in allages]).to_numpy(float) for s, t in keys]); fa = np.clip(np.abs(fa), 0, 15) / 5
        T.update(dx=dx, rel=rel, pres=pres, beside=beside, behind=behind, appr=appr, rece=rece)
    T.update(Y=Y, Mk=Mk, fm=np.isfinite(fa).astype(np.float32), fa=np.nan_to_num(fa).astype(np.float32))
    return T


def report(out, g, T, res, rtr, isdec, n):
    auc, r2, say, Y = TH.auc, TH.r2, TH.say, T["Y"]
    for setname, sm in (("all sequence ends", np.ones(n, bool)), ("decision times", isdec)):
        if g in ("rear", "front"):
            gap, close, mv, in30, fast, slow, appr, rece, gclip = (T[k] for k in ("gap", "close", "mv", "in30", "fast", "slow", "appr", "rece", "gclip"))
            say(out, f"{setname}: vehicle within 30 m {in30[sm].mean():.1%} ({in30[sm].sum()}), fast {fast[sm].sum()}, slow {slow[sm].sum()}, approaching {appr[sm].sum()} / receding {rece[sm].sum()}" + (f", lead moving {mv[sm & in30].sum()} of {(sm & in30).sum()}" if g == "front" else ""))
            say(out, "| model | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |"); say(out, "|---|---|---|---|---|---|---|---|")
            for c in res:
                for lab, P, ok in ((c, res[c], np.ones(n, bool)), (f"{c} train (in-fold)", rtr[c], np.isfinite(rtr[c][:, 0]))):
                    q = sm & ok; fs = (fast | slow) & q; ar = (appr | rece) & q; w = in30 & q; yg = np.clip(gap, 0, gclip); yc = np.clip(close, -10, 10)
                    say(out, f"| {lab} | {auc(Y[q, 0], P[q, 0]):.3f} | {auc(Y[q, 1], P[q, 1]):.3f} | {auc(fast[fs], P[fs, 2]):.3f} | {auc(appr[ar], P[ar, 4]):.3f} | {r2(P[w, 5] * 10, yg[w]):.3f} | "
                        f"{r2(P[w, 6] * 3, yc[w]):.3f} | {auc(mv[w], P[w, 3]) if g == 'front' else float('nan'):.3f} |")
        else:
            dx, rel, pres, beside, behind, appr, rece = (T[k] for k in ("dx", "rel", "pres", "beside", "behind", "appr", "rece"))
            say(out, f"{setname}: occupied (10 m) {pres[sm].mean():.1%} ({pres[sm].sum()}), beside (5 m) {beside[sm].sum()}, closing from behind {behind[sm].sum()}, getting closer {appr[sm].sum()} / farther {rece[sm].sum()}")
            say(out, "| model | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |"); say(out, "|---|---|---|---|---|---|---|")
            for c in res:
                for lab, P, ok in ((c, res[c], np.ones(n, bool)), (f"{c} train (in-fold)", rtr[c], np.isfinite(rtr[c][:, 0]))):
                    q = sm & ok; w = pres & q; ar = (appr | rece) & q
                    say(out, f"| {lab} | {auc(pres[q], P[q, 0]):.3f} | {auc(beside[q], P[q, 1]):.3f} | {auc(behind[q], P[q, 2]):.3f} | {auc(appr[ar], P[ar, 4]):.3f} | {r2(P[w, 5] * 5, np.clip(dx, -15, 15)[w]):.3f} | "
                        f"{r2(P[w, 6] * 3, np.clip(rel, -10, 10)[w]):.3f} |")
