#!/usr/bin/env python3
"""Front 'lead departing' head (the deployed front head catches a lead pulling away from our stopped
car poorly - b2 at decisions: A gap + speed precision 50 % / recall 27 %, B lead-moving head 18 % / 45 %, trigger_cadence.py).
Samples: every truth time of gcol / b1 / b2 (0.4 / 0.2 / 0.2 s) with the ego below 2 m/s and a lead within 60 m (lane band); front_wide frames at
the deployed heads' ages 0, 0.4, ..., 2.4 s. Targets: depart = lead 8-40 m ahead moving > 2 m/s (<SRV>-75's 'lead gone' truth, BCE); lead speed
(/3, clipped 0-8, lead within 40 m) and gap (/10, clipped 60) as Huber regressions; the per-age gap as the frame auxiliary (as temporal_heads3).
Model: temporal_heads3.STHead (DINOv3 ConvNeXt-T stage 3 features, d 64) started from the deployed front head (its lead-moving and gap rows seed
the new output layer). Train on gcol + b1: 3 scene-grouped folds -> out-of-fold, early stopping on 15 % held-out training scenes (patience 3,
cap 10 epochs); final model on all of gcol + b1, applied to b2 (new data, as the deployed heads). CPU (GPUs busy).
    python -I depart_head.py      -> RESULT_depart_head.md, <SFT_ROOT>/vf_frames/depart_head/ (front_depart.pt, preds_<pool>.parquet)"""
import os, sys, time
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
os.environ.setdefault("DINOV3_REPO", V + "ctx_hk/dinov3_repo")
import temporal_heads3 as TH  # noqa: E402
TH.DEV = "cpu"
# 10-25 19:2x: LABEL=v2 -> depart = lead within 40 m moving > 1 m/s
# (the v1 label 8-40 m and > 2 m/s missed the start itself: most v1 'false alarms' were leads already moving at 1-2 m/s or within 8 m)
LABEL = os.environ.get("LABEL", "v1")
OUTD = "<SFT_ROOT>/vf_frames/depart_head/" if LABEL == "v1" else f"<SFT_ROOT>/vf_frames/depart_head_{LABEL}/"; os.makedirs(OUTD, exist_ok=True); OUT = []
RES = V + ("RESULT_depart_head.md" if LABEL == "v1" else f"RESULT_depart_head_{LABEL}.md")
CAM = "camera_front_wide_120fov"; AGES = [0, 4, 8, 12, 16, 20, 24]; NC, CH = 336, 384
sig = lambda x: 1 / (1 + np.exp(-x))


def say(s=""):
    print(s, flush=True); OUT.append(s); open(RES, "w").write("\n".join(OUT) + "\n")


def dep_of(D):
    """v1: lead 8-40 m ahead moving > 2 m/s (<SRV>-75's 'lead gone'); v2: lead within 40 m moving > 1 m/s (the lead has started)"""
    return ((D.front_gap > 8) & (D.front_gap < 40) & (D.front_speed > 2)) if LABEL == "v1" else ((D.front_gap < 40) & (D.front_speed > 1.0))


def samples(pool):
    T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
    Fr = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/frames.parquet"); Fr = Fr[Fr.cam == CAM]
    fpos = {(str(s), int(t)): f"<SFT_ROOT>/vf_frames/{pool}/{f}" for s, t, f in zip(Fr.session, Fr.t, Fr.file)}
    S = T[(T.ego_speed < 2.0) & (T.front_gap < 60)]
    Tg = T.set_index(["session", "t"]).front_gap
    rows, seqs, fa = [], [], []
    for r in S.itertuples():
        ids = [fpos.get((r.session, int(r.t) - k * 100_000)) for k in AGES]
        if any(x is None for x in ids): continue
        rows.append(r); seqs.append(ids)
        fa.append(Tg.reindex([(r.session, int(r.t) - k * 100_000) for k in AGES]).to_numpy(float))
    D = pd.DataFrame(rows).drop(columns=["Index"]).assign(pool=pool)
    return D, seqs, np.array(fa)


def main():
    torch.set_num_threads(int(os.environ.get("NT", "16"))); t_all = time.time()
    parts = {p: samples(p) for p in ("gcol", "b1", "b2")}
    D = pd.concat([parts[p][0] for p in parts], ignore_index=True); seqs = [s for p in parts for s in parts[p][1]]; FA = np.concatenate([parts[p][2] for p in parts])
    files, inv = np.unique(np.array(seqs), return_inverse=True); SQ = inv.reshape(len(seqs), len(AGES))
    say(f"# Front 'lead departing' head (CPU)\n\nsamples (ego < 2 m/s, lead within 60 m, all 7 frames present): " +
        ", ".join(f"{p} {int((D.pool == p).sum())} (departing {int(((D.pool == p) & dep_of(D)).sum())})" for p in parts) +
        f"; {len(files)} frames to encode")
    t0 = time.time(); Fe = TH.encode(list(files), "<SFT_ROOT>/vf_frames/weights", 3, "dinov3_cnx_t"); say(f"encoded in {(time.time() - t0) / 60:.1f} min")
    dep = dep_of(D).to_numpy()
    Y = np.c_[dep, np.clip(D.front_speed.to_numpy(float), 0, 8) / 3, np.clip(D.front_gap.to_numpy(float), 0, 60) / 10].astype(np.float32)
    M = np.c_[np.ones(len(D)), D.front_gap.to_numpy(float) < 40, np.ones(len(D))].astype(np.float32)
    fm = np.isfinite(FA).astype(np.float32); FA = (np.clip(np.nan_to_num(FA), 0, 60) / 10).astype(np.float32)
    sc = np.array([f"{p}:{s}" for p, s in zip(D.pool, D.session)]); ages_t = torch.tensor([a / 10 for a in AGES])
    Yt, Mt, FAt, FMt, SQt = (torch.from_numpy(x) for x in (Y, M, FA, fm, SQ))
    ck0 = torch.load(V + "ctx_hk/heads/front.pt", map_location="cpu", weights_only=False)

    def new_model():
        torch.manual_seed(0); m = TH.STHead(1, 3, ncell=NC, nch=CH, drop=0.1)
        st = {k: v for k, v in ck0["state"].items() if not k.startswith("out.")}; m.load_state_dict(st, strict=False)
        with torch.no_grad():
            m.out.weight[0] = ck0["state"]["out.weight"][3]; m.out.bias[0] = ck0["state"]["out.bias"][3]      # lead-moving logit
            m.out.weight[2] = ck0["state"]["out.weight"][5]; m.out.bias[2] = ck0["state"]["out.bias"][5]      # gap / 10
        return m

    def run(m, idx):
        out = np.zeros((len(idx), 3), np.float32); m.eval()
        with torch.no_grad():
            for b in range(0, len(idx), 128):
                ib = torch.from_numpy(idx[b:b + 128]); f = Fe[SQt[ib].reshape(-1)].reshape(len(ib), 1, len(AGES), NC, CH)
                out[b:b + len(ib)] = m(f, ages_t)[0].numpy()
        return out

    def fit(tr):
        trs = np.unique(sc[tr]); np.random.default_rng(7).shuffle(trs); hv = np.isin(sc[tr], trs[:max(1, int(0.15 * len(trs)))])
        fit_i, val_i = tr[~hv], tr[hv]; m = new_model(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
        p_ = float(Y[fit_i, 0].mean()); pw = torch.tensor([min((1 - p_) / max(p_, 1e-3), 20.0)])

        def lossf(ib):
            f = Fe[SQt[ib].reshape(-1)].reshape(len(ib), 1, len(AGES), NC, CH); o, fg = m(f, ages_t); y, mm = Yt[ib], Mt[ib]
            lb = torch.nn.functional.binary_cross_entropy_with_logits(o[:, :1], y[:, :1], pos_weight=pw)
            lr_ = (torch.nn.functional.huber_loss(o[:, 1:], y[:, 1:], reduction="none", delta=0.25) * mm[:, 1:]).sum() / mm[:, 1:].sum().clamp(min=1)
            fmb = FMt[ib]; la = (torch.nn.functional.huber_loss(fg, FAt[ib], reduction="none", delta=0.25) * fmb).sum() / fmb.sum().clamp(min=1)
            return lb + lr_ + 0.3 * la
        best, best_state, best_ep, bad = np.inf, None, 10, 0
        for ep in range(10):
            m.train(); perm = np.random.default_rng(ep).permutation(fit_i); te = time.time()
            for b in range(0, len(perm), 32):
                loss = lossf(torch.from_numpy(perm[b:b + 32])); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = float(np.mean([lossf(torch.from_numpy(val_i[b:b + 256])).item() for b in range(0, len(val_i), 256)]))
            print(f"  epoch {ep + 1}: val loss {vl:.4f} ({time.time() - te:.0f} s)", flush=True)
            if vl < best - 1e-4: best, best_ep, bad = vl, ep + 1, 0; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 3: break
        m.load_state_dict(best_state); return m, best_ep

    dev = np.where(D.pool != "b2")[0]; P = np.full((len(D), 3), np.nan, np.float32); eps = []
    u = np.unique(sc[dev]); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 3)
    for k, part in enumerate(folds):
        te_ = dev[np.isin(sc[dev], part)]; tr_ = dev[~np.isin(sc[dev], part)]
        print(f"fold {k + 1}: train {len(tr_)}, test {len(te_)}", flush=True); m, ep = fit(tr_); eps.append(ep); P[te_] = run(m, te_)
    print("final model on all of gcol + b1", flush=True); m, ep = fit(dev); eps.append(ep); b2 = np.where(D.pool == "b2")[0]; P[b2] = run(m, b2)
    torch.save({"state": m.state_dict(), "group": "front_depart", "cams": (CAM,), "ages": [a / 10 for a in AGES], "layer": 3, "enc": "dinov3_cnx_t", "nout": 3,
                "ncell": NC, "nch": CH, "outputs": ["depart logit", "lead speed / 3", "gap / 10"], "epochs": ep}, OUTD + "front_depart.pt")
    for p in ("gcol", "b1", "b2"):
        q = (D.pool == p).to_numpy()
        D.loc[q, ["session", "t", "ego_speed", "front_gap", "front_speed"]].assign(p_dep=sig(P[q, 0]), speed_hat=3 * P[q, 1], gap_hat=10 * P[q, 2]).to_parquet(OUTD + f"preds_{p}.parquet")
    say(f"epochs kept (folds, final): {eps}; total {(time.time() - t_all) / 60:.0f} min")


if __name__ == "__main__":
    main()
