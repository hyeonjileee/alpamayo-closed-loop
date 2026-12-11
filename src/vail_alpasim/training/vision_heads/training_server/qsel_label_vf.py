#!/usr/bin/env python3
"""[value-function copy, D314: states without a full human future are kept (NaN future); pair-sweep copy, D312: 25 pairs from sweep/gate_features.py] Gate labels + inputs for many states (B, D266/D267; 10-23 13:xx packed version - the old batched one is qsel_label_batched_1021.py).
Per state, at the deployment noise (seed 42): the 5 candidate plans (CANDIDATES pairs, flow steps 0-4 | 5-9) sampled the way the
gate driver does it (METHOD A "packed", the same packed_step as ~/gate_bench_remote/ctx/entrypoint_gate.py: all candidates' action
tokens in one batch-1 sequence over the shared VLM prefix, block-diagonal mask, normal cache update + crop; candidate order
[DEFAULT] + the rest, the default 1|1 block's step-0 / step-5 velocities are the branch features) -> plans, errors vs the human
(err/lon/lat at 0.5-5 s), branch velocities, ego history, CoC text / ppl / nav, the gate feature dict (gate_features.features);
the VLM hidden vectors at the last prompt token (right before CoC) and the last forced-CoC token (right after CoC), last decoder layer, taken by a
forward hook on that layer (last position only; no output_hidden_states), stored fp16;
with --seed2: the same at a second noise (suffix _s<seed2>; 10-23 13:1x all states: cross-noise CV,
noise augmentation, noise-averaged targets); the human future (future_xyz / future_rot) is saved for offline k re-timing labels.
--nav PARQUET (scene_id, t0_us, nav_hyb): the nav text given to the model and the features (hybrid route_nav), else the manifest's.
Runs inside the image: python qsel_label.py --lora L --states S.parquet --out O.parquet [--nav N] [--seed2 123] [--limit N]"""
from __future__ import annotations
import argparse, gc, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/sft")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_features as GF

EXTRA = {f"{t:.1f}s": int(round(t / 0.1)) - 1 for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)}
ORDER = [GF.DEFAULT] + [p for p in GF.CANDIDATES if p != GF.DEFAULT]   # block order = the driver's


def errs(pred, fx, fr) -> dict:
    out = {}
    for name, k in list(EXTRA.items()) + [("1.6s", 15), ("3s", 29), ("5s", 49)]:   # + eval_openloop's names (err_3s, lon_3s ...)
        d = pred[k, :2] - fx[k, :2]; h = np.arctan2(fr[k, 1, 0], fr[k, 0, 0])
        out[f"err_{name}"] = float(np.hypot(*d)); out[f"lon_{name}"] = float(d[0] * np.cos(h) + d[1] * np.sin(h)); out[f"lat_{name}"] = float(-d[0] * np.sin(h) + d[1] * np.cos(h))
    return out


def _closure(fn, name):
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents


def packed_step(model, cache, step_ref):
    """method A (identical to ctx/entrypoint_gate.py packed_step): K candidates as one packed sequence over the shared prefix"""
    import torch
    pos1, mask1, prefill = _closure(step_ref, "position_ids"), _closure(step_ref, "attention_mask"), _closure(step_ref, "prefill")
    n = model.action_space.get_action_space_dims()[0]; dtype = next(model.parameters()).dtype
    extra = {"is_causal": False} if model.config.expert_non_causal_attention else {}; dev = pos1.device
    masks = {}

    def mask_for(K):
        if K not in masks:
            m1 = mask1
            fill = False if m1.dtype == torch.bool else torch.finfo(m1.dtype).min
            M = torch.full((m1.shape[0], m1.shape[1], K * n, prefill + K * n), fill, dtype=m1.dtype, device=m1.device)
            for i in range(K):
                M[:, :, i * n:(i + 1) * n, :prefill] = m1[:, :, :, :prefill]
                M[:, :, i * n:(i + 1) * n, prefill + i * n:prefill + (i + 1) * n] = m1[:, :, :, prefill:prefill + n]
            masks[K] = M
        return masks[K]

    def step(x, t):
        K = x.shape[0]
        emb = model.action_in_proj(x.to(dev, dtype), t.view(1, 1, 1).expand(K, 1, 1).to(dev, dtype))
        if emb.dim() == 2:
            emb = emb.view(K, n, -1)
        emb = emb.reshape(1, K * n, emb.shape[-1])
        pos = pos1.repeat(*([1] * (pos1.dim() - 1)), K)
        out = model.expert(inputs_embeds=emb, position_ids=pos, past_key_values=cache, attention_mask=mask_for(K), use_cache=True, **extra)
        cache.crop(prefill)
        h = out.last_hidden_state[:, -K * n:].reshape(K, n, -1)
        return model.action_out_proj(h).view(-1, *model.action_space.get_action_space_dims())
    return step


def last_decoder_layer(model):
    """the VLM's text decoder layers (the longest ModuleList named 'layers' under model.vlm), last element"""
    import torch
    best = None
    for name, m in model.vlm.named_modules():
        if name.endswith("layers") and isinstance(m, torch.nn.ModuleList) and "visual" not in name:
            if best is None or len(m) > len(best[1]): best = (name, m)
    return best[0], best[1][-1]


def sample(model, ctx, seed, tt, W, scale=1.0):
    """packed candidates from one x0 (block order ORDER) -> (plans dict, vc0, vp0, vc5, vp5) like the driver"""
    import torch
    fc, fp = packed_step(model, ctx.cache_coc, ctx.step_coc), packed_step(model, ctx.cache_prompt, ctx.step_prompt)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    x0 = scale * torch.randn(1, *model.diffusion.x_dims, device=ctx.device)   # 10-23 D293: deployed noise scale (temperature)
    xb = x0.expand(len(ORDER), *x0.shape[1:]).clone()
    for k in range(10):
        vc, vp = fc(xb, tt[k]), fp(xb, tt[k])
        if k == 0: vc0, vp0 = vc[:1], vp[:1]
        if k == 5: vc5, vp5 = vc[:1], vp[:1]
        xb = (xb + (tt[k + 1] - tt[k]).to(vp.dtype) * (vp + W[:, k].to(vp.dtype).view(-1, 1, 1) * (vc - vp))).detach()
    n = xb.shape[0]
    xyz = model.action_space.action_to_traj(xb, ctx.history_xyz.expand(n, *ctx.history_xyz.shape[1:]).contiguous(),
                                            ctx.history_rot.expand(n, *ctx.history_rot.shape[1:]).contiguous())[0].float().cpu().numpy().reshape(n, -1, 3)
    return {p: xyz[j] for j, p in enumerate(ORDER)}, vc0, vp0, vc5, vp5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("<SFT_ROOT>/manifest.parquet"))
    ap.add_argument("--coc-dir", type=Path, default=Path("<SFT_ROOT>/coc"))
    ap.add_argument("--lora", type=Path, required=True); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--states", type=Path, required=True, help="parquet with scene_id, t0_us (subset of the manifest)")
    ap.add_argument("--nav", type=Path, default=None, help="parquet scene_id, t0_us, nav_hyb (hybrid nav text)")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--seed2", type=int, default=None)
    ap.add_argument("--noise-scale", type=float, default=1.0, help="start noise = scale x randn(seed) (D293 temperature)")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rows", type=Path, default=None, help="own-state rows (key, scene_id, t0_us, pack, nav_text, coc, ppl[, coll]); replaces --states")
    args = ap.parse_args()
    import pandas as pd, torch, data, lora as lora_mod
    from gen_coc import Runner
    slack = int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)
    man = pd.read_parquet(args.manifest).drop_duplicates(["scene_id", "t0_us"]).set_index(["scene_id", "t0_us"])
    st = pd.read_parquet(args.rows if args.rows else args.states)
    if args.limit: st = st.head(args.limit)
    own = args.rows is not None   # 10-23 D292: own-state rows carry their pack, live CoC / ppl and hybrid nav; no manifest lookup
    nav = {}
    if args.nav:
        N = pd.read_parquet(args.nav); nav = {(s, int(t)): v for s, t, v in zip(N.scene_id, N.t0_us, N.nav_hyb) if isinstance(v, str) and v}
    run = Runner("cuda:0"); lora_mod.inject(run.model, rank=args.rank, alpha=2.0 * args.rank); lora_mod.load_state_dict(run.model, torch.load(args.lora, map_location="cpu"))
    bm, modeling, model = run.bm, run.modeling, run.model
    W = torch.tensor([[p[0]] * 5 + [p[1]] * 5 for p in ORDER], device=run.device)
    lname, layer = last_decoder_layer(model); grab = []
    hook = layer.register_forward_hook(lambda m, i, o: grab.append(((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy().astype(np.float16),
                                                                    int((o[0] if isinstance(o, tuple) else o).shape[1]))))
    print(f"hidden hook on {lname}[-1]; nav override for {len(nav)} states; seed {args.seed} seed2 {args.seed2}", flush=True)
    keys = ["history", "v_coc0", "v_prompt0", "v_coc5", "v_prompt5", "plans", "hid_prompt_last", "hid_coc_last", "future_xyz", "future_rot"]
    if args.seed2 is not None: keys += [f"{k}_s{args.seed2}" for k in ("v_coc0", "v_prompt0", "v_coc5", "v_prompt5", "plans")]
    rows, arrays, cocs, t_start = [], {k: [] for k in keys}, {}, time.time(); skipped = 0
    for i, row in enumerate(st.itertuples()):
        sc, t0 = row.scene_id, int(row.t0_us)
        if own:
            coc = {"coc": row.coc, "ppl": float(row.ppl)}
            r = pd.Series({"pack": row.pack, "nav_text": row.nav_text, "tags": "", "split": getattr(row, "coll", "own")})
        else:
            if sc not in cocs: cocs = {sc: data.coc_table(args.coc_dir, sc)}
            coc = cocs[sc].get(int(t0))
            if coc is None or (sc, int(t0)) not in man.index: continue
            r = man.loc[(sc, int(t0))]
        nav_text = nav.get((sc, int(t0)), r.nav_text)
        try:   # VF copy (D314): outcome labels come from the actors, so a missing 6.4 s human future is kept as NaN (not skipped)
            fx, fr = data.future_label(data.load_pack(r.pack), int(t0), slack)
        except ValueError:
            skipped += 1; fx, fr = np.full((64, 3), np.nan, np.float32), np.full((64, 3, 3), np.nan, np.float32)
        mi = run.inputs(r.pack, int(t0), nav_text, slack)
        hist = mi["ego_history_xyz"].detach().float().cpu().numpy().reshape(-1, 3)
        grab.clear()
        with torch.no_grad(), torch.autocast(run.device.type, dtype=torch.bfloat16):
            ctx = modeling.prepare_forced_coc(model, mi, coc["coc"], str(run.device), max_tokens=bm.GENERATION_MAX_TOKENS)
            calls = list(grab); grab.clear()
            tt = torch.linspace(0.0, 1.0, 11, device=ctx.device)
            plans, vc0, vp0, vc5, vp5 = sample(model, ctx, args.seed, tt, W, args.noise_scale)
            if args.seed2 is not None: plans2, vc02, vp02, vc52, vp52 = sample(model, ctx, args.seed2, tt, W, args.noise_scale)
        grab.clear()
        # hidden: the VLM calls of prepare_forced_coc (smoke 10-23 13:1x: [prompt + forced CoC = 3101-3105 tokens, prompt only = 3090]),
        # last position each; right after CoC = the LONGEST call (ends at traj_future_start), right before CoC = the prompt-only call
        lens = [c[1] for c in calls]
        h_coc = calls[int(np.argmax(lens))][0] if calls else np.zeros(1, np.float16)
        h_prompt = calls[int(np.argmin([abs(L - mi["tokenized_data"]["input_ids"].shape[1]) for L in lens]))][0] if calls else np.zeros(1, np.float16)
        row = {"key": getattr(row, "key", f"{sc}|{int(t0)}"), "scene_id": sc, "t0_us": int(t0), "coc": coc["coc"], "ppl": float(coc["ppl"]), "nav_text": nav_text, "nav_stored": r.nav_text,
               "tags": r.get("tags", ""), "split": r.get("split", ""), "vlm_calls": ",".join(map(str, lens))}
        for p in GF.CANDIDATES:
            for k, v in errs(plans[p], fx, fr).items(): row[f"{GF.pair_name(p)}|{k}"] = v
        row.update({f"f_{k}": v for k, v in GF.features(hist, nav_text, coc["coc"], coc["ppl"], vc0[0].float().cpu().numpy(), vp0[0].float().cpu().numpy(),
                                                     vc5[0].float().cpu().numpy(), vp5[0].float().cpu().numpy(), plans).items()})
        vals = {"history": hist, "v_coc0": vc0[0], "v_prompt0": vp0[0], "v_coc5": vc5[0], "v_prompt5": vp5[0],
                "plans": np.stack([plans[p] for p in GF.CANDIDATES]), "hid_prompt_last": h_prompt, "hid_coc_last": h_coc,
                "future_xyz": np.asarray(fx, np.float32), "future_rot": np.asarray(fr, np.float32)}   # the human future (k re-timing / other targets offline)
        if args.seed2 is not None:
            s2 = f"_s{args.seed2}"
            for p in GF.CANDIDATES:
                for k, v in errs(plans2[p], fx, fr).items(): row[f"{GF.pair_name(p)}|{k}{s2}"] = v
            row.update({f"f{s2}_{k}": v for k, v in GF.features(hist, nav_text, coc["coc"], coc["ppl"], vc02[0].float().cpu().numpy(), vp02[0].float().cpu().numpy(),
                                                              vc52[0].float().cpu().numpy(), vp52[0].float().cpu().numpy(), plans2).items()})
            vals.update({f"v_coc0{s2}": vc02[0], f"v_prompt0{s2}": vp02[0], f"v_coc5{s2}": vc52[0], f"v_prompt5{s2}": vp52[0],
                         f"plans{s2}": np.stack([plans2[p] for p in GF.CANDIDATES])})
        rows.append(row)
        for k, v in vals.items():
            arrays[k].append(np.asarray(v.float().cpu().numpy() if hasattr(v, "float") and not isinstance(v, np.ndarray) else v,
                                        np.float16 if k.startswith("hid_") else np.float32))
        del ctx, mi
        if i % 20 == 0:
            gc.collect(); torch.cuda.empty_cache()
        if i % 100 == 0:
            print(f"{i}/{len(st)} states, {(time.time() - t_start) / max(i, 1):.2f} s/state, mem {torch.cuda.memory_allocated() / 2**20:.0f} MiB, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, vlm calls {lens}", flush=True)
    hook.remove()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out, index=False)
    np.savez_compressed(args.out.with_suffix(".npz"), scene_id=np.array([r["scene_id"] for r in rows]), t0_us=np.array([r["t0_us"] for r in rows], np.int64),
                        pairs=np.array([GF.pair_name(p) for p in GF.CANDIDATES]), **{k: np.stack(v) for k, v in arrays.items() if v})
    print(f"wrote {args.out} ({len(rows)} states, {skipped} without a full human future (kept, NaN), {(time.time() - t_start) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
