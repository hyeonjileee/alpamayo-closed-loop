#!/usr/bin/env python3
"""Step 0 (D426): what extra noise candidates cost in the driver. Per decision as the driver makes it (gen_coc.Runner: G1 225 LoRA; CoC generation seed 42 then
the fallback seeds; forced-CoC prefill; Q3 sampling), then K candidates packed into ONE sequence over the shared prefix (method A, the
packed_step of qsel_label_vf.py / the VF driver: K x 64 action tokens, block-diagonal mask, one prefix copy), each with its own start noise
(seeds 42, 1, 2, ...) and Q3 choosing w per flow step for each candidate (the deployed policy code, one call per candidate and step):
  K = 1 (+0) / 2 (+1) / 3 (+2) / 5 (+4) / 9 (+8) / 16 (+15)
Per K: sampling time (synchronized; expert part / Q3 part / to-trajectory), peak allocated and reserved GPU memory of the sampling stage;
per state also the CoC generation and prefill times and peaks (the driver's peak is the max over its stages), the one-candidate deployed
sample_with_policy time, and plan checks: packed candidate 0 vs the deployed sample (seed 42), packed candidates 1-2 vs one-at-a-time.
    python bench_noise.py --lora L --rows rows_moments.parquet --n 21 --out bench_noise.json   (inside the image, cwd /work/sft)"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/sft")
KS = (1, 2, 3, 5, 9, 16)
SEEDS = [42] + list(range(1, 16))


def _closure(fn, name):
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents


def packed_step(model, cache, step_ref):
    """method A (as qsel_label_vf.py / ctx/entrypoint_gate.py): K candidates as one packed sequence over the shared prefix"""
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


def packed_q3(run, ctx, nav, ppl, seeds, steps=10):
    """K = len(seeds) candidates in one packed sequence, Q3 per candidate per flow step -> (plans K x 64 x 3, weights, times)"""
    import torch
    bm, modeling, model = run.bm, run.modeling, run.model
    sync = torch.cuda.synchronize
    sync(); t_a = time.perf_counter()
    ctx.cache_coc.crop(ctx.coc_prefill); ctx.cache_prompt.crop(ctx.prompt_prefill)      # as DiffusionContext.velocities does before a step
    fc, fp = packed_step(model, ctx.cache_coc, ctx.step_coc), packed_step(model, ctx.cache_prompt, ctx.step_prompt)
    xs = []
    for s in seeds:                                    # each candidate's start noise exactly as sample_with_policy(seed=s) draws it
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        xs.append(torch.randn(1, *model.diffusion.x_dims, device=ctx.device))
    x = torch.cat(xs, 0); K = len(seeds); tt = torch.linspace(0.0, 1.0, steps + 1, device=ctx.device); prev = [1.0] * K; W = []
    cmd = bm.q_command(nav); t_exp = t_q = 0.0
    for i in range(steps):
        dts = tt[i + 1] - tt[i]
        sync(); a = time.perf_counter()
        vc, vp = fc(x, tt[i]), fp(x, tt[i])
        sync(); b = time.perf_counter()
        xc, vcc, vpc = x.detach().cpu(), vc.detach().cpu(), vp.detach().cpu()     # make_state moves them to the CPU anyway
        ws = []
        for k in range(K):
            st = modeling.make_state(cmd, i, steps, float(tt[i]), float(dts), 1.0, prev[k], xc[k:k + 1], vcc[k:k + 1], vpc[k:k + 1])
            w, _ = run.policy.select(ppl, st); ws.append(float(w)); prev[k] = float(w)
        c = time.perf_counter(); t_exp += b - a; t_q += c - b; W.append(ws)
        wt = torch.tensor(ws, device=x.device, dtype=vp.dtype).view(-1, *([1] * (x.dim() - 1)))
        x = (x + dts.to(vp.dtype) * (vp + wt * (vc - vp))).detach()
    sync(); a = time.perf_counter()
    hx, hr = ctx.history_xyz, ctx.history_rot
    xyz = model.action_space.action_to_traj(x, hx.expand(K, *hx.shape[1:]).contiguous(), hr.expand(K, *hr.shape[1:]).contiguous())[0]
    plans = xyz.detach().float().cpu().numpy().reshape(K, -1, 3)
    sync(); t_traj = time.perf_counter() - a
    return plans, np.array(W, np.float32).T, {"total": time.perf_counter() - t_a, "expert": t_exp, "q3": t_q, "traj": t_traj}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--lora", type=Path, required=True); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--rows", type=Path, required=True); ap.add_argument("--n", type=int, default=21); ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import pandas as pd, torch, lora as lora_mod
    from gen_coc import Runner
    slack = int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)
    st = pd.read_parquet(args.rows).sample(args.n, random_state=0)
    run = Runner("cuda:0"); lora_mod.inject(run.model, rank=args.rank, alpha=2.0 * args.rank); lora_mod.load_state_dict(run.model, torch.load(args.lora, map_location="cpu"))
    bm, modeling, model = run.bm, run.modeling, run.model; sync = torch.cuda.synchronize; MiB = 2 ** 20
    recs = []
    for si, r in enumerate(st.itertuples()):
        mi = run.inputs(r.pack, int(r.t0_us), r.nav_text, slack); rec = {"key": r.key}
        with torch.no_grad(), torch.autocast(run.device.type, dtype=torch.bfloat16):
            sync(); torch.cuda.reset_peak_memory_stats(); rec["mem_start"] = torch.cuda.memory_allocated() / MiB; a = time.perf_counter()
            for seed in bm.GENERATION_SEEDS:                  # the driver's _generate_valid_coc
                bm._seed_everything(seed)
                text, ppl, extra = modeling.generate_coc(model, mi, seed=seed, top_p=bm.GENERATION_TOP_P, temperature=bm.GENERATION_TEMPERATURE,
                                                         max_tokens=bm.GENERATION_MAX_TOKENS)
                coc = bm._clean_coc_text(text); ppl = float(ppl) if ppl is not None else math.nan; ntok = int(extra.get("generated_token_count", 0))
                if coc and math.isfinite(ppl) and ppl > 0 and ntok > 0: break
            sync(); rec.update(t_gen=time.perf_counter() - a, coc_tokens=ntok, peak_gen=torch.cuda.max_memory_allocated() / MiB, res_gen=torch.cuda.max_memory_reserved() / MiB)
            torch.cuda.reset_peak_memory_stats(); a = time.perf_counter()
            ctx = modeling.prepare_forced_coc(model, mi, coc, str(run.device), max_tokens=bm.GENERATION_MAX_TOKENS)
            sync(); rec.update(t_prefill=time.perf_counter() - a, peak_prefill=torch.cuda.max_memory_allocated() / MiB, res_prefill=torch.cuda.max_memory_reserved() / MiB)
            torch.cuda.reset_peak_memory_stats(); a = time.perf_counter()
            bm._seed_everything(bm.DIFFUSION_SEED)              # the deployed one-candidate sampling
            action, _ = modeling.sample_with_policy(ctx, bm.q_command(r.nav_text), ppl, policy=run.policy, seed=bm.DIFFUSION_SEED, fixed_weight=1.0)
            p_dep = model.action_space.action_to_traj(action, ctx.history_xyz, ctx.history_rot)[0].detach().float().cpu().numpy().reshape(-1, 3)
            sync(); rec.update(t_deployed=time.perf_counter() - a, peak_deployed=torch.cuda.max_memory_allocated() / MiB, res_deployed=torch.cuda.max_memory_reserved() / MiB)
            seq = {}
            for s in (1, 2):                                    # one-at-a-time references for packed candidates 1-2
                bm._seed_everything(s); act, _ = modeling.sample_with_policy(ctx, bm.q_command(r.nav_text), ppl, policy=run.policy, seed=s, fixed_weight=1.0)
                seq[s] = model.action_space.action_to_traj(act, ctx.history_xyz, ctx.history_rot)[0].detach().float().cpu().numpy().reshape(-1, 3)
            for K in KS:
                sync(); torch.cuda.reset_peak_memory_stats()
                plans, W, tm = packed_q3(run, ctx, r.nav_text, ppl, SEEDS[:K])
                rec[f"K{K}"] = {**{k: round(v, 4) for k, v in tm.items()}, "peak": torch.cuda.max_memory_allocated() / MiB, "res": torch.cuda.max_memory_reserved() / MiB,
                                "d0_vs_deployed": float(np.abs(plans[0] - p_dep).max()),
                                "d_vs_seq": [float(np.abs(plans[j] - seq[SEEDS[j]]).max()) for j in (1, 2) if j < K]}
            del ctx
        del mi; torch.cuda.empty_cache(); recs.append(rec)
        print(f"{si + 1}/{len(st)} gen {rec['t_gen']:.2f} s ({rec['coc_tokens']} tok), prefill {rec['t_prefill']:.2f} s, deployed {rec['t_deployed']:.3f} s, "
              + ", ".join(f"K{K} {rec[f'K{K}']['total']:.3f} s" for K in KS) + f"; peaks gen {rec['peak_gen']:.0f} / K16 {rec['K16']['peak']:.0f} MiB", flush=True)
    args.out.write_text(json.dumps(recs, indent=1))
    R = recs[1:]                                                # the first state warms up
    print(f"\n{len(R)} states (first dropped as warm-up); means:")
    base_dec = np.mean([x["t_gen"] + x["t_prefill"] + x["t_deployed"] for x in R])
    print(f"  decision as deployed: gen {np.mean([x['t_gen'] for x in R]):.3f} + prefill {np.mean([x['t_prefill'] for x in R]):.3f} + sampling {np.mean([x['t_deployed'] for x in R]):.3f} = {base_dec:.3f} s; "
          f"peak allocated gen {max(x['peak_gen'] for x in R):.0f}, prefill {max(x['peak_prefill'] for x in R):.0f}, sampling {max(x['peak_deployed'] for x in R):.0f} MiB; "
          f"reserved max {max(max(x['res_gen'], x['res_prefill'], x['res_deployed']) for x in R):.0f} MiB")
    for K in KS:
        tot = np.array([x[f"K{K}"]["total"] for x in R]); k1 = np.array([x["K1"]["total"] for x in R])
        print(f"  K {K:2d} (+{K - 1:2d}): sampling {tot.mean() * 1e3:7.1f} ms (expert {np.mean([x[f'K{K}']['expert'] for x in R]) * 1e3:6.1f}, Q3 {np.mean([x[f'K{K}']['q3'] for x in R]) * 1e3:6.1f}), "
              f"+{(tot - k1).mean() * 1e3:6.1f} ms vs K 1 = +{(tot - k1).mean() / base_dec * 100:5.1f} % of the decision; peak allocated {max(x[f'K{K}']['peak'] for x in R):.0f} MiB "
              f"(+{max(x[f'K{K}']['peak'] - x['K1']['peak'] for x in R):.0f} vs K 1), reserved {max(x[f'K{K}']['res'] for x in R):.0f}; "
              f"cand 0 vs deployed max {max(x[f'K{K}']['d0_vs_deployed'] for x in R):.3f} m"
              + (f", cands 1-2 vs one-at-a-time max {max(max(x[f'K{K}']['d_vs_seq']) for x in R):.3f} m" if K > 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
