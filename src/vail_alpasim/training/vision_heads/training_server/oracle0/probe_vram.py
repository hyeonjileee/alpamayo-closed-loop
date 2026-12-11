#!/usr/bin/env python3
"""Where the driver's GPU memory goes.
Runs inside the final driver image (hyb_g1s225_gon6_fv2c_esc_rawlog: G1 225 merged LoRA, heads, vision module v1.4), one GPU alone:
  A  the model loaded as the driver loads it (gen_coc.Runner = the runtime loader with the CPU-offloaded input embedding; the image's LoRA
     merged with lora.merge_all_ as entrypoint.py does): allocated memory, and the weights by part (vision tower, int8 language layers,
     lm_head, expert, the rest; torchao tensors counted by their inner tensors)
  B  the auxiliary GPU modules of entrypoint_vf.py: TemporalHeads (heads/*.pt trunks), VisionModule v1.4, the VF's ResNet18 rear trunk (fp32):
     allocated memory each, and one forward on dummy frames of the driver's shapes (activation peak)
  C  decisions as the driver makes them (CoC generation seed 42 -> forced-CoC prefill = two VLM passes -> Q3 sampling): peak allocated /
     reserved per stage, the two KV caches' size, the process-level device use (cudaMemGetInfo sampled every 5 ms: CUDA context included)
Run twice: with the driver's allocator (PYTORCH_CUDA_ALLOC_CONF unset, as the image) and with expandable_segments:True.
    python probe_vram.py --rows rows_moments.parquet --n 7 --out probe_<tag>.json   (inside the image, cwd /work/sft)"""
from __future__ import annotations
import argparse, json, math, os, sys, threading, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/sft")
MiB = 2 ** 20


def tbytes(t) -> int:
    """storage bytes of a tensor, torchao subclasses by their inner tensors"""
    try:
        names, _ = t.__tensor_flatten__()
        return sum(tbytes(getattr(t, n)) for n in names)
    except Exception:
        return int(t.numel() * t.element_size())


def part_of(name: str) -> str:
    for p, lab in (("vlm.model.visual", "vision tower (bf16)"), ("vlm.lm_head", "lm_head (bf16)"), ("vlm.model.language_model.embed_tokens", "input embedding (GPU part)"),
                   ("vlm.model.language_model", "language layers (int8 + norms)"), ("expert", "action expert (bf16)")):
        if name.startswith(p): return lab
    return "other"


class Sampler(threading.Thread):
    """device memory in use (total - free, all of this process incl. the CUDA context) every 5 ms"""
    def __init__(self, torch):
        super().__init__(daemon=True); self.torch = torch; self.max = 0; self.stop = False
    def run(self):
        while not self.stop:
            f, t = self.torch.cuda.mem_get_info(); self.max = max(self.max, t - f); time.sleep(0.005)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=Path, required=True); ap.add_argument("--n", type=int, default=7); ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import pandas as pd, torch, lora as lora_mod
    from gen_coc import Runner
    out = {"alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)")}
    smp = Sampler(torch); torch.cuda.init(); f0, tot = torch.cuda.mem_get_info(); out["device_used_before_load_mib"] = round((tot - f0) / MiB); smp.start()
    # A: the model as the driver loads it
    run = Runner("cuda:0"); model = run.model
    names = lora_mod.inject(model, rank=int(os.environ.get("JM_SFT_RANK", 16)), alpha=float(os.environ.get("JM_SFT_ALPHA", 32)))
    lora_mod.load_state_dict(model, torch.load(os.environ.get("JM_SFT_LORA", "/app/jm_sft/lora.pt"), map_location="cpu")); merged = lora_mod.merge_all_(model)
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    emb = model.vlm.get_input_embeddings()
    parts = {}
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        if p.device.type == "cuda": parts[part_of(n)] = parts.get(part_of(n), 0) + tbytes(p)
    out["A"] = {"allocated_mib": round(torch.cuda.memory_allocated() / MiB), "reserved_mib": round(torch.cuda.memory_reserved() / MiB),
                "device_used_mib": round((tot - torch.cuda.mem_get_info()[0]) / MiB), "weights_by_part_mib": {k: round(v / MiB) for k, v in sorted(parts.items(), key=lambda x: -x[1])},
                "input_embedding_type": type(emb).__name__, "q_policy_mib": round(sum(tbytes(p) for m in run.policy.members for p in m.model.parameters()) / MiB, 1),
                "lora_merged": merged}
    print(json.dumps({"A": out["A"]}), flush=True)
    # B: auxiliary modules of entrypoint_vf.py
    sys.path[:0] = ["/app/jm_sft", "/app/jm_sft/vm"]
    aux = {}
    def load(name, fn):
        torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated()
        try:
            obj = fn(); torch.cuda.synchronize(); aux[name] = {"weights_mib": round((torch.cuda.memory_allocated() - a0) / MiB, 1)}; return obj
        except Exception as e:
            aux[name] = {"error": repr(e)[:300]}; return None
    import heads_rt as HR
    hdir = "/app/jm_sft/heads"; files = {g: f"{hdir}/{g}.pt" for g in HR.GROUPS + ("front_depart",) if os.path.exists(f"{hdir}/{g}.pt")}
    heads = load("heads (TemporalHeads)", lambda: HR.TemporalHeads(files, "/app/jm_sft/resnet18-f37072fd.pth", torch.device("cuda:0")))
    if heads is not None:
        aux["heads (TemporalHeads)"]["trunks"] = {str(k): [type(v).__name__, str(next(v.parameters()).dtype), round(sum(tbytes(p) for p in v.parameters()) / MiB, 1)] for k, v in heads.trunks.items()}
        aux["heads (TemporalHeads)"]["groups"] = {g: (str(info) if not isinstance(info, (int, float, str)) else info) for g, info in getattr(heads, "info", {}).items()}
        try:                                                   # one forward per trunk on dummy frames of the heads' shape (n images x 3 x 224 x 392)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); a0 = torch.cuda.memory_allocated(); n_img = 0
            for k, net in heads.trunks.items():
                n = 16; n_img += n; x = torch.zeros(n, 3, 224, 392, device="cuda")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.inference_mode():
                    y = net(x if str(next(net.parameters()).dtype) == "torch.float32" else x.half())
                del x, y
            torch.cuda.synchronize(); aux["heads (TemporalHeads)"]["forward_peak_over_weights_mib"] = round((torch.cuda.max_memory_allocated() - a0) / MiB, 1); aux["heads (TemporalHeads)"]["dummy_images_per_trunk"] = 16
        except Exception as e:
            aux["heads (TemporalHeads)"]["forward_error"] = repr(e)[:300]
    from vm_rt import VisionModule
    vm = load("vision module v1.4", lambda: VisionModule("/app/jm_sft/vm/vm_v1.4.pt", "/app/jm_sft/dinov3_repo", "/app/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth", device="cuda"))
    if vm is not None:
        aux["vision module v1.4"]["parts"] = {n: [str(next(m.parameters()).dtype), round(sum(tbytes(p) for p in m.parameters()) / MiB, 1)] for n, m in (("enc", vm.enc), ("dec", vm.dec))}
    import torchvision
    def rear():
        m = torchvision.models.resnet18(); m.load_state_dict(torch.load("/app/jm_sft/resnet18-f37072fd.pth", map_location="cpu"))
        return torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4).eval().to("cuda")
    rnet = load("VF rear trunk (ResNet18 fp32)", rear)
    if rnet is not None:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); a0 = torch.cuda.memory_allocated()
        with torch.autocast(device_type="cuda", enabled=False), torch.inference_mode():
            y = rnet(torch.zeros(6, 3, 224, 400, device="cuda")); del y
        torch.cuda.synchronize(); aux["VF rear trunk (ResNet18 fp32)"]["forward_peak_over_weights_mib"] = round((torch.cuda.max_memory_allocated() - a0) / MiB, 1)
    out["B"] = aux; print(json.dumps({"B": aux}), flush=True)
    # C: decisions
    bm, modeling = run.bm, run.modeling; slack = int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)
    st = pd.read_parquet(args.rows).sample(args.n, random_state=1); recs = []
    calls = []
    orig_vlm_forward = model.vlm.forward
    def vlm_forward(*a, **k):                                   # per VLM call inside prepare_forced_coc: peak over the call
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); a0 = torch.cuda.memory_allocated()
        r = orig_vlm_forward(*a, **k); torch.cuda.synchronize()
        calls.append({"len": int((k.get("input_ids") if k.get("input_ids") is not None else a[0]).shape[1]), "start_mib": round(a0 / MiB), "peak_mib": round(torch.cuda.max_memory_allocated() / MiB),
                      "end_mib": round(torch.cuda.memory_allocated() / MiB)})
        return r
    for i, r in enumerate(st.itertuples()):
        mi = run.inputs(r.pack, int(r.t0_us), r.nav_text, slack); rec = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); rec["start_mib"] = round(torch.cuda.memory_allocated() / MiB)
            for seed in bm.GENERATION_SEEDS:
                bm._seed_everything(seed)
                text, ppl, extra = modeling.generate_coc(model, mi, seed=seed, top_p=bm.GENERATION_TOP_P, temperature=bm.GENERATION_TEMPERATURE, max_tokens=bm.GENERATION_MAX_TOKENS)
                coc = bm._clean_coc_text(text); ppl = float(ppl) if ppl is not None else math.nan
                if coc and math.isfinite(ppl) and ppl > 0 and int(extra.get("generated_token_count", 0)) > 0: break
            torch.cuda.synchronize(); rec.update(gen_peak_mib=round(torch.cuda.max_memory_allocated() / MiB), gen_res_mib=round(torch.cuda.max_memory_reserved() / MiB), after_gen_mib=round(torch.cuda.memory_allocated() / MiB))
            calls.clear(); model.vlm.forward = vlm_forward
            try:
                ctx = modeling.prepare_forced_coc(model, mi, coc, "cuda:0", max_tokens=bm.GENERATION_MAX_TOKENS)
            finally:
                model.vlm.forward = orig_vlm_forward
            rec["prefill_calls"] = list(calls)
            kv = lambda c: sum(tbytes(t) for layer in (getattr(c, "layers", None) or []) for t in (getattr(layer, "keys", None), getattr(layer, "values", None)) if t is not None) or \
                sum(tbytes(t) for t in list(getattr(c, "key_cache", [])) + list(getattr(c, "value_cache", [])))
            rec.update(kv_coc_mib=round(kv(ctx.cache_coc) / MiB, 1), kv_prompt_mib=round(kv(ctx.cache_prompt) / MiB, 1), coc_prefill=ctx.coc_prefill, prompt_prefill=ctx.prompt_prefill,
                       after_prefill_mib=round(torch.cuda.memory_allocated() / MiB))
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            bm._seed_everything(bm.DIFFUSION_SEED)
            action, _ = modeling.sample_with_policy(ctx, bm.q_command(r.nav_text), ppl, policy=run.policy, seed=bm.DIFFUSION_SEED, fixed_weight=1.0)
            torch.cuda.synchronize(); rec.update(sample_peak_mib=round(torch.cuda.max_memory_allocated() / MiB), res_mib=round(torch.cuda.memory_reserved() / MiB))
            del ctx, action
        del mi; recs.append(rec); print(json.dumps(rec), flush=True)
    smp.stop = True; smp.join()
    out["C"] = recs; out["device_used_max_mib"] = round(smp.max / MiB); out["reserved_max_mib"] = round(torch.cuda.max_memory_reserved() / MiB)
    args.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"device_used_max_mib": out["device_used_max_mib"], "alloc_conf": out["alloc_conf"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
