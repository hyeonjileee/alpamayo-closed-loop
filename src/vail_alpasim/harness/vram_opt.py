"""VRAM options for the final driver (SFT D427). entrypoint_vf.py imports this module and uses a part
only when its flag is on:
  JM_OPT_SHARED_PREFIX=1  (6) prepare_forced_coc_shared: one prompt-only VLM pass, then a pass over the forced-CoC suffix only (the CoC
                          tokens + cot_end + traj_future_start, attending to the prompt's cache). The conditional (CoC) and unconditional
                          (prompt) caches share the prompt's key / value tensors (SharedPrefixLayer: a read-only prefix + its own suffix,
                          which also takes the expert's action tokens and is cropped back after every flow step). Saves one prompt-length
                          cache (~435 MiB) and the second full VLM pass (~0.4 s). The prompt cache is the stock prompt-only pass bit for
                          bit; the CoC cache's prompt part is that same tensor (the stock full pass recomputed it inside the longer
                          sequence) and its suffix comes from the incremental pass -> not bitwise equal to the stock two-pass prefill.
  JM_OPT_TRIM_DINO=1      (3) the heads' DINOv3 ConvNeXt-T trunks keep only the stages they run (stage 4, its downsample layer and the
                          final norms were loaded and never used)
  JM_OPT_BF16_AUX=1       (4) Conv2d / Linear weights and biases of the heads' DINOv3 trunks and of the vision module's encoder stored in
                          bf16: both run under bf16 autocast, which casts exactly these weights to bf16 at every call anyway (norms, layer
                          scales, the temporal heads and the vision decoder stay fp32)"""
from __future__ import annotations

import copy
from typing import Any

import torch

# transformers is imported only inside functions. The driver puts its vendored torchao on sys.path when it loads the model
# (entrypoint._load_golden_driver), and transformers decides once, at its own import, whether torchao is installed. A module-level
# import here ran at the entrypoint's import, before that, and the W8 checkpoint then failed to load ("TorchAoConfig requires torchao",
# vram4 / vram6 closed-loop smoke 10-29 19:1x).
_LAYER = None


def _layer_class():
    """SharedPrefixLayer, defined on first use (it subclasses transformers' DynamicLayer)"""
    global _LAYER
    if _LAYER is not None:
        return _LAYER
    from transformers.cache_utils import DynamicLayer

    class SharedPrefixLayer(DynamicLayer):
        """a cache layer = a read-only prefix (key / value tensors that other caches share) + its own suffix"""

        def __init__(self, pk: torch.Tensor, pv: torch.Tensor):     # no CacheLayerMixin.__init__: keys / values are read-only views here
            self.pk, self.pv, self.n0 = pk, pv, int(pk.shape[-2])
            self.sk, self.sv = pk[..., :0, :], pv[..., :0, :]
            self.dtype, self.device, self.is_initialized = pk.dtype, pk.device, True

        @property
        def keys(self) -> torch.Tensor:
            return torch.cat([self.pk, self.sk], dim=-2) if self.sk.shape[-2] else self.pk

        @property
        def values(self) -> torch.Tensor:
            return torch.cat([self.pv, self.sv], dim=-2) if self.sv.shape[-2] else self.pv

        def lazy_initialization(self, key_states: torch.Tensor):
            pass

        def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any] | None = None):
            self.sk = torch.cat([self.sk, key_states], dim=-2)
            self.sv = torch.cat([self.sv, value_states], dim=-2)
            return torch.cat([self.pk, self.sk], dim=-2), torch.cat([self.pv, self.sv], dim=-2)   # full length for this attention call only

        def get_seq_length(self) -> int:
            return self.n0 + int(self.sk.shape[-2])

        def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
            return self.get_seq_length() + int(cache_position.shape[0]), 0

        def crop(self, max_length: int) -> None:
            n = self.get_seq_length()
            if max_length < 0:
                max_length = n - abs(max_length)
            if n <= max_length:
                return
            if max_length < self.n0:
                raise ValueError(f"cannot crop into the shared prefix ({max_length} < {self.n0})")
            self.sk, self.sv = self.sk[..., :max_length - self.n0, :], self.sv[..., :max_length - self.n0, :]

        def _unsupported(self, *a, **k):
            raise NotImplementedError("SharedPrefixLayer: not supported")
        batch_repeat_interleave = batch_select_indices = reorder_cache = offload = prefetch = reset = _unsupported

    _LAYER = SharedPrefixLayer
    return _LAYER


def __getattr__(name: str):
    if name == "SharedPrefixLayer":
        return _layer_class()
    raise AttributeError(name)


def shared_cache(base):
    """a DynamicCache whose layers read `base`'s key / value tensors as their prefix (no copy)"""
    from transformers.cache_utils import DynamicCache
    c = DynamicCache(); layer_cls = _layer_class()
    c.layers = [layer_cls(layer.keys, layer.values) for layer in base.layers]
    return c


def prepare_forced_coc_shared(model, model_input: dict[str, Any], coc_text: str, device: str, max_tokens: int = 128):
    """q2b04.modeling.prepare_forced_coc with the prompt shared between the two caches (see the module docstring)"""
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpamayo1_5.models.token_utils import to_special_token
    from q2b04 import modeling as M

    data = copy.deepcopy(model_input)
    history_xyz = data["ego_history_xyz"].to(device)
    history_rot = data["ego_history_rot"].to(device)
    tokenized = data["tokenized_data"]
    input_ids = tokenized.pop("input_ids").to(device)
    input_ids = model.fuse_traj_tokens(input_ids, {"ego_history_xyz": history_xyz, "ego_history_rot": history_rot})
    tokenized = {key: value.to(device) if hasattr(value, "to") else value for key, value in tokenized.items()}
    prompt_length = int(input_ids.shape[1])
    cleaned = " ".join(M._SPECIAL_TOKEN.sub(" ", coc_text).split()) or "Continue safely according to the visible scene and route."
    coc_ids = model.tokenizer.encode(cleaned, add_special_tokens=False)[:max_tokens]
    suffix = coc_ids + [model.tokenizer.convert_tokens_to_ids(to_special_token("cot_end")),
                        model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))]
    suffix_tensor = torch.asarray(suffix, dtype=torch.long, device=device).unsqueeze(0)
    full_length = prompt_length + int(suffix_tensor.shape[1])
    prompt_attention = tokenized.get("attention_mask", torch.ones_like(input_ids)).to(device)
    full_attention = torch.cat([prompt_attention, torch.ones_like(suffix_tensor)], dim=1)
    prompt_args = dict(tokenized)
    prompt_args["attention_mask"] = prompt_attention
    expert_device = str(next(model.expert.parameters()).device)
    with torch.no_grad():
        prompt_output = model.vlm(input_ids=input_ids, use_cache=True, logits_to_keep=1, **prompt_args)
        rope = getattr(prompt_output, "rope_deltas", None)
        if rope is None:
            rope = getattr(model.vlm.model, "rope_deltas")
        base = M._move_cache(prompt_output.past_key_values, expert_device)
        cache_prompt, cache_coc = shared_cache(base), shared_cache(base)
        del prompt_output, base
        # cache_position must be given: without it Qwen3-VL's forward numbers the continued tokens from 0 (delta = 0) instead of
        # prompt_length + rope_deltas, the positions the one-pass prefill gives them
        model.vlm(input_ids=suffix_tensor, attention_mask=full_attention, past_key_values=cache_coc, use_cache=True, logits_to_keep=1,
                  cache_position=torch.arange(prompt_length, full_length, device=device))
    if cache_coc.get_seq_length() != full_length or cache_prompt.get_seq_length() != prompt_length:
        raise RuntimeError(f"shared prefill lengths {cache_coc.get_seq_length()} / {cache_prompt.get_seq_length()} vs {full_length} / {prompt_length}")
    token_count = model.action_space.get_action_space_dims()[0]
    dtype = next(model.parameters()).dtype

    def position(prefill: int, attention):
        offset = torch.full((1,), prefill, dtype=torch.long, device=expert_device)
        position_ids, mask = Alpamayo1_5._build_expert_pos_ids_and_attn_mask(
            offset=offset, rope_deltas=rope.to(expert_device), kv_cache_seq_len=prefill, n_diffusion_tokens=token_count, b_star=1,
            device=expert_device, prefix_mask=attention.to(expert_device))
        return position_ids, mask.to(dtype=dtype)

    position_coc, attention_coc = position(full_length, full_attention)
    position_prompt, attention_prompt = position(prompt_length, prompt_attention)
    return M.DiffusionContext(
        model=model, cache_coc=cache_coc, cache_prompt=cache_prompt, coc_prefill=full_length, prompt_prefill=prompt_length,
        step_coc=M._step_function(model, cache_coc, full_length, position_coc, attention_coc, expert_device),
        step_prompt=M._step_function(model, cache_prompt, prompt_length, position_prompt, attention_prompt, expert_device),
        history_xyz=history_xyz[:, -1].to(expert_device), history_rot=history_rot[:, -1].to(expert_device), device=expert_device)


class _Stages(torch.nn.Module):
    """the part of a DINOv3 ConvNeXt the heads run: downsample_layers[:n] and stages[:n] (same modules, same order)"""

    def __init__(self, m, n: int):
        super().__init__()
        self.downsample_layers = torch.nn.ModuleList(list(m.downsample_layers)[:n])
        self.stages = torch.nn.ModuleList(list(m.stages)[:n])


def bf16_conv_linear(module: torch.nn.Module) -> int:
    """Conv2d / Linear weights and biases -> bf16 in place (for modules that only run under bf16 autocast); returns how many"""
    n = 0
    for m in module.modules():
        if type(m) in (torch.nn.Conv2d, torch.nn.Linear):
            m.to(torch.bfloat16); n += 1
    return n


def slim_heads(heads, trim: bool, bf16: bool) -> dict:
    """(3) / (4) on a heads_rt.TemporalHeads after its __init__: trunks of type _DinoCnx (forward = stages[i](downsample_layers[i](x)), i < upto)"""
    info = {}
    for key, trunk in heads.trunks.items():
        if not (hasattr(trunk, "m") and hasattr(trunk, "upto")):
            continue
        before = sum(p.numel() * p.element_size() for p in trunk.parameters())
        if trim and trunk.upto < len(trunk.m.stages):
            trunk.m = _Stages(trunk.m, trunk.upto)
        nb = bf16_conv_linear(trunk) if bf16 else 0
        info[str(key)] = {"mib_before": round(before / 2**20, 1), "mib_after": round(sum(p.numel() * p.element_size() for p in trunk.parameters()) / 2**20, 1), "bf16_modules": nb}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info
