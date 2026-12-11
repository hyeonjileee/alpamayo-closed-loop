"""Minimal LoRA for the Alpamayo 1.5 action expert. No peft dependency.

Only the expert is touched: `expert.layers.<i>.self_attn.{q,k,v,o}_proj` and
`expert.layers.<i>.mlp.{gate,up,down}_proj` (36 layers x 7 = 252 Linears, all
bias-free, all bf16). The VLM carries the same attribute names but its Linears
are TorchAO INT8 tensor subclasses, so the match is anchored to `expert.`.

B starts at zero, so a freshly wrapped model is numerically the base model
(gate test 2). `merge_` folds BA*scale into the base weight for export.
"""

from __future__ import annotations

import re

import torch
from torch import nn

TARGET = re.compile(r"^expert\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        # Expert Linears are bias-free; vision Linears carry a bias, which stays in
        # the frozen base layer (LoRA only adds B·A·x).
        self.base = base
        self.base.weight.requires_grad_(False)
        self.rank, self.scaling = rank, alpha / rank
        # LoRA weights are kept in fp32 even though the model computes in bf16:
        # bf16 keeps ~3 significant digits, so Adam steps of ~1e-4 on lora_A entries
        # of ~1e-2 would partly round away. The matmul still runs in the input dtype.
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    enabled = True  # class-wide switch, see lora_disabled()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not LoRALinear.enabled:
            return out
        h = self.dropout(x)
        a, b = self.lora_A.to(h.dtype), self.lora_B.to(h.dtype)
        return out + (h @ a.T @ b.T) * self.scaling

    @torch.no_grad()
    def merge_(self) -> nn.Linear:
        """Fold B·A·scale into the base weight: sum in fp32, round to the base dtype once."""
        w = self.base.weight
        w.copy_((w.float() + (self.lora_B @ self.lora_A) * self.scaling).to(w.dtype))
        return self.base


# Vision encoder (Qwen3-VL visual tower, bf16 in the W8 artifact): attention qkv/proj
# and MLP fc1/fc2 of every block. Mergers stay frozen. Used by harmonizer_adapt.py.
VISION_TARGET = re.compile(r"^vlm\.model\.visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$")


class lora_disabled:
    """`with lora_disabled(): ...` runs the original (pre-LoRA) model, e.g. as a teacher."""

    def __enter__(self):
        self.prev, LoRALinear.enabled = LoRALinear.enabled, False

    def __exit__(self, *exc):
        LoRALinear.enabled = self.prev


def inject(model, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0,
           pattern: re.Pattern = TARGET) -> list[str]:
    """Wrap every Linear whose name matches `pattern` (default: the action expert)."""
    wrapped = []
    for name, module in list(model.named_modules()):
        if not pattern.match(name) or not isinstance(module, nn.Linear):
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], LoRALinear(module, rank, alpha, dropout))
        wrapped.append(name)
    if not wrapped:
        raise RuntimeError(f"no Linear matched {pattern.pattern}; check the model structure")
    return wrapped


def parameters(model) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))]


def freeze_except_lora(model) -> tuple[int, int]:
    trainable = 0
    for name, param in model.named_parameters():
        is_lora = name.endswith(("lora_A", "lora_B"))
        param.requires_grad_(is_lora)
        trainable += param.numel() if is_lora else 0
    return trainable, sum(p.numel() for p in model.parameters())


def state_dict(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))}


def load_state_dict(model, state: dict[str, torch.Tensor]) -> None:
    own = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            own[name].copy_(value.to(own[name].device, own[name].dtype))


def merge_all_(model) -> int:
    """Fold every LoRA back into its base Linear and restore plain modules."""
    merged = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], module.merge_())
            merged += 1
    return merged
