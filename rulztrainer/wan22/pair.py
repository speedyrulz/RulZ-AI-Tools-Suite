"""Wan 2.2 A14B: the high-noise and the low-noise expert (two 14B transformers of one architecture) as one module.

The trainer sees one model: LoRA injection over the pair gives one adapter dict whose names start with `high.` or
`low.`, trained by one optimizer. Only one expert's frozen weights are on the GPU at a time:

- Training: the trainer picks the expert once per optimizer step (expert_at: every `expert_switch_every` steps in
  turn, high first, for wan_experts both; the one expert otherwise) and calls set_active at that step boundary only.
  Each micro-batch's sigma is drawn inside the active expert's range (expert_sigmas), so the forward never routes to
  the idle expert; with gradients on it raises instead of swapping if one ever did.
- Sampling (no gradients): the forward swaps experts as the denoising loop crosses the boundary; sampling() puts the
  training expert back afterwards.

Where things live: the LoRA adapter tensors (lora_down / lora_up, LoKr, OFT, DoRA) of BOTH experts stay on the GPU
(`device`) for the whole run; a swap moves only the frozen tensors (the expert's own weights, its quantized buffers,
the training adapter's buffers). So the optimizer's state, which sits beside its parameters, never moves, and a step
right after a swap finds weights, gradients and state on one device. The adapters of a 14B expert at rank 16 on the
default layers are about 77M parameters (0.3 GB fp32 each expert), small beside the 14-29 GB expert. Sampling-only
LoRAs (the Lightning pair) are staged again on the expert's new device after each swap.

Routing is wan22.routing's one rule (sigma >= boundary, a 1e-6 float tolerance, no rounding), the same in the
forward, the sampler's CFG choice and the trainer's sigma ranges."""
from __future__ import annotations

import contextlib
import math

import torch
from torch import nn

from .routing import GRID, boundary_step, expert_of_sigma, expert_of_timestep  # noqa: F401  (re-exported)

EXPERTS = ("high", "low")
ADAPTER_PARTS = ("lora_down", "lora_up", "lokr_w1", "lokr_w2", "oft_blocks", "dora_scale",
                 "loha_w1_a", "loha_w1_b", "loha_w2_a", "loha_w2_b", "glora_a1", "glora_a2", "glora_b1", "glora_b2",
                 "delora_A", "delora_B", "delora_lambda", "psoft_rot", "psoft_vb", "psoft_va", "hra_u")


def expert_of_step(k: int, boundary: float) -> str:
    """The expert of training grid step k (sigma k / 1000)."""
    return expert_of_sigma(int(k) / GRID, boundary)


def grid_range(expert: str, boundary: float) -> tuple[int, int]:
    """(first, last) grid step of an expert's sigmas: high [round(b * 1000), 1000], low [1, round(b * 1000) - 1]."""
    kb = boundary_step(boundary)
    if expert == "high":
        return kb, GRID
    if expert == "low":
        return 1, kb - 1
    raise ValueError(f"unknown expert {expert!r}")


def expert_sigmas(n: int, gen: torch.Generator, expert: str, boundary: float, strata=None) -> torch.Tensor:
    """n training sigmas for `expert`: uniform on the unshifted scale inside its range (high [boundary, 1], low
    [0, boundary): ai-toolkit's Wan 2.2 A14B draw), snapped to the 1000-step grid and kept inside the range, so the
    snap never moves one across the boundary. strata (timestep_buckets): its evened-out uniform draws, mapped into
    the range. No timestep_sampling curve, timestep_shift, resolution shift or sigma_min / sigma_max applies."""
    lo_k, hi_k = grid_range(expert, boundary)
    lo, hi = (float(boundary), 1.0) if expert == "high" else (0.0, float(boundary))
    u = strata.uniform(n, gen) if strata is not None else torch.rand(n, generator=gen)
    s = lo + (hi - lo) * u.double()
    k = (s * GRID).round().clamp(lo_k, hi_k)
    return (k / GRID).float()


def expert_at(step: int, experts: str = "both", every: int = 10) -> str:
    """The expert that trains optimizer step `step` (0-based: the step about to run). both: `every` steps each in
    turn, high first (ai-toolkit's switch_boundary_every); high / low: that one. Derived from the step alone, so a
    resumed run (or a crash state saved one step on) carries on in the same stretch."""
    experts = str(experts or "both").lower()
    if experts in EXPERTS:
        return experts
    if experts != "both":
        raise ValueError(f"wan_experts must be both, high or low, got {experts!r}")
    every = max(1, int(every or 1))
    return EXPERTS[(int(step) // every) % 2]


def stretch_position(step: int, experts: str = "both", every: int = 10) -> dict:
    """{"expert", "in_stretch"}: who trains step `step` and how many steps of its stretch are already done."""
    every = max(1, int(every or 1))
    done = int(step) % every if str(experts or "both").lower() == "both" else int(step)
    return {"expert": expert_at(step, experts, every), "in_stretch": done}


def expert_of_name(name: str) -> str | None:
    """`high` / `low` for an adapter name of the pair (high.blocks.3.self_attn.q), None for another name."""
    head = name.split(".", 1)[0]
    return head if head in EXPERTS else None


def strip_expert(name: str) -> str:
    """The expert's own module name (blocks.3.self_attn.q) of a pair name."""
    head, _, rest = name.partition(".")
    return rest if head in EXPERTS else name


def split_adapter(injected: dict) -> dict[str, dict]:
    """{"high": {name without prefix: module}, "low": {...}}: one adapter dict per expert, its names as a single
    expert's (what the saved files and the Lightning LoRAs use). Experts without an adapter are left out."""
    out: dict[str, dict] = {}
    for name, m in injected.items():
        expert = expert_of_name(name)
        if expert is None:
            raise ValueError(f"{name}: not an adapter of the expert pair (no high. / low. prefix)")
        out.setdefault(expert, {})[strip_expert(name)] = m
    return out


def adapter_tensors(module: nn.Module) -> set[int]:
    """id() of every adapter tensor of the LoRA wrappers inside `module` (each kind's, active or not)."""
    from ..lora import LoRALinear

    keep = set()
    for m in module.modules():
        if isinstance(m, LoRALinear):
            for part in ADAPTER_PARTS:
                t = getattr(m, part, None)
                t = getattr(t, "weight", t)  # lora_down / lora_up are Linear modules
                if isinstance(t, torch.Tensor):
                    keep.add(id(t))
    return keep


def _same_device(t: torch.Tensor, device: torch.device) -> bool:
    if t.device.type != device.type:
        return False
    return device.index is None or t.device.index == device.index


def _to(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.to(device)


@torch.no_grad()
def move_frozen(module: nn.Module, device, adapter_device) -> int:
    """Move a module's tensors to `device`, its LoRA adapter tensors to `adapter_device` instead (where they always
    stay: the optimizer's state is beside them), keeping every Parameter object (the optimizer holds them). Returns
    the bytes moved."""
    from ..lora import LoRALinear

    device, adapter_device = torch.device(device), torch.device(adapter_device)
    keep = adapter_tensors(module)
    moved = 0
    staged = []
    for mod in module.modules():
        for name, p in mod._parameters.items():
            if p is None:
                continue
            target = adapter_device if id(p) in keep else device
            if not _same_device(p, target):
                moved += p.numel() * p.element_size()
                p.data = _to(p.data, target)
                if p.grad is not None:
                    p.grad = _to(p.grad, target)
        for name, b in mod._buffers.items():
            if b is not None and not _same_device(b, device):
                moved += b.numel() * b.element_size()
                mod._buffers[name] = _to(b, device)
        if isinstance(mod, LoRALinear) and mod.staged_extras is not None:
            staged.append(mod)
    for mod in staged:  # the sampling-only LoRAs (Lightning while sampling) on the layer's new device, once its frozen
        mod.stage_extras()  # weights are there (modules() visits a wrapper before its base)
    return moved


class WanExpertPair(nn.Module):
    """The two experts of Wan 2.2 A14B as one model (see the module docstring). Child modules `high` and `low`; no
    `layers` (block swap, kept blocks, model split, compile and the block audit are refused for this family)."""

    def __init__(self, high: nn.Module, low: nn.Module, boundary: float, device):
        super().__init__()
        self.high = high
        self.low = low
        self.boundary = float(boundary)
        self.home = torch.device(device)  # the training GPU: the active expert and every adapter tensor
        self._active: str | None = None
        self.latent_channels = high.latent_channels
        self.config = getattr(high, "config", None)
        self.shift = getattr(high, "shift", None)
        self.swaps = 0  # experts moved onto the GPU (the log and the tests read it)

    # ---- the experts
    @property
    def active(self) -> str | None:
        return self._active

    def expert(self, name: str) -> nn.Module:
        if name not in EXPERTS:
            raise ValueError(f"unknown expert {name!r}")
        return self.high if name == "high" else self.low

    @property
    def gradient_checkpointing(self) -> bool:
        return bool(getattr(self.high, "gradient_checkpointing", False))

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool) -> None:
        for m in (self.high, self.low):
            m.gradient_checkpointing = bool(value)

    def expert_for(self, sigma) -> str:
        """The expert of a noise level (sigma in [0, 1]; a tensor: every element must route alike)."""
        if isinstance(sigma, torch.Tensor):
            return expert_of_timestep(sigma.detach().double() * GRID, self.boundary)
        return expert_of_sigma(sigma, self.boundary)

    def _route(self, timestep) -> str:
        return expert_of_timestep(timestep, self.boundary)

    def set_active(self, name: str) -> None:
        """Make `name` the expert on the GPU: the other one out to the CPU first, then this one in. The adapters of
        both stay on the GPU (home_adapters puts new ones there). A no-op when it is already active. While the move
        runs no expert counts as active: one that fails (out of memory) leaves `active` None, and the next call does
        the whole move again instead of taking a half-moved pair for done."""
        if name not in EXPERTS:
            raise ValueError(f"unknown expert {name!r}")
        other = "low" if name == "high" else "high"
        if self._active == name:
            return
        self._active = None
        move_frozen(self.expert(other), "cpu", self.home)
        if self.home.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()  # the outgoing expert's memory back before the incoming one is copied in
        move_frozen(self.expert(name), self.home, self.home)
        self._active = name
        self.swaps += 1

    def home_adapters(self) -> None:
        """Every adapter tensor onto the GPU (after the LoRA is made: the idle expert's wrappers start on the CPU)."""
        for name in EXPERTS:
            m = self.expert(name)
            move_frozen(m, "cpu" if name != self._active else self.home, self.home)

    @contextlib.contextmanager
    def sampling(self):
        """Samples and probes: the forward may swap experts (no gradients); the training expert is back after."""
        was = self._active
        try:
            yield self
        finally:
            if was is not None and self._active != was:
                self.set_active(was)  # (also after a failed swap: active None does the whole move)

    def forward(self, hidden_states, timestep, encoder_hidden_states, encoder_attention_mask=None, **kw):
        name = self._route(timestep)
        if name != self._active:
            if torch.is_grad_enabled():
                raise RuntimeError(f"the {name}-noise expert is not on the GPU (the {self._active} one trains this "
                                   "step): a training forward never swaps experts")
            self.set_active(name)
        return self.expert(name)(hidden_states, timestep, encoder_hidden_states, encoder_attention_mask, **kw)


def lightning_steps_note(sigmas, boundary: float) -> str:
    """"high, high, low, low": which expert each step of a schedule runs (the log line of a Lightning sampler)."""
    return ", ".join(expert_of_sigma(float(s), boundary) for s in list(sigmas)[:-1])


def check_boundary(boundary: float) -> float:
    b = float(boundary)
    if not (0.0 < b < 1.0) or math.isnan(b):
        raise ValueError(f"expert boundary must be between 0 and 1, got {boundary}")
    return b
