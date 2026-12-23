"""LoRA on the frozen base (M1 contract 4.2), from the M0 export spike `spikes/export/llm_lora.py`.

`LoraLinear` wraps a bf16 / fp32 nn.Linear or a RulZ QuantLinear (int8 or nvfp4 storage); `LoraEmbedding` wraps an
nn.Embedding (only when listed, on untied models). The factors are fp32 and trainable; the base stays frozen:

    y = base(x) + (x A^T B^T) * scale        A [r, in] (Kaiming init), B [out, r] (zeros: no change at step 0)

The LoRA part is computed in fp32 and added to the base output in fp32, then rounded ONCE to the output dtype:
PEFT's order of operations, so a PEFT export gives the same logits (M0 rule; rounding the LoRA part to bf16 first
gave a 0.16 logit gap). scale = alpha / rank, or alpha / sqrt(rank) with rsLoRA.

`targets: all-linear` = every Linear inside the decoder layers (attention, MLP, linear-attention projections); never
lm_head or the embeddings unless listed (a list of module-name suffixes, PEFT's matching; "all-linear" may be one of
its entries). Listing lm_head or the embedding on a tied model is refused: the head IS the embedding there, and
llama.cpp refuses or crashes on such adapters (M0 export matrix). MoE routing Linears (Gemma 4's router.proj,
Qwen3.6's shared_expert_gate) are never wrapped: all-linear skips them and a target list that names them is refused.

Fixes from the M0 review (contract 7a): factors are created on the base layer's device, or on the run device for a
block-swapped layer whose frozen weights rest in RAM (item 2); PEFT's rank / alpha patterns are regexes (item 6, in
peft_io); exclusions reach the exported adapter_config (item 9, in peft_io via `LoraSet.peft_exclude`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import nn

from .quantize import is_linear_like
from .seam import find_decoder, layer_index_of, tied_embeddings


def lora_scale(rank: int, alpha: float, rslora: bool) -> float:
    return float(alpha) / math.sqrt(rank) if rslora else float(alpha) / rank


def _base_device(base: nn.Module) -> torch.device:
    for t in list(base.parameters(recurse=False)) + list(base.buffers(recurse=False)):
        if t is not None and t.numel():
            return t.device
    return torch.device("cpu")


class _LoraAdd(torch.autograd.Function):
    """out + (x A^T B^T) * scale in fp32 with PEFT's exact forward ops (x cast to fp32, linear by A, linear by B, times
    the scale, the base output added), rounded once to the base output's dtype.

    It saves the input x in ITS OWN dtype for the backward instead of the fp32 copy plain autograd would keep: at 16k
    tokens an fp32 copy of one projection's input is 256 MB (768 MB for down_proj's), and q/k/v (and gate/up) would
    each keep their own copy, while the bf16 x is one tensor they all share. The backward redoes the cast and runs the
    same matmuls autograd would (fp32).

    One function for the LoRA part and the sum, so that few of the wide [tokens, out] fp32 tensors live at once: the
    forward adds in place, and the backward takes the gradient in the output's dtype (autograd would hand the LoRA
    part an fp32 copy of it, beside the scaled one) and lets the scaled copy go before it widens x and grad_x."""

    @staticmethod
    def forward(ctx, x, out, a, b, scale: float):
        h = nn.functional.linear(x.to(a.dtype), a)
        y = nn.functional.linear(h, b).mul_(scale).add_(out).to(out.dtype)
        ctx.save_for_backward(x, a, b, h)
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, grad):
        x, a, b, h = ctx.saved_tensors
        grad_x = grad_a = grad_b = None
        if any(ctx.needs_input_grad[i] for i in (0, 2, 3)):
            # (never in place on `grad`: the base layer's backward gets the same tensor)
            gu = grad * ctx.scale if grad.dtype == a.dtype else grad.to(a.dtype).mul_(ctx.scale)
            gu = gu.reshape(-1, grad.shape[-1])
            if ctx.needs_input_grad[3]:
                grad_b = gu.t() @ h.reshape(-1, h.shape[-1])
            gh = gu @ b  # [tokens, r]
            del gu
            if ctx.needs_input_grad[2]:
                grad_a = gh.t() @ x.reshape(-1, x.shape[-1]).to(a.dtype)
            if ctx.needs_input_grad[0]:
                grad_x = (gh @ a).reshape(x.shape).to(x.dtype)
        return grad_x, grad, grad_a, grad_b, None


class LoraLinear(nn.Module):
    """y = base(x) + (x A^T B^T) * scale, the LoRA part in fp32, summed in fp32 and rounded once."""

    def __init__(self, base: nn.Module, rank: int, alpha: float, rslora: bool = False,
                 device: torch.device | None = None):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = int(base.in_features), int(base.out_features)
        self.rank, self.alpha, self.rslora = int(rank), float(alpha), bool(rslora)
        a = torch.empty(self.rank, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))  # PEFT's default init, from the CPU generator (device-independent)
        dev = device if device is not None else _base_device(base)
        self.lora_A = nn.Parameter(a.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32, device=dev))
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def scale(self) -> float:
        return lora_scale(self.rank, self.alpha, self.rslora)

    def delta_weight(self) -> torch.Tensor:
        """The update this adapter adds to the base weight, [out, in] fp32."""
        return (self.lora_B @ self.lora_A) * self.scale

    def forward(self, x):
        out = self.base(x)
        if self.alpha == 0.0 and not torch.is_grad_enabled():  # the base model alone (evals.probes.lora_disabled)
            return out
        return _LoraAdd.apply(x, out, self.lora_A, self.lora_B, self.scale)

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, rslora={self.rslora}"


class LoraEmbedding(nn.Module):
    """PEFT's embedding LoRA: y = emb(ids) + (A^T[ids] B^T) * scale, A [r, vocab] (zeros), B [dim, r] (normal),
    summed in fp32 and rounded once. Only a plain nn.Embedding (no built-in scaling) is wrapped."""

    def __init__(self, base: nn.Embedding, rank: int, alpha: float, rslora: bool = False,
                 device: torch.device | None = None):
        super().__init__()
        if type(base) is not nn.Embedding:
            raise ValueError(f"embedding LoRA needs a plain nn.Embedding, not {type(base).__name__}")
        self.base = base
        self.num_embeddings, self.embedding_dim = int(base.num_embeddings), int(base.embedding_dim)
        self.rank, self.alpha, self.rslora = int(rank), float(alpha), bool(rslora)
        b = torch.empty(self.embedding_dim, self.rank, dtype=torch.float32)
        nn.init.normal_(b)  # PEFT's init for embeddings: A = 0, B ~ N(0, 1)
        dev = device if device is not None else _base_device(base)
        self.lora_A = nn.Parameter(torch.zeros(self.rank, self.num_embeddings, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(b.to(dev))
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def scale(self) -> float:
        return lora_scale(self.rank, self.alpha, self.rslora)

    def forward(self, ids):
        out = self.base(ids)
        if self.alpha == 0.0 and not torch.is_grad_enabled():
            return out
        after_a = nn.functional.embedding(ids, self.lora_A.t(), padding_idx=self.base.padding_idx)
        return (out + (after_a @ self.lora_B.t()) * self.scale).to(out.dtype)

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, rslora={self.rslora}"


LORA_TYPES = (LoraLinear, LoraEmbedding)


@dataclass
class LoraSet:
    """The adapters of one model: `layers` maps module path -> LoraLinear / LoraEmbedding in model order.

    rank / alpha / rslora are the defaults (a PEFT import with rank or alpha patterns can give single layers other
    values: each layer carries its own rank, alpha and scale). `peft_exclude` lists the module paths PEFT's suffix
    matching of the target names would also select but that carry no adapter (written as exclude_modules)."""
    layers: dict[str, nn.Module]
    rank: int
    alpha: float
    rslora: bool
    targets: object
    exclude: list[str] = field(default_factory=list)
    peft_exclude: list[str] = field(default_factory=list)

    def named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """("<module>.lora_A", A), ("<module>.lora_B", B) per layer, in a fixed order (model order): the optimizer's
        state is positional, so an exact resume needs the same order every time."""
        out = []
        for name, m in self.layers.items():
            out.append((f"{name}.lora_A", m.lora_A))
            out.append((f"{name}.lora_B", m.lora_B))
        return out

    def parameters(self) -> list[nn.Parameter]:
        """The trainable factors (fp32), in named_parameters() order."""
        return [p for _, p in self.named_parameters()]

    def scale(self, name: str) -> float:
        return self.layers[name].scale

    def scales(self) -> dict[str, float]:
        return {n: m.scale for n, m in self.layers.items()}

    def ranks(self) -> dict[str, int]:
        return {n: m.rank for n, m in self.layers.items()}

    def alphas(self) -> dict[str, float]:
        return {n: m.alpha for n, m in self.layers.items()}

    def raw_state(self) -> dict[str, torch.Tensor]:
        """The factors as trained (unfolded, fp32), as CPU copies: "<module>.lora_A" / "<module>.lora_B". This is
        what checkpoints store; rsLoRA folding is for export only (peft_io.save_peft)."""
        return {k: p.detach().to("cpu", copy=True) for k, p in self.named_parameters()}

    @torch.no_grad()
    def load_raw(self, state: dict[str, torch.Tensor]) -> None:
        """The exact inverse of raw_state(): copies every factor IN PLACE (same Parameter objects, so an optimizer
        built on them stays valid; same devices). Refuses missing, extra or misshaped tensors, naming them."""
        own = dict(self.named_parameters())
        missing, extra = sorted(set(own) - set(state)), sorted(set(state) - set(own))
        if missing or extra:
            raise ValueError(f"LoRA state does not match the adapters: missing {missing[:5]}, extra {extra[:5]}")
        for k, p in own.items():
            t = state[k]
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"LoRA state {k}: shape {tuple(t.shape)}, the adapter has {tuple(p.shape)}")
            p.copy_(t.to(p.device, p.dtype))

    def config(self) -> dict:
        """The LoRA settings for a checkpoint (with per-layer ranks / alphas only when they differ)."""
        d = {"rank": self.rank, "alpha": self.alpha, "rslora": self.rslora, "targets": self.targets,
             "exclude": list(self.exclude), "modules": list(self.layers)}
        rk = {n: r for n, r in self.ranks().items() if r != self.rank}
        al = {n: a for n, a in self.alphas().items() if a != self.alpha}
        if rk:
            d["rank_per_module"] = rk
        if al:
            d["alpha_per_module"] = al
        return d


# ------------------------------------------------------------------------------------------------------ matching
def suffix_match(name: str, keys: Iterable[str]) -> bool:
    """PEFT's list matching: the module path equals a key or ends with "." + key."""
    return any(name == k or name.endswith("." + k) for k in keys)


def routing_modules(model: nn.Module) -> set[str]:
    """Paths of the Linears that route tokens in MoE layers. They are never adapted: a LoRA on a router changes
    which experts a token reaches, and llama.cpp's converter has no place for it.

    * any path component containing "router" (Gemma 4: layers.N.router.proj, nn.Linear(hidden, num_experts));
    * `shared_expert_gate` (Qwen3.6 MoE: mlp.shared_expert_gate, nn.Linear(hidden, 1), the shared expert's gate);
    * `gate` inside a block that has experts (Qwen3-MoE style mlp.gate when it is a Linear)."""
    out: set[str] = set()
    for name, m in model.named_modules():
        if not name or not (is_linear_like(m) or isinstance(m, LORA_TYPES)):
            continue
        parent_name, _, leaf = name.rpartition(".")
        if any("router" in part for part in name.split(".")) or leaf == "shared_expert_gate":
            out.add(name)
        elif leaf == "gate":
            parent = model.get_submodule(parent_name) if parent_name else model
            if hasattr(parent, "experts"):
                out.add(name)
    return out


def _wrapped_inner(name: str, wrapped: Iterable[str]) -> bool:
    return any(name.startswith(w + ".") for w in wrapped)


def candidate_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Modules LoRA can wrap (Linear-like or nn.Embedding), skipping those inside an existing LoRA wrapper."""
    out, inside = [], []
    for name, m in model.named_modules():
        if not name or _wrapped_inner(name, inside):
            continue
        if isinstance(m, LORA_TYPES):
            inside.append(name)
            continue
        if is_linear_like(m) or isinstance(m, nn.Embedding):
            out.append((name, m))
    return out


def select_targets(model: nn.Module, targets, exclude: Iterable[str] = ()) -> list[str]:
    """The module paths `targets` selects (see the module docstring), minus `exclude` (PEFT's matching: exact path
    or "." + suffix). An entry that selects nothing is refused (a typo must not train nothing silently), and so is
    an `exclude` that leaves nothing."""
    exclude = list(exclude or [])
    _, _, layers_path = find_decoder(model)
    entries = ["all-linear"] if targets == "all-linear" else list(targets)
    cands = candidate_modules(model)
    routers = routing_modules(model)
    chosen: dict[str, None] = {}
    for entry in entries:
        if entry == "all-linear":
            hit = [n for n, m in cands if is_linear_like(m) and layer_index_of(n, layers_path) is not None
                   and n not in routers]
        else:
            hit = [n for n, m in cands if suffix_match(n, [entry])]
            bad = [n for n in hit if n in routers]
            if bad:
                raise ValueError(f"lora.targets entry {entry!r} selects MoE routing Linears ({', '.join(bad[:4])}"
                                 f"{' ...' if len(bad) > 4 else ''}): routers are never adapted")
        if not hit:
            raise ValueError(f"lora.targets entry {entry!r} matches no Linear or Embedding of the model")
        chosen.update(dict.fromkeys(hit))
    for entry in exclude:
        if not any(suffix_match(n, [entry]) for n in chosen):
            raise ValueError(f"lora.exclude entry {entry!r} matches none of the targeted modules")
    order = {n: i for i, (n, _) in enumerate(cands)}
    left = sorted((n for n in chosen if not suffix_match(n, exclude)), key=order.__getitem__)
    if chosen and not left:
        raise ValueError("lora.exclude leaves out every targeted module: nothing would be trained")
    return left


def head_and_embedding_names(model: nn.Module) -> set[str]:
    """Module paths of the LM head and the input embedding."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    ids = {id(m) for m in (head, emb) if m is not None}
    names = set()
    for n, m in model.named_modules():
        base = getattr(m, "base", None) if isinstance(m, LORA_TYPES) else None
        if id(m) in ids or (base is not None and id(base) in ids):
            names.add(n)
    return names


def peft_extra_matches(model: nn.Module, target_names: Iterable[str], wrapped: Iterable[str]) -> list[str]:
    """Module paths that PEFT, reading target_modules = `target_names` (suffix list), would ALSO wrap although they
    carry no adapter here: they go to exclude_modules so PEFT selects exactly our set."""
    wrapped = set(wrapped)
    keys = sorted(set(target_names))
    out = []
    for name, _ in model.named_modules():
        if not name or name in wrapped or _wrapped_inner(name, wrapped):
            continue
        if suffix_match(name, keys):
            out.append(name)
    return out


def _run_device(model: nn.Module) -> torch.device:
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    w = getattr(getattr(emb, "base", emb), "weight", None)
    return w.device if w is not None else torch.device("cpu")


def factor_device(base: nn.Module, run_device: torch.device) -> torch.device:
    """The base layer's device, except for a layer whose frozen weights rest in RAM while the model runs on a GPU
    (block swap): its factors live on the run device, where they are trained."""
    dev = _base_device(base)
    if dev.type == "cpu" and run_device.type != "cpu":
        return run_device
    return dev


def wrap(model: nn.Module, name: str, rank: int, alpha: float, rslora: bool, run_device: torch.device) -> nn.Module:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    base = getattr(parent, child)
    dev = factor_device(base, run_device)
    if isinstance(base, nn.Embedding):
        w = LoraEmbedding(base, rank, alpha, rslora, device=dev)
    else:
        w = LoraLinear(base, rank, alpha, rslora, device=dev)
    setattr(parent, child, w)
    return w


def inject_lora(model: nn.Module, cfg_lora, info) -> LoraSet:
    """Wrap the modules `cfg_lora.targets` selects (minus `cfg_lora.exclude`) with fp32 LoRA factors and freeze the
    rest of the model. Refuses lm_head / embedding targets on a tied model and targets that match nothing."""
    names = select_targets(model, cfg_lora.targets, cfg_lora.exclude)
    tied = bool(getattr(info, "tied", False)) or tied_embeddings(model)
    special = head_and_embedding_names(model)
    if tied and special.intersection(names):
        raise ValueError(f"lora.targets includes {sorted(special.intersection(names))} on a model whose lm_head is "
                         f"tied to its input embedding: not supported (llama.cpp refuses or crashes on such adapters)")
    for p in model.parameters():
        p.requires_grad_(False)
    run_dev = _run_device(model)
    layers = {n: wrap(model, n, int(cfg_lora.rank), float(cfg_lora.alpha), bool(cfg_lora.rslora), run_dev)
              for n in names}
    suffixes = sorted({n.rsplit(".", 1)[-1] for n in layers})
    return LoraSet(layers=layers, rank=int(cfg_lora.rank), alpha=float(cfg_lora.alpha), rslora=bool(cfg_lora.rslora),
                   targets=cfg_lora.targets, exclude=list(cfg_lora.exclude or []),
                   peft_exclude=peft_extra_matches(model, suffixes, layers))
