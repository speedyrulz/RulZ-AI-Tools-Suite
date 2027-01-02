"""Seed soup: average the weight changes of several LoRAs of one subject (different seeds, or a race's finalists) and
save the average as one LoRA.

It is the "model soup" of Wortsman et al. (ICML 2022): models fine-tuned from the same starting point sit in one
low-loss basin, so averaging their weights keeps what they agree on and loses what each learned on its own; their
greedy soup (add an ingredient only when the held-out score does not drop) beat the best single model on ImageNet.
Here the starting point is the base model and each LoRA is a change to it.

What is averaged is each layer's weight change, delta = up @ down x scale (LoKr: kron(w1, w2); LoHa: its Hadamard
product, read as a rank r^2 LoRA), never the factors:
two runs can reach the same change with entirely different up / down, so averaging those would be meaningless. The
average of k rank-r changes has rank up to k x r; it is saved either exactly (rank 0, LoRA ingredients: the factors
side by side) or as its best rank-r approximation (an SVD, finetune.lowrank_factors), which keeps the directions the
ingredients share and drops the ones only one of them has. Where they disagree the average is smaller than each of
them, so a soup can act like a lower LoRA strength: `strength` scales it back, and the greedy soup tries a few.

OFT, BOFT, OFT + LoRA, DoRA and GLoRA files change the weights through the base weights themselves, so they cannot be averaged
from the files alone: not supported.
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import combined as CB

log = logging.getLogger("rulztrainer")


def _halved(entries: dict[str, tuple]) -> dict[str, tuple]:
    """The entries with each factor that a half type holds exactly in that type (parse_comfy_lora hands out fp32, twice
    a bf16 file's size): every reader works in fp32, so it gets the same numbers. A factor several entries share stays
    shared."""
    done: dict[int, torch.Tensor] = {}

    def half(t: torch.Tensor) -> torch.Tensor:
        if id(t) not in done:
            small = (t.to(d) for d in (torch.bfloat16, torch.float16))
            done[id(t)] = next((s for s in small if torch.equal(s.float(), t)), t)
        return done[id(t)]

    return {name: (kind, half(first), half(second), scale) for name, (kind, first, second, scale) in entries.items()}


def read_ingredient(path) -> dict[str, tuple]:
    """{module name: (kind, first, second, scale)} of a LoRA, LoKr or LoHa file (ComfyUI, PEFT or LyCORIS keys). The
    factors are bf16 or fp16 where that holds them exactly, else fp32: compute with .float()."""
    from . import lycoris_kinds as LY
    from .averaging import conv_refusal
    from .lora import parse_comfy_lora, read_peft_metadata

    state = load_file(str(path))
    if any(CB.is_combined_key(k) for k in state):  # a combined file (OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr)
        kind = CB.classify(path, state)[0]  # (a malformed one raises its own message)
        if CB.has_part(kind, "oft"):
            added = " and ".join("a " + CB.display_name_of_part(p) for p in CB.parts_of(kind) if p != "oft")
            why = f"rotates the layer's output as well as adding {added}"
        else:
            why = "holds two adapters under prefixed keys that no averaging tool reads"
        raise ValueError(f"{Path(path).name}: {CB.named(kind)} file {why}, so it cannot be averaged from the file alone; soup "
                         "LoRA, LoKr or LoHa files")
    if any(k.endswith((".oft_blocks", ".dora_scale")) for k in state):
        raise ValueError(f"{Path(path).name}: OFT, BOFT and DoRA change the weights through the base weights, so they "
                         "cannot be averaged from the files alone; soup LoRA, LoKr or LoHa files")
    if "glora" in LY.file_entries(state).values():
        raise ValueError(f"{Path(path).name}: a GLoRA change is W @ a1 @ a2 + b1 @ b2, so it depends on the base "
                         "weights and cannot be averaged from the files alone; soup LoRA, LoKr or LoHa files")
    why = conv_refusal(Path(path).name, {k: tuple(v.shape) for k, v in state.items()})
    if why:
        raise ValueError(why)
    peft = read_peft_metadata(path)
    entries = parse_comfy_lora(state, default_alpha=peft.get("lora_alpha"), alpha_pattern=peft.get("alpha_pattern"))
    if not entries:
        raise ValueError(f"{Path(path).name}: no LoRA, LoKr or LoHa layers found")
    # a 1x1 convolution's factors [r, in, 1, 1] and [out, r, 1, 1] are the linear layer's
    entries = {n: (kind, *(t.flatten(1) if t.dim() > 2 else t for t in (first, second)), scale)
               for n, (kind, first, second, scale) in entries.items()}
    return _halved(entries)


def delta_of(entry: tuple, device="cpu") -> torch.Tensor:
    """A layer's weight change [out, in] in fp32, as ComfyUI applies it."""
    kind, first, second, scale = entry
    first, second = first.to(device, torch.float32), second.to(device, torch.float32)
    if kind == "lokr":
        return torch.kron(first, second) * scale
    return (second @ first) * scale


def _in_small_basis(deltas: list[tuple], device="cpu"):
    """(changes, up basis [out, k], down basis [in, k]) of one layer's LoRA ingredients [(weight, entry)]: each change is
    small [k, k] with up basis @ change @ down basis.T = delta_of(entry). The bases are orthonormal, so norms, cosines and
    singular values are the full matrices', without making one ([out, in] is up to 100 million numbers a layer)."""
    ups = [e[2].to(device, torch.float32) for _, e in deltas]
    downs = [e[1].to(device, torch.float32) for _, e in deltas]
    q_up, r_up = torch.linalg.qr(torch.cat(ups, 1))
    q_down, r_down = torch.linalg.qr(torch.cat(downs, 0).T)
    ranks = [d.shape[0] for d in downs]
    small = [(u @ d.T) * e[3] for u, d, (_, e) in zip(r_up.split(ranks, 1), r_down.split(ranks, 1), deltas)]
    return small, q_up, q_down


def _one_name_a_layer(ingredients: list[dict]) -> list[dict]:
    """The ingredients with each layer under one name: a kohya file's blocks_0_attn_q_proj becomes another file's
    blocks.0.attn.q_proj (lora.match_layers treats them as one too), so the two are averaged, not kept side by side."""
    best: dict[str, str] = {}

    def flat(name: str) -> str:
        return name.removeprefix("unet.").replace(".", "_")

    for ing in ingredients:
        seen: dict[str, str] = {}
        for name in sorted(ing):
            key = flat(name)
            if key in seen:
                raise ValueError(f"a soup file holds {seen[key]} and {name}, two names of the same layer: average files "
                                 "that name each layer once")
            seen[key] = name
            if key not in best or name.count(".") > best[key].count("."):
                best[key] = name
    return [{best[flat(name)]: entry for name, entry in ing.items()} for ing in ingredients]


def is_lora(entry: tuple) -> bool:
    return entry[0] == "lora"


def normalize_weights(n: int, weights=None) -> list[float]:
    w = [1.0] * n if not weights else [float(x) for x in weights]
    if len(w) != n or any(x < 0 for x in w) or sum(w) <= 0:
        raise ValueError(f"soup weights: {n} values of 0 or more, not all 0")
    total = sum(w)
    return [x / total for x in w]


def cook(ingredients: list[dict], weights=None, rank: int = 32, strength: float = 1.0, device="cpu",
         min_norm: float = 1e-8) -> tuple[dict, dict]:
    """The soup of these ingredients (read_ingredient's): ({name: stub} for lora.save_lora, report). rank 0 = exact
    (LoRA ingredients only: their factors side by side, rank = the sum of theirs). The report: layers, the mean cosine
    between every two ingredients' changes ("agreement", 1 = the same direction), the soup's size against the
    ingredients' average size ("norm_ratio", below 1 where they disagree), and the share of the average kept at this
    rank ("energy", 1 = all)."""
    from .finetune import lowrank_factors

    w = normalize_weights(len(ingredients), weights)
    ingredients = _one_name_a_layer(ingredients)
    names = sorted(set().union(*ingredients))
    exact = int(rank) <= 0
    if exact and not all(is_lora(e) for ing in ingredients for e in ing.values()):
        raise ValueError("an exact soup (rank 0) needs LoRA ingredients: a LoKr change is not low-rank; give a rank")
    stubs, cos_sum, cos_n = {}, 0.0, 0
    soup_sq = ing_sq = kept_sq = 0.0
    for name in names:
        deltas = [(wi, ing[name]) for wi, ing in zip(w, ingredients) if name in ing]  # a missing layer counts 0
        basis = None
        if (all(is_lora(e) for _, e in deltas)  # and the small matrices are small: else the full ones are faster
                and 2 * sum(e[1].shape[0] for _, e in deltas) <= min(deltas[0][1][2].shape[0], deltas[0][1][1].shape[1])):
            dense, *basis = _in_small_basis(deltas, device)
        else:
            dense = [delta_of(e, device) for _, e in deltas]
        avg = sum(wi * d for (wi, _), d in zip(deltas, dense))
        norm = float(avg.norm())
        if norm < min_norm:
            continue
        flat = [d.flatten() for d in dense]
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                cos_sum += float(torch.nn.functional.cosine_similarity(flat[i], flat[j], dim=0))
                cos_n += 1
        soup_sq += norm ** 2
        ing_sq += (sum(float(d.norm()) for d in dense) / len(dense)) ** 2
        if exact:  # sum_i w_i s_i up_i @ down_i = [up_1 .. up_k] @ [w_1 s_1 down_1; ..; w_k s_k down_k]
            up = torch.cat([e[2].float() for _, e in deltas], 1)
            down = torch.cat([e[1].float() * (wi * e[3]) for wi, e in deltas], 0)
            kept_sq += norm ** 2
        else:
            down, up = lowrank_factors(avg, rank)
            kept_sq += float((up.to(device) @ down.to(device)).norm()) ** 2
            if basis is not None:
                q_up, q_down = basis
                more = min(int(rank), q_up.shape[0], q_down.shape[0]) - down.shape[0]
                down, up = down.to(device) @ q_down.T, q_up @ up.to(device)
                if more > 0:  # a rank above the ingredients' together: the file has the rank asked for, the rest is 0
                    down, up = F.pad(down, (0, 0, 0, more)), F.pad(up, (0, more))
        r = down.shape[0]
        parts = {"lora_down": (down * strength).contiguous().cpu(), "lora_up": up.contiguous().cpu()}
        stubs[name] = SimpleNamespace(kind="lora", alpha=float(r), rank=r, factor=8, trainable=True,
                                      adapter_params=lambda parts=parts: parts)
        del dense, avg, flat  # flat's views hold dense's storage too
    report = {"layers": len(stubs), "ingredients": len(ingredients), "weights": w, "rank": int(rank),
              "strength": strength, "agreement": cos_sum / cos_n if cos_n else 1.0,
              "norm_ratio": (soup_sq / ing_sq) ** 0.5 if ing_sq else 1.0,
              "energy": kept_sq / soup_sq if soup_sq else 1.0}
    return stubs, report


def save(stubs: dict, out, sources: list, report: dict, fmt: str = "comfy", meta: dict | None = None) -> Path:
    """meta: extra metadata (averaging.py: the runs and file names an Average now took, no paths)."""
    from .lora import save_lora

    if not stubs:
        raise ValueError("the soup has no layers (every ingredient's changes cancelled out or were empty)")
    ranks = sorted({s.rank for s in stubs.values()})
    meta = {**(meta or {}),
            "rulztrainer_soup": " + ".join(f"{Path(p).name} x{w:.3g}" for p, w in zip(sources, report["weights"])),
            "rulztrainer_soup_report": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report.items()},
            "ss_network_dim": str(ranks[-1]), "ss_network_alpha": str(ranks[-1]), **_merged_record(sources)}
    out = Path(out)
    save_lora(stubs, out, metadata=meta, dtype=torch.bfloat16, fmt=fmt)
    return out


def _merged_record(sources: list) -> dict:
    """The LoRAs merged into the base model the ingredients were trained on (lora_merge, rulztrainer_merged_loras):
    carried into the soup when every ingredient records the same merge; ingredients that disagree leave it out, with
    a warning (the soup was not trained on one base model)."""
    import json

    from . import lora_merge

    recs = [lora_merge.recorded_in(p) for p in sources]
    if not any(recs):
        return {}
    first = next(r for r in recs if r)
    if all(r is not None and lora_merge.same(r, first) for r in recs):
        return {lora_merge.META_KEY: json.dumps(first)}
    log.warning("Soup: the ingredients were trained on models with different LoRAs merged into them (%s): the soup "
                "records none", "; ".join(f"{Path(p).name}: {lora_merge.describe(r) if r is not None else 'unreadable'}"
                                          for p, r in zip(sources, recs)))
    return {}


def describe(report: dict) -> str:
    rank = "exact" if report["rank"] <= 0 else f"rank {report['rank']}"
    return (f"{report['ingredients']} ingredients, {report['layers']} layers, {rank}, strength {report['strength']:g}: "
            f"agreement {report['agreement']:.2f} (cosine between their changes), the average is "
            f"{report['norm_ratio']:.0%} of their size, {report['energy']:.0%} of it kept")


def make_soup(paths: list, out, rank: int = 32, weights=None, strength: float = 1.0, device="cpu",
              fmt: str | None = None, meta: dict | None = None) -> dict:
    """Read the files, cook, save; returns the report (with "out"). meta: extra metadata for the file."""
    if len(paths) < 2:
        raise ValueError("a soup needs 2 or more LoRA files")
    ingredients = [read_ingredient(p) for p in paths]
    if fmt is None:  # the ingredients' own layout (one model's LoRAs share it)
        from .lora import file_format

        formats = [file_format(p) for p in paths]
        fmt = next((f for f in ("peft", "folded", "comfy_ab", "kohya") if f in formats), "comfy")
    stubs, report = cook(ingredients, weights, rank, strength, device)
    report["out"] = str(save(stubs, out, paths, report, fmt, meta))
    return report
