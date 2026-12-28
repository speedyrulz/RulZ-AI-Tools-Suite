"""NoRA, Normalized Low-Rank Adaptation (arXiv 2608.31036; the authors' code github.com/Joluck/NoRA, MIT), as two
opt-in values of lora_init. A LoRA's lora_down (A) is [rank, in], and Norm(A) = A / (||A||_col + 1e-6): each input
column over the rank dimension.

  nora_init  once, right after the usual random start: A <- Norm(A). From then on it is an ordinary LoRA. No flag
             anywhere and no random number drawn.
  nora       the raw A stays the trained parameter and every computing use of it takes Norm(A), with gradients through
             it (LoRALinear.effective_down, under the module's `nora` flag). Every LoRA file holds Norm(A), raw B and the
             unchanged alpha: a normal LoRA with no new keys. A training state also holds the raw A
             (adapter_native.safetensors), which is what resume_state continues from.

Norm(A) is much larger than the usual random A (about sqrt(3 x in / rank) times), so the same learning rate changes the
model that much faster. No learning rate is changed here: the run says so in its log. The authors measured NoRA on
language models only."""
from __future__ import annotations

from pathlib import Path

# (torch and safetensors are imported where used: config checks and the render protocol load without them)
EPS = 1e-6
NATIVE_FILE = "adapter_native.safetensors"  # a state folder's raw lora_down (the other native kinds use the name too)
_KEY = ".lora_down"
LR_WARNING = ("lora_init %s: lora_down is normalised (length 1 per input), much larger than the usual random start, so "
              "the same learning rate changes the model about sqrt(3 x inputs / rank) times faster (about 34x at rank "
              "16 on 6,144 inputs). Use a much lower learning rate (where a LoRA takes 1e-4, try 3e-6 to 1e-5) and "
              "alpha = rank. The learning rate is not changed for you")


def wants_nora(cfg) -> bool:
    return str(getattr(cfg, "lora_init", "default")) == "nora"


def wants_nora_init(cfg) -> bool:
    return str(getattr(cfg, "lora_init", "default")) == "nora_init"


def normalize(a):
    """Norm(A), the one definition of the formula (gradients go through it; safe on an empty tensor)."""
    return a / (a.norm(dim=0, keepdim=True) + EPS)


def metadata(cfg) -> dict | None:
    """What a saved file records of its start (rulztrainer_lora_init, JSON); None for the other starts."""
    if wants_nora(cfg) or wants_nora_init(cfg):
        return {"lora_init": str(cfg.lora_init)}
    return None


def save_native(injected: dict, path) -> int:
    """The raw lora_down of every NoRA wrapper in `injected` as <module>.lora_down (fp32). Returns the modules written
    (0: nothing written)."""
    import torch

    from .atomic import save_safetensors

    tensors = {f"{name}{_KEY}": m.lora_down.weight.detach().to("cpu", torch.float32).contiguous()
               for name, m in injected.items()
               if getattr(m, "nora", False) and getattr(m, "trainable", True)}
    if tensors:
        save_safetensors(tensors, path, metadata={"rulztrainer_lora_init": '{"lora_init": "nora"}'})
    return len(tensors)


def load_native(injected: dict, path) -> int:
    """Continue exactly: the saved raw lora_down into the NoRA wrappers (after the state's lora.safetensors, which holds
    Norm(A)); raises when the file is missing or does not fit. Returns the modules loaded."""
    import torch
    from safetensors.torch import load_file

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.parent.name} has no {NATIVE_FILE}: a NoRA run resumes from the state folder's native "
                         "file (its lora.safetensors holds only the normalised lora_down). It was not saved by a NoRA "
                         "run, or the file was left out when the folder was copied")
    state = load_file(str(path))
    loaded = 0
    for name, m in injected.items():
        if not getattr(m, "trainable", True):
            continue  # save_native leaves these out
        t = state.get(f"{name}{_KEY}")
        p = m.lora_down.weight
        if t is None:
            raise ValueError(f"{NATIVE_FILE} has no {name}{_KEY}: same rank, targets and blocks (lora_rank / "
                             "lora_targets / lora_blocks)?")
        if tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"{name}{_KEY}: the file has {tuple(t.shape)}, this run {tuple(p.shape)} (lora_rank "
                             "differs?)")
        with torch.no_grad():
            p.copy_(t.to(p.device, p.dtype))
        loaded += 1
    return loaded


def bake_state(state: dict) -> dict:
    """A lora.lora_state for another process or machine: each NoRA entry with Norm(A) in place of A and no flag, so an
    older worker renders it right. `state` itself is not changed (the caller keeps it, with the raw A)."""
    if not any(entry.get("nora") for entry in state.values()):
        return state
    out = {}
    for name, entry in state.items():
        if entry.get("nora"):
            entry = {k: v for k, v in entry.items() if k != "nora"}
            entry["params"] = {**entry["params"], "lora_down": normalize(entry["params"]["lora_down"].float())}
        out[name] = entry
    return out
