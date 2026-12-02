"""A golden run of Automagic 4 and Keel on a small fixed CPU problem: the fixture automagic4_keel_golden.pt holds what
the optimizers gave before the sensitivity reference became one per reference domain (RulZ AI Trainer 4.27.0), and
tests/test_optimizer_ref_domains.py::test_golden_unchanged runs the same problem again and wants every bit back.

The problem covers: param groups by layer type, one shape stacked into a bucket, a 1-D tensor, a bf16 tensor (the
accumulation buffer, _accum_grad), a LoRA pair whose down has an all-zero gradient while its up is zero, a tensor
larger than bucket_elems (the row-slab path), a tensor whose first gradient comes late and one whose first comes only after the resume, two micro-batches per step,
a state_dict() save and load_state_dict() into a fresh optimizer midway, and brake_stats().

To (re)write the fixture, from apps/RulzTrainer: python tests/fixtures/make_automagic4_golden.py
It never runs the working tree's optimizers: it takes automagic3.py, automagic4.py and keel.py as they were at
PRE_CHANGE (git show) into a temporary folder and runs those, so the fixture is always the pre-change behaviour. The
fixture also records the torch version and OS it was made with ("meta"): the test wants every bit only on the same.
"""
import copy
import importlib.util
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "automagic4_keel_golden.pt"
APP = HERE.parent.parent
sys.path.insert(0, str(APP))
PRE_CHANGE = "a3d6d1b9"  # RulZ AI Trainer 4.27.0: one sensitivity reference for the whole optimizer
OLD_FILES = ("automagic3", "automagic4", "keel")  # (in import order: keel imports the other two)


def use_pre_change_optimizers(commit: str = PRE_CHANGE) -> None:
    """Put the optimizers as they were at `commit` in place of the working tree's (sys.modules), before anything
    imports them."""
    import rulztrainer.config  # noqa: F401  (keel's ..config: the working tree's, unchanged by the domains)
    import rulztrainer.optimizers as pkg

    for name in OLD_FILES:
        full = f"rulztrainer.optimizers.{name}"
        if full in sys.modules:
            raise RuntimeError(f"{full} is already imported: run this script in a fresh process")
    tmp = Path(tempfile.mkdtemp(prefix="automagic4_golden_"))
    for name in OLD_FILES:
        rel = f"apps/RulzTrainer/rulztrainer/optimizers/{name}.py"
        src = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=APP, check=True, capture_output=True).stdout
        path = tmp / f"{name}.py"
        path.write_bytes(src)
        full = f"rulztrainer.optimizers.{name}"
        spec = importlib.util.spec_from_file_location(full, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        setattr(pkg, name, mod)
        spec.loader.exec_module(mod)
    print(f"optimizers from {commit}: {', '.join(OLD_FILES)} (in {tmp})")


def meta() -> dict:
    return {"torch": str(torch.__version__), "os": platform.system()}  # (plain str: TorchVersion is not weights_only)

STEPS, RESUME_AT, LATE_AT, LATE2_AT, MICRO = 10, 5, 3, 7, 2
KINDS = ("automagic4", "keel")


def _make_params():
    g = torch.Generator().manual_seed(0)

    def P(*shape, scale=0.1, dtype=torch.float32):
        return torch.nn.Parameter((torch.randn(*shape, generator=g) * scale).to(dtype))

    return {
        "a0": P(8, 8), "a1": P(8, 8), "a2": P(8, 8),  # one shape: one stacked bucket
        "bias": P(8),  # 1-D
        "bf": P(8, 8, dtype=torch.bfloat16),  # low precision: the accumulation buffer
        "down": P(4, 8), "up": torch.nn.Parameter(torch.zeros(8, 4)),  # down's gradient is zero while up is zero
        "big": P(32, 16),  # larger than bucket_elems: row slabs
        "late": P(8, 16),  # its first gradient at step LATE_AT
        "late2": P(16, 8),  # its first gradient at step LATE2_AT, after the resume
    }


def _groups(ps, domain):
    groups = [{"params": [ps["a0"], ps["a1"], ps["a2"], ps["bias"], ps["bf"]]},
              {"params": [ps["down"], ps["up"], ps["big"]]},
              {"params": [ps["late"], ps["late2"]]}]
    if domain is not None:
        for g in groups:
            g["ref_domain"] = domain
    return groups


def _build(kind, ps, domain):
    kw = dict(lr=1e-3, min_lr=1e-5, max_lr=1e-2, weight_decay=0.01, polarity_history=4, bucket_elems=256,
              fused=False)
    if kind == "keel":
        from rulztrainer.optimizers.keel import Keel

        return Keel(_groups(ps, domain), pairs=[(ps["down"], ps["up"])], **kw)
    from rulztrainer.optimizers.automagic4 import Automagic4

    return Automagic4(_groups(ps, domain), **kw)


def _loss(ps, step, micro):
    g = torch.Generator().manual_seed(1000 + 10 * step + micro)
    loss = torch.zeros(())
    for k, (name, scale) in enumerate((("a0", 1.0), ("a1", 3.0), ("a2", 0.3), ("bf", 1.0), ("big", 2.0),
                                       ("late", 0.5), ("late2", 1.5))):
        if (name == "late" and step < LATE_AT) or (name == "late2" and step < LATE2_AT):
            continue
        w = ps[name].float()
        x = torch.randn(4, w.shape[1], generator=g)
        t = torch.randn(4, w.shape[0], generator=g)
        loss = loss + scale * ((x @ w.T) - t).pow(2).mean()
    loss = loss + 5.0 * (ps["bias"] - torch.randn(8, generator=g)).pow(2).mean()
    x = torch.randn(4, 8, generator=g)
    loss = loss + ((x @ ps["down"].T @ ps["up"].T) - torch.randn(4, 8, generator=g)).pow(2).mean()
    return loss


def _release(opt):
    for h in getattr(opt, "_hook_handles", None) or []:
        h.remove()


def run(kind, domain=None):
    """{"params": {name: tensor}, "state": the optimizer's state_dict()["state"], "brake": [brake_stats() midway and
    at the end], "lrs": get_learning_rates()} of a fixed run; domain: the ref_domain put on every param group."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(1234)  # (the bf16 tensor's stochastic rounding)
        ps = _make_params()
        opt = _build(kind, ps, domain)
        brake = []
        for step in range(STEPS):
            if step == RESUME_AT:
                brake.append(opt.brake_stats())
                saved = copy.deepcopy(opt.state_dict())
                _release(opt)
                opt = _build(kind, ps, domain)
                opt.load_state_dict(saved)
            opt.zero_grad(set_to_none=True)
            for m in range(MICRO):
                if kind == "keel":
                    opt.observe(torch.tensor([0.2 + 0.5 * m]))
                _loss(ps, step, m).backward()
            opt.step()
        brake.append(opt.brake_stats())
        out = {"params": {k: p.detach().clone() for k, p in ps.items()},
               "state": copy.deepcopy(opt.state_dict()["state"]),
               "brake": brake, "lrs": opt.get_learning_rates()}
        _release(opt)
        return out
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    use_pre_change_optimizers()
    torch.save({"meta": meta(), **{k: run(k) for k in KINDS}}, FIXTURE)
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")
