"""Golden test of src/main/extract/extract_lora.py on small tensors, with ComfyUI's own LoRA code as the judge.
Run by hand on Windows with the ComfyUI Python (CPU only, loads no model file):
    set CUDA_VISIBLE_DEVICES=-1 & set PYTHONDONTWRITEBYTECODE=1 & <ComfyUI>/venv/Scripts/python.exe tests/extract-golden.py <ComfyUI folder>
"""
import importlib.util
import logging
import os
import pathlib
import sys
import tempfile

here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extract_lora", here.parent / "src/main/extract/extract_lora.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)  # hides the GPUs before torch is imported

sys.argv = ["main.py", "--cpu"] + sys.argv[1:]
root = sys.argv.pop()
sys.path.insert(0, root)
import comfy.options

comfy.options.enable_args_parsing()
import torch
import comfy.lora
import comfy.quant_ops
from comfy.quant_ops import QuantizedTensor

torch.set_grad_enabled(False)
loads = E.record_loads(torch)
gen = torch.Generator().manual_seed(7)
rand = lambda *shape: torch.randn(*shape, generator=gen)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.small = torch.nn.Linear(128, 256)
        self.big = torch.nn.Linear(1400, 900)
        self.conv = torch.nn.Conv2d(32, 64, 3)
        self.query_norm = torch.nn.LayerNorm(64)
        self.same = torch.nn.Linear(64, 64)
        self.faint = torch.nn.Linear(700, 600, bias=False)
        self.shift = torch.nn.Parameter(torch.zeros(2, 64))
        self.offset = torch.nn.Parameter(torch.zeros(5))
        self.only_b = torch.nn.Linear(8, 8, bias=False)
        self.register_buffer("table", torch.zeros(4))


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()


def model(label, sd):
    core = Core()
    core.load_state_dict(sd, strict=False)
    return E.Model(label, core, loads[id(core)], QuantizedTensor)


def low(rows, cols, rank, scale):
    return rand(rows, rank) @ rand(rank, cols) * scale


base = {
    "block.small.weight": rand(256, 128),
    "block.small.bias": rand(256),
    "block.big.weight": rand(900, 1400),
    "block.big.bias": rand(900),
    "block.conv.weight": rand(64, 32, 3, 3),
    "block.conv.bias": rand(64),
    "block.query_norm.weight": rand(64),
    "block.query_norm.bias": rand(64),
    "block.same.weight": rand(64, 64),
    "block.same.bias": rand(64),
    "block.faint.weight": torch.zeros(600, 700),
    "block.shift": rand(2, 64),
    "block.offset": rand(5),
    "block.table": rand(4),
}
changed = {k: v.clone() for k, v in base.items()}
changed["block.small.weight"] += low(256, 128, 8, 0.02)
changed["block.small.bias"] += 0.01 * rand(256)
changed["block.big.weight"] += low(900, 1400, 16, 0.02)
changed["block.conv.weight"] += low(64, 288, 8, 0.02).reshape(64, 32, 3, 3)
changed["block.query_norm.weight"] += 0.1 * rand(64)
changed["block.faint.weight"] += low(600, 700, 4, 1e-15)  # fp16 cannot hold its factors
changed["block.shift"] += 0.1 * rand(2, 64)
changed["block.offset"] += 1e-9 * torch.ones(5) + 0.5
changed["block.only_b.weight"] = rand(8, 8)
before = {k: v.clone() for k, v in base.items()}


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name, detail)
    if not ok:
        sys.exit(1)


def stops(name, part, run):
    try:
        run()
    except E.Stop as e:
        check(name, part in str(e), str(e))
    else:
        check(name, False, "did not stop")


# all_finite must answer as torch.isfinite(t).all() does (its own generator: the data above stays as it was).
own = torch.Generator().manual_seed(1)
noise = lambda *shape: torch.randn(*shape, generator=own)
cases = [torch.zeros(0), torch.tensor(1.5), torch.tensor(float("nan")), torch.tensor(float("-inf")), noise(12, 34)]
for size in (1, 7, 100003):
    cases += [noise(size), torch.full((size,), float("nan"))]
    for bad in (float("nan"), float("inf"), float("-inf")):
        for at in (0, size // 2, size - 1):
            cases.append(noise(size))
            cases[-1][at] = bad
wrong = [i for i, t in enumerate(cases) if E.all_finite(t) is not bool(torch.isfinite(t).all())]
check("all_finite as isfinite().all()", not wrong, "{} cases, differing: {}".format(len(cases), wrong))


steps = []
tensors, summary = E.extract(model("A", base), model("B", changed), 16, lambda d, t: steps.append((d, t)))
print(summary)
check("inputs untouched", all(torch.equal(before[k], base[k]) for k in base))
check("counts", (summary["layers"], summary["diffs"], summary["unchanged"]) == (5, 3, 5))
check("unmatched", summary["unmatchedSample"] == ["block.only_b.weight"] and summary["unmatched"] == 1)
check("progress", steps[0] == (0, 13) and steps[-1] == (13, 13))
check("kept", summary["kept"]["min"] > 0.999 and summary["kept"]["overall"] > 0.999)
check("rank capped", tensors["diffusion_model.block.shift.lora_down.weight"].shape == (2, 64) and tensors["diffusion_model.block.shift.alpha"].item() == 2)
check("conv layout", tensors["diffusion_model.block.conv.lora_up.weight"].shape == (64, 16, 1, 1) and tensors["diffusion_model.block.conv.lora_down.weight"].shape == (16, 32, 3, 3))
check("fp16, but not where it loses", tensors["diffusion_model.block.big.lora_up.weight"].dtype == torch.float16 and tensors["diffusion_model.block.faint.lora_up.weight"].dtype == torch.float32)

# ComfyUI's own loader and its own math, through a saved file
messages = []
handler = logging.Handler()
handler.emit = lambda r: messages.append(r.getMessage())
logging.getLogger().addHandler(handler)
with tempfile.TemporaryDirectory() as folder:
    out = os.path.join(folder, "x.safetensors")
    size = E.save(tensors, {"rulz_model_merger": "{}"}, out)
    check("saved", os.path.getsize(out) == size and os.listdir(folder) == ["x.safetensors"])
    from safetensors.torch import load_file

    lora = load_file(out)
names = {}
for k in base:  # as model_lora_keys_unet builds it
    full = "diffusion_model." + k
    names[full[: -len(".weight")] if k.endswith(".weight") else full] = full
patches = comfy.lora.load_lora(lora, names)
for k in base:
    got = base[k].clone()
    full = "diffusion_model." + k
    if full in patches:
        got = comfy.lora.calculate_weight([(1.0, patches.pop(full), 1.0, None, None)], got, full)
    off, was = float((got - changed[k]).norm()), float((base[k] - changed[k]).norm())
    check("A + LoRA = B: " + k, off <= 0.02 * was, "{:.3g} of {:.3g}".format(off, was) if was else "unchanged") if k != "block.table" else None
check("every key used, nothing logged", not patches and not messages, str(messages))

again, _ = E.extract(model("A", base), model("B", changed), 16)
check("same result again", all(torch.equal(again[k], tensors[k]) for k in tensors))

# the randomised fit against the exact one, on pure noise (the hardest case) and at a high rank
noise = rand(1100, 1300)
for rank in (8, 64, 256):
    exact = torch.linalg.svdvals(noise)
    best = float((exact[:rank] ** 2).sum() / (exact ** 2).sum())
    check("rank {} exact = {}".format(rank, E.use_exact(1100, 1300, rank)), True)
    _, _, e, lost = E.low_rank(noise.clone(), rank, "n")
    check("rank {} on noise".format(rank), best - (1 - lost / e) < 0.01, "kept {:.4f}, best possible {:.4f}".format(1 - lost / e, best))

stops("nothing changed", "Nothing to extract", lambda: E.extract(model("A", base), model("B", dict(base)), 8))
bad = dict(changed)
bad["block.small.weight"] = changed["block.small.weight"].clone()
bad["block.small.weight"][3, 3] = float("nan")
stops("NaN", "block.small.weight of model B", lambda: E.extract(model("A", base), model("B", bad), 8))
raw = dict(changed)
raw["block.small.weight"] = torch.ones(256, 128, dtype=torch.int8)
core = Core()
for p in core.parameters():
    p.requires_grad_(False)
core.load_state_dict({k: v for k, v in raw.items() if k != "block.small.weight"}, strict=False)
core.block.small.weight = torch.nn.Parameter(raw["block.small.weight"], requires_grad=False)
given, missing, unexpected, formats = loads[id(core)]
m = E.Model("B", core, (given, missing - {"block.small.weight"}, unexpected, formats), QuantizedTensor)
stops("raw codes", "block.small", lambda: E.extract(model("A", base), m, 8))
marked = dict(changed)
marked["block.conv.comfy_quant"] = torch.tensor(list(b'{"format": "nvfp4"}'), dtype=torch.uint8)
stops("layer ComfyUI did not unpack", "block.conv is stored as nvfp4", lambda: model("B", marked))
print("all passed")
