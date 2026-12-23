"""Golden test of src/main/diffmap/diff_models.py on small tensors. Run by hand on Windows with the ComfyUI Python (CPU only,
loads no model file):
    set CUDA_VISIBLE_DEVICES=-1 & set PYTHONDONTWRITEBYTECODE=1 & <ComfyUI>/venv/Scripts/python.exe tests/diffmap-golden.py <ComfyUI folder>
"""
import importlib.util
import math
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parent
src = here.parent / "src/main/diffmap"
sys.path.insert(0, str(here.parent / "src/main/extract"))
spec = importlib.util.spec_from_file_location("diff_models", src / "diff_models.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)  # hides the GPUs before torch is imported
E = D.x

sys.argv = ["main.py", "--cpu"] + sys.argv[1:]
root = sys.argv.pop()
sys.path.insert(0, root)
import comfy.options

comfy.options.enable_args_parsing()
import torch
from comfy.quant_ops import QuantizedTensor

torch.set_grad_enabled(False)
loads = E.record_loads(torch)
gen = torch.Generator().manual_seed(11)
rand = lambda *shape: torch.randn(*shape, generator=gen)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(64, 32)
        self.same = torch.nn.Linear(16, 16)
        self.only_b = torch.nn.Linear(8, 8, bias=False)
        self.register_buffer("table", torch.zeros(4))


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()


def model(label, sd, replace=None):
    core = Core()
    core.load_state_dict(sd, strict=False)
    for name, value in (replace or {}).items():
        owner = core.get_submodule(name.rpartition(".")[0])
        setattr(owner, name.rpartition(".")[2], torch.nn.Parameter(value, requires_grad=False))
    given, missing, unexpected, formats = loads[id(core)]
    return E.Model(label, core, (given, missing - set(replace or {}), unexpected, formats), QuantizedTensor)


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


def measure(a, b, ad=None, bd=None):
    rows, steps = {}, []
    summary = D.compare(a, b, ad or {}, bd or {}, lambda r: rows.__setitem__(r["n"], r), lambda d, t: steps.append((d, t)))
    return rows, summary, steps


base = {
    "block.lin.weight": rand(32, 64),
    "block.lin.bias": rand(32),
    "block.same.weight": rand(16, 16),
    "block.same.bias": rand(16),
    "block.table": rand(4),
}
changed = {k: v.clone() for k, v in base.items()}
changed["block.lin.weight"] += 0.1 * rand(32, 64)
changed["block.lin.bias"] += 0.01 * rand(32)
changed["block.only_b.weight"] = rand(8, 8)
changed["block.table"] += 1
before = {k: v.clone() for k, v in base.items()}

rows, summary, steps = measure(model("A", base), model("B", changed))
check("inputs untouched", all(torch.equal(before[k], base[k]) for k in base))
check("progress", steps[0] == (0, 4) and steps[-1] == (4, 4) and len(rows) == 4)
check("counts", (summary["layers"], summary["unchanged"], summary["unmatched"], summary["tables"]) == (4, 2, 1, 1), str(summary))
check("unmatched sample", summary["unmatchedSample"] == ["block.only_b.weight"])
check("not quantized, not int8", summary["quantized"] is False and summary["bothInt8"] is False)
w = rows["block.lin.weight"]
x, y = base["block.lin.weight"].double(), changed["block.lin.weight"].double()
check("sums", all(math.isclose(w[k], v, rel_tol=1e-9) for k, v in (("d2", float(((y - x) ** 2).sum())), ("a2", float((x * x).sum())), ("b2", float((y * y).sum())), ("ab", float((x * y).sum())))))
check("shape and a pair of float32 has no rounding", w["s"] == [32, 64] and w["f2"] == 0.0)
check("equal weights are exactly 0", rows["block.same.weight"]["d2"] == 0 and rows["block.same.bias"]["d2"] == 0)

# the same models again: identical is a result, not an error
rows, summary, _ = measure(model("A", base), model("B", dict(base)))
check("identical models", summary["unchanged"] == 4 and summary["layers"] == 4 and all(r["d2"] == 0 for r in rows.values()))

# the rounding of plain 16-bit floats: two different types add up, two of one type do not
bf, hf = {k: v.bfloat16() for k, v in base.items()}, {k: v.half() for k, v in base.items()}
rows, _, _ = measure(model("A", bf), model("B", hf), {}, {})
w = rows["block.lin.weight"]
step2 = lambda t, bits: sum(4.0 ** (math.frexp(v)[1] - 1 - bits) for v in t.double().flatten().tolist())
expect = step2(bf["block.lin.weight"], 7) / 12 + step2(hf["block.lin.weight"], 10) / 12
check("bf16 against fp16", math.isclose(w["f2"], expect, rel_tol=1e-9), "{} {}".format(w["f2"], expect))
rows, _, _ = measure(model("A", bf), model("B", {k: v.clone() for k, v in bf.items()}))
check("bf16 against bf16", rows["block.lin.weight"]["f2"] == 0.0)
# the stored type wins over the loaded one (ComfyUI widens plain layers of a quantized file)
rows, _, _ = measure(model("A", base), model("B", base), {"block.lin.weight": "BF16"}, {"block.lin.weight": "F16"})
check("stored types", rows["block.lin.weight"]["f2"] > 0)
check("no step known", D.noise_of(None, ("float", "bfloat16", 7), (4, 4), 1.0, 1.0) is None)

# int8 (made from float32: the quantizer adds noise of its own on bf16 input): the same weights before and after, and two int8 files with the same codes
w0 = base["block.lin.weight"]
qa = QuantizedTensor.from_float(w0, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=64)
a_bf = model("A", dict(base))
b_q = model("B", {k: v for k, v in base.items() if k != "block.lin.weight"}, {"block.lin.weight": qa})
check("quantized is noticed", b_q.quantized)
rows, summary, _ = measure(a_bf, b_q, {}, {})
w = rows["block.lin.weight"]
check("int8 against its own bf16: d2 within 1.2 f2", 0 < w["d2"] <= 1.2 * w["f2"], "{:.4g} of {:.4g}".format(w["d2"], w["f2"]))
check("int8 against its own bf16: d2 is mostly the estimate", w["d2"] >= 0.5 * w["f2"], "ratio {:.3f}".format(w["d2"] / w["f2"]))
check("one int8 side is not 'both int8'", summary["bothInt8"] is False)

qb = QuantizedTensor(qa._qdata.clone(), qa._layout_cls, qa._params)
import dataclasses

qb = QuantizedTensor(qa._qdata.clone(), qa._layout_cls, dataclasses.replace(qa._params, scale=qa._params.scale * (1 + 1e-5)))
m_a = model("A", {k: v for k, v in base.items() if k != "block.lin.weight"}, {"block.lin.weight": qa})
m_b = model("B", {k: v for k, v in base.items() if k != "block.lin.weight"}, {"block.lin.weight": qb})
rows, summary, _ = measure(m_a, m_b)
w = rows["block.lin.weight"]
check("same codes, scales 1e-5 apart: a shared grid", w["f2"] == 0.0 and 0 < w["d2"] / w["a2"] < 1e-9 and summary["bothInt8"] is True, str(w))
qc = QuantizedTensor(qa._qdata.clone(), qa._layout_cls, dataclasses.replace(qa._params, scale=qa._params.scale * 1.5))
m_c = model("B", {k: v for k, v in base.items() if k != "block.lin.weight"}, {"block.lin.weight": qc})
rows, _, _ = measure(m_a, m_c)
w = rows["block.lin.weight"]
rows_n, cols_n = 32, 64
sa = qa._params.scale.double().flatten()
check("scales 50 % apart: both sides' rounding counts", math.isclose(w["f2"], float((cols_n * (sa**2 + (1.5 * sa) ** 2) / 12).sum()), rel_tol=1e-6), "{} {}".format(w["f2"], float((cols_n * (sa**2 + (1.5 * sa) ** 2) / 12).sum())))

# stops, with the layer's name and no "Nothing was saved"
bad = {k: v.clone() for k, v in changed.items()}
bad["block.lin.weight"][3, 3] = float("nan")
stops("NaN", "block.lin.weight of model B", lambda: measure(model("A", base), model("B", bad)))
try:
    measure(model("A", base), model("B", bad))
except E.Stop as e:
    check("plain sentence", D.plain(e) == str(e).replace(" Nothing was saved.", "") and "Nothing was saved" not in D.plain("x. Nothing was saved."))
wrong = dict(changed)
wrong["block.lin.weight"] = rand(32, 63)
core = Core()
core.block.lin = torch.nn.Linear(63, 32)
core.load_state_dict({k: v for k, v in wrong.items() if k.startswith("block.lin")}, strict=False)
given, missing, unexpected, formats = loads[id(core)]
stops("other shape", "another shape", lambda: measure(model("A", base), E.Model("B", core, (given, missing, unexpected, formats), QuantizedTensor)))
stops("nothing in common", "no layers in common", lambda: measure(model("A", {"block.lin.weight": base["block.lin.weight"]}), model("B", {"block.same.weight": base["block.same.weight"]})))
print("all passed")
