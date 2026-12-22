"""Checks of diff_models.py and extract_lora.py that need torch but no ComfyUI. Run by audit-2026-12-22-diffmap.test.ts:
prints one JSON object."""
import json
import math
import pathlib
import sys
import types

src = pathlib.Path(__file__).resolve().parents[2] / "src" / "main"
sys.path[:0] = [str(src / "extract"), str(src / "diffmap")]
import extract_lora as E
import diff_models as D
import torch

torch.set_grad_enabled(False)
loads = E.record_loads(torch)
gen = torch.Generator().manual_seed(5)


class Quantized:
    pass


class Core(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lin = torch.nn.Linear(n, n, bias=False)
        self.register_buffer("table", torch.zeros(4, 8))


def model(label, weight, table):
    core = Core(weight.shape[0])
    core.load_state_dict({"lin.weight": weight, "table": table})
    return E.Model(label, core, loads[id(core)], Quantized)


def compare(wa, wb, ta, tb):
    rows = []
    summary = D.compare(model("A", wa, ta), model("B", wb, tb), {}, {}, rows.append)
    return rows[0], summary


f32, f16, bf16, e4m3, e5m2 = torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2
name = lambda t: str(t).replace("torch.", "")
base = torch.rand(4, 8, generator=gen)
out = {"tables": {}, "rounding": {}}

for a, b in ((e4m3, f16), (bf16, e4m3), (e4m3, f32), (e5m2, e4m3), (e4m3, e4m3), (bf16, f16)):
    w = torch.randn(16, 16, generator=gen)
    _, summary = compare(w, w + 1, base.to(a), base.to(b))
    _, extracted = E.extract(model("A", w, base.to(a)), model("B", w + 1, base.to(b)), 2)
    out["tables"][name(a) + "/" + name(b)] = [summary["tables"], extracted["tables"]]
# the same values in two types are the same table
half = torch.full((4, 8), 0.5)
w = torch.randn(16, 16, generator=gen)
out["sameValues"] = [compare(w, w + 1, half.to(e4m3), half)[1]["tables"], E.extract(model("A", w, half.to(e4m3)), model("B", w + 1, half), 2)[1]["tables"]]

normal = torch.randn(512, 512, generator=gen)
flat = torch.rand(512, 512, generator=gen) - 0.5
laplace = -flat.sign() * torch.log1p(-2 * flat.abs())
for label, z in (("normal", normal), ("laplace", laplace)):
    for a, b in ((f32, bf16), (f16, bf16), (f32, f16), (f16, e4m3), (f16, e5m2)):
        for size in (0.02, 0.03, 0.002):
            w = (z * size).to(a)
            row, _ = compare(w, w.to(b), base, base)
            out["rounding"]["{} {}/{} {}".format(label, name(a), name(b), size)] = row["d2"] / row["f2"]
# a real change stands out, and weights that are 0 on both sides have no rounding
w = normal * 0.02
row, _ = compare(w, (w + 0.02 * 0.01 * laplace).to(bf16), base, base)
out["changed"] = row["d2"] / row["f2"]
sparse = torch.where(flat > 0, w, 0.0)
row, _ = compare(sparse, sparse.to(e4m3), base, base)
out["sparse"] = row["d2"] / row["f2"]
flat8, flat32 = w.to(e4m3).double().flatten(), w.double().flatten()
scaled = D.float_noise(("float", "float8_e4m3fn", (3, -6), 0.25), 0.25 * flat8, 0.25 * flat32)
out["scaled"] = scaled / (0.0625 * D.float_noise(("float", "float8_e4m3fn", (3, -6), 1.0), flat8, flat32))


# two scaled fp8 files of one model: their scales decide whether they share one grid
def scaled_fp8(label, weight, scale):
    m = model(label, weight, base)
    q = Quantized()
    q.shape = weight.shape
    q._layout_cls = "TensorCoreFP8E4M3Layout"
    q._params = types.SimpleNamespace(scale=torch.tensor(scale))
    q._qdata = (weight / scale).to(e4m3)
    m.weights["lin.weight"] = q
    m.read = lambda name: q._qdata.float() * scale
    return m


out["twoScales"] = {}
for label, z in (("normal", normal), ("laplace", laplace)):
    w = z * 0.02
    top = float(w.abs().max()) / 448
    for factor in (1.0, 1.0005, 1.002, 1.005, 1.01, 1.02, 1.03, 1.05, 1.08, 1.3, 1.7, 1 / top):
        rows = []
        D.compare(scaled_fp8("A", w, top), scaled_fp8("B", w, top * factor), {}, {}, rows.append)
        out["twoScales"]["{} {:.4f}".format(label, factor)] = [rows[0]["d2"], rows[0]["f2"]]
# a real change between two nearly equal scales still stands out
rows = []
D.compare(scaled_fp8("A", w, top), scaled_fp8("B", w * (1 + 0.02 * normal), top * 1.0005), {}, {}, rows.append)
out["nearScaleChanged"] = rows[0]["d2"] / rows[0]["f2"]
# plain fp8 and scaled fp8 with scale 1 are the same floats
rows = []
D.compare(model("A", w.to(e4m3), base), scaled_fp8("B", w, 1.0), {}, {}, rows.append)
out["scaleOne"] = [rows[0]["d2"], rows[0]["f2"]]
print(json.dumps(out))
