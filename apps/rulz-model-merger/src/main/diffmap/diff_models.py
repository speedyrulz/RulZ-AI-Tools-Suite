"""Compare models: how much model B differs from model A, layer by layer. CPU only, read only.

Started by RulZ Model Merger on Windows with the ComfyUI Python: diff_models.py <job.json> <ComfyUI folder>.
extract_lora.py must sit next to this file (the app writes both into the job folder); its model loading is used as it is.
The contract is in src/shared/diffmap.ts. Prints, one per line:
  RULZ_LAYER=<json {n, s, d2, a2, b2, ab, f2}>   per weight both models have
  RULZ_PROGRESS=<done>/<total>
  RULZ_RESULT=<json>   or   RULZ_ERR=<sentence>
Nothing is written anywhere.

Per layer, in float64 sums over float32 chunks: d2 = |B-A|^2, a2 = |A|^2, b2 = |B|^2, ab = <A,B>.
f2 is the expected |rounding noise|^2 of the pair, summed over both sides, or None when a side has no known step:
  int8 with a scale per row or per tensor: cols * scale^2 / 12 per row and side; rows where both sides are int8 with the
  same kind of grid and scales within 2 % of each other share one grid and count as 0;
  plain floats: |w|^2 * 4^-p / 28 per side, p = stored mantissa bits (fp32 and wider: 0); two sides of the same float type count as 0.
"""
import os
import sys

# Before anything can import torch: no GPU is ever visible to this process.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import json
import math
import re
import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_lora as x  # noqa: E402  (open_models replaces sys.path[0] with the ComfyUI folder)

CHUNK = 1 << 23
SHARED_GRID = 0.02
# Mantissa bits of the stored type; None: wide enough to hold any value of the other types, so no rounding noise.
MANTISSA = {"BF16": 7, "F16": 10, "F8_E4M3": 3, "F8_E5M2": 2, "F32": None, "F64": None}
TORCH_MANTISSA = {"bfloat16": 7, "float16": 10, "float8_e4m3fn": 3, "float8_e5m2": 2, "float32": None, "float64": None}
NAME_PREFIXES = ("", "model.diffusion_model.", "diffusion_model.")


def header_dtypes(path):
    """Stored dtype of every tensor in a safetensors file, by file key. {} when the header cannot be read."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        return {k: v.get("dtype") for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    except Exception:
        return {}


def stored_dtype(dtypes, name):
    for prefix in NAME_PREFIXES:
        d = dtypes.get(prefix + name)
        if d:
            return d
    return None


def grid_of(model, name, stored):
    """What is known about the rounding of one weight: ("int8", per-row scales, convrot), ("float", type name, mantissa
    bits) or None."""
    import torch

    w = model.weights[name]
    shape = tuple(w.shape)
    if isinstance(w, model.quantized_type):
        cls = w._layout_cls
        layout = cls if isinstance(cls, str) else getattr(cls, "__name__", "")
        p = w._params
        if layout == "TensorWiseINT8Layout":
            scale = p.scale.detach().double().flatten()
            rows = shape[0] if shape else 1
            if scale.numel() == 1:
                scale = scale.expand(rows)
            elif scale.numel() != rows:
                return None
            return ("int8", scale.abs(), int(getattr(p, "convrot_groupsize", 0)) if getattr(p, "convrot", False) else 0)
        qtype = str(w._qdata.dtype).replace("torch.", "")
        if qtype in ("float8_e4m3fn", "float8_e5m2") and layout.startswith("TensorCoreFP8"):
            return ("float", qtype, TORCH_MANTISSA[qtype])
        return None
    if stored in MANTISSA:
        return ("float", stored, MANTISSA[stored])
    dtype = str(w.dtype).replace("torch.", "")
    return ("float", dtype, TORCH_MANTISSA[dtype]) if dtype in TORCH_MANTISSA else None


def noise_of(ga, gb, shape, a2, b2):
    """f2 of one pair, or None when the rounding of a side is not known."""
    if ga is None or gb is None:
        return None
    rows = shape[0] if shape else 1
    numel = 1
    for d in shape:
        numel *= d
    cols = numel // max(1, rows)
    if ga[0] == "int8" and gb[0] == "int8":
        sa, sb = ga[1], gb[1]
        per_row = cols * (sa * sa + sb * sb) / 12.0
        if ga[2] == gb[2]:
            shared = (sa - sb).abs() <= SHARED_GRID * torch_min(sa, sb)
            per_row = per_row.masked_fill(shared, 0.0)
        return float(per_row.sum())
    if ga[0] == "float" and gb[0] == "float" and ga[1] == gb[1]:
        return 0.0
    total = 0.0
    for g, w2 in ((ga, a2), (gb, b2)):
        if g[0] == "int8":
            total += float((cols * g[1] * g[1] / 12.0).sum())
        else:
            total += 0.0 if g[2] is None else w2 * 4.0 ** -g[2] / 28.0
    return total


def torch_min(a, b):
    import torch

    return torch.minimum(a, b)


def sums(xt, yt):
    """(d2, a2, b2, ab) of two tensors of one shape, in float64 over chunks."""
    import torch

    xf, yf = xt.reshape(-1), yt.reshape(-1)
    d2 = a2 = b2 = ab = 0.0
    for i in range(0, xf.numel(), CHUNK):
        xa = xf[i : i + CHUNK].to(torch.float64)
        ya = yf[i : i + CHUNK].to(torch.float64)
        d = ya - xa
        d2 += float(torch.dot(d, d))
        a2 += float(torch.dot(xa, xa))
        b2 += float(torch.dot(ya, ya))
        ab += float(torch.dot(xa, ya))
    return d2, a2, b2, ab


def compare(a, b, a_dtypes, b_dtypes, layer=lambda row: None, progress=lambda done, total: None):
    """The summary of A against B; `layer` gets each row as it is measured."""
    import torch

    for name in sorted(set(a.smoothing) | set(b.smoothing)):
        s, t = a.smoothing.get(name), b.smoothing.get(name)
        if s is None or t is None or s.shape != t.shape or not torch.equal(s.float(), t.float()):
            raise x.Stop("The layer {} is scaled in another way in A than in B, so the two cannot be compared. Use unquantized copies of the models.".format(name))
    shared = [name for name in a.weights if name in b.weights]
    if not shared:
        raise x.Stop("A and B have no layers in common, so there is nothing to compare.")
    unchanged = 0
    count = 0
    both_int8 = False
    progress(0, len(shared))
    for i, name in enumerate(shared):
        xt, yt = a.read(name), b.read(name)
        if tuple(xt.shape) != tuple(yt.shape):
            raise x.Stop("The layer {} has another shape in A ({}) than in B ({}).".format(name, list(xt.shape), list(yt.shape)))
        d2, a2, b2, ab = sums(xt, yt)
        if not all(math.isfinite(v) for v in (d2, a2, b2, ab)):
            who = [m.label for m, v in ((a, a2), (b, b2)) if not math.isfinite(v)]
            raise x.Stop("The layer {} of model {} holds values that are not numbers (NaN or infinity).".format(name, " and ".join(who) or "B"))
        ga = grid_of(a, name, stored_dtype(a_dtypes, name))
        gb = grid_of(b, name, stored_dtype(b_dtypes, name))
        if ga and gb and ga[0] == "int8" and gb[0] == "int8":
            both_int8 = True
        f2 = noise_of(ga, gb, tuple(xt.shape), a2, b2)
        layer({"n": name, "s": list(xt.shape), "d2": d2, "a2": a2, "b2": b2, "ab": ab, "f2": f2})
        count += 1
        if d2 == 0:
            unchanged += 1
        del xt, yt
        progress(i + 1, len(shared))
    tables = sum(1 for k, v in a.tables.items() if k in b.tables and not (v.shape == b.tables[k].shape and torch.equal(v, b.tables[k])))
    one_sided = sorted((set(a.weights) | set(a.tables) | a.unused) ^ (set(b.weights) | set(b.tables) | b.unused))
    return {
        "layers": count,
        "unchanged": unchanged,
        "unmatched": len(one_sided),
        "unmatchedSample": one_sided[:5],
        "quantized": a.quantized or b.quantized,
        "tables": tables,
        "bothInt8": both_int8,
    }


def plain(e):
    """A sentence of this script without the 'Nothing was saved' of the extract's messages."""
    return re.sub(r"\s*Nothing was saved\.", "", str(e)).strip()


def run(job, root):
    found = x.open_models(job, root)
    result = compare(
        found[0][1],
        found[1][1],
        header_dtypes(job["a"]),
        header_dtypes(job["b"]),
        lambda row: x.say("LAYER", json.dumps(row, separators=(",", ":"))),
        lambda done, total: x.say("PROGRESS", "{}/{}".format(done, total)),
    )
    x.say("RESULT", json.dumps(result, separators=(",", ":")))


def main(path, root):
    # The app stops this process with Ctrl+C; end at once, also inside a long calculation.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    try:
        run(job, root)
    except x.Stop as e:
        x.say("ERR", plain(e))
        sys.exit(3)
    except (MemoryError, RuntimeError) as e:
        if not x.is_out_of_memory(e):
            raise
        x.say("ERR", "There was not enough memory. Close other programs.")
        sys.exit(3)
    except OSError as e:
        if isinstance(e, BrokenPipeError):
            os._exit(4)  # the app is gone
        if x.is_out_of_memory(e):
            x.say("ERR", "There was not enough memory. Close other programs.")
            sys.exit(3)
        x.say("ERR", "A model file could not be read: {}.".format(e.strerror or x.first_line(e)))
        sys.exit(3)
    try:
        sys.stdout.flush()
    except OSError as e:
        if not x.app_is_gone(e):
            raise
        os._exit(4)
    os._exit(0)  # skip taking two large models apart


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
