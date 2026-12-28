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
  floats: step^2 / 12 per value and side, step = 2^(max(exponent, smallest exponent) - mantissa bits) of the stored type
  (fp32 and wider: 0); a value stored as 0 counts as what the other side holds there, at most half a step; two sides of
  the same float type and scale count as 0, and with nearly equal scales a part of it counts (grid_share).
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
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_lora as x  # noqa: E402  (open_models replaces sys.path[0] with the ComfyUI folder)

# Values per step of sums(): small enough that its float64 buffers stay in the CPU cache, several times faster than large ones.
CHUNK = 1 << 18
POOL = None  # the threads of sums()
SHARED_GRID = 0.02
# (mantissa bits, smallest exponent) of a stored type, by its safetensors and its torch name; None: wide enough to hold any
# value of the other types, so no rounding noise.
FLOATS = {"BF16": (7, -126), "F16": (10, -14), "F8_E4M3": (3, -6), "F8_E5M2": (2, -14), "F32": None, "F64": None}
TORCH_NAMES = {"bfloat16": "BF16", "float16": "F16", "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2", "float32": "F32", "float64": "F64"}
NAME_PREFIXES = ("", "model.diffusion_model.", "diffusion_model.", "net.", "model.model.", "model.")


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
    """What is known about the rounding of one weight: ("int8", per-row scales, convrot), ("float", type name,
    (mantissa bits, smallest exponent) or None, scale of the stored values) or None."""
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
            scale = getattr(p, "scale", None)
            scale = 1.0 if scale is None else abs(float(scale)) if scale.numel() == 1 else 0.0
            return ("float", qtype, FLOATS[TORCH_NAMES[qtype]], scale) if scale > 0 else None
        return None
    if stored in FLOATS:
        return ("float", stored, FLOATS[stored], 1.0)
    dtype = str(w.dtype).replace("torch.", "")
    return ("float", dtype, FLOATS[TORCH_NAMES[dtype]], 1.0) if dtype in TORCH_NAMES else None


def same_float(ga, gb):
    """Both sides round to the same floats: one type and one scale."""
    return ga[0] == "float" and gb[0] == "float" and ga[2] == gb[2] and ga[3] == gb[3]


def grid_share(ga, gb):
    """The rounding noise of two sides that are the same float type with another scale, as a part of the full noise.

    With scales a fraction e apart, the two grids lie t = e * |w| / step apart at a value w (only the part of t after the
    point counts), which gives t * (1 - t) * step^2 on average; the full noise is step^2 / 6. Between two powers of two t
    runs from x to 2x, so this is 6 times the mean of t * (1 - t) there. It is 0 for equal scales and near 1 from x = 1."""
    if ga[0] != "float" or gb[0] != "float" or ga[2] is None or ga[2] != gb[2]:
        return 1.0
    x = 2.0 ** ga[2][0] * abs(ga[3] - gb[3]) / min(ga[3], gb[3])
    if x >= 64:
        return 1.0

    def area(u):
        t = u - math.floor(u)
        return math.floor(u) / 6.0 + t * t / 2.0 - t * t * t / 3.0

    return 6.0 * (area(2.0 * x) - area(x)) / x if x > 0 else 0.0


def float_noise(grid, w, other):
    """Sum of the expected rounding error^2 of the float64 values `w`, stored in a float type; `other` is the other side."""
    import torch

    mantissa, smallest = grid[2]
    scale = grid[3]
    floor = 2.0**smallest
    # The exponent bits alone: the power of two at or below each value, and 0 for 0.
    power = ((w / scale).view(torch.int64) & 0x7FF0000000000000).view(torch.float64)
    zero = other[power == 0]
    power.clamp_(min=floor)
    unit = (scale * 2.0**-mantissa) ** 2
    # A stored 0 is not a rounding by an even spread: its error is the value the other side still has.
    lost = torch.minimum(zero * zero, torch.full_like(zero, unit * floor * floor / 4.0))
    return unit * (float(torch.dot(power, power)) - zero.numel() * floor * floor) / 12.0 + float(lost.sum())


def noise_of(ga, gb, shape, na, nb):
    """f2 of one pair, or None when the rounding of a side is not known. na, nb: float_noise of each side."""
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
    if same_float(ga, gb):
        return 0.0
    total = 0.0
    for g, noise in ((ga, na), (gb, nb)):
        if g[0] == "int8":
            total += float((cols * g[1] * g[1] / 12.0).sum())
        else:
            total += noise
    return total * grid_share(ga, gb)


def torch_min(a, b):
    import torch

    return torch.minimum(a, b)


def pool():
    """A few threads for whole chunks, each with one torch thread: when torch splits the small steps of a chunk over its own
    threads, starting and joining them costs about as much as it saves. Made once per run."""
    global POOL
    if POOL is None:
        import torch

        def alone():
            # Both only count for the thread that calls them.
            torch.set_num_threads(1)
            torch.set_grad_enabled(False)

        POOL = ThreadPoolExecutor(min(6, os.cpu_count() or 1), initializer=alone)
    return POOL


def sums(xt, yt, ga=None, gb=None):
    """(d2, a2, b2, ab, na, nb) of two tensors of one shape, in float64 over chunks; na and nb are the float_noise of each side."""
    import torch

    xf, yf = xt.reshape(-1), yt.reshape(-1)
    known = ga is not None and gb is not None and not same_float(ga, gb)
    float_a, float_b = (known and g[0] == "float" and g[2] is not None for g in (ga, gb))

    def chunk(i):
        xa = xf[i : i + CHUNK].to(torch.float64)
        ya = yf[i : i + CHUNK].to(torch.float64)
        d = ya - xa
        return (
            float(torch.dot(d, d)),
            float(torch.dot(xa, xa)),
            float(torch.dot(ya, ya)),
            float(torch.dot(xa, ya)),
            float_noise(ga, xa, ya) if float_a else 0.0,
            float_noise(gb, ya, xa) if float_b else 0.0,
        )

    starts = range(0, xf.numel(), CHUNK)
    total = (0.0,) * 6
    # Added in the order of the chunks, so the result does not depend on the threads.
    for part in map(chunk, starts) if len(starts) < 2 else pool().map(chunk, starts):
        total = tuple(t + p for t, p in zip(total, part))
    return total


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
        ga = grid_of(a, name, stored_dtype(a_dtypes, name))
        gb = grid_of(b, name, stored_dtype(b_dtypes, name))
        d2, a2, b2, ab, na, nb = sums(xt, yt, ga, gb)
        if not all(math.isfinite(v) for v in (d2, a2, b2, ab)):
            who = [m.label for m, v in ((a, a2), (b, b2)) if not math.isfinite(v)]
            raise x.Stop("The layer {} of model {} holds values that are not numbers (NaN or infinity).".format(name, " and ".join(who) or "B"))
        if ga and gb and ga[0] == "int8" and gb[0] == "int8":
            both_int8 = True
        f2 = noise_of(ga, gb, tuple(xt.shape), na, nb)
        layer({"n": name, "s": list(xt.shape), "d2": d2, "a2": a2, "b2": b2, "ab": ab, "f2": f2})
        count += 1
        if d2 == 0:
            unchanged += 1
        del xt, yt
        progress(i + 1, len(shared))
    tables = sum(1 for k, v in a.tables.items() if k in b.tables and not x.same_table(v, b.tables[k]))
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
