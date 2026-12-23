"""Extract a LoRA: what model B changed from model A, saved as a LoRA file. CPU only.

Started by RulZ Model Merger on Windows with the ComfyUI Python: extract_lora.py <job.json> <ComfyUI folder>.
The contract (math,
key names) is in src/shared/extract.ts. Prints RULZ_PROGRESS=<done>/<total>, then RULZ_RESULT=<json>, or RULZ_ERR=<sentence>.
The finished file is written to job["out"] (through job["out"] + ".partial"); nothing else is written anywhere.
Runs on Windows only as far as the file handling goes: the final rename waits for a virus scanner or indexer that still
holds the file, and the memory limit of the process host (a job object) shows up as a MemoryError.
"""
import os
import sys

# Before anything can import torch: no GPU is ever visible to this process.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import dataclasses
import hashlib
import json
import shutil
import signal
import time

# The app is gone when stdout is a closed pipe: BrokenPipeError, or on Windows EINVAL (22) or a sharing violation (32).
GONE_ERRNOS = (22, 32)

PREFIX = "diffusion_model."
OVERSAMPLE = 16
POWER_ITERATIONS = 4
# An exact SVD is used when the smaller side is at most this, or when rank + OVERSAMPLE is more than this share of it.
EXACT_SIDE = 512
EXACT_SHARE = 0.5
# fp16 factors may cost at most this much of the kept share; a layer that loses more is saved as fp32.
FP16_LOSS = 0.001
# Keys that describe how a weight is packed. One ComfyUI did not use means the layer was not unpacked.
PACKING_KEYS = {"comfy_quant", "weight_scale", "weight_scale_2", "weight_s_rel", "weight_s_channel", "weight_codebook", "scale_weight"}
# Values a quantized layer carries next to its weight; they are not weights.
SIDE_VALUES = {"input_scale", "pre_quant_scale"}


class Stop(Exception):
    """Ends the run with a sentence for the user."""


def app_is_gone(e):
    """An error from writing to stdout that means the app (the reader of the pipe) is gone."""
    return isinstance(e, BrokenPipeError) or getattr(e, "errno", None) in GONE_ERRNOS


def say(key, value):
    try:
        print("RULZ_{}={}".format(key, " ".join(str(value).split())), flush=True)
    except OSError as e:
        if app_is_gone(e):
            os._exit(4)
        raise


def is_out_of_memory(e):
    """A MemoryError, the RuntimeError torch raises when an allocation fails ("allocate memory" on Linux, "not enough
    memory" in torch's allocator on Windows), or the OSError of a library that cannot be loaded because the commit limit
    of the job is reached (WinError 1455: the paging file is too small; 8: not enough memory)."""
    if isinstance(e, MemoryError):
        return True
    if isinstance(e, OSError):
        return getattr(e, "winerror", None) in (8, 1455) or getattr(e, "errno", None) == 12
    text = str(e).lower()
    return isinstance(e, RuntimeError) and ("allocate memory" in text or "not enough memory" in text)


def replace_file(source, target):
    """os.replace, trying again while Windows says the file is in use (a virus scanner, the search indexer)."""
    for attempt in range(10):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.3)


def last_part(name):
    return name.rsplit(".", 1)[-1]


def record_loads(torch):
    """Makes every load_state_dict of this process keep the file's own tensors (mapped, in the file's precision) instead
    of copying them into float32 ones, and remembers which names were missing or not used."""
    real = torch.nn.Module.load_state_dict
    loads = {}

    def load_state_dict(self, state_dict, strict=True, assign=False):
        formats = {}
        for key, value in state_dict.items():
            if last_part(key) == "comfy_quant":
                try:
                    formats[key[: -len(".comfy_quant")]] = json.loads(value.numpy().tobytes()).get("format")
                except Exception:
                    formats[key[: -len(".comfy_quant")]] = None
        given = set(state_dict)
        result = real(self, state_dict, strict=strict, assign=True)
        loads[id(self)] = (given, set(result.missing_keys), set(result.unexpected_keys), formats)
        return result

    torch.nn.Module.load_state_dict = load_state_dict
    return loads


class Model:
    """The diffusion model of one file: its weights by ComfyUI's own names."""

    def __init__(self, label, core, load, quantized_type):
        self.label = label
        self.quantized_type = quantized_type
        given, missing, unexpected, self.formats = load
        for key in sorted(unexpected):
            if last_part(key) in PACKING_KEYS:
                self.refuse(key.rsplit(".", 1)[0])
        self.modules = dict(core.named_modules())
        self.weights = {}
        self.smoothing = {}
        for name, value in core.named_parameters(remove_duplicate=False):
            if name in missing:
                continue  # not in the file: the model holds an uninitialised value here
            owner = self.modules.get(name.rpartition(".")[0])
            if last_part(name) in SIDE_VALUES and getattr(owner, "quant_format", None) is not None:
                if last_part(name) == "pre_quant_scale":
                    self.smoothing[name.rpartition(".")[0]] = value.detach()
                continue
            self.weights[name] = value
        self.tables = {name: value for name, value in core.named_buffers() if name in given and name not in missing}
        self.unused = {key for key in unexpected if last_part(key) not in SIDE_VALUES}
        self.quantized = any(isinstance(w, quantized_type) or "float8" in str(w.dtype) for w in self.weights.values())

    def refuse(self, layer, detail=None):
        fmt = self.formats.get(layer) or "unknown format"
        raise Stop(
            "Model {}: the layer {} is stored as {} and could not be unpacked{}. Nothing was saved. Use an unquantized copy of the model.".format(
                self.label, layer, fmt, " ({})".format(detail) if detail else ""
            )
        )

    def read(self, name):
        """The real values of one weight, as a float tensor. Never raw quantized codes. Not a copy: do not change it."""
        import torch

        value = self.weights[name]
        layer = name[: -len(".weight")] if name.endswith(".weight") else name
        packed = isinstance(value, self.quantized_type)
        if packed:
            shape = tuple(value.shape)
            try:
                if value._params.orig_dtype != torch.float32:
                    params = dataclasses.replace(value._params, orig_dtype=torch.float32)
                    value = type(value)(value._qdata, value._layout_cls, params)
                value = value.dequantize()
            except Exception as e:
                self.refuse(layer, first_line(e))
            if isinstance(value, self.quantized_type) or tuple(value.shape) != shape:
                self.refuse(layer)
        elif name.endswith(".weight") and layer in self.formats:
            self.refuse(layer)
        if not value.is_floating_point():
            raise Stop(
                "Model {}: the layer {} holds whole numbers ({}), not real weights. Nothing was saved.".format(
                    self.label, layer, str(value.dtype).replace("torch.", "")
                )
            )
        return value.detach()


def first_line(e):
    lines = str(e).strip().splitlines()
    return (lines[0] if lines else type(e).__name__)[:300]


def all_finite(t):
    """True without NaN or infinity. isfinite(t).all() builds a second copy of the layer and masks; aminmax does not, and passes NaN on."""
    if not t.numel():
        return True
    low, high = t.aminmax()
    return bool(low.isfinite() and high.isfinite())


def change_of(a, b, name):
    """B - A in float32. Every smaller float type fits float32 exactly; float64 is subtracted first, then rounded."""
    import torch

    x, y = a.read(name), b.read(name)
    if tuple(x.shape) != tuple(y.shape):
        raise Stop("The layer {} has another shape in A ({}) than in B ({}). Nothing was saved.".format(name, list(x.shape), list(y.shape)))
    wide = torch.float64 if torch.float64 in (x.dtype, y.dtype) else torch.float32
    # copy=True: the source may be the mapped file itself.
    d = y.to(wide, copy=True).sub_(x.to(wide)).float()
    if not all_finite(d):
        who = [m.label for m, w in ((a, x), (b, y)) if not torch.isfinite(w.float()).all()]
        raise Stop("The layer {} of model {} holds values that are not numbers (NaN or infinity). Nothing was saved.".format(name, " and ".join(who) or "B"))
    return d


def seed_of(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big") >> 1


def use_exact(rows, cols, rank):
    side = min(rows, cols)
    return side <= EXACT_SIDE or rank + OVERSAMPLE > side * EXACT_SHARE


def split(m, rank, name):
    """(up, down, best): m ~ up @ down in float32 with sqrt(S) on both sides, and the share of m this rank keeps."""
    import torch

    def randomised():
        torch.manual_seed(seed_of(name))
        u, s, v = torch.svd_lowrank(m, q=min(rank + OVERSAMPLE, *m.shape), niter=POWER_ITERATIONS)
        return u, s, v.T

    # Scaled to a largest value of 1 meanwhile, so a very small change does not underflow on the way.
    top = max(float(m.max()), -float(m.min()))
    m.div_(top)
    if use_exact(m.shape[0], m.shape[1], rank):
        try:
            u, s, vh = torch.linalg.svd(m, full_matrices=False)
        except RuntimeError:  # LAPACK did not converge
            u, s, vh = randomised()
    else:
        u, s, vh = randomised()
    s = s[:rank].clamp_min(0)
    best = float((s.double() ** 2).sum() / torch.linalg.vector_norm(m, dtype=torch.float64) ** 2)
    m.mul_(top)
    root = s.sqrt() * top ** 0.5
    return u[:, :rank] * root, root[:, None] * vh[:rank], best


def low_rank(d, rank, name):
    """(up, down, energy, lost): the factors as they are saved, |D|^2 and |D - up @ down|^2 of those saved values. d is
    used up."""
    import torch

    m = d.reshape(d.shape[0], -1)
    rank = min(rank, *m.shape)
    energy = float(torch.linalg.vector_norm(m, dtype=torch.float64)) ** 2
    up, down, best = split(m, rank, name)
    lost = None
    saved = up.half().contiguous(), down.half().contiguous()
    if all(torch.isfinite(f).all() for f in saved):
        m.addmm_(saved[0].float(), saved[1].float(), alpha=-1)
        lost = float(torch.linalg.vector_norm(m, dtype=torch.float64)) ** 2
        if 1 - lost / energy < best - FP16_LOSS:
            m.addmm_(saved[0].float(), saved[1].float())
            lost = None
    if lost is None:  # fp16 cannot hold this layer's factors
        saved = up.contiguous(), down.contiguous()
        m.addmm_(up, down, alpha=-1)
        lost = float(torch.linalg.vector_norm(m, dtype=torch.float64)) ** 2
        if not all(torch.isfinite(f).all() for f in saved) or 1 - lost / energy < best - FP16_LOSS:
            raise Stop("The change of the layer {} could not be stored. Nothing was saved.".format(name))
    return saved[0], saved[1], energy, lost


def most_bytes(shared, a, rank):
    """Upper limit of the saved tensors' size."""
    total = 0
    for name in shared:
        shape = tuple(a.weights[name].shape)
        rows = shape[0] if shape else 1
        cols = a.weights[name].numel() // max(1, rows)
        total += 2 * min(rank, rows, cols) * (rows + cols) + 64 if len(shape) >= 2 else 4 * rows
    return total


def same_table(x, y):
    """Equal shape and values. Compared as float64: torch cannot compare fp8 with another type."""
    import torch

    x, y = (t.to(torch.float64) if t.is_floating_point() else t for t in (x, y))
    return x.shape == y.shape and torch.equal(x, y)


def extract(a, b, rank, progress=lambda done, total: None, room=None):
    """({key: tensor}, summary). `room` checks the disk for the most bytes the file can have."""
    import torch

    for layer in sorted(set(a.smoothing) | set(b.smoothing)):
        x, y = a.smoothing.get(layer), b.smoothing.get(layer)
        if x is None or y is None or x.shape != y.shape or not torch.equal(x.float(), y.float()):
            raise Stop("The layer {} is scaled in another way in A than in B, so the two cannot be compared. Nothing was saved. Use unquantized copies of the models.".format(layer))
    shared = [name for name in a.weights if name in b.weights]
    if not shared:
        raise Stop("A and B have no layers in common, so there is nothing to compare. Nothing was saved.")
    if room:
        room(most_bytes(shared, a, rank))
    tensors = {}
    pairs = diffs = unchanged = 0
    energy = lost = 0.0
    lowest = None
    progress(0, len(shared))
    for i, name in enumerate(shared):
        d = change_of(a, b, name)
        if not d.any():
            unchanged += 1
        elif d.ndim >= 2 and not name.endswith(".bias"):
            # A parameter that is not a ".weight" is known to ComfyUI's LoRA loader by its full name.
            layer = name[: -len(".weight")] if name.endswith(".weight") else name
            shape = tuple(d.shape)
            up, down, e, x = low_rank(d, rank, name)
            r = down.shape[0]
            if len(shape) > 2 and hasattr(a.modules.get(layer), "kernel_size"):  # the usual layout of a conv LoRA
                up, down = up.reshape(shape[0], r, *[1] * (len(shape) - 2)), down.reshape(r, *shape[1:])
            tensors[PREFIX + layer + ".lora_up.weight"] = up
            tensors[PREFIX + layer + ".lora_down.weight"] = down
            tensors[PREFIX + layer + ".alpha"] = torch.tensor(float(r), dtype=torch.float16)
            pairs += 1
            energy += e
            lost += x
            if lowest is None or 1 - x / e < lowest[0]:
                lowest = (1 - x / e, layer)
        else:
            owner, _, part = name.rpartition(".")
            if part == "weight":
                key = owner + ".diff"
            elif part == "bias" and owner + ".weight" in a.weights:
                key = owner + ".diff_b"
            else:
                key = name + ".diff"
            tensors[PREFIX + key] = d.contiguous()
            diffs += 1
        del d
        progress(i + 1, len(shared))
    tables = sum(1 for k, v in a.tables.items() if k in b.tables and not same_table(v, b.tables[k]))
    if not tensors:
        raise Stop("Nothing to extract: B has the same weights as A. Nothing was saved.")
    one_sided = sorted((set(a.weights) | set(a.tables) | a.unused) ^ (set(b.weights) | set(b.tables) | b.unused))
    share = lambda v: min(1.0, max(0.0, v))
    return tensors, {
        "layers": pairs,
        "diffs": diffs,
        "unchanged": unchanged,
        "unmatched": len(one_sided),
        "unmatchedSample": one_sided[:5],
        "kept": {"overall": share(1 - lost / energy), "min": share(lowest[0]), "minLayer": lowest[1]} if lowest else None,
        "quantized": a.quantized or b.quantized,
        "tables": tables,
    }


def save(tensors, metadata, out):
    """Writes <out>.partial, reads it back and compares every value, then renames it."""
    import gc
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    partial = out + ".partial"
    save_file(tensors, partial, metadata=metadata)
    # fsync needs a handle that was opened for writing (Windows refuses it on a read-only one); r+b changes nothing.
    with open(partial, "r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    same = False
    with safe_open(partial, "pt") as f:
        same = set(f.keys()) == set(tensors) and all(torch.equal(f.get_tensor(k), t) for k, t in tensors.items())
    if not same:
        raise Stop("The saved LoRA did not read back the same, so it was not kept. Check the disk and try again.")
    # Every handle and every mapped view of the file is closed before the rename (Windows will not rename a mapped file).
    gc.collect()
    replace_file(partial, out)
    return os.path.getsize(out)


def open_models(job, root):
    sys.argv = ["main.py", "--cpu"]
    sys.path[0] = root  # instead of this script's own folder
    import comfy.options

    comfy.options.enable_args_parsing()
    import torch

    threads = max(1, (os.cpu_count() or 1) * 2 // 3)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    loads = record_loads(torch)
    import comfy.model_management
    import comfy.quant_ops
    import comfy.sd

    if torch.cuda.is_available() or comfy.model_management.get_torch_device().type != "cpu":
        raise Stop("ComfyUI did not stay on the processor, so the run was stopped. Nothing was saved.")
    found = []
    for label in ("A", "B"):
        path = job[label.lower()]
        try:
            if job["kind"] == "checkpoint":
                patcher = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=False)[0]
            else:
                patcher = comfy.sd.load_diffusion_model(path)
            load = loads[id(patcher.model.diffusion_model)]
        except Exception as e:
            if is_out_of_memory(e):
                raise
            raise Stop("ComfyUI could not open model {}: {}".format(label, first_line(e)))
        found.append((patcher, Model(label, patcher.model.diffusion_model, load, comfy.quant_ops.QuantizedTensor)))
    kinds = [type(p.model).__name__ for p, _ in found]
    if kinds[0] != kinds[1]:
        raise Stop("A and B are different types of model ({} and {}). Nothing was saved.".format(*kinds))
    return found


def run(job, root):
    found = open_models(job, root)

    def room(most):
        free = shutil.disk_usage(os.path.dirname(job["out"])).free
        if most > free:
            raise Stop("The LoRA can be up to {:.1f} GiB and only {:.1f} GiB is free. Free some space or use a lower rank.".format(most / 2**30, free / 2**30))

    tensors, summary = extract(found[0][1], found[1][1], job["rank"], lambda done, total: say("PROGRESS", "{}/{}".format(done, total)), room)
    summary["bytes"] = save(tensors, job["metadata"], job["out"])
    say("RESULT", json.dumps(summary))


def main(path, root):
    # The app stops this process with Ctrl+C and removes its files itself; end at once, also inside a long calculation.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    try:
        run(job, root)
    except Stop as e:
        say("ERR", e)
        sys.exit(3)
    except (MemoryError, RuntimeError) as e:
        if not is_out_of_memory(e):
            raise
        say("ERR", "There was not enough memory. Close other programs or use a lower rank. Nothing was saved.")
        sys.exit(3)
    except OSError as e:
        if isinstance(e, BrokenPipeError):
            os._exit(4)  # the app is gone
        if is_out_of_memory(e):
            say("ERR", "There was not enough memory. Close other programs or use a lower rank. Nothing was saved.")
            sys.exit(3)
        say("ERR", "The LoRA could not be written or read: {}.".format(e.strerror or first_line(e)))
        sys.exit(3)
    try:
        sys.stdout.flush()
    except OSError as e:
        if not app_is_gone(e):
            raise
        os._exit(4)
    os._exit(0)  # the file is written; skip taking two large models apart


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
