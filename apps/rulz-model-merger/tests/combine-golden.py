"""Golden test of src/main/combine/combine_models.py on small files, against the contract in src/shared/combine.ts worked out
one entry at a time in plain Python. Run by hand with the ComfyUI Python (CPU only, loads no model file), on Windows:
    set PYTHONDONTWRITEBYTECODE=1 & C:/ai/ComfyUI/venv/Scripts/python.exe tests/combine-golden.py [--fixture]
or on a POSIX system with <ComfyUI>/venv/bin/python.
--fixture also writes tests/fixtures/combine/script-output.json and tests/fixtures/combine/non-finite-output.json, which
tests/combine-math.test.ts checks with the app's own TypeScript code, so both implementations are compared on every test run.
"""
import base64
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import threading

here = pathlib.Path(__file__).resolve().parent
script = here.parent / "src/main/combine/combine_models.py"
spec = importlib.util.spec_from_file_location("combine_models", script)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)  # hides the GPUs before torch is imported
real_say = C.say
C.say = lambda key, value: None

rng = random.Random(20261216)
CODE = {"F32": "I", "F16": "H", "BF16": "H"}


# ---- One value at a time, from the contract. A Python float is a float64: one operation on float32 values in it, rounded
# once, is the float32 operation.


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def value(code, dtype):
    if dtype == "F32":
        return struct.unpack("<f", struct.pack("<I", code))[0]
    if dtype == "BF16":
        return struct.unpack("<f", struct.pack("<I", code << 16))[0]
    return struct.unpack("<e", struct.pack("<H", code))[0]


def code_of(x, dtype):
    if dtype == "F32":
        return struct.unpack("<I", struct.pack("<f", x))[0]
    if dtype == "F16":
        return struct.unpack("<H", struct.pack("<e", x))[0]
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    low = bits >> 16
    # The two neighbours, and the nearer of them; the even code when both are as near.
    below, above = abs(value(low, "BF16")), abs(value(low + 1, "BF16"))
    down, up = abs(x) - below, above - abs(x)
    return low if down < up or (down == up and low % 2 == 0) else low + 1


def fmix32(h):
    h ^= h >> 16
    h = h * 0x85EBCA6B % 2**32
    h ^= h >> 13
    h = h * 0xC2B2AE35 % 2**32
    return h ^ h >> 16


def finite(x):
    return not (math.isnan(x) or math.isinf(x))


def reference(job, name, a, ms):
    """(kind, values, fine-tunes by position whose layer holds no numbers at all) of one layer. Such a fine-tune is no
    change for this layer. Only for layers the script combines: the base model's values are all numbers, and so are all
    or none of each fine-tune's."""
    assert all(finite(x) for x in a)
    empty = [i for i, values in enumerate(ms) if not any(finite(x) for x in values)]
    assert all(i in empty or all(finite(x) for x in values) for i, values in enumerate(ms))
    diffs = [[0.0] * len(a) if i in empty else [f32(m - x) for m, x in zip(values, a)] for i, values in enumerate(ms)]
    kind, out = combined(job, name, a, ms, diffs)
    return kind, out, empty


def combined(job, name, a, ms, diffs):
    """(kind, values) of one layer from the changes of the fine-tunes."""
    who = [i for i, d in enumerate(diffs) if any(x != 0 for x in d)]
    w = [f32(t["weight"]) for t in job["tunes"]]
    n = len(a)
    if not who:
        return "u", a
    if len(who) == 1:
        i = who[0]
        return "s", ms[i] if w[i] == 1 else [f32(x + f32(w[i] * d)) for x, d in zip(a, diffs[i])]
    out = []
    if job["method"] == "ties":
        k = max(1, math.floor(job["keep"] * n + 0.5))
        limit = {i: sorted((abs(x) for x in diffs[i]), reverse=True)[k - 1] for i in who}
        for j in range(n):
            d = [f32(w[i] * diffs[i][j]) if abs(diffs[i][j]) >= limit[i] and diffs[i][j] != 0 else 0.0 for i in who]
            total = 0.0
            for x in d:
                total = f32(total + x)
            agree = [x for x in d if (x > 0 if total > 0 else x < 0)] if total != 0 else []
            if not agree:
                out.append(a[j])
                continue
            part = 0.0
            for x in agree:
                part = f32(part + x)
            out.append(f32(a[j] + f32(part / len(agree))))
        return "c", out
    scale = f32(1 / (1 - job["drop"]))
    limit = math.floor(job["drop"] * 2**32)
    keys = {i: struct.unpack("<II", hashlib.sha256("{}|{}|{}".format(job["seed"], name, i + 1).encode()).digest()[:8]) for i in who}
    for j in range(n):
        total = 0.0
        for i in who:
            k0, k1 = keys[i]
            if fmix32((fmix32(j ^ k0) + k1) % 2**32) >= limit:
                total = f32(total + f32(f32(w[i] * diffs[i][j]) * scale))
        out.append(f32(a[j] + total))
    return "c", out


# ---- Small model files


def pack(codes, dtype):
    return struct.pack("<{}{}".format(len(codes), CODE[dtype]), *codes)


def unpack(data, dtype):
    return list(struct.unpack("<{}{}".format(len(data) // C.WIDTH[dtype], CODE[dtype]), data))


def write(path, tensors, metadata=None):
    """tensors: {key: (dtype, shape, bytes)}. Returns the SHA-256 of the header."""
    head, at = {"__metadata__": metadata} if metadata else {}, 0
    for key, (dtype, shape, data) in tensors.items():
        head[key] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
    text = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(d for _, _, d in tensors.values()))
    return hashlib.sha256(text).hexdigest()


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    size = struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8 : 8 + size])
    return head, {k: data[8 + size + t["data_offsets"][0] : 8 + size + t["data_offsets"][1]] for k, t in head.items() if k != "__metadata__"}


def base_codes(n, dtype):
    """Ordinary weights, with zeros of both signs, subnormals and equal values in between."""
    out = []
    for _ in range(n):
        x = rng.choice([rng.gauss(0, 0.03), rng.gauss(0, 0.03), rng.gauss(0, 2), 0.0, -0.0, 0.25, -0.25, rng.gauss(0, 1) * 2.0**-20, rng.gauss(0, 1) * 2.0**-133])
        out.append(code_of(f32(x), dtype))
    return out


def tuned(codes, dtype, to, share, steps):
    """The values of `codes` as `to`, a share of them moved by one of a few equal steps (so there are ties) or at random."""
    out = []
    for c in codes:
        x = value(c, dtype)
        if rng.random() < share:
            x += rng.choice(steps) if rng.random() < 0.6 else rng.gauss(0, 0.01)
        out.append(code_of(f32(x), to))
    return out


STEPS = [2.0**-6, -(2.0**-6), 2.0**-7, -(2.0**-7), 3 * 2.0**-8, -3 * 2.0**-8]
SHAPES = [[1], [3], [5, 3], [7, 11], [13], [2, 3, 5, 3], [31, 9], []]


def make_files(folder, dtypes, tunes):
    """A base model and fine-tunes: every shape in every type, and layers for each rule. `dtypes[0]` is the base's."""
    files = [{} for _ in range(tunes + 1)]
    plan = []

    def add(name, shape, dtype, codes, theirs):
        files[0][name] = (dtype, shape, pack(codes, dtype))
        for f, (to, c) in zip(files[1:], theirs):
            f[name.replace("_norm.scale", "_norm.weight")] = (to, shape, pack(c, to))
        plan.append({"key": name, "name": name.replace("_norm.scale", "_norm.weight"), "dtype": dtype, "shape": shape, "from": [name.replace("_norm.scale", "_norm.weight")] * tunes})

    for dtype in dtypes:
        for s, shape in enumerate(SHAPES):
            n = math.prod(shape)
            codes = base_codes(n, dtype)
            to = [dtypes[(i + s) % len(dtypes)] if s % 3 == 2 else dtype for i in range(tunes)]
            add("blocks.{}.{}.weight".format(s, dtype.lower()), shape, dtype, codes, [(t, tuned(codes, dtype, t, rng.choice([0.1, 0.6, 1]), STEPS)) for t in to])
        codes = base_codes(40, dtype)
        same = (dtype, codes)
        add("one.{}.weight".format(dtype.lower()), [40], dtype, codes, [(dtype, tuned(codes, dtype, dtype, 0.5, STEPS)) if i == 1 else same for i in range(tunes)])
        add("first.{}.weight".format(dtype.lower()), [40], dtype, codes, [(dtype, tuned(codes, dtype, dtype, 0.5, STEPS)) if i == 0 else same for i in range(tunes)])
        add("late.{}.weight".format(dtype.lower()), [8, 5], dtype, codes, [same if i == 0 else (dtype, tuned(codes, dtype, dtype, 0.7, STEPS)) for i in range(tunes)])
        add("same.{}_norm.scale".format(dtype.lower()), [40], dtype, codes, [same] * tunes)
        # Equal and opposite steps: the sum is 0 in many entries. And only the sign of a zero differs: no change.
        zeros = [code_of(rng.choice([0.0, -0.0, 0.5]), dtype) for _ in range(40)]
        add("against.{}.weight".format(dtype.lower()), [40], dtype, zeros, [(dtype, tuned(zeros, dtype, dtype, 1 if i < 2 else 0, [0.125, -0.125])) for i in range(tunes)])
        add("signs.{}.weight".format(dtype.lower()), [40], dtype, zeros, [(dtype, [code_of(0.0 if value(c, dtype) == 0 else 0.5, dtype) for c in zeros])] * tunes)
        # A change so small that weight times change rounds to 0 in float32.
        if dtype == "F32":
            add("tiny.f32.weight", [16], dtype, [0] * 16, [(dtype, [rng.choice([0, 1, 2, 2**31 + 1]) for _ in range(16)]) for _ in range(tunes)])
        else:
            # Taken from fp32 at weight 1: values exactly between two of the base's, and just beside.
            halves = []
            for _ in range(60):
                c = code_of(rng.choice([rng.gauss(0, 1), rng.gauss(0, 1) * 2.0**-22]), dtype)
                x = (value(c, dtype) + value(c + 1, dtype)) / 2
                halves.append((code_of(f32(x), "F32") + rng.choice([0, 0, 0, 1, -1])) % 2**32)
            add("half.{}.weight".format(dtype.lower()), [60], dtype, [0] * 60, [("F32", halves) if i == 0 else (dtype, [0] * 60) for i in range(tunes)])
    files[0]["count"] = ("I64", [3], struct.pack("<3q", 1, 2, 3))
    plan.append({"key": "count", "name": "count", "dtype": "I64", "shape": [3], "from": None})
    files[0]["first_stage_model.x.weight"] = ("F32", [50], pack(base_codes(50, "F32"), "F32"))
    plan.append({"key": "first_stage_model.x.weight", "name": "first_stage_model.x.weight", "dtype": "F32", "shape": [50], "from": None})
    paths = [os.path.join(folder, "{}.safetensors".format("m{}".format(i) if i else "a")) for i in range(tunes + 1)]
    shas = [write(p, f, {"format": "pt"} if i == 0 else None) for i, (p, f) in enumerate(zip(paths, files))]
    return paths, shas, plan


def job_of(paths, shas, plan, out, weights, **over):
    job = {
        "a": {"path": paths[0], "headerSha256": shas[0]},
        "tunes": [{"path": p, "headerSha256": s, "weight": w} for p, s, w in zip(paths[1:], shas[1:], weights)],
        "method": "ties", "keep": 0.2, "drop": 0.5, "seed": 0,
        "out": out, "metadata": {"format": "pt", "rulz_model_merger": "{}"}, "tensors": plan,
        "slice": 7, "threads": 3,
    }
    job.update(over)
    return job


def compare(job, result):
    """Every tensor of the saved file against the reference."""
    head, saved = read(job["out"])
    sources = [read(job["a"]["path"])] + [read(t["path"]) for t in job["tunes"]]
    assert head.pop("__metadata__") == job["metadata"]
    assert list(head) == [t["key"] for t in job["tensors"]] == list(k for k in sources[0][0] if k != "__metadata__")
    assert os.path.getsize(job["out"]) == result["bytes"]
    with open(job["out"], "rb") as f:
        assert struct.unpack("<Q", f.read(8))[0] % 8 == 0
    entries, kinds, empty = 0, "", {}
    for t in job["tensors"]:
        key = t["key"]
        assert (head[key]["dtype"], head[key]["shape"]) == (t["dtype"], t["shape"])
        if not t["from"]:
            assert saved[key] == sources[0][1][key]
            kinds += "-"
            continue
        values = [[value(c, s[0][k]["dtype"]) for c in unpack(s[1][k], s[0][k]["dtype"])] for s, k in zip(sources, [key] + t["from"])]
        kind, want, none = reference(job, t["name"], values[0], values[1:])
        for i in none:
            empty.setdefault(i, []).append(t["from"][i])
        kinds += kind
        codes = unpack(sources[0][1][key], t["dtype"]) if kind == "u" else [code_of(x, t["dtype"]) for x in want]
        got = unpack(saved[key], t["dtype"])
        for j, (x, y) in enumerate(zip(got, codes)):
            assert x == y, "{} entry {}: {:#x} instead of {:#x} ({} {})".format(key, j, x, y, job["method"], kind)
        entries += len(got)
    assert kinds == result["kinds"], (kinds, result["kinds"])
    assert (result["combined"], result["single"], result["unchanged"], result["copied"]) == tuple(kinds.count(c) for c in "csu-")
    assert result["nonFinite"] == [{"tune": i + 1, "layers": keys} for i, keys in sorted(empty.items())], result["nonFinite"]
    return entries, kinds


def run(job):
    for f in (job["out"], job["out"] + ".partial"):
        if os.path.exists(f):
            os.remove(f)
    return C.combine(job)


def stops(job, text):
    try:
        run(job)
    except C.Stop as e:
        assert text in str(e), e
        assert not os.path.exists(job["out"])
        return
    raise AssertionError("not stopped: " + text)


def test_maths(folder):
    entries = runs = 0
    seen = set()
    for dtypes, tunes in ((["BF16", "F16", "F32"], 3), (["F16", "BF16"], 2), (["F32", "BF16"], 5)):
        paths, shas, plan = make_files(folder, dtypes, tunes)
        weights = [1, 0.7, 1.3, 2, 0.05][:tunes]
        out = os.path.join(folder, "out.safetensors")
        for over in (
            {"keep": 0.2}, {"keep": 0.01}, {"keep": 1}, {"keep": 0.55, "slice": 1000}, {"keep": 0.2, "slice": 1, "threads": 1},
            {"method": "dare"}, {"method": "dare", "drop": 0}, {"method": "dare", "drop": 0.95, "seed": 2**32 - 1}, {"method": "dare", "drop": 0.3, "seed": 7, "slice": 1000},
        ):
            job = job_of(paths, shas, plan, out, weights, **over)
            n, kinds = compare(job, run(job))
            entries += n
            runs += 1
            seen |= set(kinds)
    assert seen == set("csu-")
    print("maths: {} entries in {} runs the same, bit for bit".format(entries, runs))


def test_threshold():
    """The k-th largest by counting bits, against sorting, at sizes with many equal values."""
    import numpy as np

    for n in (1, 2, 100, 70001):
        x = np.array([rng.choice([0.0, 1e-42, 2.0**-9, rng.random(), rng.random() * 1e-30]) for _ in range(n)], np.float32)
        bits = x.view(np.uint32)
        for k in {1, max(1, n // 5), n}:
            upper, left = C.kth_from_top(C.count_values(bits >> np.uint32(16), 1 << 15), k)
            lower, _ = C.kth_from_top(C.count_values(bits[bits >> 16 == upper] & np.uint32(0xFFFF), 1 << 16), left)
            assert np.sort(bits)[::-1][k - 1] == (upper << 16 | lower), (n, k)
    print("threshold: ok")


def test_stops(folder):
    out = os.path.join(folder, "stop.safetensors")

    def files(a, *tunes, dtype="F16", theirs=None):
        paths, shas = [], []
        for i, v in enumerate((a,) + tunes):
            to = theirs if i and theirs else dtype
            paths.append(os.path.join(folder, "s{}.safetensors".format(i)))
            data = b"".join(struct.pack("<e", x) if to == "F16" else struct.pack("<f", x)[2:] if to == "BF16" else struct.pack("<f", x) for x in v)
            shas.append(write(paths[-1], {"layer.weight": (to, [len(v)], data)}))
        plan = [{"key": "layer.weight", "name": "layer.weight", "dtype": dtype, "shape": [len(a)], "from": ["layer.weight"] * len(tunes)}]
        return job_of(paths, shas, plan, out, [1] * len(tunes))

    nan, inf = math.nan, math.inf
    stops(files([1, 2, 3], [1, 2, nan], [1, 2, 4]), "layer.weight of fine-tune 1 holds values that are not numbers")
    stops(files([1, inf, 3], [1, 2, 3], [1, 2, 4]), "layer.weight of the base model holds values")
    stops(files([1, nan, 3], [1, nan, 3], [1, nan, 3]), "of the base model holds values")
    stops(files([1, 2, 3], [1, 2, 3], [1, 2, 3]), "None of the fine-tunes differs")
    for dtype, big in (("F16", 60000), ("BF16", 2.6e38), ("F32", 3e38)):
        job = files([big, 1], [big / 2, 1], [big / 2, 1], dtype=dtype)
        stops({**files([big / 2, 1], [big, 1], [big, 1], dtype=dtype), "method": "dare", "drop": 0}, "too large for " + C.SPOKEN[dtype])
        run(job)  # within range
    # Finite as fp32, but nearer to infinity than to the largest bf16 and fp16 value.
    stops(files([1], [3.4e38], [1], dtype="BF16", theirs="F32"), "too large for bf16")
    stops(files([1], [65520], [1], dtype="F16", theirs="F32"), "too large for fp16")
    run(files([1], [65519], [1], dtype="F16", theirs="F32"))
    job = files([3e38], [-3e38], [1.0], dtype="F32")
    stops(job, "too far from the base model")
    good = files([1, 2, 3], [1, 2, 5], [1, 2, 4])
    stops({**good, "a": {**good["a"], "headerSha256": "0" * 64}}, "of the base model was changed")
    stops({**good, "tensors": []}, "of the base model was changed")
    stops({**good, "tensors": [{**good["tensors"][0], "shape": [4]}]}, "of the base model was changed")
    stops({**good, "tensors": [{**good["tensors"][0], "from": ["layer.weight", "other"]}]}, "of fine-tune 2 was changed")
    stops({**good, "tunes": [good["tunes"][0], {**good["tunes"][1], "path": "/nowhere.safetensors"}]}, "Fine-tune 2 could not be opened: No such file")
    with open(good["tunes"][0]["path"], "r+b") as f:
        f.truncate(os.path.getsize(good["tunes"][0]["path"]) - 1)
    stops(good, "of fine-tune 1 is cut short")

    real = C.Combine.check

    def damaged(self, partial):
        with open(partial, "r+b") as f:
            f.seek(-1, 2)
            last = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([last[0] ^ 1]))
        real(self, partial)

    C.Combine.check = damaged
    stops(files([1, 2, 3], [1, 2, 5], [1, 2, 4]), "did not read back the same")
    C.Combine.check = real
    print("stops: ok")


def test_two_bad_layers(folder):
    """Several layers are worked on at a time, but the run always stops on the first bad one in the file, also when a later
    one is found bad much sooner, and leaves no thread behind."""
    out = os.path.join(folder, "two.safetensors")
    nan = 0x7FC0
    good = [0x3C00 + 3 * i for i in range(40)]
    moved = [c + 1 for c in good]

    def job(layers):
        """layers: [(name, base codes, codes of both fine-tunes)], all bf16."""
        paths = [os.path.join(folder, "t{}.safetensors".format(i)) for i in range(3)]
        shas = [write(p, {name: ("BF16", [len(a)], pack(m if i else a, "BF16")) for name, a, m in layers}) for i, p in enumerate(paths)]
        plan = [{"key": name, "name": name, "dtype": "BF16", "shape": [len(a)], "from": [name] * 2} for name, a, _ in layers]
        return job_of(paths, shas, plan, out, [1, 1], method="dare", drop=0, slice=50, threads=4)

    fine = [("fine.{}".format(i), good, moved) for i in range(6)]
    # Many slices with the bad value in the last one, so the small bad layers after it are done long before.
    long = ("long", good * 100, moved * 100)
    long[2][-1] = nan
    # Both changes together are more than bf16 holds: found only while the layer is written.
    high = ("high", [0x7F00] * 40, [0x7F70] * 40)
    small = ("small", good, moved[:-1] + [nan])
    before = threading.active_count()
    for _ in range(10):
        stops(job(fine[:2] + [long, small] + fine[2:]), "The layer long of fine-tune 1 holds")
        stops(job(fine[:2] + [small, long] + fine[2:]), "The layer small of fine-tune 1 holds")
        stops(job(fine[:1] + [high, small] + fine[1:]), "The layer high gets values too large for bf16")
        assert threading.active_count() == before
    print("two bad layers: ok")


def test_program(folder):
    """As the app starts it: its own process, a job file, lines on stdout."""
    paths, shas, plan = make_files(folder, ["BF16"], 2)
    out = os.path.join(folder, "program.safetensors")
    job = job_of(paths, shas, plan, out, [1, 1])
    del job["slice"], job["threads"]
    job_path = os.path.join(folder, "job.json")

    def start():
        with open(job_path, "w") as f:
            json.dump(job, f)
        r = subprocess.run([sys.executable, "-B", str(script), job_path, "/unused"], capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "error::RuntimeWarning"})
        return r, dict(line[5:].split("=", 1) for line in r.stdout.splitlines() if line.startswith("RULZ_"))

    posix = os.name != "nt"
    if posix:
        os.umask(0o027)
    r, said = start()
    assert r.returncode == 0, r.stderr
    result = json.loads(said["RESULT"])
    compare(job, result)
    assert said["PROGRESS"] == "{0}/{0}".format(result["bytes"])
    if posix:  # Windows gives a new file the permissions of its folder
        assert os.stat(out).st_mode & 0o777 == 0o640
    assert not os.path.exists(out + ".partial")
    job["tunes"][0]["path"] = "/nowhere"
    r, said = start()
    assert r.returncode == 3 and "could not be opened" in said["ERR"] and "RESULT" not in said
    print("program: ok")


def fixture(folder):
    paths, shas, plan = make_files(folder, ["BF16", "F16", "F32"], 3)
    out = os.path.join(folder, "fixture.safetensors")
    text = lambda p: base64.b64encode(pathlib.Path(p).read_bytes()).decode()
    data = {"made": "by tests/combine-golden.py --fixture", "weights": [1, 0.7, 1.3], "tensors": plan, "a": text(paths[0]), "tunes": [text(p) for p in paths[1:]], "runs": []}
    for over in ({"method": "ties", "keep": 0.2}, {"method": "ties", "keep": 0.7}, {"method": "dare", "drop": 0.5, "seed": 12345}, {"method": "dare", "drop": 0, "seed": 0}):
        job = job_of(paths, shas, plan, out, data["weights"], **over)
        result = run(job)
        compare(job, result)
        data["runs"].append({**{k: job[k] for k in ("method", "keep", "drop", "seed", "metadata")}, "result": result, "saved": text(out)})
    target = here / "fixtures/combine/script-output.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(data, indent=1) + "\n", newline="\n")
    print("fixture: {} bytes".format(target.stat().st_size))


# Codes that are not numbers: NaN, infinity of both signs, a NaN with another payload, a negative NaN.
NOT_NUMBERS = {
    "F32": [0x7FC00000, 0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00000],
    "F16": [0x7E00, 0x7C00, 0xFC00, 0x7C01, 0xFE00],
    "BF16": [0x7FC0, 0x7F80, 0xFF80, 0x7F81, 0xFFC0],
}


def test_non_finite(folder, record=None):
    """A layer of a fine-tune that holds no numbers at all is no change for that fine-tune; one where only some values are
    not numbers stops the run, and so does a layer of the base model that holds no numbers. In fp32, fp16 and bf16.
    With `record` (a list), the files and the saved models of the runs are added to it for the app's own check."""
    out = os.path.join(folder, "nonfinite.safetensors")
    text = lambda p: base64.b64encode(pathlib.Path(p).read_bytes()).decode()
    nothing = lambda n, dtype: [rng.choice(NOT_NUMBERS[dtype]) for _ in range(n)]
    for dtype in ("F32", "F16", "BF16"):
        other = "BF16" if dtype == "F32" else "F32"
        files = [{} for _ in range(4)]
        plan = []

        def add(name, shape, codes, theirs):
            files[0][name] = (dtype, shape, pack(codes, dtype))
            for f, (to, c) in zip(files[1:], theirs):
                f[name] = (to, shape, pack(c, to))
            plan.append({"key": name, "name": name, "dtype": dtype, "shape": shape, "from": [name] * 3})

        for s, shape in enumerate([[40], [7, 11], [3]]):
            n = math.prod(shape)
            codes = base_codes(n, dtype)
            change = lambda: (dtype, tuned(codes, dtype, dtype, 0.6, STEPS))
            same = (dtype, codes)
            # fine-tune 1 holds no numbers: the other two are combined
            add("first.{}.weight".format(s), shape, codes, [(dtype, nothing(n, dtype)), change(), change()])
            # fine-tunes 1 and 2 hold none, 3 changes it: taken whole from 3
            add("two.{}.weight".format(s), shape, codes, [(dtype, nothing(n, dtype)), (dtype, nothing(n, dtype)), change()])
            # none holds a number: the base model's layer
            add("all.{}.weight".format(s), shape, codes, [(dtype, nothing(n, dtype)) for _ in range(3)])
            # one holds none and the rest are the base model's own: unchanged
            add("rest.{}.weight".format(s), shape, codes, [same, (dtype, nothing(n, dtype)), same])
            # stored in another type than the base model
            add("other.{}.weight".format(s), shape, codes, [change(), (other, nothing(n, other)), change()])
            add("fine.{}.weight".format(s), shape, codes, [change(), change(), change()])
        paths = [os.path.join(folder, "nf{}.safetensors".format(i)) for i in range(4)]
        shas = [write(p, f) for p, f in zip(paths, files)]
        kept = {"dtype": dtype, "weights": [1, 0.7, 1.3], "tensors": plan, "a": text(paths[0]), "tunes": [text(p) for p in paths[1:]], "runs": []}
        for over in ({"keep": 0.3}, {"keep": 1, "slice": 5, "threads": 2}, {"method": "dare", "drop": 0.4, "seed": 9}):
            job = job_of(paths, shas, plan, out, [1, 0.7, 1.3], **over)
            result = run(job)
            compare(job, result)
            kept["runs"].append({**{k: job[k] for k in ("method", "keep", "drop", "seed", "metadata")}, "result": result, "saved": text(out)})
            names = lambda *kinds: [k.format(s) for s in range(3) for k in kinds]
            assert result["nonFinite"] == [
                {"tune": 1, "layers": names("first.{}.weight", "two.{}.weight", "all.{}.weight")},
                {"tune": 2, "layers": names("two.{}.weight", "all.{}.weight", "rest.{}.weight", "other.{}.weight")},
                {"tune": 3, "layers": names("all.{}.weight")},
            ], result["nonFinite"]
            assert set(result["kinds"]) == set("csu"), result["kinds"]
        if record is not None:
            record.append(kept)

        # Some values are not numbers: the run stops, in the base model and in a fine-tune.
        def one(a, *tunes, theirs=None):
            ps, ss = [], []
            for i, codes in enumerate((a,) + tunes):
                to = theirs if i and theirs else dtype
                ps.append(os.path.join(folder, "one{}.safetensors".format(i)))
                ss.append(write(ps[-1], {"layer.weight": (to, [len(codes)], pack(codes, to))}))
            plan = [{"key": "layer.weight", "name": "layer.weight", "dtype": dtype, "shape": [len(a)], "from": ["layer.weight"] * len(tunes)}]
            return job_of(ps, ss, plan, out, [1] * len(tunes))

        a = base_codes(30, dtype)
        moved = tuned(a, dtype, dtype, 0.5, STEPS)
        for bad in NOT_NUMBERS[dtype]:
            stops(one(a, a[:29] + [bad], moved), "The layer layer.weight of fine-tune 1 holds values that are not numbers (NaN or infinity). Nothing was saved.")
            stops(one(a, moved, [bad] + moved[1:]), "of fine-tune 2 holds values that are not numbers")
            stops(one(a[:3] + [bad] + a[4:], moved, moved), "The layer layer.weight of the base model holds values that are not numbers")
        # Only some values of a fine-tune stored in another type.
        as_other = lambda codes: [code_of(value(c, dtype), other) for c in codes]
        stops(one(a, as_other(a[:29]) + [NOT_NUMBERS[other][0]], as_other(moved), theirs=other), "of fine-tune 1 holds values that are not numbers")
        # The base model's layer holds no numbers: the run stops and says so, also when the fine-tunes hold none either.
        whole = "The layer layer.weight of the base model (one0.safetensors) holds no numbers at all: every value is NaN or infinity"
        stops(one(nothing(30, dtype), moved, moved), whole)
        stops(one(nothing(30, dtype), nothing(30, dtype), nothing(30, dtype)), whole)
        # A fine-tune that holds no numbers and one that holds some numbers: the second one stops the run.
        stops(one(a, nothing(30, dtype), a[:29] + [NOT_NUMBERS[dtype][1]]), "of fine-tune 2 holds values that are not numbers")
        # Only fine-tunes that hold no numbers, or the base model's own values: nothing to combine.
        stops(one(a, nothing(30, dtype), a), "None of the fine-tunes differs")
        # Taken whole from the one fine-tune that holds numbers.
        job = one(a, nothing(30, dtype), moved)
        result = run(job)
        compare(job, result)
        assert (result["kinds"], result["nonFinite"]) == ("s", [{"tune": 1, "layers": ["layer.weight"]}])
    print("not numbers: ok")


def test_say():
    """The result line keeps the spaces of layer names (json.dumps already makes it one line)."""
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        real_say("RESULT", json.dumps({"nonFinite": [{"tune": 1, "layers": ["a  b\tc"]}]}))
        real_say("ERROR", "two\nlines  here")
    result, error = out.getvalue().splitlines()
    assert json.loads(result[len("RULZ_RESULT="):])["nonFinite"][0]["layers"] == ["a  b\tc"], result
    assert error == "RULZ_ERROR=two lines here", error
    print("result line: ok")


with tempfile.TemporaryDirectory() as folder:
    test_say()
    test_threshold()
    test_maths(folder)
    test_stops(folder)
    test_two_bad_layers(folder)
    test_program(folder)
    if "--fixture" in sys.argv:
        fixture(folder)
    # Last, so the random values of the runs above (and of the fixture) stay as they were.
    kept = [] if "--fixture" in sys.argv else None
    test_non_finite(folder, kept)
    if kept is not None:
        target = here / "fixtures/combine/non-finite-output.json"
        target.write_text(json.dumps({"made": "by tests/combine-golden.py --fixture", "files": kept}, indent=1) + "\n", newline="\n")
        print("non-finite fixture: {} bytes".format(target.stat().st_size))
print("all ok")
