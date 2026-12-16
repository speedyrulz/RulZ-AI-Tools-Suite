"""Combine fine-tunes: a TIES or DARE merge of two to five fine-tunes of one base model, saved as a full model. CPU only.

Started by RulZ Model Merger in WSL with the ComfyUI Python: combine_models.py <job.json>. Imports nothing of ComfyUI.
The contract (the maths, one IEEE float32 operation at a time) is in src/shared/combine.ts; the app recomputes layers of the
result with its own code and expects the same bits. Prints RULZ_PROGRESS=<bytes written>/<total>, then RULZ_RESULT=<json>,
or RULZ_ERR=<sentence>. The finished file is written to job["out"] (through job["out"] + ".partial"); nothing else is
written anywhere.

A layer is never held whole: it is read, combined and written in slices by a few threads, each with its own buffers.
"""
import os
import sys

# Before anything can import torch: no GPU is ever visible to this process.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import hashlib
import json
import math
import shutil
import signal
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Values per slice and threads at most. The app's memory estimate (check.ts) is measured with these.
SLICE = 1 << 20
THREADS = 8
WIDTH = {"BF16": 2, "F16": 2, "F32": 4}
SPOKEN = {"BF16": "bf16", "F16": "fp16", "F32": "fp32"}
EXPONENT = np.uint32(0x7F800000)
NO_SIGN = np.uint32(0x7FFFFFFF)


class Stop(Exception):
    """Ends the run with a sentence for the user."""


def say(key, value):
    print("RULZ_{}={}".format(key, " ".join(str(value).split())), flush=True)


def first_upper(text):
    return text[:1].upper() + text[1:]


class Source:
    """One model file, read by position: no mapped memory, so nothing can change it and a bad read is an error."""

    def __init__(self, label, path, header_sha256):
        self.label = label
        try:
            self.fd = os.open(path, os.O_RDONLY)
        except OSError as e:
            raise Stop("{} could not be opened: {}. Nothing was saved.".format(first_upper(label), e.strerror))
        self.stamp = self.stat()
        head = bytearray(8)
        self.read(0, head)
        size = struct.unpack("<Q", head)[0]
        if size > 1 << 30:
            raise Stop("{} is not a safetensors file. Nothing was saved.".format(first_upper(label)))
        text = bytearray(size)
        self.read(8, text)
        if hashlib.sha256(text).hexdigest() != header_sha256:
            self.changed()
        self.tensors = json.loads(text.decode("utf-8"))
        self.tensors.pop("__metadata__", None)
        self.data = 8 + size

    def stat(self):
        st = os.fstat(self.fd)
        return st.st_size, st.st_mtime_ns

    def changed(self):
        raise Stop("The file of {} was changed while it was in use. Nothing was saved. Try again.".format(self.label))

    def read(self, at, into):
        view = memoryview(into).cast("B")
        got = 0
        while got < len(view):
            n = os.preadv(self.fd, [view[got:]], at + got)
            if n == 0:
                raise Stop("The file of {} is cut short. Nothing was saved.".format(self.label))
            got += n


class Layer:
    """Where the values of one tensor are in one file."""

    def __init__(self, source, key, shape, dtype=None):
        t = source.tensors.get(key)
        if t is None or list(t["shape"]) != list(shape) or (dtype is not None and t["dtype"] != dtype):
            source.changed()
        self.source, self.key, self.dtype = source, key, t["dtype"]
        self.at = source.data + t["data_offsets"][0]
        self.bytes = t["data_offsets"][1] - t["data_offsets"][0]

    def load(self, first, out, raw):
        """The values from `first` on as float32, in `out`. Every BF16, F16 and F32 value fits float32 exactly."""
        at = self.at + WIDTH[self.dtype] * first
        if self.dtype == "F32":
            self.source.read(at, out)
            return
        raw = raw[: len(out)]
        self.source.read(at, raw)
        if self.dtype == "F16":
            out[:] = raw.view(np.float16)
        else:
            # dtype: numpy 1.x would shift within 16 bits and give 0.
            np.left_shift(raw, np.uint32(16), out=out.view(np.uint32), dtype=np.uint32)


def fmix32(h, t):
    """MurmurHash3's finalizer on uint32 values (they wrap around), in place; t is a buffer."""
    for shift, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35), (16, None)):
        np.right_shift(h, np.uint32(shift), out=t)
        np.bitwise_xor(h, t, out=h)
        if factor is not None:
            np.multiply(h, np.uint32(factor), out=h)


def hash_keys(seed, name, number):
    digest = hashlib.sha256("{}|{}|{}".format(seed, name, number).encode("utf-8")).digest()
    return struct.unpack("<II", digest[:8])


class Room(threading.local):
    """The buffers of one thread, for one slice."""

    def __init__(self, size, tunes):
        f32 = lambda: np.empty(size, np.float32)
        u32 = lambda: np.empty(size, np.uint32)
        self.raw = np.empty(size, np.uint16)
        self.a, self.m, self.out, self.total, self.part = f32(), f32(), f32(), f32(), f32()
        self.bits, self.spare = u32(), u32()
        self.d = [f32() for _ in range(tunes)]


class Combine:
    def __init__(self, job, sources, out_fd):
        self.a, self.tunes = sources[0], sources[1:]
        self.out_fd = out_fd
        self.ties = job["method"] == "ties"
        self.keep, self.seed = job["keep"], job["seed"]
        self.weights = [np.float32(t["weight"]) for t in job["tunes"]]
        self.drop_below = math.floor(job["drop"] * 2**32)
        self.scale = np.float32(1 / (1 - job["drop"]))
        self.slice = job.get("slice", SLICE)
        self.room = Room(self.slice, len(self.tunes))
        self.pool = ThreadPoolExecutor(job.get("threads") or max(1, min(THREADS, len(os.sched_getaffinity(0)) * 2 // 3)))
        self.written = []  # (position, bytes, SHA-256) of every piece of the saved file

    def each(self, fn, count, *args):
        """fn(first, n, *args) for every slice of `count` values, in order of the slices."""

        def call(first):
            with np.errstate(all="ignore"):
                return fn(first, min(self.slice, count - first), *args)

        return self.pool.map(call, range(0, count, self.slice))

    # Writing

    def put(self, at, values):
        view = memoryview(values).cast("B")
        done = 0
        while done < len(view):
            done += os.pwrite(self.out_fd, view[done:], at + done)
        return at, len(view), hashlib.sha256(view).digest()

    def store(self, first, n, layer, at):
        """Rounds the thread's `out` to the base model's precision and writes it."""
        r = self.room
        out, bits, spare = r.out[:n], r.bits[:n], r.spare[:n]
        np.bitwise_and(out.view(np.uint32), NO_SIGN, out=bits)
        good = bits.max() < EXPONENT
        if layer.dtype == "F32":
            saved = out
        else:
            saved = r.raw[:n]
            if layer.dtype == "F16":
                saved.view(np.float16)[:] = out
                limit = 0x7C00
            else:  # to the nearest, ties to even
                np.right_shift(out.view(np.uint32), np.uint32(16), out=spare)
                np.bitwise_and(spare, np.uint32(1), out=spare)
                np.add(spare, np.uint32(0x7FFF), out=spare)
                np.add(spare, out.view(np.uint32), out=spare)
                np.right_shift(spare, np.uint32(16), out=spare)
                saved[:] = spare
                limit = 0x7F80
            good = good and (saved & np.uint16(0x7FFF)).max() < limit
        if not good:
            raise Stop("The layer {} gets values too large for {}. Nothing was saved. Use lower weights.".format(layer.key, SPOKEN[layer.dtype]))
        return self.put(at + WIDTH[layer.dtype] * first, saved)

    def copy(self, layer, at):
        def piece(first, n):
            buffer = bytearray(n)
            layer.source.read(layer.at + first, buffer)
            return self.put(at + first, buffer)

        return self.each(piece, layer.bytes)

    # The maths

    def diff(self, first, n, layers, which):
        """The thread's `a`, and m - a of the fine-tunes `which` in its `d` (by position in `which`)."""
        r = self.room
        a = r.a[:n]
        layers[0].load(first, a, r.raw)
        for slot, i in enumerate(which):
            m = r.m[:n]
            layers[i + 1].load(first, m, r.raw)
            np.subtract(m, a, out=r.d[slot][:n])
        return a, [r.d[slot][:n] for slot in range(len(which))]

    def scan(self, first, n, layers):
        """Per fine-tune: does it change these values, and (for TIES) how many |diff| have each upper half."""
        r = self.room
        a, diffs = self.diff(first, n, layers, range(len(self.tunes)))
        found = []
        for i, d in enumerate(diffs):
            bits, spare = r.bits[:n], r.spare[:n]
            np.bitwise_and(d.view(np.uint32), NO_SIGN, out=bits)
            largest = bits.max()
            if largest >= EXPONENT:
                self.not_numbers(first, n, layers, i)
            counts = None
            if self.ties:
                np.right_shift(bits, np.uint32(16), out=spare)
                counts = count_values(spare, 1 << 15)
            found.append((largest > 0, counts))
        return found

    def not_numbers(self, first, n, layers, i):
        r = self.room
        for layer in (layers[0], layers[i + 1]):
            layer.load(first, r.out[:n], r.raw)
            if not np.isfinite(r.out[:n]).all():
                raise Stop("The layer {} of {} holds values that are not numbers (NaN or infinity). Nothing was saved.".format(layer.key, layer.source.label))
        raise Stop("The layer {} of {} is too far from the base model to be combined. Nothing was saved.".format(layers[i + 1].key, layers[i + 1].source.label))

    def lower_half(self, first, n, layers, which, uppers):
        """Per fine-tune: how many |diff| whose upper half is `upper` have each lower half."""
        r = self.room
        found = []
        for d, upper in zip(self.diff(first, n, layers, which)[1], uppers):
            bits, spare = r.bits[:n], r.spare[:n]
            np.bitwise_and(d.view(np.uint32), NO_SIGN, out=bits)
            np.right_shift(bits, np.uint32(16), out=spare)
            found.append(count_values(bits[spare == upper] & np.uint32(0xFFFF), 1 << 16))
        return found

    def thresholds(self, count, layers, which, uppers_count):
        """The bits of T_i, the k-th largest |diff|, exactly. The bits of float32 values above 0 have the order of the
        values, so counting first the upper and then the lower halves finds it without holding or sorting the layer."""
        k = max(1, math.floor(self.keep * count + 0.5))
        uppers, rest = [], []
        for counts in uppers_count:
            upper, left = kth_from_top(counts, k)
            uppers.append(upper)
            rest.append(left)
        lowers = add_up(self.each(self.lower_half, count, layers, which, uppers))
        return [np.uint32(u << 16 | kth_from_top(c, left)[0]) for u, c, left in zip(uppers, lowers, rest)]

    def single(self, first, n, layers, i, at):
        a, (d,) = self.diff(first, n, layers, [i])
        out = self.room.out[:n]
        if self.weights[i] == 1:
            out[:] = self.room.m[:n]
        else:
            np.multiply(self.weights[i], d, out=d)
            np.add(a, d, out=out)
        return self.store(first, n, layers[0], at)

    def ties_slice(self, first, n, layers, which, limits, at):
        r = self.room
        a, diffs = self.diff(first, n, layers, which)
        total, part, out, bits = r.total[:n], r.part[:n], r.out[:n], r.bits[:n]
        total[:] = 0
        for d, i, limit in zip(diffs, which, limits):
            np.bitwise_and(d.view(np.uint32), NO_SIGN, out=bits)
            np.copyto(d, np.float32(0), where=bits < limit)
            np.multiply(self.weights[i], d, out=d)
            np.add(total, d, out=total)
        up, down = total > 0, total < 0
        part[:] = 0
        votes = np.zeros(n, np.uint8)
        for d in diffs:
            agree = (up & (d > 0)) | (down & (d < 0))
            votes += agree
            np.copyto(d, np.float32(0), where=~agree)
            np.add(part, d, out=part)
        np.divide(part, votes.astype(np.float32), out=part)
        np.add(a, part, out=out)
        # No change at this entry: the base model's own value, also when that is -0.
        np.copyto(out, a, where=total == 0)
        return self.store(first, n, layers[0], at)

    def dare_slice(self, first, n, layers, which, keys, at):
        r = self.room
        a, diffs = self.diff(first, n, layers, which)
        total, h, spare = r.total[:n], r.bits[:n], r.spare[:n]
        total[:] = 0
        for d, i, (k0, k1) in zip(diffs, which, keys):
            h[:] = np.arange(first, first + n, dtype=np.uint32)
            np.bitwise_xor(h, np.uint32(k0), out=h)
            fmix32(h, spare)
            np.add(h, np.uint32(k1), out=h)
            fmix32(h, spare)
            np.copyto(d, np.float32(0), where=h < np.uint32(self.drop_below))
            np.multiply(self.weights[i], d, out=d)
            np.multiply(d, self.scale, out=d)
            np.add(total, d, out=total)
        np.add(a, total, out=r.out[:n])
        return self.store(first, n, layers[0], at)

    def layer(self, count, name, layers, at):
        """(what was done, the pieces written)"""
        changes = [False] * len(self.tunes)
        uppers = None
        for found in self.each(self.scan, count, layers):
            changes = [x or y for x, (y, _) in zip(changes, found)]
            if self.ties:
                uppers = add_up([uppers, [c for _, c in found]])
        which = [i for i, changed in enumerate(changes) if changed]
        if not which:
            return "u", self.copy(layers[0], at)
        if len(which) == 1:
            return "s", self.each(self.single, count, layers, which[0], at)
        if self.ties:
            limits = self.thresholds(count, layers, which, [uppers[i] for i in which])
            return "c", self.each(self.ties_slice, count, layers, which, limits, at)
        keys = [hash_keys(self.seed, name, i + 1) for i in which]
        return "c", self.each(self.dare_slice, count, layers, which, keys, at)

    def check(self, partial):
        """Reads the saved file back from the disk and compares every piece."""
        os.fsync(self.out_fd)
        # The pages just written would hide a bad disk.
        os.posix_fadvise(self.out_fd, 0, 0, os.POSIX_FADV_DONTNEED)

        def same(piece):
            at, size, digest = piece
            buffer = bytearray(size)
            got = 0
            while got < size:
                n = os.preadv(fd, [memoryview(buffer)[got:]], at + got)
                if n == 0:
                    return False
                got += n
            return hashlib.sha256(buffer).digest() == digest

        fd = os.open(partial, os.O_RDONLY)
        try:
            if not all(self.pool.map(same, self.written)):
                raise Stop("The saved model did not read back the same, so it was not kept. Check the disk and try again.")
        finally:
            os.close(fd)


def count_values(values, size):
    """How often each value below `size` occurs. torch's bincount, as numpy's lets only one thread count at a time."""
    import torch

    return torch.bincount(torch.from_numpy(values.view(np.int32)), minlength=size).numpy()


def add_up(parts):
    total = None
    for part in parts:
        if part is not None:
            total = part if total is None else [x + y for x, y in zip(total, part)]
    return total


def kth_from_top(counts, k):
    """(value, how far into that value): where the k-th largest is."""
    above = np.cumsum(counts[::-1])
    i = int(np.searchsorted(above, k))
    return len(counts) - 1 - i, k - (int(above[i - 1]) if i else 0)


def build_header(tensors, sizes, metadata):
    entries, at = {"__metadata__": metadata}, 0
    for t, size in zip(tensors, sizes):
        entries[t["key"]] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text


def combine(job):
    sources = [Source("the base model", job["a"]["path"], job["a"]["headerSha256"])]
    for i, t in enumerate(job["tunes"]):
        sources.append(Source("fine-tune {}".format(i + 1), t["path"], t["headerSha256"]))
    tensors = job["tensors"]
    if len(tensors) != len(sources[0].tensors) or {t["key"] for t in tensors} != set(sources[0].tensors):
        sources[0].changed()
    plan = []
    for t in tensors:
        layers = [Layer(sources[0], t["key"], t["shape"], t["dtype"])]
        if t["from"]:
            layers += [Layer(s, key, t["shape"]) for s, key in zip(sources[1:], t["from"])]
            count = math.prod(t["shape"])
            for layer in layers:
                if layer.dtype not in WIDTH:
                    raise Stop("The layer {} of {} is stored as {}. Only bf16, fp16 and fp32 can be combined. Nothing was saved.".format(layer.key, layer.source.label, layer.dtype))
                if layer.bytes != count * WIDTH[layer.dtype]:
                    raise Stop("The layer {} of {} is damaged. Nothing was saved.".format(layer.key, layer.source.label))
            if not 0 < count < 2**32:
                raise Stop("The layer {} has too many values to be combined. Nothing was saved.".format(t["key"]))
        plan.append(layers)
    head = build_header(tensors, [layers[0].bytes for layers in plan], job["metadata"])
    total = len(head) + sum(layers[0].bytes for layers in plan)
    out, partial = job["out"], job["out"] + ".partial"
    free = shutil.disk_usage(os.path.dirname(out)).free
    if total > free:
        raise Stop("The model needs {:.1f} GiB and only {:.1f} GiB is free. Free some space and try again.".format(total / 2**30, free / 2**30))

    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    run = Combine(job, sources, fd)
    kinds = []
    run.written.append(run.put(0, head))
    at = done = len(head)
    shown = time.monotonic()
    say("PROGRESS", "{}/{}".format(0, total))
    for t, layers in zip(tensors, plan):
        if t["from"]:
            kind, pieces = run.layer(math.prod(t["shape"]), t["name"], layers, at)
        else:
            kind, pieces = "-", run.copy(layers[0], at)
        kinds.append(kind)
        for piece in pieces:
            run.written.append(piece)
            done += piece[1]
            if time.monotonic() - shown >= 0.3:
                shown = time.monotonic()
                say("PROGRESS", "{}/{}".format(done, total))
        at += layers[0].bytes
    say("PROGRESS", "{}/{}".format(done, total))
    if "c" not in kinds and "s" not in kinds:
        raise Stop("None of the fine-tunes differs from the base model, so there is nothing to combine. Nothing was saved.")
    for source in sources:
        if source.stat() != source.stamp:
            source.changed()
    run.check(partial)
    mask = os.umask(0)
    os.umask(mask)
    os.fchmod(fd, 0o666 & ~mask)
    os.close(fd)
    os.rename(partial, out)
    return {
        "bytes": os.path.getsize(out),
        "combined": kinds.count("c"),
        "single": kinds.count("s"),
        "unchanged": kinds.count("u"),
        "copied": kinds.count("-"),
        "kinds": "".join(kinds),
    }


def main(path):
    # The app stops this process with SIGINT and removes its files itself; end at once, also inside a long calculation.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    if job["method"] == "ties":
        import torch

        torch.set_num_threads(1)  # the slices already run side by side
    code = 0
    try:
        say("RESULT", json.dumps(combine(job)))
    except Stop as e:
        say("ERR", e)
        code = 3
    except (MemoryError, RuntimeError) as e:
        if isinstance(e, RuntimeError) and "allocate memory" not in str(e):
            raise
        say("ERR", "There was not enough memory. Close other programs or use fewer fine-tunes. Nothing was saved.")
        code = 3
    except OSError as e:
        if isinstance(e, BrokenPipeError):
            os._exit(4)  # the app is gone
        say("ERR", "The model could not be written or read: {}. Nothing was saved.".format(e.strerror or type(e).__name__))
        code = 3
    sys.stdout.flush()
    os._exit(code)  # do not wait for slices that are still being worked on


if __name__ == "__main__":
    main(sys.argv[1])
