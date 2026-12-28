"""Scores image pairs for a sweep: SSIM and (when available) LPIPS, on the CPU.

Run by the app on Windows with ComfyUI's Python: ``python score_images.py <job.json> <comfy dir>``. The job file holds
``engine`` (the app's own engine folder, the one that holds the ``mqo`` package; it is put on sys.path as it is),
``pairs`` (a list of ``{"a": path, "b": path}`` or null, in the order of the sweep's cells) and ``allowDownload``.
Pairs run one at a time. LPIPS is skipped, with a reason, when its package is not there (the app installs it into a folder
of its own and puts that folder at the end of PYTHONPATH). Its weights (AlexNet, about 233 MB) are downloaded the first time
it is used when ``allowDownload`` is true, which the app sets only when it installed LPIPS itself; otherwise nothing is
downloaded. ComfyUI itself is not imported.

stdout lines: RULZ_PROGRESS=<done>/<total>, RULZ_ERR=<text>, RULZ_RESULT=<json>.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor


def say(line: str) -> None:
    print(line, flush=True)


def fail(message: str, code: int = 2):
    say("RULZ_ERR=" + " ".join(str(message).split())[:400])
    sys.exit(code)


class NoDownload(Exception):
    pass


def no_download(*_a, **_k):
    raise NoDownload("RULZ_NO_DOWNLOAD the LPIPS weights are not in the torch cache and downloading them is not allowed")


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "..."


def keep_features(kept: dict) -> None:
    """LPIPS runs AlexNet on the reference and then on the image, for every image. From here on AlexNet's answer to the
    first input after ``kept`` was emptied (the reference) stays in it and is given again for an equal input."""
    import torch
    from lpips.pretrained_networks import alexnet

    run = alexnet.forward

    def forward(self, x):
        if kept and torch.equal(x, kept["input"]):
            return kept["features"]
        features = run(self, x)
        if not kept:
            kept["input"], kept["features"] = x, features
        return features

    alexnet.forward = forward


def ssim(a, b, kept: dict | None = None, key=None) -> float:
    """The SSIM of mqo.verify.ssim (same window, same constants) for two ``[C, H, W]`` images in [0, 1], several times faster.

    The Gaussian window is a column times a row, so two passes of 11 values give what one pass of 121 gives, up to the last
    bits of a float64. The engine folder is a pinned copy that must stay as it is, so this lives here; a test compares the two.
    ``kept[key]`` holds the part that only depends on ``a``, for the next image with the same ``a``.
    """
    import torch

    a = a.detach().double()[:, None]
    b = b.detach().double()[:, None]
    size = min(11, a.shape[-1], a.shape[-2])
    if size % 2 == 0:
        size -= 1
    ax = torch.arange(size, dtype=torch.float64, device=a.device) - (size - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    column, row = g.view(1, 1, size, 1), g.view(1, 1, 1, size)
    conv2d = torch.nn.functional.conv2d

    def blur(t):
        return conv2d(conv2d(t, column), row)

    of_a = kept.get(key) if kept is not None else None
    if of_a is None:
        mu_a = blur(a)
        of_a = mu_a, blur(a * a) - mu_a * mu_a
        if kept is not None:
            kept[key] = of_a
    mu_a, saa = of_a
    mu_b = blur(b)
    sbb = blur(b * b) - mu_b * mu_b
    sab = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (saa + sbb + c2))
    return float(m.mean())


def main() -> None:
    if len(sys.argv) < 2:
        fail("No job file was given.")
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    engine = job.get("engine")
    if not isinstance(engine, str) or not engine:
        fail("The job has no engine folder.")
    sys.path.insert(0, engine)
    try:
        import torch
        import torch.hub
        from mqo.verify import load_png, make_lpips
    except Exception as e:  # noqa: BLE001
        fail(f"The scoring tools could not be loaded: {type(e).__name__}: {e}")

    pairs = job.get("pairs")
    if not isinstance(pairs, list):
        fail("The job has no pairs.")
    cores = max(1, os.cpu_count() or 1)
    pool_size = max(1, min(6, cores))
    # Strips run in a pool with one torch thread each; LPIPS (whole image) gets the normal thread count back.
    torch.set_num_threads(1)

    # Without the app's own LPIPS install nothing is downloaded: this replaces the downloader before LPIPS is made.
    if job.get("allowDownload") is not True:
        torch.hub.download_url_to_file = no_download
    lp, why = make_lpips()
    absent = None
    if lp is None:
        why = str(why or "")
        if why.startswith("lpips not available"):
            absent = {"code": "notInstalled", "message": short(why)}
        elif "RULZ_NO_DOWNLOAD" in why:
            absent = {"code": "noWeights", "message": short(why)}
        else:
            absent = {"code": "other", "message": short(why)}

    total = len(pairs)
    ssims = [None] * total
    lpipss = [None] * total
    notes: list[str] = []

    def note(text: str) -> None:
        if len(notes) < 20:
            notes.append(text)
        elif len(notes) == 20:
            notes.append("More images could not be scored.")

    # SSIM in strips: the SSIM map has H-10 valid rows, and rows y..y+n of it need only image
    # rows y..y+n+10. The weighted mean of the strips is the whole-image number (to 9 decimals) at a fraction of the memory.
    PAD = 10
    STRIP = 32
    KEEP = 4_000_000  # pixels: the kept part of the reference is about 50 MB for each million

    def strip_ssim(a, b, pool):
        h = a.shape[-2]
        n = h - PAD
        if min(a.shape[-1], h) <= PAD or n <= STRIP:
            return float(ssim(a, b))
        spans = [(y, min(STRIP, n - y)) for y in range(0, n, STRIP)]
        kept = ref["blurs"] if h * a.shape[-1] <= KEEP else None
        parts = pool.map(lambda sp: float(ssim(a[:, sp[0]:sp[0] + sp[1] + PAD], b[:, sp[0]:sp[0] + sp[1] + PAD], kept, sp[0])) * sp[1], spans)
        return sum(parts) / n

    def lpips_whole(a, b):
        torch.set_num_threads(cores)
        try:
            return float(lp(a, b))
        finally:
            torch.set_num_threads(1)

    # Only the reference image, what was computed of it alone, and the current image are kept in memory.
    ref = {"path": None, "img": None, "err": None, "blurs": {}, "features": {}}
    if lp is not None:
        try:
            keep_features(ref["features"])
        except (ImportError, AttributeError):
            pass  # another LPIPS: it computes the reference again for every image

    def load_ref(path):
        if ref["path"] != path:
            ref["path"], ref["img"], ref["err"] = path, None, None
            ref["blurs"].clear()
            ref["features"].clear()
            try:
                ref["img"] = load_png(path)
            except Exception as e:  # noqa: BLE001
                ref["err"] = type(e).__name__
        return ref["img"], ref["err"]

    say(f"RULZ_PROGRESS=0/{total}")
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        for i, pair in enumerate(pairs):
            try:
                if pair is not None:
                    a, a_err = load_ref(pair["a"])
                    if a is None:
                        note(f"Image {i + 1}: the reference could not be read ({a_err}).")
                    else:
                        try:
                            b = a if pair["b"] == pair["a"] else load_png(pair["b"])
                        except Exception as e:  # noqa: BLE001
                            note(f"Image {i + 1}: could not be read ({type(e).__name__}).")
                            b = None
                        if b is not None:
                            if a.shape != b.shape:
                                note(f"Image {i + 1}: the two images differ in size, so it was not scored.")
                            elif torch.equal(a, b):
                                # Equal pixels (read for real) are exactly identical.
                                ssims[i] = 1.0
                                lpipss[i] = 0.0 if lp is not None else None
                            else:
                                ssims[i] = round(strip_ssim(a, b, pool), 6)
                                if lp is not None:
                                    try:
                                        lpipss[i] = round(lpips_whole(a, b), 6)
                                    except Exception as e:  # noqa: BLE001
                                        note(f"Image {i + 1}: LPIPS failed ({type(e).__name__}).")
                            del b
            finally:
                say(f"RULZ_PROGRESS={i + 1}/{total}")
    result = {
        "ssim": ssims,
        "lpips": lpipss if lp is not None else None,
        "lpipsAbsent": absent,
        "notes": notes,
    }
    say("RULZ_RESULT=" + json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
