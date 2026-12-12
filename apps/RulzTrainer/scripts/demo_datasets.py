"""Phase 5 (Datasets) part of the demo (scripts/demo_runs.py): a few small datasets under DIR/datasets and hooks that
keep every Datasets route inside DIR.

- seed(root): three datasets made of tiny made-up pictures (a plain one with captions; one with a near-duplicate pair
  and an Ideogram-style .json caption; an outside folder DIR/elsewhere/street added to the list) and one Hugging Face
  zip source that was never downloaded (no password).
- use(h, root, patch): h.datasets bound to DIR/datasets; the Hugging Face list, its password file and its opener point
  into DIR (the opener raises: no network); a zip download is a fake that unpacks two made-up pictures; a delete
  removes the folder inside DIR (never the Recycle Bin); Fleet records are not read.
- Slice 2 (Check dataset, the look filter): no model is ever loaded. The check's copy detector is DemoChecker (a small
  picture's own pixels: a copy matches 1.0) and its face and pose models are refused (the report says so); the look
  embedders are demo_embed (the picture's mean colour); the GPU claim of a Body scan is a no-op (nothing runs on a
  GPU). seed() runs the check on demo-pairs (one near-identical group) and a face scan on demo-anna, so both panels
  show something at once.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

DEMO_HF_NAME = "demo-zip"
DEMO_HF_LINK = "https://huggingface.co/datasets/demo/pictures/resolve/main/demo-zip.zip"
DEMO_NO_NETWORK = "The demo reaches no network."


def _no_network(*a, **k):
    raise OSError(DEMO_NO_NETWORK)


class DemoChecker:
    """The check's copy detector in the demo: the picture's 8 x 8 grey pixels, centred and normalized."""

    def embed(self, path):
        import numpy as np
        from PIL import Image

        a = np.asarray(Image.open(path).convert("L").resize((8, 8)), dtype=np.float32).ravel()
        a = a - a.mean()
        return a / (float(np.linalg.norm(a)) or 1.0)


def demo_embed(path):
    """A look embedding in the demo: the picture's mean colour, centred and normalized (None for a grey one)."""
    import numpy as np
    from PIL import Image

    m = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(0)
    v = m - m.mean()
    n = float(np.linalg.norm(v))
    return None if n < 1 else (v / n).astype("float32")


def _no_model(*a, **k):
    raise RuntimeError("the demo loads no model")


DEMO_CHECK_MODELS = (("_make_checker", lambda models_dir, device: DemoChecker()), ("_make_face_scorer", _no_model),
                     ("_make_body_scorer", _no_model))


def _picture(path: Path, seed: int, size: int = 64) -> Path:
    from PIL import Image

    rnd = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), tuple(rnd.randrange(40, 220) for _ in range(3)))
    for _ in range(6):
        x, y = rnd.randrange(size), rnd.randrange(size)
        img.paste(tuple(rnd.randrange(256) for _ in range(3)), (x, y, min(size, x + 12), min(size, y + 12)))
    img.save(path)
    return path


def _caption(picture: Path, text: str, ext: str = ".txt") -> None:
    picture.with_suffix(ext).write_text(text, encoding="utf-8")


def seed(root: Path) -> dict:
    """The demo's datasets under root/datasets; returns what demo.json keeps about them."""
    import webui

    root = Path(root).resolve()
    ds_root = root / "datasets"
    ds_root.mkdir(parents=True, exist_ok=True)
    plain = ds_root / "demo-anna"
    for i, text in enumerate(["anna smiling, red scarf", "anna in a park", "", "anna, close up, soft light"]):
        p = _picture(plain / f"anna_{i + 1:02d}.png", seed=10 + i)
        if text:
            _caption(p, text)
    pairs = ds_root / "demo-pairs"
    a = _picture(pairs / "beach_01.png", seed=40)
    shutil.copyfile(a, pairs / "beach_01_copy.png")  # (a near-duplicate pair)
    _caption(a, "a beach at noon")
    b = _picture(pairs / "beach_02.png", seed=41)
    _caption(b, '{"caption": "a beach at dusk", "style": "photo"}', ".json")
    for i in range(3, 7):  # (enough other photos that the copy stands out against the set's own typical match)
        _caption(_picture(pairs / f"beach_{i:02d}.png", seed=40 + i), f"a beach, view {i}")
    street = root / "elsewhere" / "street"
    for i in range(2):
        _caption(_picture(street / f"street_{i + 1}.png", seed=70 + i), f"a street, view {i + 1}")
    webui.register_dataset(str(street), root=ds_root)
    from rulztrainer import hfzip

    saved = hfzip.PASSWORDS, hfzip.OPENER  # (the source is saved with DIR's password file and no network)
    hfzip.PASSWORDS, hfzip.OPENER = root / "home" / "zip_passwords.json", _no_network
    try:
        if DEMO_HF_NAME not in hfzip._sources(ds_root):
            hfzip.add_source(DEMO_HF_LINK, DEMO_HF_NAME, "", root=ds_root, check=False)
    finally:
        hfzip.PASSWORDS, hfzip.OPENER = saved
    # slice 2: a saved check of demo-pairs and a face scan of demo-anna, made with the demo's fakes (no model)
    from rulztrainer import datacheck, lookfilter

    saved_models = [(name, getattr(datacheck, name)) for name, _ in DEMO_CHECK_MODELS]
    try:
        for name, fake in DEMO_CHECK_MODELS:
            setattr(datacheck, name, fake)
        datacheck.run_check(pairs, resolutions=[1.0], device="cpu", models_dir=str(root / "models"))
    finally:
        for name, real in saved_models:
            setattr(datacheck, name, real)
    files = sorted(str(p) for p in plain.glob("*.png"))
    bases = files[:2]
    lookfilter.save_scores(plain, bases, lookfilter.score_images(files, bases, demo_embed), "face")
    return {"folders": [str(plain), str(pairs)], "registered": str(street), "hf": DEMO_HF_NAME}


def use(h, root: Path, patch) -> None:
    """Point the Datasets routes at root/datasets (see the module text); `patch` is demo_runs' Patcher or a test's
    monkeypatch."""
    import webui
    from rulztrainer import hfzip

    root = Path(root).resolve()
    ds_root = root / "datasets"

    def inside(folder) -> Path:
        folder = Path(folder).resolve()
        folder.relative_to(root)  # (ValueError: never outside DIR)
        return folder

    def dispose(folder) -> bool:
        shutil.rmtree(inside(folder))
        return True

    def fetch(name, where, progress, cancel, overwrite):
        where = inside(where)
        entry = hfzip._get(name, where)
        folder = where / name
        if not overwrite and hfzip._changed_here(folder, entry):
            raise hfzip.ChangedHere(f"{name} has files changed on this PC since it was unzipped; downloading again "
                                    "replaces them.")
        if progress:
            progress("Unpacking (demo, no download)...", 0.5)
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            _caption(_picture(folder / f"zip_{i + 1}.png", seed=90 + i), f"a picture from the zip, {i + 1}")
        (folder / hfzip.UPLOAD_MARK).write_text("hfzip:demo", encoding="utf-8")
        hfzip._update(where, name, sha256="demo", unzipped={"sha256": "demo", "digest": hfzip.folder_digest(folder)})
        return folder

    patch.setattr(hfzip, "DATASETS_ROOT", ds_root)
    patch.setattr(hfzip, "PASSWORDS", root / "home" / "zip_passwords.json")
    patch.setattr(hfzip, "OPENER", _no_network)
    patch.setattr(webui, "dataset_fleet_users", lambda path: [])
    from rulztrainer import datacheck

    for name, fake in DEMO_CHECK_MODELS:  # (Check dataset in the demo: no model loads, nothing downloads)
        patch.setattr(datacheck, name, fake)
    h.datasets = webui.ds_api(root=ds_root, dispose=dispose, fetch=fetch, hf_check=False)
    h.datasets.look_face_embedder = lambda progress=None: demo_embed
    h.datasets.look_body_embedder = lambda device, progress=None: demo_embed  # (never on a GPU: a colour mean)
    h.datasets.gpu_claim = lambda device: (None, None)
    h.datasets.gpu_release = lambda token: None
