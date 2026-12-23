"""What a run's start reads once and keeps: the copy check's descriptors, the face analysis, the picture headers, the
dataset folder's place on the disk, the person mask's landmarks, and the files of an average in their own precision."""
import json
import os
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps, PngImagePlugin
from safetensors.torch import save_file

from rulztrainer import bodysim, copycheck as CC, datacheck as DC, dataset as D, regions as R, soup as S
from rulztrainer.config import TrainConfig

OLD_NS = 1_700_000_000_000_000_000  # a time stamp long past


def _vec(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def _photo(path, color=(1, 2, 3), size=(32, 32), age=0, **kw):
    """A picture last written `age` seconds after OLD_NS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, **kw)
    os.utime(path, ns=(OLD_NS + age * 10**9,) * 2)
    return path


def _exif(orientation):
    ex = Image.Exif()
    ex[0x0112] = orientation
    return ex.tobytes()


# ---------------------------------------------------------------- 1: the photos' descriptors


@pytest.fixture
def sscd(monkeypatch):
    """CopyChecker with a stand-in model: loads and embedded names are recorded, a descriptor follows the content."""
    log = SimpleNamespace(loads=0, embedded=[], fail_load=False, fail_on="")

    def load(self):
        if self.model is None:
            if log.fail_load:
                raise RuntimeError("no model")
            log.loads += 1
            self.model = "sscd"

    def embed(self, path):
        self._load()
        if log.fail_on and Path(path).name == log.fail_on:
            raise OSError("cut off")
        log.embedded.append(Path(path).name)
        return _vec(zlib.crc32(Path(path).read_bytes()))

    monkeypatch.setattr(CC.CopyChecker, "_load", load)
    monkeypatch.setattr(CC.CopyChecker, "embed", embed)
    return log


@pytest.fixture
def photos(tmp_path):
    ds = tmp_path / "ds"
    (ds / ".rulz_cache").mkdir(parents=True)
    for i in range(3):
        _photo(ds / f"p{i}.png", (i, i, i))
    _photo(ds / "sub" / "p0.png", (9, 9, 9))
    return ds


def _items(ds):
    return [SimpleNamespace(image=p, category="image", dataset=str(ds)) for p in sorted(ds.rglob("*.png"))]


def _trainer(**over):
    from rulztrainer import trainer as T

    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(**{"face_provider": "cpu", "probe_every": 100, **over})
    tr.controller, tr.face_scorer, tr.body_scorer, tr.race_rows, tr.copy_checker = object(), object(), None, None, None
    said = {}
    tr.status = SimpleNamespace(update=lambda **k: said.update(k), data={})
    return tr, said


def test_a_second_start_neither_loads_the_model_nor_reads_the_photos(sscd, photos):
    items = _items(photos)
    tr, _ = _trainer()
    tr._check_near_duplicates(items)
    assert sscd.loads == 1 and len(sscd.embedded) == 4
    tr._check_near_duplicates(items)
    assert sscd.loads == 1 and len(sscd.embedded) == 4
    assert set(DC.load_descriptors(photos)) == {"p0.png", "p1.png", "p2.png", "sub/p0.png"}


def test_kept_descriptors_give_the_same_answer_and_a_changed_photo_is_read_again(sscd, photos):
    paths = [str(it.image) for it in _items(photos)]
    folders = dict.fromkeys(paths, str(photos))
    plain, first, again = (CC.CopyChecker() for _ in range(3))
    plain.set_photos(paths)
    first.set_photos(paths, folders)
    sscd.embedded.clear()
    again.set_photos(paths, folders)
    assert sscd.embedded == []
    assert np.array_equal(plain.descs, first.descs) and np.array_equal(plain.descs, again.descs)
    assert plain.baseline == again.baseline and plain.near_duplicates(-1) == again.near_duplicates(-1)
    _photo(photos / "p1.png", (200, 0, 0), age=1)  # the same size, another time
    again.set_photos(paths, folders)
    plain.set_photos(paths)
    assert sscd.embedded == ["p1.png", *[Path(p).name for p in paths]]
    assert np.array_equal(plain.descs, again.descs)


def test_the_dataset_checks_descriptors_are_used_and_stay(sscd, photos):
    mine = _vec(1)
    DC.save_descriptors(photos, {"p0.png": (DC.stamp_of(photos / "p0.png"), mine), "gone.png": ([1, 2], _vec(2))})
    cc = CC.CopyChecker()
    paths = [str(photos / "p0.png"), str(photos / "p1.png")]
    cc.set_photos(paths, dict.fromkeys(paths, str(photos)))
    assert sscd.embedded == ["p1.png"] and np.array_equal(cc.descs[0], mine)
    kept = DC.load_descriptors(photos)
    assert set(kept) == {"p0.png", "p1.png", "gone.png"} and np.array_equal(kept["p0.png"][1], mine)


def test_a_photo_outside_its_dataset_folder_never_takes_a_namesakes_descriptor(sscd, photos, tmp_path):
    other = _photo(tmp_path / "elsewhere" / "p0.png")
    DC.save_descriptors(photos, {"p0.png": (DC.stamp_of(other), _vec(1))})
    cc = CC.CopyChecker()
    cc.set_photos([str(other)], {str(other): str(photos)})
    assert sscd.embedded == ["p0.png"] and len(DC.load_descriptors(photos)) == 1


def test_nothing_is_kept_without_a_cache_folder_or_for_a_photo_written_just_now(sscd, photos, tmp_path):
    bare = _photo(tmp_path / "bare" / "a.png")
    CC.CopyChecker().set_photos([str(bare)], {str(bare): str(bare.parent)})
    assert not (bare.parent / ".rulz_cache").exists()
    new = photos / "p1.png"
    os.utime(new)  # it could change again under this very stamp
    paths = [str(photos / "p0.png"), str(new)]
    CC.CopyChecker().set_photos(paths, dict.fromkeys(paths, str(photos)))
    assert set(DC.load_descriptors(photos)) == {"p0.png"}


def test_a_photo_that_changes_while_it_is_read_is_not_kept(sscd, photos, monkeypatch):
    embed = CC.CopyChecker.embed

    def slow(self, path):
        out = embed(self, path)
        _photo(Path(path), (250, 1, 1), age=5)
        return out

    monkeypatch.setattr(CC.CopyChecker, "embed", slow)
    p = str(photos / "p0.png")
    CC.CopyChecker().set_photos([p], {p: str(photos)})
    assert DC.load_descriptors(photos) == {}


def test_a_folder_that_cannot_be_written_only_warns(sscd, photos, monkeypatch, caplog):
    def refuse(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(DC, "save_descriptors", refuse)
    tr, _ = _trainer()
    with caplog.at_level("INFO", logger="rulztrainer"):
        tr._check_near_duplicates(_items(photos))
    assert "read-only" in caplog.text and "Near-duplicate check: no two of the 4" in caplog.text


def test_an_unreadable_photo_fails_the_check_and_keeps_what_was_done(sscd, photos, caplog):
    sscd.fail_on = "p2.png"
    tr, _ = _trainer()
    with caplog.at_level("WARNING", logger="rulztrainer"):
        tr._check_near_duplicates(_items(photos))
    assert "cut off" in caplog.text and set(DC.load_descriptors(photos)) == {"p0.png", "p1.png"}


def test_a_kept_checker_still_finds_a_model_that_cannot_load(sscd, photos, caplog):
    items = _items(photos)
    tr, said = _trainer(copy_check="on")
    assert tr._make_copy_checker(items).model == "sscd" and "copy_baseline" in said
    sscd.embedded.clear()
    assert tr._make_copy_checker(items).model == "sscd" and sscd.embedded == []
    sscd.fail_load = True  # every descriptor is there; the renders could not be described
    with caplog.at_level("WARNING", logger="rulztrainer"):
        assert tr._make_copy_checker(items) is None
    assert "no model" in caplog.text


# ---------------------------------------------------------------- 2: the near-duplicate pairs


def test_near_duplicate_pairs_come_from_one_comparison(monkeypatch):
    rng = np.random.default_rng(0)
    descs = rng.normal(size=(60, 512)).astype(np.float32)
    descs /= np.linalg.norm(descs, axis=1, keepdims=True)
    descs[7] = descs[3]
    descs[41] = descs[20] = descs[3]  # equal cosines: their order counts
    cc = CC.CopyChecker.with_embedder(None)
    cc.photos, cc.descs = [f"p{i}" for i in range(60)], descs
    sims = descs @ descs.T
    for limit in (0.9, 0.05, float(sims[0, 1]), -2.0):
        want = [(f"p{i}", f"p{j}", float(sims[i, j])) for i in range(60) for j in range(i + 1, 60) if sims[i, j] > limit]
        assert cc.near_duplicates(limit) == sorted(want, key=lambda p: -p[2])

    def walked(*a, **k):
        raise AssertionError("every pair is walked in Python")

    monkeypatch.setattr(np, "triu_indices", walked)
    assert len(cc.near_duplicates(0.9)) == 6


# ---------------------------------------------------------------- 4: the face analysis


class Faces:
    def __init__(self, found=True):
        self.found, self.calls = found, []

    def faces(self, p):
        self.calls.append(Path(p).name)
        return [SimpleNamespace(bbox=[1, 2, 10, 12], kps=None, det_score=0.9)] if self.found else []


def _count(monkeypatch, owner, name):
    calls, orig = [], getattr(owner, name)

    def counting(*a, **k):
        calls.append(a)
        return orig(*a, **k)

    monkeypatch.setattr(owner, name, counting)
    return calls


def test_faces_json_is_written_only_when_it_changes(tmp_path, monkeypatch):
    from rulztrainer import atomic

    img = _photo(tmp_path / "a.png")
    items, cache = [SimpleNamespace(image=img)], tmp_path / "c" / "faces.json"
    writes = _count(monkeypatch, atomic, "writing")
    first = R.analyze_faces(items, Faces(), cache)
    assert len(writes) == 1
    assert R.analyze_faces(items, Faces(), cache) == first and len(writes) == 1  # nothing new
    R.analyze_faces(items, Faces(), cache, recache=True)
    assert len(writes) == 2
    b = _photo(tmp_path / "b.png")
    both = [*items, SimpleNamespace(image=b)]
    R.analyze_faces(both, None, cache)  # no detector: b is faceless for this run, the file holds nothing new
    assert len(writes) == 2
    R.analyze_faces(both, Faces(), cache)
    assert len(writes) == 3 and len(json.loads(cache.read_text())) == 2
    old = {R._file_key(img): {"bbox": None, "kps": None, "det": 0.0, "W": 32, "H": 32}}  # (a record without "detected")
    cache.write_text(json.dumps(old))
    R.analyze_faces(items, None, cache)  # dropped
    assert len(writes) == 4 and json.loads(cache.read_text()) == {}
    cache.write_text("{")
    R.analyze_faces([], None, cache)
    assert len(writes) == 5 and json.loads(cache.read_text()) == {}
    cache.unlink()
    R.analyze_faces([], None, cache)
    assert len(writes) == 6 and cache.exists()


@pytest.mark.parametrize("kind", ["faces", "bodies"])
def test_a_source_picture_is_looked_up_once_however_many_items_it_has(tmp_path, monkeypatch, kind):
    files = [_photo(tmp_path / f"{i}.png") for i in range(3)]
    items = [SimpleNamespace(image=Path(p)) for p in files for _ in range(4)]
    cache = tmp_path / f"{kind}.json"

    def run():
        return (R.analyze_faces(items, Faces(), cache) if kind == "faces"
                else R.analyze_bodies(items, lambda p: [0.5], cache))

    first = run()
    keys, resolved = _count(monkeypatch, R, "_file_key"), _count(monkeypatch, Path, "resolve")
    assert run() == first and list(first) == [str(p.resolve()) for p in files]
    assert len(keys) == 3 and len(resolved) == 3 + 3  # (the last three are this test's own)


def _late_chunk(path, kind, data):
    """Put a chunk right before the PNG's IEND: after its pixel data."""
    raw = path.read_bytes()
    at = raw.rindex(b"IEND") - 4
    chunk = struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(raw[:at] + chunk + raw[at:])
    return path


def _pictures(tmp_path):
    xmp = b'XML:com.adobe.xmp\0\0\0\0\0<x tiff:Orientation="8"/>'
    out = [_photo(tmp_path / "plain.png", size=(40, 20)), _photo(tmp_path / "plain.jpg", size=(40, 20)),
           _photo(tmp_path / "early.png", size=(40, 20), exif=_exif(6)),
           _photo(tmp_path / "turned.jpg", size=(40, 20), exif=_exif(8)),
           _photo(tmp_path / "upside.jpg", size=(40, 20), exif=_exif(3)),
           _photo(tmp_path / "turned.webp", size=(40, 20), exif=_exif(5))]
    out.append(_late_chunk(_photo(tmp_path / "late.png", size=(40, 20)), b"eXIf", _exif(6).removeprefix(b"Exif\0\0")))
    out.append(_late_chunk(_photo(tmp_path / "latexmp.png", size=(40, 20)), b"iTXt", xmp))
    out.append(_late_chunk(_photo(tmp_path / "comment.png", size=(40, 20)), b"tEXt", b"Comment\0hello"))
    both = _photo(tmp_path / "both.png", size=(40, 20), exif=_exif(6))
    out.append(_late_chunk(both, b"eXIf", _exif(1).removeprefix(b"Exif\0\0")))
    return out


def test_the_analysis_has_the_size_a_full_read_gives(tmp_path):
    for p in _pictures(tmp_path):
        with Image.open(p) as im:
            want = ImageOps.exif_transpose(im).size
        rec = next(iter(R.analyze_faces([SimpleNamespace(image=p)], None, tmp_path / "f.json").values()))
        assert (rec["W"], rec["H"]) == want, p.name
    assert R._upright_size(tmp_path / "late.png") == (20, 40) == R._upright_size(tmp_path / "latexmp.png")


def test_the_analysis_decodes_only_a_png_with_a_late_orientation(tmp_path, monkeypatch):
    files = {p.name: p for p in _pictures(tmp_path)}
    loads = []
    for cls in (Image.Image, PngImagePlugin.PngImageFile):
        orig = cls.load
        monkeypatch.setattr(cls, "load", lambda self, *a, _o=orig, **k: loads.append(1) or _o(self, *a, **k))
    for name in ("plain.png", "plain.jpg", "early.png", "turned.jpg", "comment.png"):
        R.analyze_faces([SimpleNamespace(image=files[name])], None, tmp_path / "f.json")
        assert loads == [], name
    R.analyze_faces([SimpleNamespace(image=files["late.png"])], None, tmp_path / "f.json")
    assert loads
    cut = tmp_path / "cut.png"
    cut.write_bytes(files["plain.png"].read_bytes()[:-14])
    assert D.png_late_orientation(cut) and D.png_late_orientation(files["plain.jpg"])  # odd files: Pillow decides


# ---------------------------------------------------------------- 8: the person mask's landmarks


def _scorer(seen=None):
    """A BodyScorer whose pose model finds the brightest pixel (as every landmark)."""
    bs = bodysim.BodyScorer.__new__(bodysim.BodyScorer)

    def detect(im, world=False):
        arr = np.asarray(im)
        if seen is not None:
            seen.append((im.mode, im.size))
        y, x = np.unravel_index(int(arr.sum(2).argmax()), arr.shape[:2])
        if arr[y, x].sum() == 0:
            return None
        return np.array([[x, y]] * 33, dtype=np.float32), np.ones(33, dtype=np.float32), None

    bs._detect = detect
    return bs


def test_landmarks_of_a_picture_in_memory_are_those_of_its_file(tmp_path):
    rng = np.random.default_rng(0)
    for size in ((640, 480), (1536, 1024)):
        im = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
        im.save(tmp_path / "x.png")
        a, b = _scorer().landmarks(tmp_path / "x.png"), _scorer().landmarks_in(im)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert _scorer().landmarks_in(Image.new("RGB", (64, 64))) is None


def test_landmarks_of_a_large_picture_are_in_its_own_pixels():
    im = Image.new("RGB", (3072, 1000))
    im.paste((255, 255, 255), (2400, 600, 2440, 640))
    seen = []
    pts, _ = _scorer(seen).landmarks_in(im)
    assert seen == [("RGB", (1536, 500))] and im.size == (3072, 1000)  # found on the capped copy
    assert 2395 <= pts[0][0] <= 2445 and 595 <= pts[0][1] <= 645
    pts, _ = _scorer().landmarks_in(im.convert("RGBA"))  # transparency as a file's: laid on white
    assert 2395 <= pts[0][0] <= 2445


def test_the_trainers_person_mask_writes_no_picture(tmp_path, monkeypatch):
    """The masks analyze_dataset hands the region maps, with the pose model stood in: no temporary file."""
    import tempfile

    from rulztrainer import trainer as T

    def no_file(*a, **k):
        raise AssertionError("the picture went through a file")

    made = {}

    class Body:
        def __init__(self, *a, **k):
            pass

        def landmarks_in(self, im):
            w, h = im.size
            pts = np.array([[w * .75, h * .25], [w * .9, h * .25], [w * .9, h * .75], [w * .75, h * .75]], np.float32)
            return pts, np.ones(4, np.float32)

    def maps(items, cfg, analysis, person_fn, **k):
        made["mask"] = person_fn(Image.new("RGB", (2048, 512)))
        return {}

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", no_file)
    monkeypatch.setattr(bodysim, "BodyScorer", Body)
    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(R, "cache_region_maps", maps)
    monkeypatch.setattr(T, "unload_model", lambda m: None)
    tr, _ = _trainer(region_weights=True, body_backend="mediapipe", dataset_dir=str(tmp_path), cache_dir=str(tmp_path))
    tr._ensure_face_detector = lambda: None
    tr.side_devices = lambda: []
    tr.analyze_dataset([])
    ys, xs = np.nonzero(made["mask"])
    assert made["mask"].shape == (512, 2048) and xs.min() > 1400 and xs.max() < 2000 and 90 < ys.min() < ys.max() < 420


# ---------------------------------------------------------------- 12: the scan


def test_skipped_answers_from_the_parts_as_relative_to_would(monkeypatch):
    root = Path("C:/data/.hidden/ds") if os.name == "nt" else Path("/data/.hidden/ds")
    cases = {"a.png": False, "sub/a.png": False, ".thumbs/a.png": True, "sub/._a.png": True,
             "excluded_by_look/a.png": True, ".rulz_cache/x": True}
    calls = _count(monkeypatch, Path, "relative_to")
    for rel, want in cases.items():
        assert D.skipped(root / rel, root) is want, rel
    assert calls == []
    assert D.skipped(Path(".thumbs/a.png"), Path(".")) and not D.skipped(Path("sub/a.png"), Path("."))
    elsewhere = root.parent / "other"
    assert not D.skipped(elsewhere / ".b" / "a.png", root) and D.skipped(elsewhere / "excluded_by_look" / "a.png", root)
    if os.name == "nt":  # another spelling of the same folder
        assert not D.skipped(Path("c:/DATA/.hidden/ds/a.png"), root) and D.skipped(Path("c:/DATA/.hidden/ds/.t/a.png"), root)


def _scan(ds, **over):
    return D.scan_dataset(TrainConfig(dataset_dir=str(ds), trigger_word="ohwx", resolution=512, **over))


def _dataset(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    for p in _pictures(ds):
        p.with_suffix(".txt").write_text("a photo", encoding="utf-8")
    Image.new("RGBA", (40, 20), (1, 2, 3, 0)).save(ds / "clear.png")
    Image.new("I;16", (40, 20), 700).save(ds / "deep.png")
    return ds


def test_the_scan_opens_a_picture_once_and_names_its_latents_as_before(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    want = {p.name: (D.upright_header(p), D.latent_key(p)) for p in ds.iterdir() if p.suffix in (".png", ".jpg", ".webp")}
    opened = _count(monkeypatch, Image, "open")
    items = _scan(ds)
    assert len(items) == len(want) == len(opened)
    for it in items:
        (w, h, _), key = want[it.image.name]
        assert (it.width, it.height) == D.bucket_size(w, h, TrainConfig(resolution=512), 512)
        assert it.latent_path.name.startswith(D._hash(key) + "_"), it.image.name


def test_the_regularisation_scan_opens_a_picture_once(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    cfg = TrainConfig(dataset_dir=str(ds), reg_dir=str(ds), reg_caption="a woman", resolution=512)
    want = {p.name: D.latent_key(p) for p in ds.iterdir() if p.suffix in (".png", ".jpg", ".webp")}
    opened = _count(monkeypatch, Image, "open")
    items = D.scan_reg(cfg)
    assert len(opened) == len(items) == len(want)
    assert all(it.latent_path.name.startswith(D._hash(want[it.image.name]) + "_") for it in items)


def test_an_unreadable_picture_is_skipped_but_a_colour_tag_that_fails_stops_the_scan(tmp_path, monkeypatch, caplog):
    from rulztrainer import pictures

    ds = _dataset(tmp_path)
    (ds / "broken.jpg").write_bytes(b"no picture")
    with caplog.at_level("WARNING", logger="rulztrainer"):
        assert "broken.jpg" not in {it.image.name for it in _scan(ds)}
    assert "Skipping unreadable image" in caplog.text and "broken.jpg" in caplog.text

    def fails(im):
        raise MemoryError("the profile")

    monkeypatch.setattr(pictures, "colour_tag", fails)
    monkeypatch.setattr(D, "colour_tag", fails, raising=False)
    with pytest.raises(MemoryError, match="the profile"):
        _scan(ds)


# ---------------------------------------------------------------- 13: the dataset check


def test_the_dataset_folder_is_resolved_once_per_look(photos, monkeypatch):
    files = DC.list_images(photos)
    report = {"stamps": {DC.rel_of(photos, p): DC.stamp_of(p) for p in files}}
    assert set(report["stamps"]) == {"p0.png", "p1.png", "p2.png", "sub/p0.png"}
    resolved = _count(monkeypatch, Path, "resolve")
    assert DC.is_stale(report, photos) is False
    assert len(resolved) == len(files) + 1
    _photo(photos / "sub" / "p0.png", (0, 0, 1), age=7)
    assert DC.is_stale(report, photos) is True


def test_a_check_resolves_its_folder_once(photos, monkeypatch):
    for name in ("_make_checker", "_make_face_scorer", "_make_body_scorer"):
        monkeypatch.setattr(DC, name, lambda *a: (_ for _ in ()).throw(RuntimeError("off")))
    resolved = _count(monkeypatch, Path, "resolve")
    report = DC.run_check(photos)
    assert sum(1 for a in resolved if Path(a[0]) == photos) == 1
    assert set(report["stamps"]) == {"p0.png", "p1.png", "p2.png", "sub/p0.png"}


def test_rel_of_a_file_outside_is_its_name(photos, tmp_path):
    out = _photo(tmp_path / "out" / "z.png")
    assert DC.rel_of(photos, out) == "z.png" and DC.rel_in(photos.resolve(), out) is None


# ---------------------------------------------------------------- 15: the files of an average


def _lora(path, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    state = {}
    for n in ("diffusion_model.blocks.0.attn.q", "diffusion_model.blocks.0.proj.qkv"):
        state[f"{n}.lora_A.weight"] = torch.randn(4, 20, generator=g).to(dtype)
        state[f"{n}.lora_B.weight"] = torch.randn(24, 4, generator=g).to(dtype)
    state["diffusion_model.blocks.1.attn.q.lokr_w1"] = torch.randn(2, 2, generator=g).to(dtype)
    state["diffusion_model.blocks.1.attn.q.lokr_w2"] = torch.randn(12, 10, generator=g).to(dtype)
    save_file(state, path)
    return state


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_an_ingredient_is_held_in_its_files_precision(tmp_path, dtype):
    from rulztrainer.lora import parse_comfy_lora

    path = tmp_path / "a.safetensors"
    state = _lora(path, dtype)
    entries, full = S.read_ingredient(path), parse_comfy_lora(state)
    assert set(entries) == set(full) and len(entries) == 5
    for name, e in entries.items():
        assert e[1].dtype == e[2].dtype == dtype, name
        assert e[0] == full[name][0] and e[3] == full[name][3]
        assert torch.equal(S.delta_of(e), S.delta_of(full[name])), name
    qkv = [entries[f"blocks.0.proj.{c}"] for c in "qkv"]
    assert qkv[0][1] is qkv[1][1] is qkv[2][1]  # one down for all three


def test_a_factor_a_half_type_cannot_hold_stays_as_it_is():
    t, nan = torch.tensor([[1.0, 0.1]]), torch.tensor([[float("nan")]])
    one = torch.ones(1, 1)
    got = S._halved({"a": ("lokr", one, t, 1.0), "b": ("lora", t, nan, 1.0)})
    assert got["a"][1].dtype == torch.bfloat16 and got["a"][2] is t and got["b"][1] is t and got["b"][2] is nan


@pytest.mark.parametrize("rank", [0, 4])
def test_the_soup_of_half_precision_files_is_the_same(tmp_path, monkeypatch, rank):
    paths = [tmp_path / f"{i}.safetensors" for i in range(3)]
    for i, p in enumerate(paths):
        state = _lora(p, torch.bfloat16, seed=i)
        save_file({k: v for k, v in state.items() if "lokr" not in k}, p)
    ings = [S.read_ingredient(p) for p in paths]
    full = [{n: (k, a.float(), b.float(), s) for n, (k, a, b, s) in ing.items()} for ing in ings]
    torch.manual_seed(0)
    got, rep = S.cook(ings, [1, 2, 3], rank)
    torch.manual_seed(0)
    want, rep2 = S.cook(full, [1, 2, 3], rank)
    assert rep == rep2 and list(got) == list(want)
    for n in want:
        a, b = got[n].adapter_params(), want[n].adapter_params()
        assert all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in b)
