"""Ignored areas in training (ignoremask.py): a dataset without any trains exactly as before, a mask follows its photo
through the crop, every training size, the mirroring and the kept cells of background_kept, both loss steps (the
trainer's and the parallel race's) agree, and what this version leaves out says so. The runs are the tiny MOSS model of
test_run_safety on the CPU, its latents written ahead."""
import contextlib
import dataclasses
import io
import logging
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from rulztrainer import archs
from rulztrainer import dataset as D
from rulztrainer import elementboost as EB
from rulztrainer import high_noise as HN
from rulztrainer import ignoremask as IM
from rulztrainer import regions as R
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.losses import apply_loss_mask
from test_run_safety import _job, _status, rig  # noqa: F401  (the tiny run)


def photo(path: Path, size=(256, 256), seed=0, **save) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1] // 8, size[0] // 8, 3), dtype=np.uint8)).resize(size).save(path, **save)
    return path


def paint(root: Path, picture: Path, *boxes, size=None) -> Path:
    """A mask of `picture` with these boxes (x0, y0, x1, y1 of the upright photo) painted over."""
    facts = IM.picture_facts(picture)
    im = Image.new("L", size or facts[1:], 255)
    for box in boxes:
        im.paste(0, box)
    path = IM.mask_path(root, picture.relative_to(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(IM.encode(im, facts))
    return path


def folder(tmp_path, n=3, **kw) -> Path:
    root = tmp_path / "set"
    for i in range(n):
        photo(root / f"{i}.png", seed=i, **kw)
        (root / f"{i}.txt").write_text(f"a photo number {i}", encoding="utf-8")
    return root


def config(root, tmp_path, **kw) -> TrainConfig:
    return TrainConfig(**{**dict(dataset_dir=str(root), output_dir=str(tmp_path / "out"), resolution=256,
                                 min_bucket_side=32, caption_dropout=0.0), **kw})


def by_name(items) -> dict:
    return {it.image.name: it for it in items}


# ---------------------------------------------------------------- the file


def test_a_mask_file_is_a_one_bit_png_beside_the_photos(tmp_path):
    root = folder(tmp_path, 1)
    pic = photo(root / "sub" / "a.b.jpg")
    path = paint(root, pic, (0, 0, 64, 256))
    assert path == root / "ignore_masks" / "sub" / "a.b.jpg.mask"
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "1" and im.size == (256, 256)
        assert im.info["rulz-picture-width"] == "256" and int(im.info["rulz-picture-bytes"]) == pic.stat().st_size
    got = IM.load(root, pic)
    assert got.ignored == pytest.approx(0.25) and IM.picture_of(root, path) == "sub/a.b.jpg"
    assert IM.load(root, root / "0.png") is None and IM.any_masks(root) and IM.files(root) == [path]
    paint(root, pic)  # nothing painted: no mask
    assert IM.load(root, pic) is None


def test_a_replaced_photo_a_broken_file_and_a_link_are_not_used(tmp_path):
    root = folder(tmp_path)
    paint(root, root / "0.png", (0, 0, 128, 256))
    photo(root / "0.png", seed=99)
    with pytest.raises(IM.Outdated):
        IM.load(root, root / "0.png")
    p = paint(root, root / "1.png", (0, 0, 128, 256))
    p.write_bytes(b"not a picture")
    with pytest.raises(IM.MaskError):
        IM.load(root, root / "1.png")
    outside = tmp_path / "outside.mask"
    outside.write_bytes(paint(root, root / "2.png", (0, 0, 128, 256)).read_bytes())
    link = IM.mask_path(root, "2.png")
    link.unlink()
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("no links here")
    with pytest.raises(IM.MaskError, match="leads out"):
        IM.load(root, root / "2.png")


@pytest.mark.parametrize("mode", ["1", "L", "RGB", "RGBA", "P"])
def test_any_kind_of_png_is_read_as_black_and_white(mode):
    im = Image.new("RGBA", (40, 30), (0, 0, 0, 0))  # see-through: trains
    if mode != "RGBA":
        im = Image.new("RGB", (40, 30), "white")
    im.paste((0, 0, 0, 255) if mode == "RGBA" else (0, 0, 0), (0, 0, 20, 30))
    buf = io.BytesIO()
    im.convert(mode).save(buf, "PNG")
    got = IM.check_png(buf.getvalue(), (40, 30))
    assert IM.ignored_share(got) == 0.5 and got.getpixel((0, 0)) == 0 and got.getpixel((39, 0)) == 255
    with pytest.raises(IM.MaskError, match="40 x 30"):
        IM.check_png(buf.getvalue(), (30, 40))


# ---------------------------------------------------------------- the scan


def test_masks_are_never_pictures(tmp_path):
    from rulztrainer import datacheck

    root = folder(tmp_path)
    cfg = config(root, tmp_path)
    before = D.scan_dataset(cfg)
    listed = datacheck.list_images(root)
    paint(root, root / "0.png", (0, 0, 64, 64))
    after = D.scan_dataset(cfg)
    assert [it.image for it in after] == [it.image for it in before] and datacheck.list_images(root) == listed
    assert [(it.latent_path, it.latent_flip_path, it.region_path, it.text_path, it.key) for it in after] == \
        [(it.latent_path, it.latent_flip_path, it.region_path, it.text_path, it.key) for it in before]
    assert [it.ignore_mask is not None for it in after] == [True, False, False]
    assert all(it.loss_mask is None for it in after)


def test_the_log_says_what_happens_to_the_masks(tmp_path, caplog):
    root = folder(tmp_path, 5)
    cfg = config(root, tmp_path)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        D.scan_dataset(cfg)
    assert "ignored" not in caplog.text and "ignore_masks" not in caplog.text
    paint(root, root / "0.png", (0, 0, 64, 256))
    paint(root, root / "1.png", (0, 0, 230, 256))
    paint(root, root / "2.png", (0, 0, 256, 256))
    paint(root, root / "3.png", (0, 0, 64, 256))
    photo(root / "3.png", seed=77)
    paint(root, photo(root / "gone.png"), (0, 0, 9, 9))
    (root / "gone.png").unlink()
    aside = photo(root / "excluded_by_look" / "out.png")
    paint(root, aside, (0, 0, 9, 9))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        items = D.scan_dataset(dataclasses.replace(cfg, id_loss_weight=0.1, element_boost=True, isolation=True))
    assert "3 pictures have ignored areas" in caplog.text
    assert "left out of the identity loss, Element boost and LoRA Isolation's side-by-side pairs" in caplog.text
    assert "more than 75% ignored" in caplog.text and "1.png" in caplog.text
    assert "1 picture(s) are left out" in caplog.text and "2.png" not in by_name(items)
    assert "3.png (the picture was changed after its areas were painted)" in caplog.text
    assert by_name(items)["3.png"].ignore_mask is None
    assert "1 file(s) in ignore_masks belong to no picture" in caplog.text  # (gone.png; not the one set aside)


def test_a_folder_painted_over_completely_says_so(tmp_path):
    root = folder(tmp_path, 2)
    for i in range(2):
        paint(root, root / f"{i}.png", (0, 0, 256, 256))
    with pytest.raises(ValueError, match="painted over completely"):
        D.scan_dataset(config(root, tmp_path))


def test_videos_edit_pairs_and_regularisation_pictures_are_not_masked_and_the_log_says_so(tmp_path, caplog):
    root = folder(tmp_path, 1)
    (root / "clip.mp4").write_bytes(b"x")
    m = IM.mask_path(root, "clip.mp4")
    m.parent.mkdir()
    m.write_bytes(b"x")
    reg = tmp_path / "reg"
    (photo(reg / "r.png")).with_suffix(".txt").write_text("a man", encoding="utf-8")
    paint(reg, reg / "r.png", (0, 0, 64, 64))
    edit = tmp_path / "edit"
    (photo(edit / "e.png")).with_suffix(".txt").write_text("make it red", encoding="utf-8")
    photo(edit / "control" / "e.png", seed=4)
    paint(edit, edit / "e.png", (0, 0, 64, 64))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        D.scan_dataset(config(root, tmp_path))
        items = D.scan_reg(config(root, tmp_path, reg_dir=str(reg)))
        pairs = D.scan_dataset(config("", tmp_path, model_arch="fibo2",
                                      datasets=[{"path": str(edit), "control_dir": "control"}]))
    assert "1 of its video clips have ignored areas" in caplog.text
    assert "1 of its edit pictures have ignored areas" in caplog.text
    assert "Regularisation folder" in caplog.text and "not used for regularisation pictures" in caplog.text
    assert all(it.ignore_mask is None for it in items + pairs) and pairs[0].ref is not None


# ---------------------------------------------------------------- the cells


def test_a_black_corner_lands_on_its_cells_at_two_sizes(tmp_path):
    root = tmp_path / "set"
    pic = photo(root / "a.png", (512, 256))
    paint(root, pic, (0, 0, 128, 64))  # the top left corner
    cfg = config(root, tmp_path, resolutions=[0.0625, 0.25], resolution=512)
    items = [it for it in D.scan_dataset(cfg)]
    assert len({(it.width, it.height) for it in items}) == 2
    for it in items:
        full = D.ignore_cells(it.ignore_mask, it.width, it.height)[0]
        assert full.shape == (it.height // 16, it.width // 16)
        # the reference: the photo itself with that corner painted, through the photo's own fit
        ref = Image.new("RGB", (512, 256), "white")
        ref.paste((0, 0, 0), (0, 0, 128, 64))
        ref.save(tmp_path / "ref.png")
        fit = np.asarray(D.load_image_fit(tmp_path / "ref.png", it.width, it.height).convert("L"), np.float32) / 255
        want = fit.reshape(it.height // 16, 16, it.width // 16, 16).mean((1, 3))
        assert np.abs(full.numpy() - want).max() < 0.05
        assert float(full[0, 0]) == 0.0 and float(full[-1, -1]) == 1.0 and float(full[0, -1]) == 1.0


def test_a_bucket_that_cuts_the_photo_cuts_the_mask_the_same_way(tmp_path):
    root = tmp_path / "set"
    pic = photo(root / "a.png", (512, 256))
    paint(root, pic, (128, 0, 256, 256))
    mask = IM.load(root, pic)
    cells = IM.pooled(mask, 256, 256)[0]  # the middle square: x 128 to 384 of the photo
    assert torch.equal(cells[:, :8], torch.zeros(16, 8)) and torch.equal(cells[:, 8:], torch.ones(16, 8))


def test_a_photo_with_an_exif_turn_is_masked_as_it_is_seen(tmp_path):
    root = tmp_path / "set"
    exif = Image.Exif()
    exif[0x0112] = 6  # turned a quarter: stored 256 x 128, seen 128 x 256
    pic = photo(root / "a.jpg", (256, 128), exif=exif)
    assert IM.picture_facts(pic)[1:] == (128, 256)
    paint(root, pic, (0, 0, 128, 64))
    it = D.scan_dataset(config(root, tmp_path, resolution=176))[0]
    assert it.height > it.width
    cells = D.ignore_cells(it.ignore_mask, it.width, it.height)[0]
    assert float(cells[0].max()) == 0.0 and float(cells[-1].min()) == 1.0


def crops(root, cfg, bbox):
    items = D.scan_dataset(cfg)
    rec = {"W": 512, "H": 512, "bbox": bbox, "det": 0.9}
    return D.augment_items(items, cfg, {str(it.image.resolve()): rec for it in items})


def test_a_face_crop_takes_its_part_of_the_mask(tmp_path, caplog):
    root = tmp_path / "set"
    pic = photo(root / "a.png", (512, 512))
    cfg = config(root, tmp_path, crop_augment="face", crop_augment_min_px=8, crop_face_scale=2.0)
    box = next(it for it in crops(root, cfg, [192, 192, 320, 320]) if it.category == "face_crop").src_box
    assert box == (128, 128, 384, 384)
    paint(root, pic, (0, 0, 192, 512))  # the crop's left quarter
    crop = next(it for it in crops(root, cfg, [192, 192, 320, 320]) if it.category == "face_crop")
    got = D.batch_loss_mask([crop], [False])[0, 0]
    n = got.shape[-1]
    assert torch.equal(got[:, :n // 4], torch.zeros(n, n // 4)) and torch.equal(got[:, n // 4:], torch.ones(n, n - n // 4))
    assert torch.equal(D.batch_loss_mask([crop], [True])[0, 0], got.flip(-1))
    paint(root, pic, (0, 0, 64, 512))  # nothing of it in the crop: a crop like any other
    assert next(it for it in crops(root, cfg, [192, 192, 320, 320]) if it.category == "face_crop").ignore_mask is None
    paint(root, pic, (0, 0, 280, 512))  # more than half of the crop
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert [it.category for it in crops(root, cfg, [192, 192, 320, 320])] == ["image"]
    assert "1 crops left out, as more than half of each is ignored" in caplog.text


# ---------------------------------------------------------------- load_batch


def latents(cfg, items) -> None:
    """Latents whose every cell holds its column number (the mirrored file: mirrored), texts and region maps."""
    for it in items:
        h, w = it.height // 16, it.width // 16
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(sum(map(ord, it.latent_path.name)) % 1000)
        lat = torch.randn(128, h, w)
        lat[0] = torch.arange(w).float()
        save_file({"latent": lat}, str(it.latent_path))
        if it.latent_flip_path:
            save_file({"latent": lat.flip(-1).contiguous()}, str(it.latent_flip_path))
        if it.small_latent_path:
            small = torch.randn(128, it.small_height // 16, it.small_width // 16)
            save_file({"latent": small}, str(it.small_latent_path))
            if it.small_latent_flip_path:
                save_file({"latent": small.flip(-1).contiguous()}, str(it.small_latent_flip_path))
        save_file({"embeds": torch.randn(5, 32).to(torch.bfloat16)}, str(it.text_path))
        if it.region_path is not None:
            weight = torch.full((1, h, w), 0.4)
            weight[:, h // 4:h // 2, w // 4:w // 2] = 1.0
            weight[:, h // 4, w // 4] = 3.0
            R.save_region_map(it.region_path, R.RegionMap(weight / weight.mean(), weight <= 0.4, (
                w // 4, h // 4, w // 4 + 2, h // 4 + 2), [[70.0, 70.0]] * 5, True, torch.full((7, h, w), 40).byte()))


def test_the_mask_is_mirrored_with_the_latent_that_was_picked(tmp_path):
    root = folder(tmp_path)
    paint(root, root / "0.png", (0, 0, 64, 256))
    cfg = config(root, tmp_path, flip_augment=True)
    items = by_name(D.scan_dataset(cfg))
    latents(cfg, items.values())
    batch = [items["0.png"], items["1.png"]]  # a mixed batch: the other picture trains whole
    rng, seen = random.Random(0), set()
    for _ in range(12):
        loaded = D.load_batch(batch, cfg, rng)
        mirrored = bool(loaded[0][0, 0, 0, 0] != 0)
        columns = loaded[0][0, 0]  # the column of the photo each cell shows
        assert torch.equal(loaded.loss_mask[0, 0], (columns >= 4).float())  # columns 0 to 3 are painted over
        assert torch.equal(loaded.loss_mask[1], torch.ones(1, 16, 16))
        carried = D.train_batch(batch, loaded)
        assert list(carried) == batch and D.batch_loss_mask(carried) is loaded.loss_mask
        seen.add(mirrored)
    assert seen == {True, False}
    with pytest.raises(RuntimeError, match="mirrored"):  # never guessed
        D.batch_loss_mask(batch)


def test_without_masks_the_batch_and_its_draws_are_what_they_were(tmp_path, monkeypatch):
    root = folder(tmp_path)
    cfg = config(root, tmp_path, flip_augment=True, region_weights=True)
    items = D.scan_dataset(cfg)
    latents(cfg, items)
    monkeypatch.setattr(IM, "pooled", None)  # nothing of this feature runs
    monkeypatch.setattr(D, "_without_face", None)
    rng, ref = random.Random(5), random.Random(5)
    for _ in range(6):
        batch = [items[0], items[1]]
        loaded = D.load_batch(batch, cfg, rng)
        picked = [ref.random() < 0.5 for _ in batch]  # one draw a picture, as ever
        assert rng.getstate() == ref.getstate()
        for row, it, flipped in zip(loaded[0], batch, picked):
            assert torch.equal(row, load_file(str(it.latent_flip_path if flipped else it.latent_path))["latent"])
        assert loaded.loss_mask is None and loaded[3].trains is None and D.train_batch(batch, loaded) is batch
        assert loaded[3].meta[0].kps and D.batch_loss_mask(batch) is None
        assert loaded[3].watched_parts()[0] is loaded[3].meta[0].parts


def test_the_region_map_of_a_masked_photo(tmp_path):
    """No landmarks (the identity loss leaves the photo out), the person's own cells untouched (background_kept picks its
    tokens with them), the face box only while most of it trains, painted cells out of the prior and the region watch."""
    root = folder(tmp_path)
    paint(root, root / "0.png", (0, 0, 32, 256))  # beside the face (cells 4 to 6)
    paint(root, root / "1.png", (0, 0, 100, 256))  # over it
    cfg = config(root, tmp_path, region_weights=True)
    items = by_name(D.scan_dataset(cfg))
    latents(cfg, items.values())
    regions = D.load_batch([items[f"{i}.png"] for i in range(3)], cfg, random.Random(0))[3]
    beside, over, plain = regions.meta
    assert (beside.kps, over.kps) == (None, None) and plain.kps
    assert beside.face_cells == plain.face_cells and over.face_cells is None
    assert all(rm.has_person for rm in regions.meta) and torch.equal(regions.prior[0], plain.prior)
    assert float(regions.trains[0, 0, :, :2].max()) == 0 and torch.equal(regions.trains[2], torch.ones(1, 16, 16))
    parts = regions.watched_parts()
    assert parts[2] is plain.parts and int(parts[0][:, :, :2].max()) == 0 and torch.equal(
        parts[0][:, :, 2:], beside.parts[:, :, 2:])

    from rulztrainer.idloss import IdentityLoss

    loss = SimpleNamespace(sigma_max=1.0, min_cells=1)
    assert [IdentityLoss.eligible(loss, 0.1, rm) for rm in regions.meta] == [False, False, True]
    big = dataclasses.replace(items["0.png"], width=2048, height=2048)
    boost = TrainConfig(element_boost=True)
    assert EB.gains_for(big, plain, boost, 2.0) is None
    assert EB.gains_for(dataclasses.replace(big, ignore_mask=None), plain, boost, 2.0) is not None


def test_a_region_sweep_reads_only_what_trains(tmp_path, monkeypatch):
    """Painted cells never train: in a sweep's reading they would keep their region's loss high, and steering would push
    that region up on the cells beside them. Training and held-out photos alike, a photo without a mask as it was."""
    from rulztrainer import regionwatch

    root = folder(tmp_path)
    paint(root, root / "0.png", (0, 0, 64, 256))
    paint(root, root / "2.png", (128, 0, 256, 256))
    cfg = config(root, tmp_path, region_weights=True, flip_augment=True, region_sweep_every=1)
    items = by_name(D.scan_dataset(cfg))
    latents(cfg, items.values())
    made = {}
    monkeypatch.setattr(T.regionsweep, "RegionSweep", lambda job_dir, probes, *a, **k: made.update(probes=probes) or
                        SimpleNamespace(probes=probes, sigmas=(0.5,), late=False))
    me = SimpleNamespace(arch=None, batcher=SimpleNamespace(items=[items["0.png"], items["1.png"]]), job_dir=tmp_path,
                         holdout_items=[items["2.png"]], _maps_epoch_steps=lambda copies: (1, 1), _sweep_side=lambda c: None)
    me._sweep_pictures = lambda *a: T.Trainer._sweep_pictures(me, *a)
    assert T.Trainer._make_sweep(me, cfg) is not None
    assert [p["held"] for p in made["probes"]] == [False, False, True]
    first, plain, held = [p["parts"] for p in made["probes"]]
    assert int(first[:, :, :4].max()) == 0 and int(first[:, :, 4:].min()) == 40
    assert int(plain.min()) == 40 and int(held[:, :, 8:].max()) == 0 and int(held[:, :, :8].min()) == 40
    sq = torch.ones(1, 4, 16, 16)
    sq[..., :4] = 100.0  # the painted columns were never learned
    losses, _ = regionwatch.region_losses(sq, [first])
    assert max(losses[0]) == pytest.approx(1.0)


def test_all_black_is_zero_not_nan():
    sq = torch.rand(2, 3, 4, 4, requires_grad=True)
    mask = torch.ones(2, 1, 4, 4)
    mask[0] = 0
    out = apply_loss_mask(sq, mask)
    out.mean().backward()
    assert float(out[0].detach().abs().sum()) == 0 and torch.equal(out[1], sq[1]) and torch.isfinite(sq.grad).all()
    assert float(sq.grad[0].abs().sum()) == 0


# ---------------------------------------------------------------- the training loop


SETUPS = {
    "plain": {},
    "regions": dict(batch_size=2, region_weights=True, region_prior_weight=0.3),
    "kept": dict(region_weights=True, region_prior_weight=0.3, background_kept="half"),
    "small": dict(high_noise_downscale=0.5, high_noise_from=0.0, high_noise_sigma=0.05),
}


def run(cfg, monkeypatch, name="job", masked=(), around=None, **kw):
    """One run of the tiny model over three 256 px photos. masked: the photos with their left quarter painted. around:
    a context manager of (trainer's job) that stands around each batch's forward and backward."""
    root = Path(cfg.dataset_dir)
    for i in range(3):
        if not (root / f"{i}.png").stat().st_size > 5000:
            photo(root / f"{i}.png", seed=i)
            os.utime(root / f"{i}.png", (1e9, 1e9))
        if i in masked:
            paint(root, root / f"{i}.png", (0, 0, 64, 256))
    cfg = dataclasses.replace(cfg, resolution=256, flip_augment=True, job_name=name, **{"steps": 6, **kw})
    items = D.scan_dataset(cfg)
    HN.attach(items, cfg, archs.arch_by_name("moss_image"))
    torch.manual_seed(1)
    latents(cfg, items)
    negative = T.Trainer.negative_prompt(SimpleNamespace(cfg=cfg, arch=archs.arch_by_name("moss_image")))
    for p in (D.dropout_prompt(cfg), *cfg.sample_prompts, negative, cfg.probe_face_prompt):
        path = D.text_cache_path(cfg, p or "")
        if not path.exists():
            save_file({"embeds": torch.randn(5, 32).to(torch.bfloat16)}, str(path))
    seen = []
    with monkeypatch.context() as m:
        m.setattr(T.Trainer, "analyze_dataset", lambda self, its: its)  # (the region maps are written above)
        real = T.Trainer._module_drop

        def drop(self, c, job, k=0, *a):
            seen.append(job)
            inner = real(self, c, job, k, *a)
            if around is None:
                return inner
            stack = contextlib.ExitStack()
            stack.enter_context(inner)
            stack.enter_context(around(job, c))
            return stack

        m.setattr(T.Trainer, "_module_drop", drop)
        T.Trainer(cfg).run()
    st = _status(cfg)
    assert st["stage"] == "finished" and st.get("skipped_steps", 0) == 0, st.get("error")
    return SimpleNamespace(jobs=seen, losses=st["losses"], lora=load_file(str(_job(cfg) / f"{name}.safetensors")))


def same_draws(a, b):
    assert len(a.jobs) == len(b.jobs)
    for x, y in zip(a.jobs, b.jobs):
        assert [it.key for it in x[1]] == [it.key for it in y[1]]
        assert all(torch.equal(x[i], y[i]) for i in (2, 3, 5, 6))  # latents (so the flips), texts, sigmas, noise


@pytest.mark.parametrize("name", list(SETUPS))
def test_no_mask_gives_exactly_the_loss_it_gave(rig, monkeypatch, name):  # noqa: F811
    """With no mask every value of the step is the formula without this feature, to the bit; an unpainted mask is no mask;
    and masks on one photo change no batch, flip, noise level or noise."""
    cfg, _, _ = rig
    kw = SETUPS[name]
    with monkeypatch.context() as m:
        m.setattr(IM, "pooled", None)  # nothing of this feature is reached
        m.setattr(D, "TrainBatch", None)
        m.setattr(T, "apply_loss_mask", None)
        plain = run(cfg, m, "plain", around=lambda job, c: checked(job, c, None), **kw)
    assert all(type(job[1]) is list for job in plain.jobs)
    white = run(cfg, monkeypatch, "white", masked=(), **kw)
    paint(Path(cfg.dataset_dir), Path(cfg.dataset_dir) / "1.png")  # a file with nothing painted
    white2 = run(cfg, monkeypatch, "white2", **kw)
    for other in (white, white2):
        same_draws(plain, other)
        assert other.losses == plain.losses
        assert all(torch.equal(other.lora[k], v) for k, v in plain.lora.items())
    masked = run(cfg, monkeypatch, "masked", masked=(1,), **kw)
    same_draws(plain, masked)
    assert masked.losses != plain.losses


@contextlib.contextmanager
def checked(job, cfg, painted):
    """The trainer's own gradients of a batch against this file's plain formula. painted: the columns of a photo that
    are painted over, by its name (None: no mask at all)."""
    (model, inj, _), batch, lat, emb, mask, sigma, noise, regions, _, n_total = job[:10]
    params = [p for m in inj.values() for p in m.adapter_params().values() if p.requires_grad]
    assert all(p.grad is None or not p.grad.any() for p in params)
    s = sigma.view(-1, 1, 1, 1)
    noisy, target = (1 - s) * lat + s * noise, noise - lat
    keep = getattr(regions, "keep", None)
    call = dict(token_keep=keep) if keep is not None else {}
    args = (noisy.to(torch.bfloat16), sigma * 1000.0, emb, mask)

    def cells(x):  # [B, C, n]: the cells the model ran
        x = x.flatten(2)
        return x if keep is None else x[..., keep]

    def forward():
        return model(*args, **call).float().flatten(2)

    pred = forward()
    sq = (pred - cells(target)).pow(2)
    trains = torch.ones(len(batch), 1, *lat.shape[-2:])
    for i, it in enumerate(batch):
        if painted and it.image.name in painted:
            full = float(it.width // 16)  # (columns of the full-size grid; a small latent has half of them)
            share = lat.shape[-1] / full
            cols = int(painted[it.image.name] * share)
            mirrored = torch.equal(lat[i], load_file(str(
                it.latent_flip_path if share == 1 else it.small_latent_flip_path))["latent"].float())
            trains[i, :, :, slice(lat.shape[-1] - cols, None) if mirrored else slice(0, cols)] = 0.0
    trains = cells(trains)
    if cfg.region_weights:
        w = cells(regions.weight)
        sq = sq * (w if keep is None else w / w.mean((1, 2), keepdim=True).clamp_min(1e-8))
    if painted is not None:
        sq = sq * (trains / trains.mean((1, 2), keepdim=True).clamp_min(1e-6))
    per = sq.mean((1, 2))
    if cfg.region_weights and cfg.region_prior_weight > 0:
        from rulztrainer import lora as L

        L.set_multiplier(inj, 0.0)
        with torch.no_grad():
            base = forward()
        L.set_multiplier(inj, 1.0)
        pm = cells(regions.prior.float()) * trains
        per = per + cfg.region_prior_weight * ((pred - base).pow(2) * pm).sum((1, 2)) / (
            pm.sum((1, 2)) * pred.shape[1]).clamp(min=1)
    weights = archs.get_arch(cfg).loss_weight(cfg, sigma)
    want = torch.autograd.grad((per * weights).mean() / n_total, params)
    assert any(bool(g.any()) for g in want)
    yield
    for p, g in zip(params, want):
        assert torch.allclose(p.grad, g, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("name", list(SETUPS))
def test_painted_cells_are_out_of_the_loss_in_every_setup(rig, monkeypatch, name):  # noqa: F811
    """The trainer's gradients are those of the loss over the unpainted cells alone: at full size, mirrored or not, beside
    whole pictures in a batch, with region weights and the prior, on the kept cells, and on the small latents."""
    cfg, _, _ = rig
    shapes = []

    def around(job, c):
        shapes.append(tuple(job[2].shape[-2:]))
        return checked(job, c, {"0.png": 4, "1.png": 4})

    got = run(cfg, monkeypatch, "masked", masked=(0, 1), around=around, steps=8, **SETUPS[name])
    flips = {bool(job[2][0, 0, 0, 0] != 0) for job in got.jobs if job[1][0].image.name != "2.png"} if name != "small" \
        else {True, False}
    assert flips == {True, False}  # both ways round were trained
    if name == "small":
        assert (8, 8) in shapes
    if name == "kept":
        assert any(job[7].keep is not None and job[7].keep.numel() < 256 for job in got.jobs)


@pytest.mark.parametrize("name", ["plain", "regions"])
def test_the_parallel_race_takes_the_same_loss(rig, monkeypatch, name):  # noqa: F811
    from rulztrainer import race_parallel as RP

    cfg, _, _ = rig

    @contextlib.contextmanager
    def around(job, c):
        params = [p for m in job[0][1].values() for p in m.adapter_params().values() if p.requires_grad]
        ctx = SimpleNamespace(cfg=c, loss_watch=None, look=None, arch=archs.arch_by_name("moss_image"))
        RP._forward_backward((*job[:10], ctx))
        want = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        yield
        for p, g in zip(params, want):
            assert torch.allclose(p.grad, g, rtol=1e-5, atol=1e-8)

    got = run(cfg, monkeypatch, "both", masked=(0, 2), around=around, **SETUPS[name])
    assert any(isinstance(job[1], D.TrainBatch) for job in got.jobs)


def test_a_parallel_races_step_carries_the_mask(tmp_path, monkeypatch):
    """_rp_step wraps the batch it trains, as the trainer's loop does."""
    from rulztrainer import race_parallel as RP

    import test_race_parallel as TRP

    root = folder(tmp_path)
    paint(root, root / "0.png", (0, 0, 64, 256))
    item = D.scan_dataset(config(root, tmp_path, flip_augment=True))[0]
    mask = torch.ones(1, 1, 1, 1)

    def load(batch, cfg, rng):
        out = D.LoadedBatch((torch.randn(1, 4, 1, 1), torch.zeros(1, 2, 3), torch.ones(1, 2).bool(), None))
        out.loss_mask = mask
        return out

    monkeypatch.setattr(D, "load_batch", load)
    monkeypatch.setattr(T, "sample_sigmas", lambda cfg, n, *a, **k: torch.full((n,), 0.5))
    seen = []
    real = RP._forward_backward
    monkeypatch.setattr(RP, "_forward_backward", lambda job: (seen.append(job[1]), real(job))[1])
    fake, (a, *_), _ = TRP._lane_setup(n_replicas=1, ga=1)
    a.state["batch_iter"] = iter(lambda: [item], None)
    lanes = fake._rp_plan([a])
    fake._rp_place(lanes)
    fake._rp_step(lanes)
    assert seen and all(isinstance(b, D.TrainBatch) and b.loss_mask is mask for b in seen)


# ---------------------------------------------------------------- what else reads the photos


def test_a_set_where_every_photo_is_painted_still_trains_small_latents(tmp_path):
    root = folder(tmp_path)
    for i in range(3):
        paint(root, root / f"{i}.png", (0, 0, 64, 256))
    cfg = config(root, tmp_path, high_noise_downscale=0.5)
    items = D.scan_dataset(cfg)
    arch = archs.arch_by_name("moss_image")
    assert all(it.ignore_mask is not None for it in items) and HN.refusal(cfg, arch, items) is None
    assert HN.attach(items, cfg, arch) == 3
    pair = dataclasses.replace(items[0], ignore_mask=None, loss_mask=tmp_path / "m.png", pair_side="left")
    assert not HN.eligible(pair)  # (a pair still trains at full size)
    trains = torch.zeros(1, 1, 16, 16)
    trains[..., 4:] = 1
    regions = D.RegionBatch(torch.ones(1, 1, 16, 16), torch.ones(1, 1, 16, 16).bool(), [], trains=trains)
    small = HN.resize_regions(regions, (8, 8))
    assert torch.equal(small.trains[0, 0], (torch.arange(8) >= 2).float().expand(8, 8))


def test_isolation_pairs_are_made_of_unpainted_photos(tmp_path, monkeypatch, caplog):
    from rulztrainer import isolation as ISO

    root = tmp_path / "gwelt"
    for i in range(3):
        photo(root / f"{i}.png", (96, 128), seed=i)
        (root / f"{i}.txt").write_text(f"a man at a cafe {i}", encoding="utf-8")
    cfg = TrainConfig(datasets=[{"path": str(root), "trigger": "gwelt"}], cache_dir=str(tmp_path / "cache"),
                      isolation=True, isolation_pairs=2, resolutions=[0.25])
    used = []
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: [])
    monkeypatch.setattr(ISO, "build_pairs", lambda s, photos, *a, **k: used.append([p.name for p in photos]) or [])

    def prepare():
        tr = T.Trainer.__new__(T.Trainer)
        tr.face_analysis, tr.isolation = {}, None
        with caplog.at_level(logging.INFO, logger="rulztrainer"):
            tr._isolation_prepare(dataclasses.replace(cfg), D.scan_dataset(cfg))

    prepare()
    assert "ignored areas" not in caplog.text
    paint(root, root / "1.png", (0, 0, 32, 32))
    prepare()
    assert "1 of gwelt's 3 pictures have ignored areas and are left out" in caplog.text
    for i in (0, 2):
        paint(root, root / f"{i}.png", (0, 0, 32, 32))
    prepare()
    assert used == [["0.png", "1.png", "2.png"], ["0.png", "2.png"], []]
    assert "so it gets no side-by-side pairs" in caplog.text


def test_alignment_leaves_masked_photos_out(tmp_path, monkeypatch):
    from rulztrainer import alignment as A

    root = folder(tmp_path, 2)
    paint(root, root / "0.png", (0, 0, 32, 256))
    cfg = config(root, tmp_path, region_weights=True)
    items = D.scan_dataset(cfg)
    latents(cfg, items)
    regions = D.load_batch(items, cfg, random.Random(0))[3]
    got = []
    monkeypatch.setattr(A, "localization_loss", lambda taps, reg, masks: got.append(reg) or (None, 0))
    tr = SimpleNamespace(id_aligner=SimpleNamespace(face=None, body=None))
    T.Trainer._alignment_losses(tr, cfg, None, items, regions, True, False)
    assert [A.subject_mask(rm) is None for rm in got[0].meta] == [True, False]
    T.Trainer._alignment_losses(tr, cfg, None, items[1:], regions, True, False)
    assert got[1] is regions
    assert regions.meta[0].has_person  # the batch's own maps are untouched
