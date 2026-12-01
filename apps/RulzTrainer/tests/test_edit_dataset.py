import dataclasses
import json
import random

import pytest
import torch
from PIL import Image

from rulztrainer import dataset as D
from rulztrainer import datacheck
from rulztrainer.config import TrainConfig


def picture(path, colour=(20, 40, 60)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), colour).save(path)
    return path


def config(root, arch="fibo2"):
    return TrainConfig(model_arch=arch, datasets=[{"path": str(root), "control_dir": "control"}],
                       resolution=64, flip_augment=True)


def test_pairing_and_exclusions(tmp_path):
    target = picture(tmp_path / "sub" / "photo.png")
    ref = picture(tmp_path / "control" / "sub" / "photo.jpg")
    picture(tmp_path / "control" / "orphan.png")
    cfg = config(tmp_path)
    cfg.validate()
    items = D.scan_dataset(cfg)
    assert len(items) == 1 and items[0].image == target and items[0].ref == ref
    assert items[0].latent_flip_path is None and items[0].model_tokens == 2 * items[0].tokens
    assert D.augment_items(items, dataclasses.replace(cfg, crop_augment="face"), {}) == items
    assert datacheck.list_images(tmp_path, [tmp_path / "control"]) == [target]
    target.with_suffix(".txt").write_text("a subject", encoding="utf-8")
    reg = D.scan_reg(dataclasses.replace(cfg, reg_dir=str(tmp_path)))
    assert len(reg) == 1 and reg[0].reg and reg[0].ref is None
    picture(tmp_path / "sub" / "missing.png")
    with pytest.raises(ValueError, match="missing.png"):
        D.scan_dataset(cfg)
    (tmp_path / "sub" / "missing.png").unlink()
    picture(tmp_path / "control" / "sub" / "photo.png")
    with pytest.raises(ValueError, match="Multiple control"):
        D.scan_dataset(cfg)


@pytest.mark.parametrize("control", ["..", "../elsewhere", ".", "ABSOLUTE"])
def test_a_control_folder_outside_the_dataset_is_refused(tmp_path, control):
    root = tmp_path / "set"
    picture(root / "photo.png")
    picture(tmp_path / "elsewhere" / "photo.png")
    if control == "ABSOLUTE":
        control = str(tmp_path / "elsewhere")
    cfg = TrainConfig(model_arch="fibo2", datasets=[{"path": str(root), "control_dir": control}], resolution=64)
    with pytest.raises(ValueError, match="subfolder of the dataset folder"):
        D.scan_dataset(cfg)
    with pytest.raises(ValueError, match="subfolder of the dataset folder"):
        cfg.validate()


def test_cache_keys_and_batch_separation(tmp_path):
    picture(tmp_path / "a.png")
    ref = picture(tmp_path / "control" / "a.png")
    cfg = config(tmp_path)
    item = D.scan_dataset(cfg)[0]
    assert item.text_path != D.text_cache_path(cfg, item.caption)
    assert item.text_path != D.edit_text_cache_path(cfg, item.caption, ref, item.width + 16, item.height)
    other = picture(tmp_path / "control" / "other.png")
    assert item.text_path != D.edit_text_cache_path(cfg, item.caption, other, item.width, item.height)
    assert item.text_path != D.edit_text_cache_path(cfg, item.caption + "x", ref, item.width, item.height)
    assert item.ref_latent_path != D.scan_dataset(dataclasses.replace(cfg, resolution=128))[0].ref_latent_path
    old = item.ref_latent_path
    picture(ref, (200, 30, 20))
    assert D.scan_dataset(cfg)[0].ref_latent_path != old
    plain = dataclasses.replace(item, ref=None, ref_latent_path=None)
    assert all(len({it.ref is not None for it in batch}) == 1 for batch in D.BucketBatcher([item, plain], 2, 0).epoch())


def test_reference_latent_and_batch(tmp_path, monkeypatch):
    picture(tmp_path / "a.png")
    picture(tmp_path / "control" / "a.png", (200, 0, 0))
    cfg = config(tmp_path)
    item = D.scan_dataset(cfg)[0]
    arch = D.get_arch(cfg)
    monkeypatch.setattr(arch, "encode_images", lambda vae, images: images[:, :1, ::16, ::16].repeat(1, 128, 1, 1))
    vae = type("VAE", (), {"device": "cpu"})()
    D.cache_latents([item], cfg, vae)
    assert item.ref_latent_path.is_file() and D.latents_todo([item], cfg) == []
    D.cache_text([item], cfg, None, None,
                 encode_batch_fn=lambda te, tok, texts, n, **kw: [torch.ones(1, 2) for _ in texts])
    loaded = D.load_batch([item], cfg, random.Random(0))
    assert len(loaded) == 4 and loaded.ref_latents.shape == (1, 128, item.height // 16, item.width // 16)


def test_text_images_and_oom(tmp_path):
    for name, colour in [("a", (10, 0, 0)), ("b", (20, 0, 0))]:
        picture(tmp_path / f"{name}.png")
        picture(tmp_path / "control" / f"{name}.png", colour)
        (tmp_path / f"{name}.txt").write_text(name, encoding="utf-8")
    cfg = config(tmp_path)
    items = D.scan_dataset(cfg)
    calls = []
    def encode(te, tok, texts, length, images=None):
        if images and len(images) > 1:
            raise torch.OutOfMemoryError()
        calls.extend((text, image.getpixel((0, 0))[0]) for text, image in zip(texts, images or []))
        return [torch.ones(1, 2) for _ in texts]
    D.cache_text(items, cfg, None, None, encode_batch_fn=encode)
    assert dict(calls) == {items[0].caption: 10, items[1].caption: 20}
    assert D.text_jobs(items, cfg)[0] == {}


def test_old_config_and_unsupported_arch(tmp_path):
    cfg = TrainConfig.from_dict({"dataset_dir": str(tmp_path)})
    assert cfg.dataset_specs()[0].control_dir == ""
    edit = config(tmp_path)
    assert TrainConfig.from_dict(edit.to_dict()).dataset_specs()[0].control_dir == "control"
    with pytest.raises(ValueError, match="only supported for FIBO"):
        D.scan_dataset(config(tmp_path, "moss_image"))
    with pytest.raises(ValueError, match="only supported for FIBO"):
        config(tmp_path, "moss_image").validate()


def test_single_encoder_receives_edit_image(tmp_path):
    picture(tmp_path / "a.png")
    picture(tmp_path / "control" / "a.png", (123, 0, 0))
    cfg = config(tmp_path)
    item = D.scan_dataset(cfg)[0]
    calls = []
    def fake(te, tok, text, length, image=None):
        if image is not None:
            calls.append(image.getpixel((0, 0))[0])
        return torch.ones(1, 2)
    D.cache_text([item], cfg, None, None, encode_fn=fake)
    assert calls == [123]


def test_edit_json_preserves_structure_and_adds_trigger(tmp_path):
    image = picture(tmp_path / "a.png")
    original = {"structured_caption": {"short_description": "a cat", "text_render": []},
                "edit_instruction": "recolor"}
    image.with_suffix(".json").write_text(json.dumps(original), encoding="utf-8")
    result = json.loads(D.read_caption(image, config(tmp_path), "sks", edit=True))
    assert result == {**original, "edit_instruction": "sks, recolor"}
    # a picture of a plain (non-edit) dataset: the JSON caption is cleaned as before, whatever keys it has
    assert D.read_caption(image, config(tmp_path), "sks") != D.read_caption(image, config(tmp_path), "sks", edit=True)
    # an edit_instruction that is not text is not treated as an instruction
    image.with_suffix(".json").write_text(json.dumps({"edit_instruction": None, "short_description": "x"}),
                                          encoding="utf-8")
    assert "None" not in D.read_caption(image, config(tmp_path), "sks", edit=True)


def test_mixed_reference_batch_is_refused(tmp_path):
    picture(tmp_path / "a.png")
    picture(tmp_path / "control" / "a.png")
    cfg = config(tmp_path)
    item = D.scan_dataset(cfg)[0]
    with pytest.raises(ValueError, match="mix items"):
        D.load_batch([item, dataclasses.replace(item, ref=None)], cfg, random.Random(0))


def test_scan_reg_ignores_invalid_control_exclusion(tmp_path):
    image = picture(tmp_path / "a.png")
    image.with_suffix(".txt").write_text("a cat", encoding="utf-8")
    cfg = dataclasses.replace(config(tmp_path), reg_dir=str(tmp_path),
                              datasets=[{"path": str(tmp_path), "control_dir": ".."}])
    assert len(D.scan_reg(cfg)) == 1


def test_load_report_excludes_control_from_staleness(tmp_path):
    target = picture(tmp_path / "a.png")
    picture(tmp_path / "control" / "a.png")
    cache = tmp_path / datacheck.CACHE_DIR
    cache.mkdir()
    report = {"version": datacheck.VERSION, "stamps": {"a.png": datacheck.stamp_of(target)}}
    (cache / datacheck.REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")
    assert datacheck.load_report(tmp_path, exclude_dirs=[tmp_path / "control"])["stale"] is False
