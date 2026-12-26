"""NaN and infinity: never written into a cache file (the error names the picture), and a step left out for them names
the pictures it trained on, in a normal run and in a parallel race."""
import logging
import types
from pathlib import Path

import pytest
import torch
from PIL import Image

from rulztrainer import dataset as D
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from test_race_parallel import _break_loss, _count_bad_steps, _lane_setup, stubbed  # noqa: F401
from test_run_safety import _go, rig  # noqa: F401


class _Vae:
    device = "cpu"


def _item(tmp_path, name):
    img = tmp_path / f"{name}.png"
    Image.new("RGB", (32, 32), (90, 20, 10)).save(img)
    return D.Item(image=img, caption=f"a photo of {name}", width=32, height=32,
                  latent_path=tmp_path / f"{name}.safetensors", latent_flip_path=None,
                  text_path=tmp_path / f"{name}_text.safetensors")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_latent_that_is_not_finite_is_not_cached(tmp_path, monkeypatch, value):
    def encode_images(v, t):
        out = torch.zeros(1, 4, 2, 2)
        out[0, 1, 0, 1] = value
        return out

    monkeypatch.setattr(D, "get_arch", lambda cfg: types.SimpleNamespace(encode_images=encode_images, video_fps=24.0))
    it = _item(tmp_path, "bad")
    with pytest.raises(ValueError, match="bad.png"):
        D.cache_latents([it], TrainConfig(), _Vae())
    assert not it.latent_path.exists()


def test_the_flipped_latent_and_the_control_pictures_are_checked_too(tmp_path, monkeypatch):
    calls = []

    def encode_images(v, t):  # (in this order: the latent, the flipped one, the control picture's)
        calls.append(1)
        return torch.full((1, 4, 2, 2), float("nan") if len(calls) == broken else 1.0)

    monkeypatch.setattr(D, "get_arch", lambda cfg: types.SimpleNamespace(encode_images=encode_images, video_fps=24.0))
    for broken, named, kind in ((2, "set.png", "_flip"), (3, "before.png", "_ref")):
        calls.clear()
        it = _item(tmp_path, "set")
        Image.new("RGB", (32, 32)).save(tmp_path / "before.png")
        it.latent_flip_path, it.ref = tmp_path / f"{broken}_flip.safetensors", tmp_path / "before.png"
        it.latent_path, it.ref_latent_path = tmp_path / f"{broken}.safetensors", tmp_path / f"{broken}_ref.safetensors"
        with pytest.raises(ValueError, match=named):
            D.cache_latents([it], TrainConfig(), _Vae())
        assert it.latent_path.exists() and not (tmp_path / f"{broken}{kind}.safetensors").exists()


def test_text_features_that_are_not_finite_are_not_cached(tmp_path, monkeypatch):
    cfg = TrainConfig(output_dir=str(tmp_path / "out"), dataset_dir=str(tmp_path))
    (cfg.resolved_cache_dir() / "text").mkdir(parents=True)
    items = [_item(tmp_path, "good"), _item(tmp_path, "bad")]

    def encode(te, tok, texts, length):
        return [torch.full((3, 4), float("nan") if "bad" in t else 1.0) for t in texts]

    with pytest.raises(ValueError, match="bad.png"):
        D.cache_text(items, cfg, None, None, encode_batch_fn=encode, batch_size=1)
    assert not items[1].text_path.exists()


def test_a_step_left_out_names_its_pictures(rig, caplog, monkeypatch):  # noqa: F811
    cfg, faults, _ = rig
    faults[3] = "nan"
    seen = []
    real = T.load_batch
    monkeypatch.setattr(T, "load_batch",
                        lambda batch, *a, **k: (seen.append(batch[0].image.name), real(batch, *a, **k))[1])
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        _go(cfg)
    line = next(r.getMessage() for r in caplog.records if "left out" in r.getMessage())
    assert line.startswith("Step 3 left out") and line.endswith(f"trained on: {seen[2]}")


def test_only_the_batches_that_broke_are_named_and_only_a_few_pictures():
    def jobs(*batches):
        return [(None, [types.SimpleNamespace(key=str(Path("set") / name)) for name in b]) for b in batches]

    def done(*losses):
        return [((loss, None, None), 0.1, 16) for loss in losses]

    two = [jobs(["a.png"], ["b.png", "c.png#face_crop"]), jobs(["d.png"])]  # two model copies
    assert T.bad_step_pictures(two, [done(1.0, float("nan")), done(2.0)]) == "b.png, c.png#face_crop"
    assert T.bad_step_pictures(two, [done(1.0, 1.0), done(2.0)]) == "a.png, b.png, c.png#face_crop, d.png"
    many = [jobs([f"{i}.png" for i in range(7)], ["0.png"])]
    assert T.bad_step_pictures(many, [done(float("inf"), float("nan"))]) == "0.png, 1.png, 2.png, 3.png and 3 more"


def test_a_parallel_race_names_the_pictures_of_a_step_left_out(stubbed, monkeypatch, caplog):  # noqa: F811
    fake, (a, _, _), _ = _lane_setup()
    _count_bad_steps(fake)
    lanes = fake._rp_plan([a])
    fake._rp_place(lanes)
    _break_loss(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        fake._rp_step(lanes)
    line = next(r.getMessage() for r in caplog.records if "left out" in r.getMessage())
    assert line.startswith("Step 1 left out") and line.endswith("trained on: k"), line
