"""Data set audit, December 2026: the text cache of a text encoder file of the user's own, crops of pictures with a
JSON caption, region maps after SAM 3 comes back, and mistyped caption and crop settings."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

import rulztrainer.dataset as D
import rulztrainer.regions as R
from rulztrainer.config import TrainConfig

# ---------------------------------------------------------------- the text cache follows the text encoder file


def _photo(folder, size=512):
    folder.mkdir()
    Image.new("RGB", (size, size), "red").save(folder / "a.png")
    return folder


def _encode(cfg, value):
    """Scan and cache the captions with an encoder that writes `value`; (prompts encoded, the feature trained on)."""
    items, asked = D.scan_dataset(cfg), []

    def encode(_te, _tok, texts, _length, images=None):
        asked.extend(texts)
        return [torch.full((4, 8), value) for _ in texts]

    D.cache_text(items, cfg, None, None, encode_batch_fn=encode)
    return len(asked), float(load_file(str(items[0].text_path))["embeds"][0, 0])


def test_another_text_encoder_file_is_not_given_the_first_ones_features(tmp_path):
    data = _photo(tmp_path / "set")
    (data / "a.txt").write_text("a woman", encoding="utf-8")
    files = [tmp_path / "tuned_a.safetensors", tmp_path / "tuned_b.safetensors"]
    for f in files:
        f.write_bytes(b"x" * 10)  # the same size: the name tells them apart

    def cfg(f):
        return TrainConfig(model_arch="krea2", dataset_dir=str(data), model_source="files", text_encoder_file=str(f))

    first, feature = _encode(cfg(files[0]), 1.0)
    assert first > 0 and feature == 1.0
    assert _encode(cfg(files[1]), 2.0) == (first, 2.0)
    assert _encode(cfg(files[0]), 3.0) == (0, 1.0)  # its own cache is still there


@pytest.mark.parametrize("arch", ["moss_image", "krea2", "fibo2", "zimage", "flux2_klein", "qwen_image21", "ltx2",
                                  "anima", "pan2", "ideogram4", "wan22_5b", "minimax_h3"])
def test_every_family_with_a_text_encoder_file_tags_its_cache(arch, tmp_path):
    a, b = (TrainConfig(model_arch=arch, model_source="files", cache_dir=str(tmp_path),
                        text_encoder_file=str(tmp_path / f"{n}.safetensors")) for n in "ab")
    assert D.text_cache_path(a, "p") != D.text_cache_path(b, "p")


@pytest.mark.parametrize("arch, name", [("krea2", "qwen3vl_4b_fp8_scaled.safetensors"),
                                        ("flux2_klein", "qwen_3_8b_fp8mixed.safetensors"),
                                        ("ltx2", "gemma_3_12B_it_fp8_scaled.safetensors")])
def test_the_familys_own_encoder_file_keeps_the_cache_made_before(arch, name, tmp_path):
    kw = dict(model_arch=arch, model_source="files", cache_dir=str(tmp_path))
    before_download = D.text_cache_path(TrainConfig(**kw), "p")
    assert D.text_cache_path(TrainConfig(**kw, text_encoder_file=str(tmp_path / name)), "p") == before_download
    left_over = TrainConfig(**{**kw, "model_source": "hf"}, text_encoder_file=str(tmp_path / "tuned.safetensors"))
    assert D.text_cache_path(left_over, "p") == before_download  # (the folder's encoder is read, not the file)


# ---------------------------------------------------------------- crops of a picture with a JSON caption


def _crops(tmp_path, arch, caption, name="a.json", **kw):
    data = _photo(tmp_path / "set", 1500)
    (data / name).write_text(caption, encoding="utf-8")
    cfg = TrainConfig(model_arch=arch, dataset_dir=str(data), trigger_word="zxc", crop_augment="face+bust",
                      resolution=256, crop_skip_cover=1.0, **kw)
    cfg.validate()
    rec = {"bbox": [600, 500, 900, 800], "det": 0.9, "W": 1500, "H": 1500}
    items = D.augment_items(D.scan_dataset(cfg), cfg, {str((data / "a.png").resolve()): rec})
    out = {it.category: it.caption for it in items}
    assert set(out) == {"image", "face_crop", "bust_crop"}
    return out


FIBO = {"short_description": "a woman on a beach", "objects": [{"description": "woman"}], "background_setting": "sea"}


def test_a_fibo_crop_of_a_json_caption_is_still_a_json_caption(tmp_path):
    out = _crops(tmp_path, "fibo2", json.dumps(FIBO))
    face, bust = json.loads(out["face_crop"]), json.loads(out["bust_crop"])
    assert face["short_description"] == "close-up portrait photo of zxc, a woman on a beach"
    assert bust["short_description"] == "head and shoulders photo of zxc, a woman on a beach"
    assert face["objects"] == FIBO["objects"] and face["background_setting"] == "sea"


def test_raw_leaves_the_trigger_out_of_a_json_caption_and_a_fixed_template_replaces_it(tmp_path):
    out = _crops(tmp_path, "fibo2", json.dumps(FIBO), crop_face_caption="{trigger} up close: {raw}",
                 crop_bust_caption="a portrait of {trigger}")
    assert json.loads(out["face_crop"])["short_description"] == "zxc up close: a woman on a beach"
    assert out["bust_crop"] == "a portrait of zxc"


def test_a_plain_fibo_caption_takes_the_template_as_before(tmp_path):
    out = _crops(tmp_path, "fibo2", "a woman", name="a.txt")
    assert out["face_crop"] == "close-up portrait photo of zxc, a woman"


@pytest.mark.parametrize("caption, field", [
    ({"init_frame_visual_description": "a woman", "events": [{"event_description": "she waves"}]},
     lambda c: c["init_frame_visual_description"]),
    ({"subjects_lifecycle": [{"display_name": "woman"}], "events": [{"event_description": "a woman"}]},
     lambda c: c["events"][0]["event_description"])])
def test_a_pan2_crop_of_a_structured_caption_stays_structured(tmp_path, caption, field):
    out = _crops(tmp_path, "pan2", json.dumps(caption), name="a.txt")
    face = json.loads(out["face_crop"])
    assert field(face).startswith("close-up portrait photo of ") and field(face).endswith("a woman")
    assert set(face) >= set(caption)


# ---------------------------------------------------------------- region maps after SAM 3 comes back


class _Sam3:
    """What SilhouetteScorer gives the region maps: person_mask of an object that names its model."""

    def __init__(self, model="facebook/sam3"):
        self.mask_source = f"sam3:{model}"

    def person_mask(self, img):
        m = np.zeros((img.height, img.width), bool)
        m[:, : img.width // 4] = True
        return m


def _hull(img):
    return np.ones((img.height, img.width), bool)


@pytest.fixture
def maps(tmp_path):
    data = _photo(tmp_path / "set")

    def build(fn, **kw):
        cfg = TrainConfig(model_arch="krea2", dataset_dir=str(data), resolution=512, region_weights=True, **kw)
        items = D.scan_dataset(cfg)
        built = sum(R.cache_region_maps(items, cfg, {}, fn).values())
        return built, items[0].region_path
    return build


def test_maps_of_the_landmark_hull_are_built_again_once_sam3_works(maps):
    built, path = maps(_hull)
    hull = R.load_region_map(path).weight
    assert built == 1
    assert maps(_Sam3().person_mask)[0] == 1
    assert not torch.equal(R.load_region_map(path).weight, hull)
    assert maps(_Sam3().person_mask)[0] == 0
    assert maps(_Sam3("me/other").person_mask)[0] == 1  # another sam3_model


def test_sam3_maps_outlive_a_run_where_sam3_does_not_load_but_not_a_change_of_backend(maps):
    maps(_Sam3().person_mask)
    assert maps(_hull)[0] == 0  # the hull only stands in: the better maps stay
    assert maps(_hull, body_backend="mediapipe")[0] == 1  # asked for


def test_maps_from_before_the_source_was_recorded_stay(maps):
    _, path = maps(_hull)
    old = R.load_region_map(path)
    old.mask_source = ""
    R.save_region_map(path, old)
    assert maps(_Sam3().person_mask)[0] == 0


def test_the_sam3_scorer_names_its_model_and_so_does_its_copy():
    from rulztrainer.bodysim import SilhouetteScorer

    sil = object.__new__(SilhouetteScorer)
    sil.torch, sil.threshold, sil.processor = torch, 0.3, object()
    sil.model, sil.mask_source = torch.nn.Linear(1, 1), "sam3:x"
    assert R.mask_source(sil.person_mask) == R.mask_source(sil.clone("cpu").person_mask) == "sam3:x"
    assert R.mask_source(_hull) == R.HULL_MASKS and R.mask_source(None) == ""


# ---------------------------------------------------------------- mistyped settings


@pytest.mark.parametrize("key, value", [("crop_augment", "faces"), ("crop_augment", "bust"), ("max_token_length", 0),
                                        ("max_token_length", -5), ("caption_ext", ""), ("caption_ext", "."),
                                        ("caption_ext", "captions/txt")])
def test_a_mistyped_setting_is_refused_by_name(key, value):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        TrainConfig(model_arch="krea2", dataset_dir="set", **{key: value}).validate()


def test_a_caption_ext_without_its_dot_gets_one():
    for given, used in (("txt", ".txt"), (".caption", ".caption")):
        cfg = TrainConfig(model_arch="krea2", dataset_dir="set", caption_ext=given, crop_augment="Face+Bust")
        cfg.validate()
        assert cfg.caption_ext == used
