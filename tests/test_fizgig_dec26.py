"""After Fizgig's December 2026 changes (4.154.0): {trigger} in the sample prompts, AVIF pictures in a dataset, and
the v2 Ideogram 4.6 training adapter as the default."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import config as C  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import sampleprompts as SP  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.pictures import AVIF_EXTS  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402


# ---------------------------------------------------------------- {trigger} in the sample prompts

@pytest.mark.parametrize("line, word, want", [
    ("a photo of {trigger}", "ohwx", "a photo of ohwx"),
    ("{trigger}, a woman --seed 7", "ohwx", "ohwx, a woman --seed 7"),  # the flags stay as written
    ("{trigger} and {trigger}", "  sks   man ", "sks man and sks man"),
    ("{trigger}, a photo of a woman", "", "a photo of a woman"),  # no word: the placeholder and its comma go
    ("a photo of a woman, {trigger}", "", "a photo of a woman"),
    ("a photo of {trigger} smiling --seed 3", "", "a photo of smiling --seed 3"),
    ("  a plain prompt  ", "", "  a plain prompt  "),  # no placeholder: exactly as written (same text-cache key)
    ("a photo --n {trigger}", "", "a photo --n {trigger}"),  # only the prompt text is read, never a flag
])
def test_fill_trigger(line, word, want):
    assert SP.fill_trigger(line, word) == want


def test_caption_trigger_is_the_first_word_of_the_first_caption():
    assert SP.caption_trigger(["", "  ", "ohwx, a woman", "sks"]) == "ohwx"
    assert SP.caption_trigger(["ohwx. a woman"]) == "ohwx"
    assert SP.caption_trigger(["", None]) == ""


def _trainer(cfg):
    tr = Trainer.__new__(Trainer)
    tr.race_base, tr.race_rows = None, None
    return tr


def _items(*captions):
    return [SimpleNamespace(caption=c, category="image") for c in captions]


def test_run_start_fills_the_trigger_word(tmp_path):
    cfg = TrainConfig(dataset_dir=str(tmp_path), trigger_word="ohwx", sample_prompts=["{trigger}, a woman", "a cat"])
    _trainer(cfg)._fill_sample_trigger(cfg, _items("zzz, a woman"))
    assert cfg.sample_prompts == ["ohwx, a woman", "a cat"]


def test_run_start_falls_back_to_the_first_caption_word_then_to_nothing(tmp_path):
    cfg = TrainConfig(dataset_dir=str(tmp_path), sample_prompts=["{trigger}, a woman --seed 4"])
    _trainer(cfg)._fill_sample_trigger(cfg, [SimpleNamespace(caption="pair", category="pair")] + _items("sks, a man"))
    assert cfg.sample_prompts == ["sks, a woman --seed 4"]
    cfg = TrainConfig(dataset_dir=str(tmp_path), sample_prompts=["{trigger}, a woman"])
    _trainer(cfg)._fill_sample_trigger(cfg, _items(""))
    assert cfg.sample_prompts == ["a woman"]


def test_run_start_fills_a_races_configurations_too(tmp_path):
    cfg = TrainConfig(dataset_dir=str(tmp_path), trigger_word="ohwx", sample_prompts=["{trigger}"])
    row = TrainConfig(dataset_dir=str(tmp_path), trigger_word="ohwx", sample_prompts=["{trigger}"])
    tr = _trainer(cfg)
    tr.race_base, tr.race_rows = cfg, [("a", row, {})]
    tr._fill_sample_trigger(cfg, [])
    assert cfg.sample_prompts == row.sample_prompts == ["ohwx"]


# ---------------------------------------------------------------- AVIF pictures

@pytest.mark.skipif(not AVIF_EXTS, reason="this Pillow has no AVIF codec")
def test_an_avif_picture_trains(tmp_path):
    Image.new("RGB", (64, 64), (200, 30, 30)).save(tmp_path / "a.avif")
    (tmp_path / "a.txt").write_text("a red square", encoding="utf-8")
    assert ".avif" in D.IMAGE_EXTS
    items = D.scan_dataset(TrainConfig(dataset_dir=str(tmp_path), min_bucket_side=64, trigger_word="ohwx"))
    assert [Path(it.image).name for it in items] == ["a.avif"] and "red square" in items[0].caption


def test_avif_is_left_out_without_the_codec():
    from rulztrainer import datacheck, facesim, score_folders

    for exts in (D.IMAGE_EXTS, datacheck.IMAGE_EXTS, facesim.IMAGE_EXTS, score_folders.IMAGE_EXTS):
        assert (".avif" in exts) == bool(AVIF_EXTS)


# ---------------------------------------------------------------- the Ideogram 4.6 adapter

def test_ideogram46_adapter_is_fizgigs_v2():
    assert C.training_adapter_for("ideogram46") == ("ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                                                    "fizgig_ideogram_4.6_training_adapter_v2.safetensors")
