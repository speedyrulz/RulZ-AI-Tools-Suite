"""Sample prompt lines with flags (sampleprompts.py): the text without them, a prompt's own seed (--seed N, --seed=N,
kohya's --d N), the seed of each job with and without Walk seed, and the places that read the text never see a flag."""
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import sampleprompts as SP  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402

from test_edit_training import _edit_trainer  # noqa: E402
from test_isolation import _strangers  # noqa: E402


@pytest.mark.parametrize("line, want", [
    ("a photo of ohwx --seed 77", ("a photo of ohwx", 77)),
    ("a photo of ohwx --seed=77", ("a photo of ohwx", 77)),
    ("a photo of ohwx --seed = 77", ("a photo of ohwx", 77)),
    ("a photo of ohwx --d 77", ("a photo of ohwx", 77)),
    ("a photo of ohwx   --SEED 0  ", ("a photo of ohwx", 0)),
    ("a photo of ohwx", ("a photo of ohwx", None)),
    ("  a photo of ohwx  ", ("  a photo of ohwx  ", None)),  # no flag: exactly as written (same text-cache key)
    ("", ("", None)),
    ("a photo --n blurry --w 512 --seed 5 --steps 20", ("a photo", 5)),  # other flags dropped, the seed found
    ("a photo --n blurry --w 512", ("a photo", None)),  # an unknown flag is dropped, no seed
    ("a photo --cfg 4 --d 9 --seed 3", ("a photo", 9)),  # the first seed flag wins
    ("a photo --seed abc", ("a photo", None)),  # not a number: no seed
    ("a photo --seed -4", ("a photo", None)),
    ("a cat -- happy", ("a cat -- happy", None)),  # a "--" no letter follows is part of the sentence
    ("a cat -- happy --seed 8", ("a cat -- happy", 8)),
    ("a --- b, c--d, e -- f", ("a --- b, c--d, e -- f", None)),
])
def test_split_line(line, want):
    assert SP.split_line(line) == want
    assert SP.prompt_text(line) == want[0]


def test_texts_and_map_text_keep_the_flags_out_and_in():
    lines = ["ohwx at the beach --seed 77", "a plain one", "x --d 3 --n bad"]
    assert SP.texts(lines) == ["ohwx at the beach", "a plain one", "x"]
    assert SP.map_text(lines[0], str.upper) == "OHWX AT THE BEACH --seed 77"  # the line stays a line with its flags
    assert SP.split_line(SP.map_text(lines[0], str.upper)) == ("OHWX AT THE BEACH", 77)
    assert SP.map_text(lines[1], str.upper) == "A PLAIN ONE"


def test_seed_for_each_prompt():
    lines = ["a", "b --seed 77", "c", "d --d 5"]
    assert SP.seeds(lines, 42, True) == [42, 77, 44, 5]  # the others keep the seed they had without the flags
    assert SP.seeds(lines, 42, False) == [42, 77, 42, 5]
    assert SP.seeds(["x", "y"], 42, True) == [42, 43]  # no own seed: today's seeds exactly
    assert SP.seeds(["x", "y"], 42, False) == [42, 42]
    assert SP.seed_for(3, None, 10, True) == 13 and SP.seed_for(3, 0, 10, True) == 0


@pytest.mark.parametrize("walk", [True, False])
def test_sample_jobs_use_the_prompts_own_seed(tmp_path, walk):
    lines = ["with ohwx --seed 77", "without", "with ohwx again --d 12", "last"]
    trainer = _edit_trainer(tmp_path, prompts=lines)
    trainer.cfg.sample_walk_seed = walk
    trainer.edit_pairs = []
    jobs = trainer._sample_jobs(5)
    assert [j.prompt for j in jobs] == ["with ohwx", "without", "with ohwx again", "last"]  # no flag reaches the text
    assert [j.shown for j in jobs] == [j.prompt for j in jobs]
    assert [j.seed for j in jobs] == ([77, 8, 12, 10] if walk else [77, 7, 12, 7])  # sample_seed is 7 here
    assert trainer._sample_prompts_seeds() == list(zip([j.prompt for j in jobs], [j.seed for j in jobs]))
    assert trainer.cfg.sample_prompts == lines  # the config keeps the lines as written


def test_a_config_without_flags_renders_on_the_same_seeds_as_before(tmp_path):
    trainer = _edit_trainer(tmp_path, prompts=["a", "b", "c"])
    trainer.edit_pairs = []
    assert [j.seed for j in trainer._sample_jobs(0)] == [7, 8, 9]
    trainer.cfg.sample_walk_seed = False
    assert [j.seed for j in trainer._sample_jobs(0)] == [7, 7, 7]


def test_isolation_fuses_the_text_and_the_text_cache_never_sees_the_flag(tmp_path, monkeypatch):
    from rulztrainer import isolation as ISO

    roots = {}
    for name, trig, n in (("anna", "zwx", 2), ("gwelt", "gwelt", 2)):
        root = tmp_path / name
        root.mkdir()
        for i in range(n):
            Image.new("RGB", (96, 128), (10 * i, 90, 140)).save(root / f"{i}.png")
            (root / f"{i}.txt").write_text(f"a {'woman' if name == 'anna' else 'man'} at a cafe {i}", encoding="utf-8")
        roots[name] = root
    cfg = TrainConfig(datasets=[{"path": str(roots["anna"]), "trigger": "zwx"},
                                {"path": str(roots["gwelt"]), "trigger": "gwelt"}],
                      cache_dir=str(tmp_path / "cache"), isolation=True, isolation_pairs=0, resolutions=[0.25],
                      sample_prompts=["gwelt at the beach --seed 77", "zwx and gwelt --d 5", "zwx alone"])
    items = D.scan_dataset(cfg)
    people = _strangers(tmp_path)
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: people)
    tr = Trainer.__new__(Trainer)
    tr.face_analysis, tr.isolation = {}, None
    tr._isolation_prepare(cfg, items)
    # the words are fused in the text only; the line keeps its flag, so its seed still holds
    assert cfg.sample_prompts == ["gweltman at the beach --seed 77", "zwxwoman and gweltman --d 5", "zwxwoman alone"]
    assert SP.texts(cfg.sample_prompts) == ["gweltman at the beach", "zwxwoman and gweltman", "zwxwoman alone"]
    assert [s for _, s in (SP.split_line(x) for x in cfg.sample_prompts)] == [77, 5, None]
    # the text cache: prepare_cache works out which texts to encode; none of them holds a flag
    from rulztrainer import trainer as T

    class Stop(Exception):
        pass

    asked = []
    here = tmp_path / "exists.safetensors"
    here.write_bytes(b"")
    monkeypatch.setattr(T, "dropout_text_path", lambda c: here)
    monkeypatch.setattr(T, "text_cache_path", lambda c, text: asked.append(text) or here)
    tr.cfg, tr.arch = cfg, type("A", (), {"supports_video": False, "preview_negative": lambda self, cfg, frames=1: "bad"})()
    tr.status, tr.race_rows = None, None

    def stop(_cfg):
        raise Stop

    tr._setup_reference_images = stop
    monkeypatch.setattr(Trainer, "_samples_on", lambda self: True)
    monkeypatch.setattr(Trainer, "_trigger_off_prompts", lambda self, c, it: [])
    with pytest.raises(Stop):
        tr.prepare_cache([])
    assert asked[:3] == ["gweltman at the beach", "zwxwoman and gweltman", "zwxwoman alone"]
    assert not any("--" in t for t in asked)
