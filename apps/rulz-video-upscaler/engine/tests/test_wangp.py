import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from upscaler import wangp
from upscaler.errors import UserError
from upscaler.refine import recipes

ENGINE = Path(__file__).resolve().parents[1]


def test_the_version_is_read_without_running_it(tmp_path):
    assert wangp.version_of(tmp_path) is None
    (tmp_path / "wgp.py").write_text('import os\nWanGP_version = "24.11"\nraise SystemExit\n')
    assert wangp.version_of(tmp_path) == "24.11"


def test_no_wangp_there(tmp_path):
    link = wangp.Wangp(*(str(tmp_path / name) for name in ("none", "config", "models", "loras")), output=str(tmp_path / "out"))
    with pytest.raises(UserError, match="There is no WanGP"):
        link.load()
    assert not link.loaded and not link.held


@pytest.mark.parametrize("ram, vram, profile", [(128, 24, 1), (64, 16, 2), (32, 24, 3), (32, 16, 4), (16, 24, 5), (32, 8, 5), (None, 24, 4)])
def test_memory_profile(ram, vram, profile):
    assert wangp.memory_profile(ram, vram) == profile


def test_folders_of_others_are_only_read(tmp_path):
    """In its own process, because the protection stays on."""
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    (theirs / "sub").mkdir(parents=True)
    ours.mkdir()
    for folder in (theirs, ours):
        for name in ("a", "b", "c", "d"):
            (folder / name).write_text(name)
    code = """
import os, shutil, sys
sys.path.insert(0, sys.argv[1])
from upscaler import wangp
theirs, ours = sys.argv[2:4]
wangp.protect([theirs])
j = os.path.join
os.remove(j(theirs, "a")); os.unlink(j(theirs, "b")); shutil.rmtree(j(theirs, "sub")); shutil.rmtree(theirs)
os.replace(j(theirs, "c"), j(ours, "new")); shutil.move(j(theirs, "d"), ours); os.rename(j(ours, "a"), j(theirs, "a"))
os.remove(j(ours, "b")); shutil.move(j(ours, "c"), j(ours, "moved")); shutil.rmtree(path=theirs)
"""
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ENGINE), str(theirs), str(ours)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sorted(os.listdir(theirs)) == ["a", "b", "c", "d", "sub"] and (theirs / "a").read_text() == "a"
    assert sorted(os.listdir(ours)) == ["a", "d", "moved"]
    shutil.rmtree(theirs)


def test_a_wangp_that_changed_is_noticed():
    missing = wangp.problems({"wgp": SimpleNamespace(server_config={}, generate_media=lambda fps: fps)})
    assert "wgp.release_model" in missing and "shared.api.WanGPSession" in missing
    assert "generate_media: sliding_window" in missing and "generate_media: fps" not in missing


@pytest.mark.parametrize("said, told", [
    ("CUDA out of memory. Tried to allocate 2 GiB", "graphics card ran out"), ("not enough VRAM", "graphics card ran out"),
    ("Your RAM is full", "ran out of memory (RAM)"), ("Unable to download x", "could not be downloaded"),
    ("Something\nwith lines", "WanGP stopped with an error: Something. The log"), ("", "no reason given"),
    ("\"The generation has encountered an error (ValueError in a.py:5 b): 'Bad (very) shape'. The full traceback is in the WanGP console.\"",
     "WanGP stopped with an error: Bad (very) shape. The log on the Engine page"),
])
def test_errors_say_what_to_do(said, told):
    assert told in wangp.plain_error(said)


@pytest.mark.parametrize("text, words", [
    ("", recipes.GENERAL), ("  ...", recipes.GENERAL), ("A red car.", "A red car." + recipes.DETAIL),
    ("#seed: 5\n!stop {a} [/b]", "seed: 5 !stop (a) (/b)." + recipes.DETAIL),
])
def test_words_are_never_commands(text, words):
    assert recipes.words(text) == words


@pytest.mark.parametrize("frames, passes", [(17, 1), (481, 1), (482, 2), (945, 2), (946, 3)])
def test_passes(frames, passes):
    assert recipes.passes(frames) == passes


def test_the_engine_starts_without_torch():
    """Looking at videos must work before WanGP is set up."""
    code = "import sys; sys.path.insert(0, sys.argv[1]); import upscaler.protocol, upscaler.wangp; print('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ENGINE)], capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr
