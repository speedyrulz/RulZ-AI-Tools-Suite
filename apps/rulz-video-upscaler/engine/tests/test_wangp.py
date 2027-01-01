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


def test_loras_the_person_has_are_lent_to_the_own_folder(tmp_path, monkeypatch):
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    (theirs / "ltx2").mkdir(parents=True)
    ours.mkdir()
    link = wangp.Wangp(loras=str(ours), shared_loras=str(theirs))
    link.wgp = SimpleNamespace(get_lora_dir=lambda model: str(ours / "ltx2"), get_lora_local_path=lambda folder, url: os.path.join(folder, os.path.basename(url)))
    assert not link._lora_file(recipes.REFINE_LORA).exists()  # nobody has it: it is downloaded
    for url in (recipes.REFINE_LORA, recipes.HDR_LORA):
        (theirs / "ltx2" / os.path.basename(url)).write_text(url)
    lent = link._lora_file(recipes.REFINE_LORA)
    assert lent.parent == ours / "ltx2" and lent.samefile(theirs / "ltx2" / lent.name)

    def another_drive(*args):
        raise OSError("another drive")
    monkeypatch.setattr(os, "link", another_drive)
    copied = link._lora_file(recipes.HDR_LORA)
    assert copied.read_text() == recipes.HDR_LORA and os.listdir(ours / "ltx2").count(copied.name) == 1 and len(os.listdir(ours / "ltx2")) == 2


def test_one_model_makes_way_for_the_other():
    link, held = wangp.Wangp(), []
    link.wgp = SimpleNamespace(wan_model=None, offload_registry=SimpleNamespace(registered_names=lambda: held))
    link.release = lambda: gone.append(True)
    gone = []
    assert not link.held
    link._make_way(True), link._make_way(False)
    assert not gone
    held.append("TaoMate-RefVSR")
    link._make_way(True)
    assert link.held and not gone
    link._make_way(False)
    assert len(gone) == 1
    held.clear()
    link.wgp.wan_model = object()
    link._make_way(False)
    assert link.held and len(gone) == 1
    link._make_way(True)
    assert len(gone) == 2


def test_a_wangp_without_taomate_says_so(monkeypatch):
    link = wangp.Wangp()
    link.version, link.wgp = "24.10", SimpleNamespace(get_model_def=lambda name: None)
    monkeypatch.setattr(link, "_modules", lambda names: {})
    with pytest.raises(UserError, match="has no TaoMate that fits"):
        link._taomate()
    assert link._taomate_files(None) is None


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


def test_the_apps_own_folders_may_lie_inside_a_folder_that_is_only_read(tmp_path):
    """Someone who picks the WanGP folder, or one around it, for the engine and for the results."""
    theirs = tmp_path / "Wan2GP"
    ours, results = theirs / "Engine", theirs / "results"
    for folder in (theirs / "ckpts", ours / "models", results):
        folder.mkdir(parents=True)
    for file in (theirs / "ckpts" / "old", ours / "models" / "new.incomplete"):
        file.write_text("x")
    code = """
import os, shutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from upscaler import job, media, wangp
from upscaler.work import Work
theirs = Path(sys.argv[2])
ours = theirs / "Engine"
work = Work(ours / "work")
work.path("wangp").mkdir()
work.path("wangp", "made.mp4").write_text("x")  # a render makes it after the start, which empties the folder
wangp.protect([theirs], own=(ours / "models", work.folder))
os.remove(theirs / "ckpts" / "old"); shutil.rmtree(theirs / "ckpts"); shutil.rmtree(theirs)
shutil.move(ours / "models" / "new.incomplete", ours / "models" / "new")
work.keep(work.path("wangp", "made.mp4"), "part")
job.can_write(theirs / "results")
media.save_image(np.zeros((16, 16, 3), np.uint8), theirs / "results" / "a.png")
"""
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ENGINE), str(theirs)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    files = sorted(file.relative_to(theirs).as_posix() for file in theirs.rglob("*") if file.is_file())
    assert files == ["Engine/models/new", "Engine/work/parts/part.mp4", "ckpts/old", "results/a.png"]


def test_a_wangp_that_changed_is_noticed():
    missing = wangp.problems({"wgp": SimpleNamespace(server_config={}, generate_media=lambda fps: fps)})
    assert "wgp.release_model" in missing and "shared.api.WanGPSession" in missing
    assert "generate_media: sliding_window" in missing and "generate_media: fps" not in missing


@pytest.mark.parametrize("said, told", [
    ("CUDA out of memory. Tried to allocate 2 GiB", "graphics card ran out"), ("not enough VRAM", "graphics card ran out"),
    ("Your RAM is full", "ran out of memory (RAM)"), ("[enforce fail] DefaultCPUAllocator: not enough memory: you tried to allocate 6 bytes", "ran out of memory (RAM)"),
    ("Unable to allocate 11.6 GiB for an array with shape (993, 1088)", "ran out of memory (RAM)"), ("Unable to download x", "could not be downloaded"),
    ("Unable to Download a.safetensors From b/c: 429 Client Error: Too Many Requests for url: https://x\nWe had to rate limit your IP.", "limiting downloads right now"),
    ("Unable to Download a.safetensors From b/c: [Errno 28]\nThe disk of D:\\m is full (12 MB free): free space on it", "disk for the models is full"),
    ("Something\nwith lines", "WanGP stopped with an error: Something. The log"), ("", "no reason given"),
    ("\"The generation has encountered an error (ValueError in a.py:5 b): 'Bad (very) shape'. The full traceback is in the WanGP console.\"",
     "WanGP stopped with an error: Bad (very) shape. The log on the Engine page"),
])
def test_errors_say_what_to_do(said, told):
    assert told in wangp.plain_error(said)


def test_hdr_is_not_told_to_cut_a_shot():
    for said in ("CUDA out of memory", "Your RAM is full"):
        assert "shot" in wangp.plain_error(said) and "shot" not in wangp.plain_error(said, hdr=True)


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
