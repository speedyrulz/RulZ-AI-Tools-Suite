"""Cleaning of pasted images: only this app's own files, never anything else."""

from __future__ import annotations

import os

import pytest

from posematch.ui import inputs

DEAD = 4_000_000_000  # no process has a pid this large


def _folder(tmp_path):
    folder = inputs.inputs_dir(tmp_path)
    folder.mkdir(parents=True)
    return folder


def test_unrelated_files_and_folders_survive_start_and_close(tmp_path):
    folder = _folder(tmp_path)
    (folder / "photo.jpg").write_bytes(b"mine")
    (folder / "pasted-notapid.png").write_bytes(b"x")
    (folder / "pasted-1-2.png.bak").write_bytes(b"x")
    (folder / "sub").mkdir()
    (folder / "sub" / "pasted-4000000000-5.png").write_bytes(b"x")
    (folder / f"pasted-{DEAD}-9.png").mkdir()  # a folder with a matching name
    inputs.clean_inputs(tmp_path)
    inputs.clean_inputs(tmp_path, own_only=True)
    assert (folder / "photo.jpg").read_bytes() == b"mine"
    assert (folder / "pasted-notapid.png").exists() and (folder / "pasted-1-2.png.bak").exists()
    assert (folder / "sub" / "pasted-4000000000-5.png").exists()
    assert (folder / f"pasted-{DEAD}-9.png").is_dir()
    assert folder.exists()  # not empty, so not removed


def test_start_keeps_live_pids_and_removes_dead_ones(tmp_path):
    folder = _folder(tmp_path)
    live = folder / f"pasted-{os.getpid()}-1.png"
    dead = folder / f"pasted-{DEAD}-2.png"
    live.write_bytes(b"x")
    dead.write_bytes(b"x")
    assert inputs.clean_inputs(tmp_path) == 1
    assert live.exists() and not dead.exists()


def test_close_removes_only_this_process_and_the_empty_folder(tmp_path):
    folder = _folder(tmp_path)
    mine = folder / f"pasted-{os.getpid()}-1.png"
    other = folder / f"pasted-{DEAD}-2.png"
    mine.write_bytes(b"x")
    other.write_bytes(b"x")
    inputs.clean_inputs(tmp_path, own_only=True)
    assert not mine.exists() and other.exists() and folder.exists()
    other.unlink()
    mine.write_bytes(b"x")
    inputs.clean_inputs(tmp_path, own_only=True)
    assert not folder.exists()


def test_saved_name_has_the_pid(tmp_path, qapp):
    from PySide6.QtGui import QImage

    image = QImage(8, 8, QImage.Format.Format_RGB32)
    path = inputs.save_pasted_image(image, tmp_path)
    assert path.name.startswith(f"pasted-{os.getpid()}-") and path.name.endswith(".png")


def test_a_link_as_inputs_folder_is_left_alone(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    victim = target / f"pasted-{DEAD}-3.png"
    victim.write_bytes(b"x")
    link = inputs.inputs_dir(tmp_path / "data")
    link.parent.mkdir()
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import subprocess

            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
        except Exception:
            pytest.skip("cannot create a symlink or junction here")
    assert inputs.clean_inputs(tmp_path / "data") == 0
    assert inputs.clean_inputs(tmp_path / "data", own_only=True) == 0
    assert victim.exists()


def test_pid_running_tells_live_from_dead():
    assert inputs.pid_running(os.getpid())
    assert not inputs.pid_running(DEAD)
