"""Open folder: ComfyUI's folder rules, the WSL script (run for real) and its answer."""
from __future__ import annotations

import os

import pytest

from conftest import BASH, needs_bash, run_bash
from rulz_comfy_launcher import folders
from rulz_comfy_launcher.model import OptionState, Profile

OUT, IN, MODELS, NODES = folders.OUTPUT, folders.INPUT, folders.MODELS, folders.CUSTOM_NODES


def win(**kwargs) -> Profile:
    return Profile(backend="windows", comfy_dir='"C:\\Comfy UI"', python="", **kwargs)


def test_default_folders_are_inside_the_comfyui_folder(catalog):
    got = {kind: folders.windows_path(win(), catalog, kind) for kind in folders.LABELS}
    assert got == {kind: f"C:\\Comfy UI\\{kind}" for kind in folders.LABELS}


def test_base_directory_and_the_folder_options(catalog):
    p = win(options={"--base-directory": OptionState(True, "D:\\base")})
    assert folders.windows_path(p, catalog, OUT) == "D:\\base\\output"
    assert folders.windows_path(p, catalog, NODES) == "D:\\base\\custom_nodes"
    p.options["--output-directory"] = OptionState(True, "E:\\a, b")
    p.options["--input-directory"] = OptionState(False, "E:\\off")   # not ticked
    assert folders.windows_path(p, catalog, OUT) == "E:\\a, b"
    assert folders.windows_path(p, catalog, IN) == "D:\\base\\input"
    p.extra_args = '--models-directory=\\\\srv\\share\\m --input-directory "F:\\in"'
    assert folders.windows_path(p, catalog, MODELS) == "\\\\srv\\share\\m"
    assert folders.windows_path(p, catalog, IN) == "F:\\in"
    assert folders.windows_path(p, catalog, NODES) == "D:\\base\\custom_nodes"


def test_extra_arguments_win_and_the_last_one_counts(catalog):
    p = win(options={"--output-directory": OptionState(True, "E:\\first")},
            extra_args="--output-directory rel --output-d=..\\up")
    assert folders.windows_path(p, catalog, OUT) == "C:\\up"
    p.extra_args = "--output-directory="   # empty: ComfyUI takes it as not set
    assert folders.windows_path(p, catalog, OUT) == "C:\\Comfy UI\\output"
    p.extra_args = "--base=~ --in sub"
    assert folders.windows_path(p, catalog, NODES) == "C:\\Comfy UI\\~\\custom_nodes"
    assert folders.windows_path(p, catalog, IN) == "C:\\Comfy UI\\sub"


def test_names_are_shortened_only_when_unambiguous():
    known = {"--input-directory", "--in-other", "--output-directory"}
    assert folders.folder_options(["--in", "a", "--inp", "b", "--out=c"], known) == {
        "--input-directory": "b", "--output-directory": "c"}
    assert folders.folder_options(["--output-directory", "--cpu", "--", "--input-directory", "x"], known) == {}


def test_an_empty_windows_comfyui_folder(catalog):
    p = Profile(backend="windows", comfy_dir="", python="")
    assert folders.windows_path(p, catalog, OUT) == ""
    p.extra_args = "--output-directory D:\\o"
    assert folders.windows_path(p, catalog, OUT) == "D:\\o"


@pytest.mark.parametrize("path, good", [
    ("C:\\a, b\\output", True), ("\\\\wsl.localhost\\Ubuntu\\home\\u", True), ("\\\\wsl$\\Ubuntu", True),
    ("\\\\nas\\share\\ComfyUI\\output", True), ("\\\\nas", False), ("\\\\?\\C:\\a", False),
    ("\\\\.\\pipe\\x", False), ("\\\\wsl.localhost", False), ("relative", False), ("C:x", False),
    ("C:\\a\\..\\b", False), ("C:\\a\"b", False), ("calc.exe", False), ("http://x", False), ("", False),
])
def test_only_drive_and_share_paths_are_opened(path, good):
    assert folders.openable(path) is good
    answer = folders.parse_answer(OUT, 0, f"noise\nrcl-folder ok {path}\n")
    assert (answer.path == path and not answer.error) if good else (not answer.path and answer.error)


def test_the_answers_in_words():
    assert folders.parse_answer(OUT, 0, "rcl-folder missing /x/o\n").error == "The Output folder does not exist: /x/o"
    assert "ComfyUI folder was not found: ~/C" in folders.parse_answer(IN, 0, "rcl-folder comfy ~/C\n").error
    assert "did not answer" in folders.parse_answer(IN, -1, "").error
    gone = folders.parse_answer(IN, 1, "There is no distribution with the supplied name.\r\n")
    assert "no distribution" in gone.error
    assert folders.as_folder("C:\\a") == "C:\\a\\" and folders.as_folder("C:\\") == "C:\\"


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="needs Linux paths and links")
class TestTheScript:
    @pytest.fixture
    def run(self, tmp_path, monkeypatch, catalog):
        tools = tmp_path / "bin"
        tools.mkdir()
        fake = tools / "wslpath"
        fake.write_text('#!/bin/sh\nprintf \'\\\\\\\\wsl.localhost\\\\U%s\\n\' "$(printf %s "$2" | tr / \'\\\\\')"\n')
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("HOME", str(tmp_path))
        assert BASH

        def go(profile, kind):
            done = run_bash(["-s"], folders.wsl_script(profile, catalog, kind))
            return folders.parse_answer(kind, done.returncode, done.stdout.decode(), done.stderr.decode())
        return go

    @staticmethod
    def shown(path) -> str:
        return "\\\\wsl.localhost\\U" + str(path).replace("/", "\\")

    def test_folders_are_found_and_nothing_is_made(self, run, tmp_path):
        comfy = tmp_path / "Comfy UI"
        (comfy / "custom_nodes").mkdir(parents=True)
        p = Profile(comfy_dir="~/Comfy UI")
        assert run(p, NODES).path == self.shown(comfy / "custom_nodes")
        assert run(p, OUT).error == f"The Output folder does not exist: {comfy / 'output'}"
        assert not (comfy / "output").exists()

    def test_options_relative_paths_links_and_text_that_is_not_run(self, run, tmp_path):
        comfy = tmp_path / "c"
        real = tmp_path / "it's $(touch pwned); x, y"
        real.mkdir()
        comfy.mkdir()
        (comfy / "link").symlink_to(real)
        p = Profile(comfy_dir=str(comfy), extra_args="--output-directory link")
        assert run(p, OUT).path == self.shown(real)
        p.extra_args = "--input-directory '$HOME'"   # not expanded by the launch script either
        assert run(p, IN).error.endswith(f"{comfy}/$HOME")
        p.options = {"--base-directory": OptionState(True, str(real))}
        p.extra_args = ""
        (real / "models").mkdir()
        assert run(p, MODELS).path == self.shown(real / "models")
        assert not (comfy / "pwned").exists() and not (tmp_path / "pwned").exists()

    def test_an_absolute_folder_does_not_need_the_comfyui_folder(self, run, tmp_path):
        p = Profile(comfy_dir="~/gone")
        assert run(p, OUT).error == "The ComfyUI folder was not found: ~/gone"
        p.extra_args = f"--output-directory {tmp_path}"
        assert run(p, OUT).path == self.shown(tmp_path)

    def test_a_tilde_means_what_it_means_to_the_launch_script(self, run, tmp_path):
        comfy, home_out = tmp_path / "c", tmp_path / "my out"
        for folder in (comfy / "~" / "x", home_out, tmp_path / "base" / "models"):
            folder.mkdir(parents=True)
        p = Profile(comfy_dir=str(comfy), options={"--output-directory": OptionState(True, "~/my out")})
        assert run(p, OUT).path == self.shown(home_out)
        p.options = {}
        p.extra_args = "--output-directory '~/my out' --base-directory ~/base --input-directory ~"
        assert [run(p, kind).path for kind in (OUT, MODELS, IN)] == [
            self.shown(home_out), self.shown(tmp_path / "base" / "models"), self.shown(tmp_path)]
        p.extra_args = "--output-directory=~/x"      # one word: bash and the launch script leave it as it is
        assert run(p, OUT).path == self.shown(comfy / "~" / "x")

    def test_a_file_is_never_opened(self, run, tmp_path):
        (tmp_path / "c").mkdir()
        (tmp_path / "c" / "output").write_text("")
        assert "does not exist" in run(Profile(comfy_dir=str(tmp_path / "c")), OUT).error
