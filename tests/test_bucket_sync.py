"""Hugging Face bucket model sync on vast.ai instances (RulZ Music Trainer 0.11): no network, no real vast.ai."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
FOLDER = APP / "scripts" / "vast"
SCRIPTS = ("provision_music.sh", "download_models_music.sh", "create_template_music.sh")
SECRET = "hf_SECRET_TOKEN_VALUE_123"


def _real_bash() -> str | None:
    """A bash that runs scripts here. On Windows the bash on PATH may be System32's WSL launcher, so Git's bash is
    looked for instead; None when there is no usable one."""
    found = shutil.which("bash")
    if os.name != "nt":
        return found
    if found and "system32" not in found.lower() and "windowsapps" not in found.lower():
        return found
    git = shutil.which("git")
    candidates = [Path(git).resolve().parents[1] / "bin" / "bash.exe"] if git else []
    candidates.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe")
    return next((str(c) for c in candidates if c.is_file()), None)


BASH = _real_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash (not the WSL launcher)")


def _text(name: str) -> str:
    return (FOLDER / name).read_bytes().decode("utf-8")


@pytest.mark.parametrize("name", SCRIPTS)
def test_lf_endings_only(name):
    assert b"\r" not in (FOLDER / name).read_bytes()


@needs_bash
@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_parse(name):
    done = subprocess.run([BASH, "-n", str(FOLDER / name)], capture_output=True)
    assert done.returncode == 0, (name, done.stderr)


def test_names_and_no_trainer_names():
    dl = _text("download_models_music.sh")
    for var in ("RULZMUSIC_MODEL_BUCKET", "RULZMUSIC_MODEL_DIR", "RULZMUSIC_MODEL_INCLUDE", "HF_TOKEN"):
        assert var in dl
    assert "/RulzMusicTrainer/models/bucket" in dl
    assert dl.splitlines()[1] == "# Copied from rulztrainer 4.22.0 scripts/vast/download_models.sh"
    for name in SCRIPTS:
        text = _text(name)
        assert "RULZ_MODEL" not in text and "/RulzTrainer" not in text
        assert "echo \"${HF_TOKEN" not in text and "echo $HF_TOKEN" not in text


def test_token_is_never_written_or_put_in_the_template():
    assert "HF_TOKEN" not in _text("provision_music.sh").replace("HF_TOKEN (private bucket)", "")
    tpl = _text("create_template_music.sh")
    assert "RULZMUSIC_MODEL_BUCKET=${MODEL_BUCKET}" in tpl
    assert "-e HF_TOKEN" not in tpl
    dl = _text("download_models_music.sh")
    assert "HF_TOKEN" not in "\n".join(line for line in dl.splitlines() if not line.lstrip().startswith("#"))


def test_provision_starts_the_download_in_the_background_only_when_set():
    text = _text("provision_music.sh")
    assert 'if [ -n "${RULZMUSIC_MODEL_BUCKET:-}" ]; then' in text
    line = next(x for x in text.splitlines() if "download_models_music.sh" in x and "nohup" in x)
    assert line.rstrip().endswith("&") and "bucket_download.log" in text
    assert text.index("nohup bash") < text.index('touch "${DIR}/.provisioned"')


@needs_bash
def test_template_command_with_and_without_bucket(tmp_path):
    env = dict(os.environ, MODEL_BUCKET="")
    base = subprocess.run([BASH, str(FOLDER / "create_template_music.sh")], capture_output=True, text=True, env=env)
    assert base.returncode == 0 and "RULZMUSIC_MODEL_BUCKET" not in base.stdout
    env = dict(os.environ, MODEL_BUCKET="me/music-bucket", HF_TOKEN=SECRET)
    done = subprocess.run([BASH, str(FOLDER / "create_template_music.sh")], capture_output=True, text=True, env=env)
    assert done.returncode == 0
    assert "RULZMUSIC_MODEL_BUCKET=me/music-bucket" in done.stdout.replace("\\", "")
    assert SECRET not in done.stdout


def _fake_hf(tmp_path: Path, fail_first: int) -> tuple[Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    counter = tmp_path / "calls"
    script = bindir / "hf"
    script.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = buckets ] && [ "$2" = --help ]; then exit 0; fi\n'
        f'echo x >> "{counter.as_posix()}"\n'
        f'n=$(wc -l < "{counter.as_posix()}")\n'
        f'if [ "$n" -le {fail_first} ]; then echo "sync failed" >&2; exit 1; fi\n'
        'mkdir -p "$4" && echo data > "$4/model.bin"\n'
        "exit 0\n", encoding="utf-8", newline="\n")
    script.chmod(0o755)
    return bindir, counter


def _run_download(tmp_path: Path, fail_first: int):
    bindir, counter = _fake_hf(tmp_path, fail_first)
    dest = tmp_path / "models" / "bucket"
    env = dict(os.environ, PATH=f"{bindir.as_posix()}:{os.environ['PATH']}", RULZMUSIC_MODEL_BUCKET="me/bucket",
               RULZMUSIC_MODEL_DIR=dest.as_posix(), RULZMUSIC_RETRY_SLEEP="0", WORKSPACE=(tmp_path / "ws").as_posix(),
               HF_TOKEN=SECRET)
    done = subprocess.run([BASH, str(FOLDER / "download_models_music.sh")], capture_output=True, text=True, env=env)
    calls = counter.read_text().count("x") if counter.exists() else 0
    return done, dest, calls


@needs_bash
def test_download_succeeds_after_two_failures(tmp_path):
    done, dest, calls = _run_download(tmp_path, fail_first=2)
    assert done.returncode == 0, done.stderr
    assert calls == 3 and (dest / ".download_complete").is_file() and (dest / "model.bin").is_file()
    assert SECRET not in done.stdout + done.stderr


@needs_bash
def test_download_gives_up_after_three_attempts_without_marker(tmp_path):
    done, dest, calls = _run_download(tmp_path, fail_first=99)
    assert done.returncode == 1 and calls == 3
    assert not (dest / ".download_complete").exists()
    assert "failed after 3 attempts" in done.stdout
    assert SECRET not in done.stdout + done.stderr


@needs_bash
def test_download_needs_a_bucket(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "RULZMUSIC_MODEL_BUCKET"}
    done = subprocess.run([BASH, str(FOLDER / "download_models_music.sh")], capture_output=True, text=True, env=env)
    assert done.returncode == 1 and "RULZMUSIC_MODEL_BUCKET" in done.stdout
