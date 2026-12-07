"""The WebUI's small parts: the launch and install scripts, the host check, the folder picker's listing, the entry point."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]


def test_scripts_use_port_7890_and_the_right_line_endings():
    bat, sh = (APP / "run_webui.bat").read_bytes(), (APP / "run_webui.sh").read_bytes()
    assert b"7890" in bat and b"7890" in sh and b"--open" in bat and b"--open" in sh
    for name in ("install.sh", "run_webui.sh"):
        assert b"\r" not in (APP / name).read_bytes(), f"{name} must use LF line endings"
    for name in ("install.bat", "run_webui.bat"):
        data = (APP / name).read_bytes()
        assert data.count(b"\r\n") == data.count(b"\n"), f"{name} must use CRLF line endings"


def test_install_scripts_do_the_documented_steps():
    for name in ("install.bat", "install.sh"):
        text = (APP / name).read_text(encoding="ascii")
        assert "cu130" in text and "venv" in text
        assert "--no-deps" in text and "liger-kernel==0.8.5" in text
        assert "d141011c25781519123be51019441cd710260cb2" in text and "https://github.com/ggml-org/llama.cpp" in text
        assert "--depth 1" in text and "gguf-py" in text and "install gguf" in text
        assert "git" in text and "Settings page" in text  # no git: say GGUF export needs a llama.cpp folder
        assert "sparse-checkout" in text and "conversion" in text  # the converter imports the conversion package
        assert "sparse-checkout set" not in text  # that command needs Git 2.37: the list is written by hand
        assert "core.sparseCheckout" in text
        assert "pip uninstall -y torch" in text  # an index URL really switches the CUDA build


def test_install_bat_checks_every_step_the_robust_way():
    text = (APP / "install.bat").read_text(encoding="ascii")
    code = [ln for ln in text.splitlines() if not ln.startswith("rem ")]
    assert not any("if errorlevel" in ln.lower() for ln in code), "use if %errorlevel% neq 0"
    assert '--index-url "%TORCH_INDEX%"' in text
    # every command that can fail is followed by its check
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.match(r'^(git -C|git init|"%PY%"|python |where )', ln):
            assert lines[i + 1].startswith("if %errorlevel% neq 0") or lines[i + 1].startswith("if %errorlevel% neq 0"), (
                ln, lines[i + 1])
    assert "for %%F in" in text and "%%~zF==0" in text  # an empty requirements file fails
    assert text.count("rmdir /s /q llama.cpp") >= 2  # a fresh start and the removal after a failure
    assert "if %errorlevel% neq 0 goto :fail" in text
    # the final torch import is checked
    tail = text[text.index(":done"):]
    assert "import torch" in tail and "if %errorlevel% neq 0 goto :fail" in tail


def test_install_sh_guards_git_and_falls_back_to_pypi_gguf():
    text = (APP / "install.sh").read_text(encoding="ascii")
    body = text[text.index("fetch_llama() {"):text.index("llama_ok=0")]
    git_lines = [ln for ln in body.splitlines() if re.match(r"\s+git (init|-C llama.cpp (remote|config|fetch|checkout))", ln)]
    assert git_lines and all(ln.rstrip().endswith("|| return 1") for ln in git_lines), git_lines
    assert "if fetch_llama; then" in text and "rm -rf llama.cpp" in text and "pip install gguf" in text
    assert '--index-url "${1:-' in text and '|| fail "torch cannot be imported"' in text
    import subprocess

    bash = _real_bash()
    if bash:
        done = subprocess.run([bash, "-n", str(APP / "install.sh")], capture_output=True)
        assert done.returncode == 0, (done.stdout, done.stderr)


def _real_bash():
    """A real bash (Git Bash on Windows), never the WSL launcher (System32 or WindowsApps bash.exe): on a Windows CI
    runner with no WSL distribution that launcher prints an install hint and exits 1 instead of checking the script."""
    import os
    import shutil

    candidates = [shutil.which("bash")]
    if os.name == "nt":
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), r"C:\Program Files"):
            if base:
                candidates += [os.path.join(base, "Git", "bin", "bash.exe"), os.path.join(base, "Git", "usr", "bin", "bash.exe")]
    for path in candidates:
        if not path:
            continue
        low = path.lower()
        if os.name == "nt" and ("\\system32\\" in low or "\\windowsapps\\" in low):
            continue
        if os.path.isfile(path):
            return path
    return None


def test_requirements_keep_the_pins_and_add_the_webui():
    lines = [ln.split("#")[0].strip() for ln in (APP / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    for pin in ("transformers==5.25.1", "peft==0.22.0", "liger-kernel==0.8.5", "flash-linear-attention==0.6.0",
                "torch>=2.14"):
        assert pin in lines
    assert "nicegui>=3" in lines and "psutil" in lines


def test_entry_point_help_and_default_port():
    out = subprocess.run([sys.executable, str(APP / "webui.py"), "--help"], capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert out.returncode == 0 and "--port" in out.stdout and "7890" in out.stdout
    from rulzllm.webui import app

    assert app.DEFAULT_PORT == 7890


def test_host_check_refuses_other_names(monkeypatch):
    from rulzllm.webui import hostcheck

    assert hostcheck.allowed("localhost:7890") and hostcheck.allowed("127.0.0.1:7890") and hostcheck.allowed("[::1]:7890")
    assert not hostcheck.allowed("evil.example:7890") and not hostcheck.allowed("")
    monkeypatch.setenv("RULZLLM_ALLOWED_HOSTS", "my-pc, other")
    assert hostcheck.extra_hosts_from_env() == frozenset({"my-pc", "other"})
    monkeypatch.setenv("RULZLLM_ALLOWED_HOSTS", "*")
    assert hostcheck.extra_hosts_from_env() is None


def test_picker_lists_folders_and_the_wanted_files(tmp_path):
    from rulzllm.webui.pickers import list_folder

    (tmp_path / "b-folder").mkdir()
    (tmp_path / "A-folder").mkdir()
    (tmp_path / ".hidden").mkdir()
    for name in ("train.jsonl", "notes.TXT", "model.safetensors", ".secret.json"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    info = list_folder(tmp_path, (".jsonl", ".txt"))
    assert info["folders"] == ["A-folder", "b-folder"] and info["files"] == ["notes.TXT", "train.jsonl"]
    assert list_folder(tmp_path, None)["files"] == ["model.safetensors", "notes.TXT", "train.jsonl"]
    assert list_folder(tmp_path, ())["files"] == []
    with pytest.raises(NotADirectoryError):
        list_folder(tmp_path / "train.jsonl")


def test_every_page_module_imports_without_the_trainers_heavy_parts():
    code = ("import sys\nfrom rulzllm.webui import (app, compare_page, data_page, export_page, monitor_page, "
            "settings_page, taskscores_page, train_page, votes)\n"
            "assert 'torch' not in sys.modules, 'the WebUI process must not import torch'\nprint('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=str(APP),
                         env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-800:]


def test_no_vast_fleet_or_audio_leftovers_in_the_webui():
    bad = re.compile(r"vast|fleet|rulzmusic|RULZMUSIC|audio|waveform", re.I)
    for f in (APP / "rulzllm" / "webui").glob("*.py"):
        if f.name == "theme.py":  # copied unchanged: its CSS still has the audio player rules
            continue
        text = f.read_text(encoding="utf-8")
        hits = [ln.strip() for ln in text.splitlines() if bad.search(ln)]
        assert not hits, (f.name, hits[:3])
