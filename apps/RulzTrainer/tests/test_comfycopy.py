"""Copy to ComfyUI: settings, the launcher's folders, the WSL distro, the copy itself (temp folders only)."""
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from rulztrainer import comfycopy as CC


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def utf16_list(*names):
    return SimpleNamespace(returncode=0, stdout="".join(n + "\r\n" for n in names).encode("utf-16-le"))


# ---- settings

def test_settings_round_trip(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    CC.save_settings(f, {"comfy_loras": "D:\\ComfyUI\\models\\loras", "comfy_subfolders": False})
    assert CC.load_settings(f) == {"version": 1, "comfy_loras": "D:\\ComfyUI\\models\\loras", "comfy_subfolders": False}
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_or_broken_settings_read_as_defaults(tmp_path):
    assert CC.load_settings(tmp_path / "missing.json") == CC.DEFAULTS
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert CC.load_settings(broken) == CC.DEFAULTS
    listy = tmp_path / "list.json"
    listy.write_text("[1, 2]", encoding="utf-8")
    assert CC.load_settings(listy) == CC.DEFAULTS


def test_settings_bad_types_fall_back_per_key(tmp_path):
    f = write_json(tmp_path / "s.json", {"comfy_loras": 5, "comfy_subfolders": "yes"})
    assert CC.load_settings(f) == CC.DEFAULTS


# ---- launcher candidates

def no_user(distro):
    return None


def test_launcher_candidates_default_user_resolved(tmp_path):
    cfg = write_json(tmp_path / "config.json", {"version": 1, "settings": {}, "profiles": [
        {"name": "a", "distro": "Ubuntu-24.04", "user": "", "comfy_dir": "~/ComfyUI"}]})
    seen = []

    def resolve(distro):
        seen.append(distro)
        return "jeff"

    assert CC.launcher_candidates(cfg, resolve) == [
        "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras"]
    assert seen == ["Ubuntu-24.04"]


def test_launcher_candidates_explicit_user_skips_resolver(tmp_path):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "Debian", "user": "bob", "comfy_dir": "~/apps/ComfyUI/"}]})

    def boom(distro):
        raise AssertionError("resolver must not run")

    assert CC.launcher_candidates(cfg, boom) == [
        "\\\\wsl.localhost\\Debian\\home\\bob\\apps\\ComfyUI\\models\\loras"]


def test_launcher_candidates_absolute_dir_used_as_is(tmp_path):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "/srv/comfy"},
        {"name": "b", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "D:\\ComfyUI"}]})
    assert CC.launcher_candidates(cfg, no_user) == [
        "\\\\wsl.localhost\\Ubuntu-24.04\\srv\\comfy\\models\\loras",
        "D:\\ComfyUI\\models\\loras"]


def test_launcher_candidates_empty_distro_uses_default(tmp_path, monkeypatch):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "", "user": "jeff", "comfy_dir": "~/ComfyUI"}]})
    monkeypatch.setattr(CC, "resolve_default_distro", lambda run=subprocess.run: "Ubuntu-24.04")
    assert CC.launcher_candidates(cfg, no_user) == [
        "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras"]


def test_launcher_candidates_no_distro_or_user_is_skipped(tmp_path, monkeypatch):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "", "user": "jeff", "comfy_dir": "~/ComfyUI"},
        {"name": "b", "distro": "Debian", "user": "", "comfy_dir": "~/ComfyUI"}]})
    monkeypatch.setattr(CC, "resolve_default_distro", lambda run=subprocess.run: None)
    assert CC.launcher_candidates(cfg, no_user) == []


def test_launcher_candidates_drops_duplicates_keeps_order(tmp_path):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "~/ComfyUI"},
        {"name": "b", "distro": "Debian", "user": "jeff", "comfy_dir": "~/ComfyUI"},
        {"name": "c", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "~/ComfyUI/"},
        {"name": "d", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "~/Other"}]})
    assert CC.launcher_candidates(cfg, no_user) == [
        "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras",
        "\\\\wsl.localhost\\Debian\\home\\jeff\\ComfyUI\\models\\loras",
        "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\Other\\models\\loras"]


def test_launcher_candidates_bad_config_is_empty(tmp_path):
    assert CC.launcher_candidates(tmp_path / "none.json", no_user) == []
    assert CC.launcher_candidates(write_json(tmp_path / "x.json", {"profiles": "nope"}), no_user) == []


def test_detect_keeps_existing_candidates(tmp_path):
    cfg = write_json(tmp_path / "config.json", {"profiles": [
        {"name": "a", "distro": "Ubuntu-24.04", "user": "jeff", "comfy_dir": "~/ComfyUI"},
        {"name": "b", "distro": "Debian", "user": "jeff", "comfy_dir": "~/ComfyUI"}]})
    found = CC.detect(cfg, no_user, exists=lambda p: "Debian" in p)
    assert found == ["\\\\wsl.localhost\\Debian\\home\\jeff\\ComfyUI\\models\\loras"]


# ---- default distro

def test_resolve_default_distro_reads_utf16_with_nuls():
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        return utf16_list("", "Ubuntu-24.04", "Debian")

    assert CC.resolve_default_distro(run=fake_run) == "Ubuntu-24.04"
    assert calls[0][:3] == ["wsl", "-l", "-q"]


def test_resolve_default_distro_with_bom_and_blank_lines():
    raw = "\ufeffUbuntu-24.04\r\n".encode("utf-16-le")
    assert CC.resolve_default_distro(run=lambda a, **k: SimpleNamespace(returncode=0, stdout=raw)) == "Ubuntu-24.04"


@pytest.mark.parametrize("behaviour", ["missing", "timeout", "failed", "empty"])
def test_resolve_default_distro_errors_give_none(behaviour):
    def fake_run(args, **kw):
        if behaviour == "missing":
            raise FileNotFoundError("wsl")
        if behaviour == "timeout":
            raise subprocess.TimeoutExpired("wsl", 10)
        if behaviour == "failed":
            return SimpleNamespace(returncode=1, stdout="".encode("utf-16-le"))
        return SimpleNamespace(returncode=0, stdout=b"\x00\x00")

    assert CC.resolve_default_distro(run=fake_run) is None


# ---- target path

def test_target_path_with_and_without_subfolders(tmp_path):
    assert CC.target_path(tmp_path, "krea2", "a.safetensors", True) == tmp_path / "krea2" / "a.safetensors"
    assert CC.target_path(tmp_path, "krea2", "a.safetensors", False) == tmp_path / "a.safetensors"
    assert CC.target_path(tmp_path, "", "a.safetensors", True) == tmp_path / "a.safetensors"


# ---- copy

def make_file(path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_copy_lora_copies_then_reports_same(tmp_path):
    src = make_file(tmp_path / "job" / "a.safetensors", b"lora-bytes" * 1000)
    dst = tmp_path / "comfy" / "krea2" / "a.safetensors"
    assert CC.copy_lora(src, dst) == "copied"
    assert dst.read_bytes() == src.read_bytes()
    assert not dst.with_name("a.safetensors.part").exists()
    assert CC.copy_lora(src, dst) == "same"


def test_copy_lora_different_file_raises_and_keeps_old(tmp_path):
    src = make_file(tmp_path / "job" / "a.safetensors", b"new-bytes")
    dst = make_file(tmp_path / "comfy" / "a.safetensors", b"old")
    with pytest.raises(FileExistsError):
        CC.copy_lora(src, dst)
    assert dst.read_bytes() == b"old"


def test_copy_lora_same_size_different_content_raises(tmp_path):
    src = make_file(tmp_path / "s.safetensors", b"aaaa")
    dst = make_file(tmp_path / "d.safetensors", b"bbbb")
    with pytest.raises(FileExistsError):
        CC.copy_lora(src, dst)


def test_copy_lora_overwrite_replaces(tmp_path):
    src = make_file(tmp_path / "s.safetensors", b"new-bytes")
    dst = make_file(tmp_path / "d.safetensors", b"old")
    assert CC.copy_lora(src, dst, overwrite=True) == "copied"
    assert dst.read_bytes() == b"new-bytes"


def test_copy_lora_failed_copy_leaves_no_part_file(tmp_path, monkeypatch):
    src = make_file(tmp_path / "s.safetensors", b"data" * 100)
    dst = tmp_path / "comfy" / "s.safetensors"

    def broken_copy(a, b, *args, **kw):
        with open(b, "wb") as f:
            f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfile", broken_copy)
    with pytest.raises(OSError, match="disk full"):
        CC.copy_lora(src, dst)
    assert not dst.exists()
    assert not dst.with_name("s.safetensors.part").exists()


def test_copy_lora_failed_rename_leaves_no_part_file(tmp_path, monkeypatch):
    src = make_file(tmp_path / "s.safetensors", b"data")
    dst = tmp_path / "comfy" / "s.safetensors"

    def broken_replace(a, b):
        raise PermissionError("locked")

    monkeypatch.setattr(CC.os, "replace", broken_replace)
    with pytest.raises(PermissionError):
        CC.copy_lora(src, dst)
    assert not dst.exists()
    assert not dst.with_name("s.safetensors.part").exists()


def test_copy_lora_size_mismatch_removes_part(tmp_path, monkeypatch):
    src = make_file(tmp_path / "s.safetensors", b"abcdef")
    dst = tmp_path / "comfy" / "s.safetensors"

    def short_copy(a, b, *args, **kw):
        with open(b, "wb") as f:
            f.write(b"abc")

    monkeypatch.setattr(shutil, "copyfile", short_copy)
    with pytest.raises(OSError, match="expected 6"):
        CC.copy_lora(src, dst)
    assert not dst.with_name("s.safetensors.part").exists()


# ---- free name

def test_free_name_first_free(tmp_path):
    dst = tmp_path / "name.safetensors"
    assert CC.free_name(dst) == tmp_path / "name_2.safetensors"
    make_file(tmp_path / "name_2.safetensors", b"x")
    make_file(tmp_path / "name_3.safetensors", b"x")
    assert CC.free_name(dst) == tmp_path / "name_4.safetensors"


# ---- family notes

def test_family_note():
    assert CC.family_note("krea2") == ""
    assert CC.family_note("sdxl") == ""
    assert "diffusers" in CC.family_note("fibo2")
    assert "LoRA loader" in CC.family_note("fibo2")
    assert "PAN 2 support" in CC.family_note("pan2")
    assert CC.family_note("wan22_5b") == ""  # stock ComfyUI loads Wan 2.2 TI2V-5B and its diffusion_model.* LoRAs
