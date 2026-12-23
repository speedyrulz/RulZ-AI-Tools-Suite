import json
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from wf2bucket import __main__ as cli
from wf2bucket import config as cfg
from .conftest import LOCAL


def make_comfy(path):
    (path / "models").mkdir(parents=True)
    return path


# ---- the ComfyUI folder the page starts with ----
def test_comfy_dir_prefers_the_field_then_the_environment_then_a_usual_place(tmp_path, monkeypatch):
    first, second = tmp_path / "first", make_comfy(tmp_path / "second")
    monkeypatch.setattr(cfg, "usual_places", lambda: [str(first), str(second)])
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    assert cfg.comfy_dir() == str(second)            # the first usual place has no ComfyUI
    make_comfy(first)
    assert cfg.comfy_dir() == str(first)
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path / "env"))
    assert cfg.comfy_dir() == str(tmp_path / "env")
    assert cfg.comfy_dir(str(tmp_path / "typed")) == str(tmp_path / "typed")


def test_comfy_dir_falls_back_to_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "usual_places", lambda: [str(tmp_path / "nothing")])
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    assert cfg.comfy_dir() == cfg.DEFAULT_COMFYUI


def test_portable_folder_is_read_one_level_down(tmp_path):
    outer = tmp_path / "ComfyUI_windows_portable"
    inner = make_comfy(outer / "ComfyUI")
    assert cfg.comfy_root(str(outer)) == str(inner)
    assert cfg.comfy_dir(str(outer)) == str(inner)
    assert cfg.comfy_root(str(inner)) == str(inner)
    assert cfg.comfy_root(str(tmp_path / "missing")) == str(tmp_path / "missing")


def test_windows_default_is_the_suite_folder():
    assert cfg.WINDOWS_COMFYUI == "C:\\ai\\ComfyUI"
    if cfg.IS_WINDOWS:
        assert cfg.usual_places()[0] == cfg.WINDOWS_COMFYUI


# ---- ComfyUI inside WSL, through the RulZ ComfyUI Launcher ----
def write_config(tmp_path, profiles):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"profiles": profiles}), encoding="utf-8")
    return p


def test_launcher_folders_become_wsl_paths(tmp_path):
    asked = []

    def user_of(distro):
        asked.append(distro)
        return {"Ubuntu-24.04": "alice"}.get(distro)

    conf = write_config(tmp_path, [
        {"name": "Main", "distro": "Ubuntu-24.04", "comfy_dir": "~/ComfyUI", "user": ""},
        {"name": "Second", "distro": "Ubuntu-24.04", "comfy_dir": "~/ComfyUI/", "user": ""},   # same folder
        {"name": "Opt", "distro": "", "comfy_dir": "/opt/ComfyUI"},                            # default distro
        {"name": "Other user", "distro": "Ubuntu-24.04", "comfy_dir": "comfy", "user": "bob"},
        {"name": "Root", "distro": "Ubuntu-24.04", "comfy_dir": "~", "user": "root"},
        {"name": "On Windows", "comfy_dir": "D:\\ComfyUI"},
        {"name": "Unknown user", "distro": "Ghost", "comfy_dir": "~/ComfyUI"},
        "not a profile",
    ])
    out = cfg.launcher_folders(conf, default_distro=lambda: "Debian", user_of=user_of)
    assert out == [
        {"path": "\\\\wsl.localhost\\Ubuntu-24.04\\home\\alice\\ComfyUI", "source": "RulZ ComfyUI Launcher: Main"},
        {"path": "\\\\wsl.localhost\\Debian\\opt\\ComfyUI", "source": "RulZ ComfyUI Launcher: Opt"},
        {"path": "\\\\wsl.localhost\\Ubuntu-24.04\\home\\bob\\comfy", "source": "RulZ ComfyUI Launcher: Other user"},
        {"path": "\\\\wsl.localhost\\Ubuntu-24.04\\root", "source": "RulZ ComfyUI Launcher: Root"},
        {"path": "D:\\ComfyUI", "source": "RulZ ComfyUI Launcher: On Windows"},
    ]
    assert asked == ["Ubuntu-24.04", "Ghost"]          # one whoami per distro


def test_launcher_folders_without_a_config(tmp_path):
    assert cfg.launcher_folders(tmp_path / "missing.json") == []
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert cfg.launcher_folders(tmp_path / "bad.json") == []


def test_wsl_default_distro_reads_utf16():
    out = "\ufeffUbuntu-24.04\r\nDebian\r\n".encode("utf-16-le")
    assert cfg.wsl_default_distro(run=lambda *a, **k: NS(returncode=0, stdout=out)) == "Ubuntu-24.04"
    assert cfg.wsl_default_distro(run=lambda *a, **k: NS(returncode=1, stdout=b"")) is None

    def missing(*a, **k):
        raise FileNotFoundError("wsl.exe")
    assert cfg.wsl_default_distro(run=missing) is None


def test_wsl_user_refuses_odd_names():
    assert cfg.wsl_user("U", run=lambda *a, **k: NS(returncode=0, stdout=b"alice\n")) == "alice"
    assert cfg.wsl_user("U", run=lambda *a, **k: NS(returncode=0, stdout=b"a b\\c\n")) is None
    assert cfg.wsl_user("U", run=lambda *a, **k: NS(returncode=1, stdout=b"alice")) is None


def test_detect_folders_keeps_existing_ones_once(tmp_path, monkeypatch):
    here = str(make_comfy(tmp_path / "here"))
    monkeypatch.setattr(cfg, "IS_WINDOWS", True)
    monkeypatch.setattr(cfg, "usual_places", lambda: [here, str(tmp_path / "gone")])
    wsl = [{"path": "\\\\wsl.localhost\\U\\home\\a\\ComfyUI", "source": "RulZ ComfyUI Launcher: Main"},
           {"path": here.upper(), "source": "RulZ ComfyUI Launcher: Same"}]
    exists = lambda p: p.lower() in (here.lower(), wsl[0]["path"].lower())
    assert cfg.detect_folders(exists=exists, launcher=lambda: wsl) == [{"path": here, "source": "this PC"}, wsl[0]]
    monkeypatch.setattr(cfg, "IS_WINDOWS", False)       # WSL is not asked off Windows
    assert cfg.detect_folders(exists=exists, launcher=lambda: wsl) == [{"path": here, "source": "this PC"}]


# ---- the page and the command line ----
def test_api_config_and_comfy_folders(monkeypatch):
    from wf2bucket import __version__
    from wf2bucket import app as appmod
    monkeypatch.setattr(appmod, "comfy_dir", lambda: "C:\\ai\\ComfyUI")
    monkeypatch.setattr(appmod, "detect_folders", lambda: [{"path": "X", "source": "this PC"}])
    client = TestClient(appmod.app, base_url=LOCAL)
    assert client.get("/api/config").json() == {"comfy_dir": "C:\\ai\\ComfyUI", "version": __version__}
    assert client.post("/api/comfy-folders", json={}).json() == {"folders": [{"path": "X", "source": "this PC"}]}


def test_serve_uses_the_port_setting(monkeypatch):
    import uvicorn
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: seen.update(app=app, host=host, port=port))
    monkeypatch.setenv("WF2BUCKET_PORT", "7999")
    assert cli.main(["serve"]) == 0
    assert seen == {"app": "wf2bucket.app:app", "host": "127.0.0.1", "port": 7999}
    assert cli.main(["serve", "--port", "7001"]) == 0 and seen["port"] == 7001
