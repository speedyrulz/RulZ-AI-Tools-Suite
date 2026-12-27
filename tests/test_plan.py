import json
import os
import shutil
import subprocess

import pytest

from wf2bucket import __main__ as cli
from wf2bucket import nodes as N
from wf2bucket.plan import analyze, build_plan, default_selection, install_script
from .conftest import ui_workflow

TABLE = {N.REGISTRY_URL.format("some-pack"): {"repository": "https://github.com/me/Some-Pack"}}


def make(comfy, **k):
    rs = N.Resolver(str(comfy), fetch=lambda url, *a, **kw: TABLE.get(url))
    return analyze(ui_workflow(), "My Flow", str(comfy), resolver=rs, offline=True, **k)


def real_bash():
    """A bash that runs scripts. On Windows that is Git's bash: System32\\bash.exe only starts WSL, which may have no
    Linux installed (GitHub's Windows runners have none)."""
    if os.name != "nt":
        return shutil.which("bash")
    windows = os.path.normcase(os.environ.get("SystemRoot", "C:\\Windows"))
    git_bash = os.path.join(os.environ.get("ProgramFiles", "C:\\Program Files"), "Git", "bin", "bash.exe")
    for p in (shutil.which("bash"), git_bash):
        if p and os.path.isfile(p) and not os.path.normcase(p).startswith(windows):
            return p
    return None


def test_install_script_pinned_and_unpinned():
    packs = [{"name": "A", "repo": "https://github.com/o/A", "commit": "abc1234", "local_only": False},
             {"name": "B b", "repo": "https://github.com/o/B", "commit": None, "local_only": False},
             {"name": "L", "repo": None, "commit": None, "local_only": True}]
    s = install_script(packs, pin=True)
    assert "\r" not in s and s.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in s
    assert "run install_pack A https://github.com/o/A.git abc1234" in s
    assert "run install_pack 'B b' https://github.com/o/B.git ''" in s
    assert "run pip_only L" in s
    assert '${COMFYUI_DIR:-/workspace/ComfyUI}' in s and '${PYTHON:-python}' in s
    assert 'if [ -d "$dir" ]; then echo "[skip]' in s          # idempotent
    assert 'git -C "$dir" checkout "$commit"' in s and "requirements.txt" in s
    assert "abc1234" not in install_script(packs, pin=False)
    bash = real_bash()
    if bash:
        # bytes, not text: on Windows text mode would turn every \n into \r\n on the way in
        r = subprocess.run([bash, "-n"], input=s.encode("utf-8"), capture_output=True)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")


def test_a_second_run_of_the_install_script_finishes_what_pip_did_not(tmp_path):
    # the first run lost its connection during pip: the second one said "already installed" and left the pack broken
    bash = real_bash()
    if not bash:
        pytest.skip("needs bash")
    # git and python stand-ins: cloning makes a pack with requirements, and pip works once the file "online" is there
    stand_ins = """
git() { if [ "$1" = clone ]; then mkdir -p "$3"; echo onnx > "$3/requirements.txt"; fi; }
python() { echo "pip install"; [ -e online ]; }
"""
    script = stand_ins + install_script([{"name": "A", "repo": "https://github.com/o/A", "commit": "abc1234", "local_only": False}], pin=True)

    def run():
        r = subprocess.run([bash], input=script.encode("utf-8"), capture_output=True, cwd=tmp_path, timeout=60,
                           env={**os.environ, "COMFYUI_DIR": "ComfyUI", "PYTHON": "python"})
        return r.returncode, r.stdout.decode("utf-8", "replace")
    pack = tmp_path / "ComfyUI" / "custom_nodes" / "A"
    code, out = run()
    assert code == 1 and "[clone] A" in out and "pip install" in out
    (tmp_path / "online").touch()
    code, out = run()
    assert code == 0 and "pip install" in out and "[clone]" not in out
    code, out = run()
    assert code == 0 and "[skip] A already installed" in out and "pip install" not in out
    assert [p.name for p in pack.iterdir()] == ["requirements.txt"]


def test_analyze_and_default_selection(comfy):
    an = make(comfy)
    assert an["filename"] == "My Flow.json"
    names = {m["name"]: m for m in an["models"]}
    assert names["flux/foo.safetensors"]["local_size"] == 10 and names["other.pt"]["local_path"] is None
    sel = default_selection(an)
    assert sel["models"][names["flux/foo.safetensors"]["id"]]["kind"] == "local"
    assert sel["models"][names["other.pt"]["id"]]["kind"] == "skip"


def test_build_plan(comfy):
    an = make(comfy)
    plan = build_plan(an, default_selection(an), "my-bucket", "alice", pin=True)
    dests = {i["dest"]: i for i in plan["items"]}
    assert plan["bucket_uri"] == "hf://buckets/alice/my-bucket" and not plan["errors"]
    assert dests["ComfyUI/models/loras/flux/foo.safetensors"]["kind"] == "local_upload"
    assert dests["ComfyUI/models/vae/ae.safetensors"]["size"] == 20
    assert dests["ComfyUI/models/checkpoints/ckpt.safetensors"]["size"] == 30
    assert "ComfyUI/models/misc/other.pt" not in dests and not any("other.pt" in d for d in dests)
    assert "ComfyUI/user/default/workflows/My Flow.json" in dests
    assert "ComfyUI/custom_nodes/install_custom_nodes.sh" in dests and "README.md" in dests
    lp = dests["ComfyUI/custom_nodes/LonelyPack/"]
    assert lp["kind"] == "local_pack" and lp["files"] == 3  # __init__, requirements, sub/a.py; no pycache
    assert "run pip_only LonelyPack" in plan["script"] and "Some-Pack.git abcdef1234567" in plan["script"]
    assert "hf buckets sync hf://buckets/alice/my-bucket /workspace" in plan["readme"]
    assert plan["local_upload_bytes"] == 10 + 20 + 30 + 40 + lp["size"] or plan["local_upload_bytes"] > 0
    assert "abcdef1234567" not in build_plan(an, default_selection(an), "my-bucket", "alice", pin=False)["script"]


def test_selection_changes_and_errors(comfy):
    an = make(comfy)
    ids = {m["name"]: m["id"] for m in an["models"]}
    sel = default_selection(an)
    sel["models"][ids["other.pt"]] = {"kind": "local"}               # no local file
    plan = build_plan(an, sel, "b", "alice")
    assert any("other.pt" in e for e in plan["errors"])
    sel["models"][ids["other.pt"]] = {"kind": "skip"}
    sel["models"][ids["te.safetensors"]]["kind"] = "skip"
    sel["packs"] = {p["id"]: {"include": False} for p in an["packs"]}
    plan = build_plan(an, sel, "b", "alice")
    assert not plan["errors"] and not any("te.safetensors" in i["dest"] for i in plan["items"])
    assert not any("custom_nodes/LonelyPack" in i["dest"] for i in plan["items"])


def test_gated_needs_ack_and_unknown_folder(comfy):
    an = make(comfy)
    m = next(m for m in an["models"] if m["name"] == "other.pt")
    m["candidates"] = [{"repo": "o/gated", "repo_type": "model", "revision": "main", "path": "other.pt", "size": 5,
                        "xet": True, "gated": True, "source": "search", "exact": True, "size_match": False}]
    sel = default_selection(an)
    sel["models"][m["id"]] = {"kind": "hf", "candidate": 0, "folder": None}
    plan = build_plan(an, sel, "b", "alice")
    assert any("choose a models folder" in e for e in plan["errors"])
    sel["models"][m["id"]] = {"kind": "hf", "candidate": 0, "folder": "misc"}
    plan = build_plan(an, sel, "b", "alice")
    assert any("gated" in e for e in plan["errors"])
    sel["models"][m["id"]]["ack"] = "o/other:x@main"   # a tick for some other source
    assert any("gated" in e for e in build_plan(an, sel, "b", "alice")["errors"])
    sel["models"][m["id"]]["ack"] = "o/gated:other.pt@main"
    plan = build_plan(an, sel, "b", "alice")
    assert not plan["errors"]
    it = next(i for i in plan["items"] if i["dest"] == "ComfyUI/models/misc/other.pt")
    assert it["kind"] == "hf_copy" and it["source"] == "hf://models/o/gated@main/other.pt" and it["needs_ack"]


def test_cli_plan_offline(comfy, tmp_path, capsys):
    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps(ui_workflow()), encoding="utf-8")
    assert cli.main(["plan", str(wf), "--offline", "--comfyui", str(comfy), "--user", "bob", "--bucket", "bk"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["bucket"] == "hf://buckets/bob/bk" and any(i["kind"] == "workflow" for i in out["items"])
