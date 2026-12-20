import os
import subprocess
from pathlib import Path

import pytest

from wf2bucket import nodes as N
from wf2bucket.parser import parse_nodes
from .conftest import ui_workflow


def fake_fetch(table):
    def f(url, *a, **k):
        return table.get(url)
    return f


def fake_git(info):
    return lambda path: info.get(Path(path).name, {"remote": None, "head": None})


def resolve(comfy, fetch=None, git=None, wf=None):
    nodes, sg = parse_nodes(wf or ui_workflow())
    rs = N.Resolver(str(comfy), fetch=fetch or fake_fetch({}), git=git or N.git_info)
    packs, warns = N.resolve_packs(nodes, sg, rs)
    return {p["name"]: p for p in packs}, warns


def test_core_scan(comfy):
    core = N.scan_core_nodes(str(comfy))
    assert {"KSampler", "LoraLoader", "SamplerCustomAdvanced", "CLIPTextEncodeFlux", "SomeApiNode"} <= core
    assert N.scan_core_nodes(str(comfy)) == core  # cached path


def test_normalize_and_commit_detection():
    assert N.norm_repo("git@github.com:o/r.git") == "https://github.com/o/r"
    assert N.norm_repo("https://github.com/o/r.git/") == "https://github.com/o/r"
    assert N.looks_like_commit("5c7c2fe54b12") and N.looks_like_commit("abcdef1")
    assert not N.looks_like_commit("1.0.26103000") and not N.looks_like_commit("0.44.0")
    assert not N.looks_like_commit("20260101") and not N.looks_like_commit(None)


def test_grouping_and_resolution(comfy):
    table = {N.REGISTRY_URL.format("some-pack"): {"repository": "https://github.com/me/Some-Pack.git"}}
    packs, warns = resolve(comfy, fetch=fake_fetch(table))
    assert set(packs) == {"Some-Pack", "Aux-Repo", "ComfyUI-GitPack", "LonelyPack"}  # core, Note, subgraph skipped
    sp = packs["Some-Pack"]
    assert sp["repo"] == "https://github.com/me/Some-Pack" and sp["resolved_by"] == "registry"
    assert sp["commit"] == "abcdef1234567" and sp["commit_source"] == "workflow"  # ver looks like a commit
    ax = packs["Aux-Repo"]
    assert ax["repo"] == "https://github.com/owner/Aux-Repo" and ax["resolved_by"] == "aux_id"
    assert ax["commit"] is None  # ver 1.2.3 is a version, no local copy
    assert not warns


def test_manager_map_fallback(comfy):
    mgr = {"https://github.com/x/MapPack": [["CustomLoaderX"], {"title_aux": "t"}]}
    packs, _ = resolve(comfy, fetch=fake_fetch({N.MANAGER_MAP_URL: mgr}))
    assert packs["MapPack"]["resolved_by"] == "manager-map"


def test_local_scan_git_and_local_only(comfy):
    info = {"ComfyUI-GitPack": {"remote": "https://github.com/me/ComfyUI-GitPack", "head": "f" * 40}}
    packs, _ = resolve(comfy, git=fake_git(info))
    g = packs["ComfyUI-GitPack"]
    assert g["repo"] == "https://github.com/me/ComfyUI-GitPack" and g["resolved_by"] == "local-git"
    assert g["commit"] == "f" * 40 and g["commit_source"] == "local"
    lo = packs["LonelyPack"]
    assert lo["local_only"] and lo["repo"] is None and lo["local_path"].endswith("LonelyPack")


def test_local_head_used_when_workflow_has_no_hash(comfy):
    wf = {"nodes": [{"id": 1, "type": "GitNode", "properties": {"aux_id": "me/ComfyUI-GitPack", "ver": "1.0"}}]}
    info = {"ComfyUI-GitPack": {"remote": "https://github.com/me/ComfyUI-GitPack", "head": "a" * 40}}
    packs, _ = resolve(comfy, git=fake_git(info), wf=wf)
    assert packs["ComfyUI-GitPack"]["commit"] == "a" * 40
    # a local copy with a different remote must not provide the pin
    info2 = {"ComfyUI-GitPack": {"remote": "https://github.com/other/fork", "head": "a" * 40}}
    packs, _ = resolve(comfy, git=fake_git(info2), wf=wf)
    assert packs["ComfyUI-GitPack"]["commit"] is None


def test_unresolved_pack_warns(comfy):
    wf = {"nodes": [{"id": 1, "type": "Nope", "properties": {"cnr_id": "ghost"}}]}
    packs, warns = resolve(comfy, wf=wf)
    assert packs["ghost"]["repo"] is None and not packs["ghost"]["local_only"] and warns


def test_git_info_ignores_enclosing_repo(comfy):
    # LonelyPack lives inside tmp, not in a repo; a repo above it must not be mistaken for its own
    subprocess.run(["git", "-C", str(comfy), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(comfy), "remote", "add", "origin", "https://github.com/me/ComfyUI.git"], check=True)
    assert N.git_info(str(comfy / "custom_nodes" / "LonelyPack")) == {"remote": None, "head": None}


def test_git_info_reads_its_own_repo(comfy):
    pack = comfy / "custom_nodes" / "ComfyUI-GitPack"
    subprocess.run(["git", "-C", str(pack), "remote", "add", "origin", "git@github.com:me/ComfyUI-GitPack.git"], check=True)
    assert N.git_info(str(pack))["remote"] == "https://github.com/me/ComfyUI-GitPack"


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
def test_git_info_matches_a_windows_path_in_any_case_and_slash(comfy):
    # git answers C:/Users/..., the pack folder may be typed as c:\USERS\...: the same folder either way
    pack = comfy / "custom_nodes" / "ComfyUI-GitPack"
    subprocess.run(["git", "-C", str(pack), "remote", "add", "origin", "https://github.com/me/ComfyUI-GitPack"], check=True)
    assert N.git_info(str(pack).upper())["remote"] == "https://github.com/me/ComfyUI-GitPack"
    assert N.same_dir(str(pack).replace("\\", "/"), str(pack).lower())
