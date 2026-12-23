import json
import os
import threading
import time

import pytest

from wf2bucket import bucket
from wf2bucket import nodes as N
from wf2bucket.models import CandidateFinder, LocalModels
from wf2bucket.parser import extract_models, parse_nodes, resolve_dir, safe_rel
from wf2bucket.plan import analyze, ack_key, build_plan, default_selection, hf_source_uri, pack_files
from .conftest import LOCAL, ui_workflow
from .test_bucket_app import FakeBucketApi, plan_for, wait


def wf_with(value, directory=None, ntype="LoraLoader"):
    props = {"models": [{"name": value, "url": "u", "directory": directory}]} if directory else {}
    return {"nodes": [{"id": 1, "type": ntype, "widgets_values": [value], "properties": props}]}


# ---- 1. path escape ----
@pytest.mark.parametrize("bad", ["../secret.safetensors", "a/../../x.safetensors", "/etc/x.safetensors",
                                 "C:\\Windows\\x.safetensors", "..\\x.safetensors", "D:x.safetensors"])
def test_unsafe_model_names_are_refused(comfy, bad):
    assert safe_rel(bad) is None
    nodes, _ = parse_nodes(wf_with(bad))
    m = extract_models(nodes)[0]
    assert m.invalid
    assert LocalModels(str(comfy)).find(bad) is None
    an = analyze(wf_with(bad), "w", str(comfy), offline=True)
    assert an["models"][0]["local_path"] is None
    sel = {"models": {"m0": {"kind": "local", "folder": "loras"}}, "packs": {}}
    assert any("refused" in e for e in build_plan(an, sel, "bkt", "alice")["errors"])
    sel["models"]["m0"]["kind"] = "skip"
    assert any("refused" in w for w in build_plan(an, sel, "bkt", "alice")["warnings"])


def test_local_find_does_not_escape_models_root(comfy):
    (comfy / "secret.safetensors").write_bytes(b"s")
    lm = LocalModels(str(comfy))
    assert lm.find("../secret.safetensors", "loras") is None
    assert lm.find("x.safetensors", "../") is None


def test_unsafe_folder_refused(comfy):
    an = analyze(ui_workflow(), "w", str(comfy), offline=True)
    sel = default_selection(an)
    mid = next(m["id"] for m in an["models"] if m["name"] == "ae.safetensors")
    for bad in ["../../etc", "/abs", "C:x", "a/../b"]:
        sel["models"][mid]["folder"] = bad
        assert any("unsafe models folder" in e for e in build_plan(an, sel, "bkt", "alice")["errors"])
    nodes, _ = parse_nodes(wf_with("x.safetensors", directory="../../etc"))
    assert "unsafe folder" in extract_models(nodes)[0].invalid


def test_symlinked_model_allowed_and_real_source_shown(comfy, tmp_path):
    other = tmp_path / "other_drive"
    other.mkdir()
    (other / "big.safetensors").write_bytes(b"z" * 7)
    link = comfy / "models" / "loras" / "big.safetensors"
    try:
        os.symlink(other / "big.safetensors", link)
    except OSError:
        pytest.skip("no symlinks")
    an = analyze(wf_with("big.safetensors"), "w", str(comfy), offline=True)
    plan = build_plan(an, default_selection(an), "bkt", "alice")
    it = next(i for i in plan["items"] if i["kind"] == "local_upload")
    assert not plan["errors"] and it["size"] == 7
    assert it["real_source"] == os.path.realpath(other / "big.safetensors") != it["source"]


# ---- 2. pack files ----
def test_pack_files_skips_secrets_and_outside_symlinks(tmp_path):
    pack = tmp_path / "pack"
    (pack / ".github").mkdir(parents=True)
    (pack / ".github" / "ci.yml").write_text("x")
    (pack / "a.py").write_text("x")
    for n in [".env", ".env.local", "id.key", "cert.pem", ".gitignore"]:
        (pack / n).write_text("secret")
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    try:
        os.symlink(outside, pack / "link.txt")
        os.symlink(pack / "a.py", pack / "inside_link.py")
    except OSError:
        pytest.skip("no symlinks")
    files, skipped = pack_files(str(pack))
    rels = sorted(r for _, r in files)
    assert rels == ["a.py", "inside_link.py"]
    assert skipped >= 6   # .env, .env.local, id.key, cert.pem, .gitignore, link.txt (+ .github dir)


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_pack_files_skips_junctions_and_never_loops(tmp_path):
    import _winapi
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "a.py").write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("private")
    _winapi.CreateJunction(str(outside), str(pack / "out"))   # a folder elsewhere on the disk
    _winapi.CreateJunction(str(pack), str(pack / "loop"))     # the pack itself: os.walk would go round forever
    files, skipped = pack_files(str(pack))
    assert sorted(r for _, r in files) == ["a.py"]
    assert skipped == 2


def test_plan_reports_skipped_pack_files(comfy):
    (comfy / "custom_nodes" / "LonelyPack" / ".env").write_text("k=v")
    an = analyze(ui_workflow(), "w", str(comfy), offline=True,
                 resolver=N.Resolver(str(comfy), fetch=lambda *a, **k: None))
    plan = build_plan(an, default_selection(an), "bkt", "alice")
    lp = next(i for i in plan["items"] if i["dest"].endswith("/LonelyPack/"))
    assert lp["skipped_files"] >= 1 and plan["skipped_pack_files"] >= 1 and lp["files"] == 3


# ---- 3/4. gated unknown + ack bound to the source ----
def cand(gated, repo="o/r", path="m.safetensors", rev="main"):
    return {"repo": repo, "repo_type": "model", "revision": rev, "path": path, "size": 5, "xet": True,
            "gated": gated, "source": "search", "exact": True, "size_match": False}


def test_unknown_gated_needs_tick_bound_to_candidate(comfy):
    an = analyze(wf_with("m.safetensors"), "w", str(comfy), offline=True)
    m = an["models"][0]
    m["candidates"] = [cand(None), cand(None, repo="o/other")]
    sel = {"models": {m["id"]: {"kind": "hf", "candidate": 0, "folder": "loras"}}, "packs": {}}
    assert any("unknown gated" in e for e in build_plan(an, sel, "bkt", "alice")["errors"])
    sel["models"][m["id"]]["ack"] = ack_key(m["candidates"][1])        # tick given for another source
    assert build_plan(an, sel, "bkt", "alice")["errors"]
    sel["models"][m["id"]]["ack"] = ack_key(m["candidates"][0])
    assert not build_plan(an, sel, "bkt", "alice")["errors"]
    m["candidates"][0]["gated"] = False                                # known not gated: no tick needed
    sel["models"][m["id"]].pop("ack")
    assert not build_plan(an, sel, "bkt", "alice")["errors"]


def test_finder_marks_gated_unknown_when_lookup_fails():
    class Api:
        def repo_info(self, *a, **k):
            raise RuntimeError("down")

        def get_paths_info(self, repo, paths, **k):
            from types import SimpleNamespace as NS
            return [NS(path=paths[0], size=5, lfs=None, xet_hash="h")]

    from wf2bucket.parser import ModelRef
    ref = ModelRef("m.safetensors", "loras", "loader", url="https://huggingface.co/o/r/resolve/main/m.safetensors")
    c = CandidateFinder(Api(), fetch=lambda *a, **k: None).find(ref, None)[0]
    assert c["gated"] is None


# ---- 6/7. job behaviour ----
def run_job(monkeypatch, api, items, analysis=None):
    monkeypatch.setattr(bucket, "make_api", lambda token: api)
    bucket.JOBS.clear()
    return wait(bucket.start_job("tok", plan_for(items), analysis or {"workflow_bytes": b'{ "orig" :1 }'}))


def test_local_pack_skips_only_equal_size_and_continues_after_batch_failure(monkeypatch, tmp_path):
    pack = tmp_path / "p"
    pack.mkdir()
    for i in range(250):
        (pack / f"f{i:03}.py").write_text("x" * 3)
    api = FakeBucketApi(existing={"ComfyUI/custom_nodes/p/f000.py": 3, "ComfyUI/custom_nodes/p/f001.py": 999})
    orig = api.batch_bucket_files
    calls = []

    def flaky(bid, add=None, **k):
        calls.append(len(add))
        if len(calls) == 1:
            raise RuntimeError("first batch down")
        return orig(bid, add=add, **k)
    api.batch_bucket_files = flaky
    item = {"id": "i0", "dest": "ComfyUI/custom_nodes/p/", "kind": "local_pack", "source": str(pack), "size": 750, "files": 250}
    job = run_job(monkeypatch, api, [item])
    assert calls == [200, 49]                       # f000 (same size) skipped; f001 (different size) re-uploaded
    it = job["items"][0]
    assert it["status"] == "error" and "200 of 249" in it["message"]
    assert len(api.files) == 2 + 49                  # the second batch still went through
    assert job["summary"]["errors"] == 1


def test_pack_changed_since_plan_is_an_error(monkeypatch, tmp_path):
    pack = tmp_path / "p"
    pack.mkdir()
    (pack / "a.py").write_text("x")
    item = {"id": "i0", "dest": "ComfyUI/custom_nodes/p/", "kind": "local_pack", "source": str(pack), "size": 1, "files": 5}
    job = run_job(monkeypatch, FakeBucketApi(), [item])
    assert job["items"][0]["status"] == "error" and "changed since the plan" in job["items"][0]["message"]


def test_generated_and_workflow_always_upload_with_original_bytes(monkeypatch):
    api = FakeBucketApi(existing={"README.md": 1, "ComfyUI/user/default/workflows/w.json": 13,
                                  "ComfyUI/custom_nodes/install_custom_nodes.sh": 12})
    items = [{"id": "i0", "dest": "ComfyUI/user/default/workflows/w.json", "kind": "workflow", "size": 13, "source": "w"},
             {"id": "i1", "dest": "ComfyUI/custom_nodes/install_custom_nodes.sh", "kind": "generated", "size": 12, "source": "g"},
             {"id": "i2", "dest": "README.md", "kind": "generated", "size": 1, "source": "g"}]
    seen = []
    orig = api.batch_bucket_files
    api.batch_bucket_files = lambda bid, add=None, **k: (seen.extend(add), orig(bid, add=add, **k))[1]
    job = run_job(monkeypatch, api, items)
    assert [i["status"] for i in job["items"]] == ["done", "done", "done"]   # same size, still uploaded
    assert (b'{ "orig" :1 }', "ComfyUI/user/default/workflows/w.json") in seen  # original bytes, not re-serialised


# ---- 10/11/12 ----
def test_summary_is_set_before_state_finished_and_snapshot_is_a_copy(monkeypatch):
    api = FakeBucketApi()
    monkeypatch.setattr(bucket, "make_api", lambda token: api)
    bucket.JOBS.clear()
    items = [{"id": f"i{n}", "dest": f"README{n}.md", "kind": "generated", "size": 1, "source": "g"} for n in range(30)]
    jid = bucket.start_job("tok", plan_for(items), {"workflow_bytes": b"{}"})
    for _ in range(2000):
        snap = bucket.snapshot(jid)
        if snap["state"] == "finished":
            assert snap["summary"] is not None
            break
        assert snap["summary"] is None
        time.sleep(0.001)
    snap["items"][0]["status"] = "tampered"
    assert bucket.snapshot(jid)["items"][0]["status"] != "tampered"


def test_only_one_job_at_a_time(monkeypatch):
    gate = threading.Event()

    class Slow(FakeBucketApi):
        def create_bucket(self, *a, **k):
            gate.wait(5)
    monkeypatch.setattr(bucket, "make_api", lambda token: Slow())
    bucket.JOBS.clear()
    items = [{"id": "i0", "dest": "README.md", "kind": "generated", "size": 1, "source": "g"}]
    jid = bucket.start_job("tok", plan_for(items), {"workflow_bytes": b"{}"})
    with pytest.raises(bucket.JobBusy):
        bucket.start_job("tok", plan_for(items), {"workflow_bytes": b"{}"})
    gate.set()
    wait(jid)
    wait(bucket.start_job("tok", plan_for(items), {"workflow_bytes": b"{}"}))   # free again


def test_redact():
    tok = "abc-secret-token"
    out = bucket.redact(f"401 for {tok} and hf_{'A' * 25} done", tok)
    assert tok not in out and "hf_AAAA" not in out and out.count("[token]") == 2


def test_errors_in_job_are_redacted(monkeypatch):
    api = FakeBucketApi()

    def boom(*a, **k):
        raise RuntimeError("bad auth tok hf_" + "B" * 30)
    api.batch_bucket_files = boom
    job = run_job(monkeypatch, api, [{"id": "i0", "dest": "README.md", "kind": "generated", "size": 1, "source": "g"}])
    text = str(job)
    assert "tok hf_" not in text and "hf_BBBB" not in text and "[token]" in text


def test_api_errors_redacted(monkeypatch):
    from fastapi.testclient import TestClient
    from wf2bucket import app as appmod

    def boom(token):
        raise RuntimeError(f"nope {token}")
    monkeypatch.setattr(bucket, "whoami", boom)
    r = TestClient(appmod.app, base_url=LOCAL).get("/api/whoami", headers={"X-HF-Token": "my-secret-token"})
    assert r.status_code == 401 and "my-secret-token" not in r.text


# ---- 7b. only the app's own page may use the API ----
def test_api_refuses_other_hosts_origins_and_non_json(monkeypatch):
    from fastapi.testclient import TestClient
    from wf2bucket import app as appmod
    called = []
    monkeypatch.setattr(appmod, "detect_folders", lambda: called.append(1) or [])
    own = TestClient(appmod.app, base_url=LOCAL)
    assert own.get("/api/config").status_code == 200
    assert own.post("/api/comfy-folders", json={}, headers={"Origin": LOCAL}).status_code == 200
    assert TestClient(appmod.app, base_url="http://localhost:7865").post("/api/comfy-folders", json={}).status_code == 200
    # DNS rebinding: another site's name pointed at 127.0.0.1
    assert TestClient(appmod.app, base_url="http://evil.example:7865").get("/api/config").status_code == 403
    # another site (or another app on this PC, or a sandboxed frame) calling in
    for origin in ["http://evil.example", "http://127.0.0.1:9999", "null", "https://127.0.0.1:7865"]:
        assert own.post("/api/comfy-folders", json={}, headers={"Origin": origin}).status_code == 403, origin
    # a form or text/plain POST needs no permission from the browser: refused before it runs
    analyze = {"workflow_text": "{}", "comfy_dir": "\\\\evil-host\\share"}
    assert own.post("/api/analyze", content=json.dumps(analyze), headers={"Content-Type": "text/plain"}).status_code == 415
    assert own.post("/api/comfy-folders", data={"x": "1"}).status_code == 415
    assert own.get("/api/comfy-folders").status_code == 405    # a picture or link cannot start WSL
    assert len(called) == 2


# ---- 8. directory normalisation ----
def test_resolve_dir():
    assert resolve_dir("models/loras/", None)[:2] == ("loras", "properties")
    assert resolve_dir("loras//", "vae")[:2] == ("loras", "properties")
    assert resolve_dir("weird_folder", "vae")[:2] == ("vae", "loader")      # unknown name loses to the loader table
    assert resolve_dir("weird_folder", None)[:2] == ("weird_folder", "properties")
    assert resolve_dir("models", "vae")[:2] == ("vae", "loader")
    assert resolve_dir("../x", "vae")[2]


# ---- 9. folder name collisions ----
def test_same_name_different_repos_get_distinct_folders(comfy):
    wf = {"nodes": [{"id": 1, "type": "NodeA", "properties": {"aux_id": "alice/Pack"}},
                    {"id": 2, "type": "NodeB", "properties": {"aux_id": "bob/Pack"}}]}
    nodes, sg = parse_nodes(wf)
    packs, warns = N.resolve_packs(nodes, sg, N.Resolver(str(comfy), fetch=lambda *a, **k: None))
    names = sorted(p["name"] for p in packs)
    assert names == ["Pack", "Pack-bob"] and warns
    script = N.__name__ and __import__("wf2bucket.plan", fromlist=["x"]).install_script(packs, True)
    assert "install_pack Pack-bob https://github.com/bob/Pack.git" in script


# ---- 13. hf:// URIs ----
def test_hf_uri_encoding():
    assert hf_source_uri(cand(False, rev="main")) == "hf://models/o/r@main/m.safetensors"
    u = hf_source_uri(cand(False, rev="feature/x"))
    assert "@feature%2Fx/" in u
    assert hf_source_uri(cand(False, rev=None)) == "hf://models/o/r/m.safetensors"
    assert hf_source_uri(cand(False, path="sub dir/m@1.safetensors")).endswith("/sub dir/m@1.safetensors")
    with pytest.raises(Exception):
        hf_source_uri(cand(False, path="a//b.safetensors"))


def test_plan_error_for_ambiguous_uri(comfy):
    an = analyze(wf_with("m.safetensors"), "w", str(comfy), offline=True)
    m = an["models"][0]
    m["candidates"] = [cand(False, path="a//m.safetensors")]
    sel = {"models": {m["id"]: {"kind": "hf", "candidate": 0, "folder": "loras"}}, "packs": {}}
    assert any("safe hf:// copy" in e for e in build_plan(an, sel, "bkt", "alice")["errors"])
