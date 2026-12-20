import json
import time
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from wf2bucket import app as appmod
from wf2bucket import bucket
from wf2bucket import nodes as N
from .conftest import LOCAL, ui_workflow


class FakeBucketApi:
    def __init__(self, existing=None, fail=()):
        self.files = dict(existing or {})
        self.fail = fail
        self.created = []
        self.calls = []

    def create_bucket(self, bid, **k):
        self.created.append((bid, k))

    def list_bucket_tree(self, bid, recursive=None):
        return [NS(path=p, size=s) for p, s in self.files.items()]

    def get_bucket_paths_info(self, bid, paths):
        return [NS(path=p, size=self.files[p]) for p in paths if p in self.files]

    def batch_bucket_files(self, bid, add=None, **k):
        for src, dest in add or []:
            if any(f in dest for f in self.fail):
                raise RuntimeError("boom")
            self.files[dest] = len(src) if isinstance(src, bytes) else 1
            self.calls.append(("add", dest))

    def copy_files(self, src, dst):
        if any(f in dst for f in self.fail):
            raise RuntimeError("boom")
        self.calls.append(("copy", src, dst))
        self.files[dst.split(f"hf://buckets/alice/b/", 1)[1]] = 99


def plan_for(items):
    return {"bucket_id": "alice/b", "bucket_url": "u", "bucket_uri": "hf://buckets/alice/b", "errors": [],
            "script": "#!/bin/bash\n", "readme": "r", "items": items}


def wait(jid):
    for _ in range(100):
        if bucket.JOBS[jid]["state"] != "running":
            return bucket.JOBS[jid]
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_skips_same_size_isolates_errors_and_makes_public_bucket(monkeypatch, tmp_path):
    local = tmp_path / "m.bin"
    local.write_bytes(b"x" * 10)
    api = FakeBucketApi(existing={"ComfyUI/models/vae/same.safetensors": 5}, fail=("bad.safetensors",))
    monkeypatch.setattr(bucket, "make_api", lambda token: api)
    items = [
        {"id": "i0", "dest": "ComfyUI/models/vae/same.safetensors", "kind": "hf_copy", "size": 5,
         "source": "hf://o/r@main/same.safetensors"},
        {"id": "i1", "dest": "ComfyUI/models/vae/bad.safetensors", "kind": "hf_copy", "size": 99,
         "source": "hf://o/r@main/bad.safetensors"},
        {"id": "i2", "dest": "ComfyUI/models/vae/ok.safetensors", "kind": "hf_copy", "size": 99,
         "source": "hf://o/r@main/ok.safetensors"},
        {"id": "i3", "dest": "ComfyUI/models/loras/m.bin", "kind": "local_upload", "size": 10, "source": str(local)},
        {"id": "i4", "dest": "ComfyUI/user/default/workflows/w.json", "kind": "workflow", "size": None, "source": "w"},
        {"id": "i5", "dest": "ComfyUI/custom_nodes/install_custom_nodes.sh", "kind": "generated", "size": 12, "source": "g"},
    ]
    jid = bucket.start_job("tok", plan_for(items), {"workflow_bytes": b"{ \"orig\":1 }"})
    job = wait(jid)
    st = {i["id"]: i["status"] for i in job["items"]}
    assert st == {"i0": "skipped", "i1": "error", "i2": "done", "i3": "done", "i4": "done", "i5": "done"}
    assert api.created == [("alice/b", {"visibility": "public", "exist_ok": True})]
    assert ("copy", "hf://o/r@main/ok.safetensors", "hf://buckets/alice/b/ComfyUI/models/vae/ok.safetensors") in api.calls
    assert job["summary"]["errors"] == 1 and "tok" not in str(job)  # token never kept in job state


def test_start_job_refuses_plan_with_errors():
    p = plan_for([])
    p["errors"] = ["x"]
    with pytest.raises(ValueError):
        bucket.start_job(None, p, {})


def test_api_endpoints(monkeypatch, comfy):
    monkeypatch.setenv("COMFYUI_DIR", str(comfy))
    monkeypatch.setattr(bucket, "whoami", lambda token: {"name": "alice", "orgs": []})
    monkeypatch.setattr(bucket, "make_api", lambda token: FakeBucketApi())
    monkeypatch.setattr(bucket, "bucket_exists", lambda api, bid: bid == "alice/exists")
    monkeypatch.setattr(N, "fetch_json", lambda *a, **k: None)
    monkeypatch.setattr(N.Resolver, "__init__", lambda self, comfy, **k: _init(self, comfy))
    c = TestClient(appmod.app, base_url=LOCAL)
    assert "RulZ Workflow to Bucket Helper" in c.get("/").text
    assert c.get("/icon.png").headers["content-type"] == "image/png"
    assert c.get("/api/config").json()["comfy_dir"] == str(comfy)
    assert c.get("/api/whoami").json()["name"] == "alice"
    r = c.post("/api/analyze", json={"workflow_text": json.dumps(ui_workflow()), "filename": "wf.json", "offline": True})
    assert r.status_code == 200, r.text
    aid = r.json()["analysis_id"]
    assert "workflow_bytes" not in r.json()["analysis"]
    p = c.post("/api/plan", json={"analysis_id": aid, "bucket_name": "bkt", "selection": r.json()["selection"]})
    assert p.status_code == 200 and p.json()["bucket_id"] == "alice/bkt"
    assert c.post("/api/plan", json={"analysis_id": aid, "bucket_name": "bad name!"}).status_code == 400
    assert c.get("/api/bucket-status", params={"name": "exists"}).json()["exists"] is True
    pid = p.json()["plan_id"]
    assert c.post("/api/build", json={"plan_id": "nope"}).status_code == 404
    px = c.post("/api/plan", json={"analysis_id": aid, "bucket_name": "exists", "selection": r.json()["selection"]})
    assert c.post("/api/build", json={"plan_id": px.json()["plan_id"]}).status_code == 409   # exists, not confirmed
    ok = c.post("/api/build", json={"plan_id": pid})
    assert ok.status_code == 200
    job = wait(ok.json()["job_id"])
    assert job["state"] == "finished"
    assert c.get(f"/api/job/{job['id']}").json()["bucket_id"] == "alice/bkt"
    assert c.post("/api/analyze", json={"workflow_text": "{\"x\": 1}"}).status_code == 400
    assert c.post("/api/analyze", json={"workflow_text": "not json"}).status_code == 400


def _init(self, comfy):
    self.comfy, self.fetch, self.git = comfy, (lambda *a, **k: None), N.git_info
    self._core = self._local = self._mgr = None
    self._reg = {}
