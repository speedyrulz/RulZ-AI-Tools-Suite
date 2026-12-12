"""Phase 5: the demo's Datasets (scripts/demo_datasets.py through demo_runs.build and make_hooks) stay inside the
demo folder: the datasets, the Hugging Face zip list, its password file and the zip download (a fake, no network).
The real datasets folder and the real zip password file are only looked at for existence, size and change time."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))
sys.path.insert(0, str(APP / "tests"))

import demo_datasets  # noqa: E402
import webui  # noqa: E402
from test_demo_isolation import demo_server  # noqa: E402

from rulztrainer import hfzip  # noqa: E402
from rulztrainer.app import datasets  # noqa: E402

REAL_DATASETS = Path(webui.__file__).resolve().parent / "datasets"
REAL_PASSWORDS = Path.home() / ".rulztrainer" / "zip_passwords.json"
SENTINEL = "Zq9DemoZipPassw0rd_SENTINEL"


def looks(path: Path):
    """Existence, size and change time of a path and, for a folder, of its entries (never their content)."""
    if not path.exists():
        return None
    out = {"": (path.stat().st_size, path.stat().st_mtime_ns)}
    if path.is_dir():
        for p in path.iterdir():
            st = p.stat()
            out[p.name] = (st.st_size, st.st_mtime_ns)
    return out


def test_the_demo_datasets_stay_inside_the_demo_folder(tmp_path, monkeypatch):
    before = looks(REAL_DATASETS), looks(REAL_PASSWORDS)
    demo, info, hooks, ui, call = demo_server(tmp_path, monkeypatch)
    assert info["datasets"]["hf"] == demo_datasets.DEMO_HF_NAME
    assert Path(hooks.datasets.root()) == demo / "datasets" and hfzip.PASSWORDS == demo / "home" / "zip_passwords.json"
    rows = {d["name"]: d for d in call("GET", "/datasets").json()["datasets"]}
    assert {"demo-anna", "demo-pairs", "street", demo_datasets.DEMO_HF_NAME} <= set(rows)
    anna, pairs = rows["demo-anna"], rows["demo-pairs"]
    assert (anna["images"], anna["captions"]) == (4, 3) and rows["street"]["source"] == "registry"
    assert rows[demo_datasets.DEMO_HF_NAME]["exists"] is False
    pics = call("GET", f"/datasets/{pairs['id']}/pictures").json()
    assert pics["total"] == 7
    # slice 2: the seeded check (a near-identical group) and face scan; a new check and a Body scan run on fakes
    check = call("GET", f"/datasets/{pairs['id']}/check").json()
    assert check["near_dups"] == [{"pictures": ["beach_01.png", "beach_01_copy.png"], "score": 1.0}]
    look = call("GET", f"/datasets/{anna['id']}/look").json()
    assert look["mode"] == "face" and len(look["scores"]) == 4 and all(v is not None for v in look["scores"].values())
    job = call("POST", f"/datasets/{pairs['id']}/check", {}).json()["job"]
    assert ui.datasets().jobs.wait(job["id"], 10)["state"] == "done"
    job = call("POST", f"/datasets/{anna['id']}/look/scan", {"mode": "body", "baselines": ["anna_01.png"]}).json()
    assert ui.datasets().jobs.wait(job["job"]["id"], 10)["state"] == "done"
    plan = call("POST", f"/datasets/{pairs['id']}/near-dups/move",
                {"groups": [{"keep": "beach_01.png", "others": ["beach_01_copy.png"]}], "apply": False}).json()
    call("POST", f"/datasets/{pairs['id']}/near-dups/move",
         {"groups": [{"keep": "beach_01.png", "others": ["beach_01_copy.png"]}], "apply": True,
          "token": plan["token"]})
    assert (demo / "datasets" / "demo-pairs" / "excluded_by_look" / "beach_01_copy.png").is_file()
    assert call("POST", f"/datasets/{pairs['id']}/look/move-back", {}).json()["moved"] == ["beach_01_copy.png"]
    # a caption, a bulk change and its undo, all in DIR
    pic = call("GET", f"/datasets/{anna['id']}/pictures").json()["pictures"][2]
    call("PUT", f"/datasets/{anna['id']}/caption/{pic['name']}", {"text": "anna, new caption", "stamp": "none",
                                                                  "file": pic["caption"]["file"]})
    plan = call("POST", f"/datasets/{anna['id']}/captions/bulk", {"find": "anna", "replace": "ana"}).json()
    call("POST", f"/datasets/{anna['id']}/captions/bulk", {"find": "anna", "replace": "ana", "apply": True,
                                                           "token": plan["token"]})
    call("POST", f"/datasets/{anna['id']}/captions/undo")
    # the zip: a password, a download (the fake), then forget with its folder
    name = demo_datasets.DEMO_HF_NAME
    call("PUT", f"/datasets/hf/{name}/password", {"password": SENTINEL})
    plan = call("POST", f"/datasets/hf/{name}/download", {"apply": False}).json()
    job = call("POST", f"/datasets/hf/{name}/download", {"apply": True, "token": plan["token"]}).json()["job"]
    view = ui.datasets().jobs.wait(job["id"], 10)
    assert view["state"] == "done", view
    assert (demo / "datasets" / name / "zip_1.png").is_file()
    assert SENTINEL in (demo / "home" / "zip_passwords.json").read_text(encoding="utf-8")
    plan = call("POST", f"/datasets/hf/{name}/forget", {"delete_folder": True, "apply": False}).json()
    call("POST", f"/datasets/hf/{name}/forget", {"delete_folder": True, "apply": True, "token": plan["token"]})
    assert not (demo / "datasets" / name).exists()
    # a new dataset and a delete (removed inside DIR, never the Recycle Bin)
    made = call("POST", "/datasets", {"name": "demo-new"}).json()["id"]
    assert made == datasets.dataset_id(str(demo / "datasets" / "demo-new"), webui.ROOT)
    # (the demo's waiting runs have settings the classic check cannot read: it refuses, as the classic page does)
    refused = call("POST", f"/datasets/{made}/delete", {"apply": False}, ok=(409,)).json()
    assert refused["error"] == "refused" and "queued-one" in refused["message"]
    assert webui.QUEUE.path == demo / "output" / "_queue.json"
    webui.QUEUE.clear()
    plan = call("POST", f"/datasets/{made}/delete", {"apply": False}).json()
    call("POST", f"/datasets/{made}/delete", {"apply": True, "token": plan["token"]})
    assert not (demo / "datasets" / "demo-new").exists()
    assert (looks(REAL_DATASETS), looks(REAL_PASSWORDS)) == before
