"""The audit of 2027-01-02, the new UI's server side: a race's likeness column, the settings' saves, a run queue that
cannot be read (nothing is deleted or trimmed then, and the queue view says so), an error line that was unreadable once,
what a remote run's status lets through, and the caption search of a large dataset. Everything is in a temporary
folder."""
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import awake, gpubusy, power, train_queue  # noqa: E402
from rulztrainer.app import datasets, jobs, recipes, remoterun, runlist, runremove  # noqa: E402
from test_app_datasets import anna, w  # noqa: E402,F401
from test_app_runs_api import BASE, HERE, get, isolated_home, post, rows, world  # noqa: E402,F401


def quiet(world):
    """The server's own 500 as an answer (the test client would raise it)."""
    world.client = TestClient(world.client.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    return world


def files_of(answer: dict) -> dict:
    return {f["name"]: f for g in answer["groups"] for f in g["files"]}


# ---------------------------------------------------------------- a race's saved files


@pytest.mark.parametrize("race", ["lowdrop", "relay"])
def test_a_races_files_show_their_own_configurations_likeness(world, race):
    """The list of the whole race and the one of each configuration say the same about a file."""
    info = world.info["races"][race]
    whole = files_of(get(world, f"/runs/{info['id']}/saved").json())
    compared = set()
    for name in info["names"]:
        for file, row in files_of(get(world, f"/runs/{info['id']}~{name}/saved").json()).items():
            assert (file, whole[file]["likeness"]) == (file, row["likeness"])
            compared.add(row["likeness"])
    assert len(compared - {None}) >= 2


def test_the_files_after_a_race_have_the_likeness_of_the_run_that_went_on(world):
    info = world.info["races"]["lowdrop"]
    whole = files_of(get(world, f"/runs/{info['id']}/saved").json())
    status = json.loads((Path(world.info["runs"]["race_lowdrop"]["folder"]) / "status.json").read_text("utf-8"))
    at300 = next(p for p in status["probes"] if p["step"] == 300)
    assert whole["race-lowdrop_000300.safetensors"]["likeness"] == round(at300["combined_ema"], 1)


def remote_saved(status: dict, names: list[str], job: str = "far") -> dict:
    files = [{"rel": n, "size": 1, "mtime": 1.0} for n in names]
    relay = SimpleNamespace(view=lambda rec: {"capability": "full", "identity": "ok"}, entry=lambda key: {"loras": files},
                            cached_rels=lambda key: set(), cleaned=lambda key, j: remoterun.clean(status, j))
    run = SimpleNamespace(fleet_record=lambda: {"key": "1:far", "job": job}, relay=lambda: relay)
    return files_of(remoterun.saved_answer(run))


def probe(name: str, step: int, score: float, best: float, best_step: int) -> dict:
    return {"step": step, "combined_ema": score, "best": best, "best_step": best_step,
            "images": [f"probes/{name + '_' if name else ''}step{step:06d}_face_s1.png"]}


def test_a_race_on_a_rental_shows_each_files_own_likeness():
    got = remote_saved({"race": {"names": ["lo", "hi"]},
                        "probes": [probe("lo", 100, 41.0, 41.0, 100), probe("hi", 100, 30.0, 30.0, 100),
                                   probe("lo", 200, 52.0, 52.0, 200), probe("hi", 200, 28.0, 30.0, 100)]},
                       ["far_lo_000100.safetensors", "far_hi_000100.safetensors", "far_lo_000200.safetensors",
                        "far_lo_best.safetensors", "far_hi_best.safetensors", "far_best.safetensors"])
    assert {n: (f["step"], f["likeness"]) for n, f in got.items()} == {
        "far_lo_000100.safetensors": (100, 41.0), "far_hi_000100.safetensors": (100, 30.0),
        "far_lo_000200.safetensors": (200, 52.0), "far_lo_best.safetensors": (200, 52.0),
        "far_hi_best.safetensors": (100, 30.0), "far_best.safetensors": (None, None)}  # (whose it is, is not known)


def test_a_plain_run_on_a_rental_keeps_its_likeness():
    got = remote_saved({"probes": [probe("", 100, 41.0, 41.0, 100)]},
                       ["far_000100.safetensors", "far_best.safetensors"])
    assert [(f["step"], f["likeness"]) for f in got.values()] == [(100, 41.0), (100, 41.0)]


# ---------------------------------------------------------------- what a remote run's status lets through


def test_a_remote_status_keeps_the_failed_side_job_and_the_training_notice():
    raw = {"step": 5, "side_job_error": "The save at step 500: No space left on device",
           "training_notice": "body_loss_weight is off: no person masks."}
    assert remoterun.clean(raw, "far") == raw
    assert remoterun.clean({"step": 5, "side_job_error": {"a": 1}, "training_notice": ["x"]}, "far") == {"step": 5}


def test_the_run_status_of_this_pc_has_them_too(world):
    st = Path(world.info["runs"]["finished"]["folder"]) / "status.json"
    raw = {**json.loads(st.read_text("utf-8")), "side_job_error": "The save: disk full", "training_notice": "x is off"}
    st.write_text(json.dumps(raw), encoding="utf-8")
    shown = get(world, f"/runs/{world.info['runs']['finished']['id']}/status").json()["status"]
    assert (shown["side_job_error"], shown["training_notice"]) == ("The save: disk full", "x is off")


# ---------------------------------------------------------------- a run queue that cannot be read


def break_queue(world, monkeypatch, how: str):
    path = world.hooks.queue().path
    if how == "damaged":
        path.write_text('{"waiting": [{"job": "fin', encoding="utf-8")
        return

    def held(p):
        raise PermissionError(13, "held by another program", str(p))

    monkeypatch.setattr(train_queue, "read_object", held)


@pytest.mark.parametrize("how", ["damaged", "locked"])
def test_no_folder_is_deleted_while_the_queue_cannot_be_read(world, monkeypatch, how):
    rid, folder = world.info["runs"]["failed"]["id"], Path(world.info["runs"]["failed"]["folder"])
    good = post(world, "/runs/remove-plan", {"ids": [rid]}).json()
    assert good["runs"][0]["files"] == "delete"
    break_queue(world, monkeypatch, how)
    plan = post(world, "/runs/remove-plan", {"ids": [rid]}).json()
    assert (plan["runs"][0]["files"], plan["runs"][0]["why"]) == ("keep", runremove.QUEUE_UNREAD)
    # a plan made before the queue broke deletes nothing either
    done = post(world, "/runs/remove", {"ids": [rid], "files": True, "plan": {rid: good["runs"][0]["token"]}}).json()
    assert done["deleted"]["folders"] == 0 and done["failed"][0]["id"] == rid and folder.is_dir()


def test_a_waiting_run_keeps_its_folder_whatever_the_classic_names_say(world):
    """webui.busy_job_names shows an unreadable queue as an empty one: the queue itself is asked."""
    folder = Path(world.info["runs"]["failed"]["folder"])
    world.hooks.busy_job_names = lambda: set()
    world.hooks.queue().add({"job_name": folder.name})
    plan = post(world, "/runs/remove-plan", {"ids": [world.info["runs"]["failed"]["id"]]}).json()
    assert plan["runs"][0]["why"] == runremove.IN_USE


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("how", ["damaged", "locked"])
def test_keep_newest_moves_nothing_while_the_queue_cannot_be_read(world, monkeypatch, how, apply):
    folder = Path(world.info["runs"]["finished"]["folder"])
    before = sorted(p.name for p in folder.iterdir())
    break_queue(world, monkeypatch, how)
    r = post(world, f"/runs/{world.info['runs']['finished']['id']}/trim", {"keep": 1, "apply": apply})
    assert r.status_code == 409 and "queue cannot be read" in r.json()["message"], r.text
    assert sorted(p.name for p in folder.iterdir()) == before


def test_the_queue_view_says_what_is_wrong_with_the_queue(world):
    queue = world.hooks.queue()
    queue.problem = lambda: ""
    assert get(world, "/runs").json()["queue"]["problem"] == ""
    queue.problem = lambda: "The queue file was damaged."
    assert get(world, "/runs").json()["queue"]["problem"] == "The queue file was damaged."
    world.hooks.queue = lambda: SimpleNamespace(snapshot=lambda: {"waiting": []})  # (a queue that cannot tell)
    assert get(world, "/runs").json()["queue"]["problem"] == ""


@pytest.mark.parametrize("how", ["damaged", "locked"])
def test_the_pills_queue_is_unknown_while_it_cannot_be_read(world, monkeypatch, how):
    assert get(world, "/state").json()["queue"]["waiting"] == len(world.info["queue"])
    break_queue(world, monkeypatch, how)
    assert get(world, "/state").json()["queue"] is None


# ---------------------------------------------------------------- a failed run's error line


def lister(folder):
    found = iter(folder) if isinstance(folder, list) else None
    o = runlist.RunLister.__new__(runlist.RunLister)
    o._lock, o._errors = threading.Lock(), {}
    o.res = SimpleNamespace(history_job_dir=lambda rec, records: next(found) if found else folder,
                            history_index=lambda: SimpleNamespace(records=[]))
    return o


def test_an_error_line_that_could_not_be_read_once_is_read_again(tmp_path, monkeypatch):
    answers = iter([None, {"error": "CUDA out of memory"}])  # (a third read would raise StopIteration: it is kept)
    monkeypatch.setattr(jobs, "read_status", lambda d: next(answers))
    o = lister(tmp_path)
    assert [o._failed_line({"id": "a", "updated": 1}) for _ in range(3)] == [None] + ["CUDA out of memory"] * 2


def test_a_folder_that_was_away_is_looked_for_again_but_not_at_every_list(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(runlist.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(jobs, "read_status", lambda d: {"error": "disk full"})
    o, rec = lister([None, tmp_path]), {"id": "a", "updated": 1}
    assert o._failed_line(rec) is None and o._failed_line(rec) is None
    clock[0] += runlist.STATE_SECONDS + 1
    assert o._failed_line(rec) == "disk full" and o._failed_line(rec) == "disk full"


# ---------------------------------------------------------------- settings


def test_after_queue_keeps_its_action_when_the_save_fails(world, tmp_path, monkeypatch):
    after = power.AfterQueue()
    world.hooks.after_queue, world.hooks.settings_file = (lambda: after), tmp_path / "s.json"
    assert post(world, "/settings/after", {"action": "sleep"}, method="PUT").json()["action"] == "sleep"

    def locked(*a, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(power, "save", locked)
    for action in ("nothing", "shutdown"):
        assert action in power.ACTIONS
        r = post(world, "/settings/after", {"action": action}, method="PUT")
        assert r.status_code == 500 and "Could not save" in r.json()["message"]
        assert after.action == power.load(tmp_path / "s.json")["action"] == "sleep"


def test_two_settings_of_this_pc_saved_at_once_are_both_kept(tmp_path, monkeypatch):
    """Both saves read "pc" before either writes it, unless the reading is under the file's lock too."""
    from rulztrainer import notify

    path, real, meet = tmp_path / "s.json", notify.read_key, threading.Barrier(2)

    def read(p, key):
        value = real(p, key)
        try:
            meet.wait(0.3)
        except threading.BrokenBarrierError:
            pass
        return value

    monkeypatch.setattr(notify, "read_key", read)
    saves = [threading.Thread(target=awake.save, args=(path, {"keep_awake": False})),
             threading.Thread(target=gpubusy.save, args=(path, 7.5))]
    for t in saves:
        t.start()
    for t in saves:
        t.join()
    assert json.loads(path.read_text("utf-8"))["pc"] == {"keep_awake": False, "gpu_busy_warn_gb": 7.5}


@pytest.mark.parametrize("channel", [{"id": [1], "kind": "ntfy"}, {"kind": {}}, {"kind": [1]},
                                     {"kind": "ntfy", "events": [["failed"]]}])
def test_a_malformed_channel_is_refused(world, tmp_path, channel):
    world.hooks.settings_file = tmp_path / "s.json"
    quiet(world)
    for method, route, body in (("PUT", "/settings/notify", {"channels": [channel]}),
                                ("POST", "/settings/notify/test", {"channel": channel})):
        r = post(world, route, body, method=method)
        assert (r.status_code, r.json().get("error")) == (400, "bad_request"), (route, r.text)


def test_a_rev_of_thousands_of_digits_is_refused(w):
    client = TestClient(w.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    r = client.get("/api/v1/train/conflicts?id=x&rev=" + "9" * 5000)
    assert (r.status_code, r.headers["content-type"]) == (400, "application/json") and r.json()["error"] == "bad_request"


def test_a_recipe_that_cannot_be_deleted_says_why(w, tmp_path, monkeypatch):
    held = tmp_path / "r" / "mine.yaml"
    held.parent.mkdir()
    held.write_text("x", encoding="utf-8")
    monkeypatch.setattr(recipes, "path_of", lambda slug: held)

    def no(self, missing_ok=False):
        raise PermissionError(13, "used by another process", str(self))

    monkeypatch.setattr(Path, "unlink", no)
    client = TestClient(w.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    r = client.delete("/api/v1/recipes/mine", headers=w.token)
    assert r.status_code == 400 and "used by another process" in r.json()["message"] and held.is_file()


# ---------------------------------------------------------------- the caption search


def old(path: Path, seconds: float = 60.0) -> None:
    """As if the file was last written a while ago (one written a moment ago is read each time)."""
    t = time.time() - seconds
    os.utime(path, (t, t))


def search(w, ident: str, **query) -> dict:
    return w.client.get(f"/api/v1/datasets/{ident}/pictures", params=query).json()


def test_the_caption_search_reads_a_file_again_only_when_it_changed(w, monkeypatch):
    ds = anna(w)
    for p in ds.rglob("*.txt"):
        old(p)
    ident, reads, real = w.ident(ds), [], datasets.read_raw
    monkeypatch.setattr(datasets, "read_raw", lambda p: reads.append(Path(p).name) or real(p))
    first = search(w, ident, q="red car")
    assert first["matching"] == 1 and sorted(set(reads)) == ["a.txt", "c.txt"]  # (b has none)
    reads.clear()
    assert search(w, ident, q="zebra")["matching"] == 0 and reads == []  # (only a picture shown is read again)
    assert search(w, ident, q="red car") == first and search(w, ident, q="RED")["matching"] == 2
    (ds / "a.txt").write_text("a sad cow", encoding="utf-8")  # (the same length)
    old(ds / "a.txt", 30)
    assert search(w, ident, q="red car")["matching"] == 0 and search(w, ident, q="sad")["matching"] == 1
    (ds / "a.txt").unlink()
    assert search(w, ident, show="no_caption")["matching"] == 2
    (ds / "b.txt").write_text("sad", encoding="utf-8")
    assert search(w, ident, q="sad")["pictures"][0]["name"] == "b.png"


def test_a_caption_written_a_moment_ago_is_not_kept(w):
    """Two writes within one tick of the file system's clock have one change time: only an older file is kept."""
    ds = anna(w)
    ident, now = w.ident(ds), time.time()
    os.utime(ds / "a.txt", (now, now))
    assert search(w, ident, q="red car")["matching"] == 1
    (ds / "a.txt").write_text("a sad cow", encoding="utf-8")
    os.utime(ds / "a.txt", (now, now))
    assert search(w, ident, q="sad")["matching"] == 1


def test_the_kept_captions_stay_within_their_limit(w, monkeypatch):
    monkeypatch.setattr(datasets, "CAPTIONS_KEPT", 2)
    monkeypatch.setattr(datasets, "CAPTION_BYTES_KEPT", 40)
    ds = anna(w)
    for i, text in enumerate(["x" * 30, "y" * 30, "z", "q" * 41]):
        (ds / f"b{i}.png").write_bytes((ds / "b.png").read_bytes())
        (ds / f"b{i}.txt").write_text(text, encoding="utf-8")
    for p in ds.rglob("*.txt"):
        old(p)
    for text in ("xxx", "yyy", "z", "qqq", "red car"):
        assert search(w, w.ident(ds), q=text)["matching"] == 1
        kept = w.svc()._captions
        assert len(kept) <= 2 and sum(k[0][1] for k in kept.values()) <= 40


def test_the_search_never_reads_a_caption_that_is_a_link_out_of_the_dataset(w, tmp_path):
    ds = anna(w)
    (tmp_path / "secret.txt").write_text("secret words", encoding="utf-8")
    try:
        os.symlink(tmp_path / "secret.txt", ds / "b.txt")
    except OSError:
        pytest.skip("no right to make links here")
    ident = w.ident(ds)
    assert search(w, ident, q="secret")["matching"] == 0 and search(w, ident, show="no_caption")["matching"] == 0
