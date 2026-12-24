"""Audit of 2026-12-23, the small files the app reads, changes and writes back: a file another program holds for a moment
(Windows: a virus scan, a backup) or a damaged one must never cost what was saved in it. Also files of a dataset, a
config or an instance with numbers no float can hold. Temporary folders only; no GPU, nothing contacts the network."""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import hfzip, history, lookfilter, storage  # noqa: E402
from rulztrainer.app import dsscan, runs, sendroutes  # noqa: E402
from test_app_datasets import img, World as DatasetWorld  # noqa: E402
from test_app_send_routes import app, preview, send_body  # noqa: E402,F401  (a fixture and its helpers)
from test_train_helpers_routes import w as helpers  # noqa: E402,F401  (a fixture)

ALWAYS = 10 ** 6
HUGE = "9" * 400  # (more than 308 digits: float() raises OverflowError)
DEEP = "[" * 100_000


@pytest.fixture
def hold(monkeypatch):
    """hold(name, times): the next reads of files called `name` are refused, as Windows does while a program holds it."""
    left = {}
    read = Path.read_text

    def read_text(self, *a, **k):
        if left.get(self.name, 0) > 0:
            left[self.name] -= 1
            raise PermissionError(13, "The process cannot access the file", str(self))
        return read(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    return left.__setitem__


def dump(path: Path, data) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path.read_bytes()


def kept_aside(path: Path) -> list[bytes]:
    return [p.read_bytes() for p in path.parent.glob(f"{path.stem}.unreadable-*")]


# ---------------------------------------------------------------- hfzip: zip passwords and sources (vast2-1)

COMMIT, SHA = "c" * 40, "a" * 64


@pytest.fixture
def zips(tmp_path, monkeypatch):
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    root = tmp_path / "datasets"
    root.mkdir()
    for n in "abc":
        add(root, n)
    return root


def add(root, n):
    return hfzip.add_source(f"https://huggingface.co/datasets/me/repo/resolve/main/{n}.zip", n, f"pw-{n}", root=root,
                            check=False)


def saved_sources(root):
    return sorted(json.loads((root / hfzip.SOURCES_FILE).read_text(encoding="utf-8"))["sources"])


def saved_passwords():
    return sorted(json.loads(hfzip.PASSWORDS.read_text(encoding="utf-8"))["passwords"].values())


def test_one_refused_read_keeps_every_zip_and_password(zips, hold):
    hold(hfzip.PASSWORDS.name, 1)
    hfzip.set_password("a", "new", root=zips)
    assert saved_passwords() == ["new", "pw-b", "pw-c"]
    hold(hfzip.SOURCES_FILE, 1)
    hold(hfzip.PASSWORDS.name, 1)
    add(zips, "d")
    assert saved_sources(zips) == ["a", "b", "c", "d"] and saved_passwords() == ["new", "pw-b", "pw-c", "pw-d"]
    hold(hfzip.PASSWORDS.name, 1)
    hfzip.remove_source("d", root=zips)
    assert saved_sources(zips) == ["a", "b", "c"] and saved_passwords() == ["new", "pw-b", "pw-c"]
    hold(hfzip.SOURCES_FILE, 1)
    hfzip._update(zips, "a", unzipped={"sha256": SHA})
    assert hfzip._sources(zips)["a"]["unzipped"] == {"sha256": SHA}


@pytest.mark.parametrize("held", ["passwords", "sources"])
def test_a_zip_file_that_stays_held_refuses_the_change_and_nothing_is_written(zips, hold, held):
    files = (hfzip.PASSWORDS, zips / hfzip.SOURCES_FILE)
    before = [f.read_bytes() for f in files]
    name = hfzip.PASSWORDS.name if held == "passwords" else hfzip.SOURCES_FILE
    actions = [lambda: add(zips, "d")]
    if held == "passwords":
        actions += [lambda: hfzip.set_password("a", "new", root=zips), lambda: hfzip.remove_source("a", root=zips)]
    for act in actions:
        hold(name, ALWAYS)
        with pytest.raises(ValueError, match="cannot be read now") as e:
            act()
        hold(name, 0)
        assert "pw-" not in str(e.value) and [f.read_bytes() for f in files] == before


def test_a_damaged_password_file_is_kept_aside(zips):
    torn = hfzip.PASSWORDS.read_bytes()[:-20]
    hfzip.PASSWORDS.write_bytes(torn)
    if os.name != "nt":
        hfzip.PASSWORDS.chmod(0o600)
    hfzip.set_password("a", "new", root=zips)
    assert saved_passwords() == ["new"] and kept_aside(hfzip.PASSWORDS) == [torn]
    if os.name != "nt":
        assert all(p.stat().st_mode & 0o77 == 0 for p in hfzip.PASSWORDS.parent.iterdir())


# ---------------------------------------------------------------- storage.json (vast2-4)


@pytest.fixture
def chosen(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(tmp_path / "home"))
    storage.set_history_dir(tmp_path / "mine")
    storage.set_history_move({"from": "x", "to": "y", "pid": 0})
    return tmp_path / "mine"


def test_one_refused_read_keeps_the_chosen_history_folder(chosen, hold):
    hold("storage.json", 1)
    storage.set_history_move({"from": "x", "to": "z", "pid": 0})
    assert storage.history_dir_setting() == chosen and storage.history_move()["to"] == "z"
    hold("storage.json", 1)
    storage.clear_history_move()
    assert storage.history_dir_setting() == chosen and storage.history_move() is None


def test_settings_that_stay_held_or_are_damaged_are_never_written_over(chosen, hold):
    before = storage.settings_path().read_bytes()
    hold("storage.json", ALWAYS)
    with pytest.raises(storage.StorageError, match="cannot be read now"):
        storage.clear_history_move()
    hold("storage.json", 0)
    assert storage.settings_path().read_bytes() == before
    storage.settings_path().write_bytes(before[:-5])
    storage.set_history_dir(chosen)
    assert storage.history_dir_setting() == chosen and kept_aside(storage.settings_path()) == [before[:-5]]


def test_a_move_whose_last_step_is_refused_can_be_resumed(tmp_path, monkeypatch, hold):
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(tmp_path / "home"))
    old, new = tmp_path / "old", tmp_path / "new"
    dump(old / "r.json", {"id": "r"})
    new.mkdir()  # (there already: the move copies)

    def switch():
        storage.set_history_dir(new)

    def refused_clear():
        hold("storage.json", ALWAYS)
        try:
            storage.clear_history_move()
        finally:
            hold("storage.json", 0)

    how = dict(kind="history", switch=switch, set_move=storage.set_history_move)
    with pytest.raises(storage.StorageError):
        storage.move_folder(old, new, clear_move=refused_clear, **how)
    journal = storage.history_move()
    assert journal["phase"] == "switched" and storage.history_dir_setting() == new and not old.exists()
    storage.move_folder(old, new, clear_move=storage.clear_history_move, journal=journal, **how)
    assert storage.history_move() is None and storage.history_dir_setting() == new and (new / "r.json").is_file()


# ---------------------------------------------------------------- the hidden lists (vast2-5)


@pytest.fixture
def hidden(tmp_path):
    root = tmp_path / "history"
    dump(root / history.HIDDEN_VAST, ["vast-1-a", "vast-1-b"])
    dump(root / history.HIDDEN_FOLDERS, {"k1": "run:1", "k2": "run:2"})
    for rid in ("vast-1-c", "local"):
        dump(root / f"{rid}.json", {"id": rid})
    return root


def test_one_refused_read_keeps_the_runs_removed_earlier_hidden(hidden, tmp_path, hold):
    hold(history.HIDDEN_VAST, 1)
    assert history.delete_runs(["vast-1-c"], hidden) == 1
    assert history.hidden_vast(hidden) == {"vast-1-a", "vast-1-b", "vast-1-c"}
    hold(history.HIDDEN_FOLDERS, 1)
    assert history.hide_folders([tmp_path / "job"], hidden) == 1
    assert len(history.hidden_folders(hidden)) == 3


def test_a_hidden_list_that_stays_held_removes_nothing(hidden, tmp_path, hold):
    before = {p.name: p.read_bytes() for p in hidden.iterdir()}
    hold(history.HIDDEN_VAST, ALWAYS)
    hold(history.HIDDEN_FOLDERS, ALWAYS)
    for remove in (lambda: history.delete_runs(["vast-1-c", "local"], hidden),
                   lambda: history.hide_folders([tmp_path / "job"], hidden),
                   lambda: history.check_hidden_lists(hidden)):
        with pytest.raises(history.HiddenHeld, match="nothing was removed"):  # (said, not only logged)
            remove()
    assert history.hide_folders([], hidden) == 0
    assert {p.name: p.read_bytes() for p in hidden.iterdir()} == before


@pytest.mark.parametrize("text", [b'["vast-1-a", "vas', b'{"not": "a list"}'])
def test_a_damaged_hidden_list_is_kept_aside(hidden, text):
    (hidden / history.HIDDEN_VAST).write_bytes(text)
    assert history.delete_runs(["vast-1-c"], hidden) == 1
    assert history.hidden_vast(hidden) == {"vast-1-c"} and kept_aside(hidden / history.HIDDEN_VAST) == [text]
    assert [r["id"] for r in history.list_runs(hidden)] == []  # (the copy is no run)


# ---------------------------------------------------------------- the label of a run (vast2-6)

CFG = SimpleNamespace(to_dict=lambda: {"job_name": "j", "steps": 100}, arch_name=lambda: "krea2")
PROBES = [{"step": s, "face_ema": 50.0, "combined_ema": 50.0} for s in (50, 100)]


def save(root, state="running", step=100):
    return history.save_run(CFG, "r1", 1.0, {"step": step, "probes": PROBES}, state, root=root)


@pytest.mark.parametrize("state", ["running", "finished"])
def test_a_run_keeps_its_label_when_its_record_is_held(tmp_path, hold, state):
    path = save(tmp_path)
    assert history.set_label("r1", "my best", tmp_path)
    hold("r1.json", 1)
    assert save(tmp_path, state) == path and json.loads(path.read_text(encoding="utf-8"))["label"] == "my best"
    before = path.read_bytes()
    hold("r1.json", ALWAYS)
    if state == "running":
        assert save(tmp_path, state, step=101) is None
    else:
        with pytest.raises(PermissionError):
            save(tmp_path, state, step=101)
    hold("r1.json", 0)
    assert path.read_bytes() == before


def test_a_damaged_record_is_written_anew(tmp_path):
    for text in ("{", "[1]"):
        (tmp_path / "r1.json").write_text(text, encoding="utf-8")
        assert json.loads(save(tmp_path).read_text(encoding="utf-8"))["label"] == ""


# ---------------------------------------------------------------- Infinity from an instance (api2-2)


def finite(x) -> bool:
    if isinstance(x, dict):
        return all(map(finite, x.values()))
    if isinstance(x, list):
        return all(map(finite, x))
    try:
        return not isinstance(x, (int, float)) or math.isfinite(x)
    except OverflowError:
        return False


INF = float("inf")


def besides_settings(rec: dict) -> dict:
    """A run's settings may be infinite (hull_clip: .inf), nothing else in its record."""
    return {k: v for k, v in rec.items() if k not in ("config", "config_all")}


def fleet_record(fleet: Path, **kw):
    rec = {"key": "7-j", "job": "j", "state": "done", "step": INF, "total": 10 ** 400, "started": 5.0, "ended": 9.0,
           "config": {"job_name": "j", "learning_rate": float("nan")}, "downloaded": [],
           "probes": [*PROBES, {"step": INF, "face_ema": 60.0, "combined_ema": 60.0},
                      {"step": 150, "face_ema": INF, "combined_ema": 70.0}], **kw}
    dump(fleet / "7-j.json", rec)


def test_infinity_in_a_fleet_record_stays_out_of_the_run_history(tmp_path):
    fleet, root = tmp_path / "fleet", tmp_path / "history"
    root.mkdir()
    fleet_record(fleet)
    assert history.import_fleet_runs(fleet, root) == 1
    rec = json.loads((root / "vast-7-j.json").read_text(encoding="utf-8"))
    assert finite(besides_settings(rec)) and rec["step"] == 0 and rec["total"] == 0
    assert rec["probes"]["face"] == [[50, 50.0], [100, 50.0]]
    assert rec["probes"]["combined"] == [[50, 50.0], [100, 50.0], [150, 70.0]]
    assert history.import_fleet_runs(fleet, root) == 0  # (the same data: not imported again)


def test_infinity_in_a_downloaded_status_stays_out_of_the_run_history(tmp_path):
    fleet, root, job = tmp_path / "fleet", tmp_path / "history", tmp_path / "job"
    root.mkdir()
    dump(job / "status.json", {"step": INF, "total": 100, "probes": [*PROBES, {"step": INF, "combined_ema": 1.0}],
                               "face_scores": [{"step": INF, "percent": 50.0}, {"step": 50, "percent": 40.0}]})
    (job / "config.yaml").write_text("job_name: j\nhull_clip: .inf\n", encoding="utf-8")
    fleet_record(fleet, folder=str(job))
    assert history.import_fleet_runs(fleet, root) == 1
    rec = json.loads((root / "vast-7-j.json").read_text(encoding="utf-8"))
    assert rec["config_all"]["hull_clip"] == INF and finite(besides_settings(rec))
    assert rec["identity"]["face"] == [[50, 40.0]] and len(rec["probes"]["combined"]) == 2


def test_an_import_keeps_the_label_while_the_record_is_held(tmp_path, hold):
    fleet, root = tmp_path / "fleet", tmp_path / "history"
    root.mkdir()
    fleet_record(fleet, step=1, total=2)
    history.import_fleet_runs(fleet, root)
    history.set_label("vast-7-j", "mine", root)
    fleet_record(fleet, step=2, total=2)
    hold("vast-7-j.json", ALWAYS)
    assert history.import_fleet_runs(fleet, root) == 0
    hold("vast-7-j.json", 1)
    assert history.import_fleet_runs(fleet, root) == 1
    assert json.loads((root / "vast-7-j.json").read_text(encoding="utf-8"))["label"] == "mine"


def test_a_history_record_with_infinity_does_not_break_the_runs_list(tmp_path, monkeypatch):
    world = DatasetWorld(tmp_path, monkeypatch)
    root = tmp_path / "history"
    root.mkdir()
    bad = history.build_record({"job_name": "bad"}, "krea2", "bad", 5.0, {"probes": PROBES}, "finished", 9.0)
    good = history.build_record({"job_name": "good"}, "krea2", "good", 4.0, {"probes": PROBES, "step": 7}, "finished",
                                8.0)
    bad.update(step=INF, total=10 ** 400, updated=float("nan"))
    bad["probes"]["combined"].append([INF, 99.0])
    dump(root / "bad.json", bad)
    dump(root / "good.json", good)
    runs = {r["id"]: r for r in history.list_runs(root)}
    assert finite(runs["bad"]) and runs["bad"]["step"] == 0 and runs["bad"]["probes"]["combined"][-1] == [100, 50.0]
    assert runs["good"] == json.loads(json.dumps(good))  # (a sound record is as it was saved)
    rows = {r["id"]: r for r in world.call("GET", "/runs").json()["runs"]}
    assert rows["history:bad"]["best"] == {"score": 50.0, "step": 50} and rows["history:good"]["step"] == 7
    world.call("GET", "/runs/history:bad")


def test_an_infinite_setting_stays_in_the_run_history(tmp_path):
    rec = history.build_record({"job_name": "r", "hull_clip": INF}, "krea2", "r", 5.0, {"step": INF}, "finished", 9.0)
    dump(tmp_path / "r.json", rec)
    got = history.list_runs(tmp_path)[0]
    assert got["config_all"]["hull_clip"] == INF and got["step"] == 0  # (no clipping: Run again needs it)


@pytest.mark.parametrize("started", ["yesterday", [1], {}, 10 ** 400])
def test_a_start_time_that_is_no_number_does_not_break_the_runs_list(tmp_path, started):
    for name, at in (("bad", started), ("good", 4.0)):
        rec = history.build_record({"job_name": name}, "krea2", name, 4.0, {"step": 7}, "finished", 8.0)
        dump(tmp_path / f"{name}.json", {**rec, "started": at})
    assert [r["id"] for r in history.list_runs(tmp_path)] == ["good", "bad"]


def test_an_infinite_step_is_no_step():
    assert runs._int(INF) is None and runs._int("7") == 7


# ---------------------------------------------------------------- probe prompt presets (vast2-7)


def presets_file(helpers) -> Path:
    path = helpers.tmp / "probe_presets.json"
    dump(path, [{"name": n, "kind": "face", "template": "t", "expect": ""} for n in "abc"])
    helpers.change({"probe_face_prompt": "a photo"})
    import webui

    if hasattr(webui, "load_probe_presets_strict"):  # (looked up by name, as the page does)
        helpers.fakes["load_probe_presets_strict"] = webui.load_probe_presets_strict
    return path


def test_a_preset_save_after_one_refused_read_keeps_the_others(helpers, hold):
    path = presets_file(helpers)
    hold(path.name, 1)
    assert helpers.post("/train/checks/probe-presets", {"kind": "face", "name": "d"}).status_code == 200
    assert [p["name"] for p in json.loads(path.read_text(encoding="utf-8"))] == ["a", "b", "c", "d"]


def test_a_damaged_presets_file_is_never_written_over(helpers):
    import webui

    path = presets_file(helpers)
    for text in (path.read_bytes()[:-1] + b",]", b'{"a": 1}'):
        path.write_bytes(text)
        r = helpers.post("/train/checks/probe-presets", {"kind": "face", "name": "d"})
        assert r.status_code == 409 and r.json()["error"] == "save" and path.name in r.json()["message"]
        assert str(helpers.tmp) not in r.text and path.read_bytes() == text
        assert webui.load_probe_presets() == []  # (the lists still show the built-in ones)
        with pytest.raises(ValueError, match="cannot be read"):
            webui.load_probe_presets_strict()


def test_the_classic_page_saves_a_preset_over_the_strict_read():
    source = (ROOT / "webui.py").read_text(encoding="utf-8")
    body = source.split("async def save_probe_preset(")[1].split("def delete_probe_preset(")[0]
    assert "load_probe_presets_strict()" in body and "load_probe_presets()" not in body


# ---------------------------------------------------------------- where a send was made (vast2-8)


def test_a_refused_read_never_forgets_where_earlier_sends_were_made(tmp_path, hold):
    o = sendroutes.Origins(lambda: tmp_path)
    o.put("s1", True)
    o.put("s2", False)
    hold(sendroutes.ORIGINS_FILE, 1)
    o.put("s3", True)
    assert o.snapshot() == {"s1": True, "s2": False, "s3": True}
    before = (tmp_path / sendroutes.ORIGINS_FILE).read_bytes()
    hold(sendroutes.ORIGINS_FILE, ALWAYS)
    o.put("s4", True)  # (no error: the send is made)
    hold(sendroutes.ORIGINS_FILE, 0)
    assert (tmp_path / sendroutes.ORIGINS_FILE).read_bytes() == before
    (tmp_path / sendroutes.ORIGINS_FILE).write_bytes(before[:-9])
    o.put("s5", True)
    assert o.snapshot() == {"s5": True} and kept_aside(tmp_path / sendroutes.ORIGINS_FILE) == [before[:-9]]


def test_a_send_is_answered_when_its_origin_cannot_be_saved(app, hold):  # noqa: F811
    p = preview(app)
    hold(sendroutes.ORIGINS_FILE, ALWAYS)
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 200 and r.json()["send"]["origin"] == "unknown", r.text


# ---------------------------------------------------------------- look marks and scans (vast2-9, api2-5)


@pytest.fixture
def looks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    world = DatasetWorld(tmp_path, monkeypatch)
    folder = world.root / "eve"
    for n in "abc":
        img(folder / f"{n}.png", n)
    dsscan.write_marks(folder, {"mode": "body", "marks": {"face": ["a.png"], "body": ["b.png"]}})
    return SimpleNamespace(world=world, folder=folder, url=f"/datasets/{world.ident(folder)}",
                           file=dsscan.marks_path(folder))


def marks(looks) -> dict:
    return json.loads(looks.file.read_text(encoding="utf-8"))["marks"]


def test_a_refused_read_never_loses_look_marks(looks, hold):
    hold(dsscan.MARKS_FILE, 1)
    assert dsscan.read_marks(looks.folder)["marks"] == {"face": ["a.png"], "body": ["b.png"]}
    dsscan.forget(looks.folder)
    hold(dsscan.MARKS_FILE, ALWAYS)
    assert looks.world.call("GET", looks.url + "/look").json()["marks"] == []  # (the page still opens)
    looks.world.call("GET", looks.url + "/pictures")
    before = looks.file.read_bytes()
    for body in ({"marked": ["c.png"]}, {"marked": ["c.png"], "mode": "face"}):
        r = looks.world.call("PUT", looks.url + "/look/marks", body, ok=(503,)).json()
        assert r["error"] == "marks" and "nothing was changed" in r["message"]
    hold(dsscan.MARKS_FILE, 0)
    assert looks.file.read_bytes() == before
    assert looks.world.call("GET", looks.url + "/look").json()["marks"] == ["b.png"]  # (the failed read is not kept)
    looks.world.call("PUT", looks.url + "/look/marks", {"marked": ["c.png"], "mode": "face"})
    assert marks(looks) == {"face": ["c.png"], "body": ["b.png"]}


def scan_text(score: str) -> str:
    return '{"baselines": [], "scores": {"a.png": %s, "b.png": 0.5}, "median": %s, "cutoff": %s}' % ((score,) * 3)


@pytest.mark.parametrize("where, text", [(".rulz_cache/look_marks.json", DEEP), ("look_scores.json", DEEP),
                                         ("look_scores.json", scan_text(HUGE))], ids=["marks", "scan", "score"])
def test_a_crafted_look_file_does_not_break_the_dataset_pages(looks, where, text):
    (looks.folder / where).write_text(text, encoding="utf-8")
    dsscan.forget(looks.folder)
    looks.world.call("GET", looks.url + "/pictures")
    looks.world.call("GET", looks.url + "/look")
    looks.world.call("GET", looks.url + "/look?mode=face")
    assert lookfilter.outliers(looks.folder) == set()  # (what a training start reads)
    if text is not DEEP:
        assert list(lookfilter.load_scores(looks.folder)["scores"].values()) == [0.5]


# ---------------------------------------------------------------- a huge number in a loaded config (api2-8)


@pytest.mark.parametrize("key", ["probe_steps", "sample_every"])
def test_a_config_with_a_huge_number_leaves_the_guided_draft_usable(helpers, key):
    def send(method, route, **body):
        d = helpers.ui.draft()
        return helpers.client.request(method, "/api/v1/draft" + route, json={"id": d.id, "rev": d.rev, **body},
                                      headers=helpers.headers())

    helpers.get("/draft")
    assert send("POST", "/guide/setup", goal="character").status_code == 200
    r = send("POST", "/load", name="a.yaml", text=f"job_name: a\n{key}: {HUGE}\n")
    assert r.status_code < 500, r.text
    assert helpers.get("/draft").status_code == 200
    r = send("PATCH", "", set={"job_name": "b"})
    assert r.status_code == 200, r.text
