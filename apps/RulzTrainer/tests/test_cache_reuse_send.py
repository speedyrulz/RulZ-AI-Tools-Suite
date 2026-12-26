"""Saved dataset caches (docs/vast-send-contract.md, section 13), the PC side: the source record and its API
(rulztrainer.hfzip, the Datasets route), the plan's entries (rulz_plan), the transfers (rulz_files: pack, pull, upload,
place) and the send's restore and "cache" step (rulz_send.SendManager). Everything is a fake: no ssh, no vast.ai, no
Hugging Face. The send tests reuse test_vast_send's World (a fake market, fake instances, a fake clock)."""
import hashlib
import inspect
import json
import os
import posixpath
import sys
import threading
import urllib.error
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files  # noqa: E402
import rulz_plan  # noqa: E402
import rulz_send as send_module  # noqa: E402
from rulz_send import SendManager  # noqa: E402
from test_vast_send import FakeFiles, World, bound  # noqa: E402

from rulztrainer import hfzip  # noqa: E402

ZSHA = "ab" * 32  # the dataset zip
CSHA = "cd" * 32  # its saved cache pack
PASSWORD = "Pa55-zip-word"
TOKEN = "hf_" + "Q" * 34
PACK_BYTES = b"rulzcache-pack-bytes"
PACK_SHA = hashlib.sha256(PACK_BYTES).hexdigest()


# ---------------------------------------------------------------- hfzip: the source record

@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    hfzip.add_source("hf://datasets/me/sets/folder/anna.zip", "anna", PASSWORD, root=root, check=False)
    hfzip._update(root, "anna", size=4000, sha256=ZSHA, commit="c" * 40)
    return root


def record(**kw):
    return {"path": "folder/anna.rulzcache.zip", "sha256": CSHA, "size": 1234, "commit": "d" * 40, **kw}


@pytest.mark.parametrize("path, want", [("folder/anna.zip", "folder/anna.rulzcache.zip"),
                                        ("anna.7z", "anna.rulzcache.zip"), ("A.ZIP", "A.rulzcache.zip"),
                                        ("odd", "odd.rulzcache.zip")])
def test_the_cache_pack_lives_beside_the_dataset_zip(path, want):
    assert hfzip.cache_path_for({"path": path}) == want


def test_save_cache_is_off_by_default_and_the_list_shows_it_and_the_saved_cache(home):
    src = hfzip.list_sources(home)[0]
    assert src["save_cache"] is False and src["cache"] is None
    assert hfzip.set_save_cache("anna", True, root=home)["save_cache"] is True
    got = hfzip.set_cache("anna", record(), root=home)
    assert got["cache"]["size"] == 1234 and got["cache"]["commit"] == "d" * 40 and got["cache"]["saved"] > 0
    src = hfzip.list_sources(home)[0]
    assert src["save_cache"] is True and src["cache"]["sha256"] == CSHA
    assert hfzip.set_save_cache("anna", False, root=home)["cache"]["sha256"] == CSHA  # off keeps the saved one
    assert hfzip.set_cache("anna", None, root=home)["cache"] is None
    with pytest.raises(ValueError):
        hfzip.set_save_cache("nobody", True, root=home)
    with pytest.raises(ValueError):
        hfzip.set_cache("anna", record(sha256="nothex"), root=home)
    with pytest.raises(ValueError):
        hfzip.set_cache("anna", record(path="folder/anna.zip"), root=home)
    raw = json.loads((home / hfzip.SOURCES_FILE).read_text(encoding="utf-8"))
    assert PASSWORD not in json.dumps(raw)


class Hub:
    """HEAD on huggingface.co answers as Hugging Face does (302 with X-Linked-ETag / Size / X-Repo-Commit)."""

    def __init__(self, files):
        self.files, self.asked, self.fail = files, [], ""

    def __call__(self, request, timeout=30):
        url = request.full_url
        rev, path = url.split("/resolve/", 1)[1].split("/", 1)
        self.asked.append((urllib.parse.unquote(rev), urllib.parse.unquote(path)))
        if self.fail and path.endswith(".rulzcache.zip"):
            raise urllib.error.HTTPError(url, int(self.fail), "no", {}, None)
        body = self.files.get(urllib.parse.unquote(path))
        if body is None:
            raise urllib.error.HTTPError(url, 404, "no", {}, None)
        sha, size, commit = body
        raise urllib.error.HTTPError(url, 302, "Found", {"Location": "https://cas.xethub.hf.co/x", "X-Linked-ETag":
                                                          f'"{sha}"', "X-Linked-Size": str(size),
                                                          "X-Repo-Commit": commit}, None)


def test_refresh_heads_the_cache_too_drops_it_when_gone_and_keeps_it_when_unreachable(home, monkeypatch):
    hub = Hub({"folder/anna.zip": (ZSHA, 4000, "c" * 40), "folder/anna.rulzcache.zip": (CSHA, 1234, "e" * 40)})
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.set_cache("anna", record(), root=home)
    got = hfzip.refresh_source("anna", root=home)
    assert ("main", "folder/anna.rulzcache.zip") in hub.asked
    assert got["cache"]["commit"] == "d" * 40  # the same file: the pinned commit stays
    hub.files["folder/anna.rulzcache.zip"] = ("ef" * 32, 99, "f" * 40)  # another PC saved a newer one
    got = hfzip.refresh_source("anna", root=home)
    assert got["cache"]["sha256"] == "ef" * 32 and got["cache"]["size"] == 99 and got["cache"]["commit"] == "f" * 40
    hub.fail = "401"
    assert hfzip.refresh_source("anna", root=home)["cache"]["sha256"] == "ef" * 32  # not asked: kept
    hub.fail = ""
    del hub.files["folder/anna.rulzcache.zip"]
    assert hfzip.refresh_source("anna", root=home)["cache"] is None  # 404: gone
    assert issubclass(hfzip.NotFound, ValueError)


def test_a_source_without_a_cache_is_asked_nothing_more(home, monkeypatch):
    hub = Hub({"folder/anna.zip": (ZSHA, 4000, "c" * 40)})
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.refresh_source("anna", root=home)
    assert hub.asked == [("main", "folder/anna.zip")]


# ---------------------------------------------------------------- rulz_plan: the hf_zip entry

def test_the_plan_carries_the_cache_and_save_cache_only_when_there_are_some(tmp_path, home):
    root = home.parent
    cfg = {"dataset_dir": "datasets/anna", "steps": 10, "output_dir": "C:/out"}
    entry = rulz_plan.plan_send(cfg, root).datasets[0]
    assert entry["kind"] == "hf_zip" and "save_cache" not in entry and "cache" not in entry["source"]
    hfzip.set_save_cache("anna", True, root=home)
    hfzip.set_cache("anna", record(), root=home)
    entry = rulz_plan.plan_send(cfg, root).datasets[0]
    assert entry["save_cache"] is True
    assert entry["source"]["cache"] == {"path": "folder/anna.rulzcache.zip", "sha256": CSHA, "size": 1234,
                                        "commit": "d" * 40}


# ---------------------------------------------------------------- rulz_files: pack, pull, upload, place

class Agent:
    """An instance's agent for the cache commands: answers in turn, records the arguments and the sent configs."""

    def __init__(self, answers):
        self.answers, self.calls, self.configs, self.timeouts = list(answers), [], [], []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        self.timeouts.append(timeout)
        self.configs.append(config)
        code, out = self.answers.pop(0)
        return SimpleNamespace(returncode=code, stdout=json.dumps(out).encode() if out is not None else b"",
                               stderr=b"")


DONE = {"name": "anna", "state": "done", "done": 3, "size": 3, "path": "output/_cachepack/anna.rulzcache.zip",
        "bytes": len(PACK_BYTES), "sha256": PACK_SHA}


def test_pack_on_instance_sends_the_password_only_in_the_config_and_polls_to_done():
    agent = Agent([(0, {"state": "starting", "done": 0, "size": 0}), (0, {"state": "running", "done": 1, "size": 3}),
                   (0, DONE)])
    seen = []
    got = rulz_files.pack_on_instance(agent, "anna", PASSWORD, progress=lambda d, t: seen.append((d, t)),
                                      sleep=lambda s: None)
    assert got["path"] == DONE["path"] and seen[-1] == (len(PACK_BYTES), len(PACK_BYTES))
    assert agent.calls == [("cache-pack", "--name", "anna"), ("cache-pack-state", "--name", "anna"),
                           ("cache-pack-state", "--name", "anna")]
    assert json.loads(agent.configs[0]) == {"password": PASSWORD} and not any(agent.configs[1:])
    assert agent.timeouts == [rulz_files.rr.SHORT_CALL_TIMEOUT] * 3
    assert all(PASSWORD not in " ".join(c) for c in agent.calls)


def test_pack_on_instance_kinds_empty_failed_interrupted_and_a_hostile_answer():
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.pack_on_instance(Agent([(1, {"state": "failed", "kind": "empty", "error": "No cache."})]), "anna",
                                    PASSWORD, sleep=lambda s: None)
    assert e.value.kind == "empty"
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.pack_on_instance(Agent([(1, {"state": "failed", "kind": "disk", "error": "No room."})]), "anna",
                                    PASSWORD, sleep=lambda s: None)
    assert e.value.kind == "remote" and "No room" in e.value.message
    agent = Agent([(0, {"state": "interrupted"}), (0, DONE)])
    assert rulz_files.pack_on_instance(agent, "anna", PASSWORD, sleep=lambda s: None)["sha256"] == PACK_SHA
    assert [c[0] for c in agent.calls] == ["cache-pack", "cache-pack"]
    for bad in ({**DONE, "path": "../../etc/passwd"}, {**DONE, "path": "output/_cachepack/x.zip"},
                {**DONE, "bytes": 0}, {**DONE, "sha256": "zz"}):
        with pytest.raises(rulz_files.FilesError) as e:
            rulz_files.pack_on_instance(Agent([(0, bad)]), "anna", PASSWORD, sleep=lambda s: None)
        assert e.value.kind == "remote"
    with pytest.raises(rulz_files.Cancelled):
        rulz_files.pack_on_instance(Agent([(0, {"state": "running"})]), "anna", PASSWORD, sleep=lambda s: None,
                                    cancel=lambda: True)


class Proc:
    """A process whose stdout is a real pipe: `data` is written; hang keeps the pipe open until kill()."""

    def __init__(self, data: bytes, code: int = 0, hang: bool = False):
        r, self.w = os.pipe()
        self.stdout = os.fdopen(r, "rb")
        self.code, self.killed = code, False
        os.write(self.w, data)
        if not hang:
            os.close(self.w)
            self.w = None

    def kill(self):
        self.killed = True
        if self.w is not None:
            os.close(self.w)
            self.w = None

    def wait(self, timeout=None):
        return -9 if self.killed else self.code


class Target:
    def __init__(self):
        self.shells = []

    def command(self, shell, in_folder=True):
        self.shells.append((shell, in_folder))
        return ["ssh", shell]


def test_pull_pack_copies_one_file_checks_it_and_renames_it(tmp_path):
    target = Target()
    got = rulz_files.pull_pack(target, DONE["path"], tmp_path / "stage", size=len(PACK_BYTES), sha256=PACK_SHA,
                               popen=lambda *a, **k: Proc(PACK_BYTES))
    assert got == tmp_path / "stage" / "anna.rulzcache.zip" and got.read_bytes() == PACK_BYTES
    assert target.shells == [("cat -- output/_cachepack/anna.rulzcache.zip", True)]
    assert sorted(p.name for p in (tmp_path / "stage").iterdir()) == ["anna.rulzcache.zip"]


@pytest.mark.parametrize("data, code, kind", [(b"other bytes!!!!!!!!!", 0, "checksum"), (PACK_BYTES[:5], 0, "ssh"),
                                              (PACK_BYTES, 255, "ssh"), (PACK_BYTES + b"more", 0, "remote")])
def test_pull_pack_refuses_what_did_not_arrive_whole_and_leaves_nothing(tmp_path, data, code, kind):
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.pull_pack(Target(), DONE["path"], tmp_path, size=len(PACK_BYTES), sha256=PACK_SHA,
                             popen=lambda *a, **k: Proc(data, code))
    assert e.value.kind == kind and list(tmp_path.iterdir()) == []


def test_pull_pack_refuses_another_file_and_a_cancel_kills_a_hung_copy(tmp_path):
    with pytest.raises(rulz_files.FilesError):
        rulz_files.pull_pack(Target(), "models/sent/x.safetensors", tmp_path, size=1, sha256=PACK_SHA)
    procs = []
    stop = threading.Event()

    def popen(*a, **k):
        procs.append(Proc(PACK_BYTES[:4], hang=True))
        threading.Timer(0.2, stop.set).start()
        return procs[0]

    with pytest.raises(rulz_files.Cancelled):
        rulz_files.pull_pack(Target(), DONE["path"], tmp_path, size=len(PACK_BYTES), sha256=PACK_SHA, popen=popen,
                             cancel=stop.is_set, watch_every=0.05)
    assert procs[0].killed and list(tmp_path.iterdir()) == []


class Api:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def upload_file(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise self.fail
        return SimpleNamespace(oid="e" * 40)


def test_upload_pack_goes_to_the_sources_repository_beside_the_zip_on_the_default_branch(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    local = tmp_path / "anna.rulzcache.zip"
    local.write_bytes(PACK_BYTES)
    asked = []

    def check(info, token):
        asked.append((info, token))
        return {"sha256": PACK_SHA, "size": len(PACK_BYTES), "commit": "e" * 40, "address": "x"}

    api = Api()
    source = {"repo_type": "dataset", "repo_id": "me/sets", "path": "folder/anna.zip", "commit": "c" * 40}
    got = rulz_files.upload_pack(source, local, api=api, name="anna", check=check)
    assert got == {"path": "folder/anna.rulzcache.zip", "sha256": PACK_SHA, "size": len(PACK_BYTES),
                   "commit": "e" * 40}
    kw = api.calls[0]
    assert kw["path_in_repo"] == "folder/anna.rulzcache.zip" and kw["repo_id"] == "me/sets"
    assert kw["repo_type"] == "dataset" and kw["revision"] == hfzip.CACHE_REVISION == "main"
    assert kw["commit_message"] == "RulZ AI Trainer: saved cache for anna" and kw["path_or_fileobj"] == str(local)
    assert asked[0][0] == {"repo_type": "dataset", "repo_id": "me/sets", "path": "folder/anna.rulzcache.zip",
                           "revision": "e" * 40} and asked[0][1] == TOKEN
    with pytest.raises(rulz_files.FilesError) as e:  # not the file sent
        rulz_files.upload_pack(source, local, api=Api(), check=lambda i, t: {"sha256": CSHA, "size": 3, "commit": "e"},
                               sleep=lambda s: None)
    assert e.value.kind == "hf"
    with pytest.raises(rulz_files.FilesError) as e:  # Hugging Face's error, its token and address scrubbed
        rulz_files.upload_pack(source, local, api=Api(RuntimeError(f"401 for https://huggingface.co/x {TOKEN}")),
                               check=check)
    assert e.value.kind == "hf" and TOKEN not in e.value.message and "https://" not in e.value.message


def test_a_pack_that_drops_now_and_then_keeps_its_retry_budget():
    running = (0, {"state": "running", "done": 1, "size": 3})
    answers = [running]
    for _ in range(rulz_files.MAX_FAILURES + 3):  # more drops in all than one budget, never two in a row
        answers += [(255, None), running]
    agent = Agent(answers + [(0, DONE)])
    assert rulz_files.pack_on_instance(agent, "anna", PASSWORD, sleep=lambda s: None)["sha256"] == PACK_SHA


def test_cache_place_is_asked_at_most_twice_with_its_timeout():
    agent = Agent([(255, None), (255, None), (255, None)])
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.place_cache(agent, "anna", "anna.rulzcache", sleep=lambda s: None, timeout=300)
    assert e.value.kind == "ssh" and len(agent.calls) == 2 and agent.timeouts == [300, 300]
    agent = Agent([(255, None), (0, {"mark": "m", "matched": 1})])
    assert rulz_files.place_cache(agent, "anna", "anna.rulzcache", sleep=lambda s: None)["matched"] == 1


def test_cache_state_gives_mark_and_listings():
    agent = Agent([(0, {"name": "anna", "mark": "hfzip:" + CSHA, "listing": "a", "placed_listing": "a"}),
                   (0, {"name": "anna", "mark": ""})])
    assert rulz_files.cache_state(agent, "anna") == {"mark": "hfzip:" + CSHA, "listing": "a", "placed_listing": "a"}
    assert rulz_files.cache_state(agent, "anna") == {"mark": "", "listing": "", "placed_listing": ""}


def test_upload_pack_reads_the_file_back_a_few_times_before_giving_up(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    local = tmp_path / "anna.rulzcache.zip"
    local.write_bytes(PACK_BYTES)
    source = {"repo_type": "dataset", "repo_id": "me/sets", "path": "anna.zip"}
    answers = [ValueError("not there yet"), {"sha256": "0" * 64, "size": 1, "commit": "e" * 40},
               {"sha256": PACK_SHA, "size": len(PACK_BYTES), "commit": "e" * 40}]

    def check(info, token):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    sleeps = []
    got = rulz_files.upload_pack(source, local, api=Api(), check=check, sleep=sleeps.append)
    assert got["sha256"] == PACK_SHA and sleeps == [rulz_files.CHECK_PAUSE] * 2

    def never(info, token):
        raise hfzip.NotFound("not in that repository")

    sleeps.clear()
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.upload_pack(source, local, api=Api(), check=never, sleep=sleeps.append)
    assert e.value.kind == "hf" and len(sleeps) == rulz_files.CHECK_TRIES - 1


def test_place_cache_and_cache_mark():
    agent = Agent([(0, {"mark": "hfzip:" + CSHA, "placed": 3, "matched": 2}), (0, {"name": "anna", "mark": ""}),
                   (1, {"error": "Not a dataset name"})])
    assert rulz_files.place_cache(agent, "anna", "anna.rulzcache")["matched"] == 2
    assert rulz_files.cache_mark(agent, "anna") == ""
    with pytest.raises(rulz_files.FilesError) as e:
        rulz_files.place_cache(agent, "anna", "../x")
    assert e.value.kind == "remote"
    assert agent.calls[0] == ("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert agent.calls[1] == ("cache-state", "--name", "anna")
    # cache-place hashes pictures in the call: a long timeout; cache-state is a short one
    assert agent.timeouts[:2] == [rulz_files.PLACE_TIMEOUT, rulz_files.rr.SHORT_CALL_TIMEOUT]


# ---------------------------------------------------------------- the send: restore and the cache step

def bind(real, *args, **kwargs):
    """test_vast_send.bound for a function with a parameter called `name`: the call bound to the real signature."""
    got = inspect.signature(real).bind(*args, **kwargs)
    got.apply_defaults()
    return got.arguments


class CacheFiles(FakeFiles):
    """FakeFiles with the cache calls (bound to the real signatures). The instance keeps its cache marks in
    machine.cache_marks; pull_pack writes the pack into the stage folder it is given."""

    def __init__(self):
        super().__init__()
        self.pack_errors: list = []
        self.mark_error = None
        self.stages: list[Path] = []
        self.pack_passwords: list = []
        self.hang_pack = None

    @staticmethod
    def marks(remote):
        m = remote.machine
        if not hasattr(m, "cache_marks"):
            m.cache_marks = {}
        return m.cache_marks

    def pack_on_instance(self, *args, **kw):
        got = bound("files.pack_on_instance", rulz_files.pack_on_instance, *args, **kw)
        self.calls.append(("pack_on_instance", got["name"]))
        self.pack_passwords.append(got["password"])
        if self.pack_errors:
            raise self.pack_errors.pop(0)
        if got["progress"]:
            got["progress"](len(PACK_BYTES), len(PACK_BYTES))
        return {**DONE, "name": got["name"], "path": f"output/_cachepack/{got['name']}.rulzcache.zip"}

    def pull_pack(self, *args, **kw):
        got = bound("files.pull_pack", rulz_files.pull_pack, *args, **kw)
        self.calls.append(("pull_pack", got["rel"]))
        dest = Path(got["dest_dir"])
        self.stages.append(dest)
        out = dest / posixpath.basename(got["rel"])
        out.write_bytes(PACK_BYTES)
        return out

    def upload_pack(self, *args, **kw):
        got = bind(rulz_files.upload_pack, *args, **kw)  # (bound() itself takes a `name`)
        assert Path(got["local_zip"]).read_bytes() == PACK_BYTES
        self.calls.append(("upload_pack", got["source"]["repo_id"], got["source"]["path"], got["name"]))
        return {"path": hfzip.cache_path_for(got["source"]), "sha256": PACK_SHA, "size": len(PACK_BYTES),
                "commit": "e" * 40}

    def cache_mark(self, *args, **kw):
        got = bound("files.cache_mark", rulz_files.cache_mark, *args, **kw)
        self.calls.append(("cache_mark", got["name"]))
        if self.mark_error is not None:
            raise self.mark_error
        return self.marks(got["remote"]).get(got["name"], "")

    def cache_state(self, *args, **kw):
        got = bound("files.cache_state", rulz_files.cache_state, *args, **kw)
        self.calls.append(("cache_state", got["name"]))
        m = got["remote"].machine
        return {"mark": self.marks(got["remote"]).get(got["name"], ""),
                "listing": getattr(m, "listing", {}).get(got["name"], ""),
                "placed_listing": getattr(m, "placed_listing", {}).get(got["name"], "")}

    root_same = True
    place_timeouts: list = []

    def place_cache(self, *args, **kw):
        got = bound("files.place_cache", rulz_files.place_cache, *args, **kw)
        self.calls.append(("place_cache", got["name"], got["pack"]))
        self.place_timeouts.append(got["timeout"])
        m = got["remote"].machine
        self.marks(got["remote"])[got["name"]] = m.marks.pop(got["pack"])
        m.datasets.remove(got["pack"])
        return {"mark": self.marks(got["remote"])[got["name"]], "placed": 4, "matched": 2, "changed": 2,
                "root_same": self.root_same}


class CacheWorld(World):
    """test_vast_send's World with CacheFiles; with defer_cache the cache step's worker waits in jobs_deferred, with
    defer_upload a pulled pack's upload waits in uploads."""

    defer_cache = False
    defer_upload = False

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self.files = CacheFiles()
        self.mgr = self.new_manager()

    def new_manager(self):
        def run(iid, mark, func):
            if mark[0] == "cache" and self.defer_cache:
                self.jobs_deferred.append(func)
                return True
            func()
            return True

        mgr = SendManager(home=self.tmp, fleet=self.fleet, market=self.market, files=self.files, now=self.clock,
                          sleep=lambda s: self.sleeps.append(s), executor=run)
        self.uploads = getattr(self, "uploads", [])
        mgr.uploader = lambda func: self.uploads.append(func) if self.defer_upload else func()
        return mgr


@pytest.fixture
def cw(tmp_path, monkeypatch):
    """The source "anna" (not unpacked here) with a saved password and Save cache on."""
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    w = CacheWorld(tmp_path)
    ds = w.root / "datasets"
    ds.mkdir()
    hfzip.add_source("hf://datasets/me/sets/anna.zip", "anna", PASSWORD, root=ds, check=False)
    hfzip._update(ds, "anna", size=4000, sha256=ZSHA, commit="c" * 40)
    hfzip.set_save_cache("anna", True, root=ds)
    w.ds = ds
    return w


def zip_config(**extra):
    return {"dataset_dir": "datasets/anna", "steps": 100, "output_dir": "C:/out", **extra}


def kinds(w, *only):
    return [c[0] for c in w.files.calls if not only or c[0] in only]


def reach_cache(w, sid):
    w.until(lambda: w.view(sid)["step"] == "run" and w.view(sid)["run"])
    w.finish_runs()
    w.until(lambda: w.view(sid)["step"] in ("cache", "after"))
    w.tick()  # the step's first look starts its worker


def steps_of(view):
    return {s["key"]: s for s in view["steps"]}


def test_a_send_saves_the_cache_after_the_download_and_only_then_stops_the_instance(cw):
    send = cw.create(config=zip_config(), after="stop")
    assert "cache" in steps_of(send)
    assert [s["key"] for s in send["steps"]][-3:] == ["download", "cache", "after"]
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and "stopped" in done["result"] and done["warnings"] == []
    assert kinds(cw, "pack_on_instance", "pull_pack", "upload_pack") == ["pack_on_instance", "pull_pack",
                                                                          "upload_pack"]
    assert ("pack_on_instance", "anna") in cw.files.calls
    assert ("upload_pack", "me/sets", "anna.zip", "anna") in cw.files.calls
    assert cw.files.pack_passwords == [PASSWORD]  # read at the moment of the pack
    assert steps_of(done)["cache"]["state"] == "done" and "anna: saved" in steps_of(done)["cache"]["text"]
    cache = hfzip.list_sources(cw.ds)[0]["cache"]
    assert cache["path"] == "anna.rulzcache.zip" and cache["sha256"] == PACK_SHA and cache["commit"] == "e" * 40
    assert cw.files.stages and not any(p.exists() for p in cw.files.stages)  # the temporary copy is gone
    assert cw.market.of("stop") == [("stop", 1)]
    saved = [p for p in cw.tmp.rglob("*") if p.is_file() and "zip_passwords" not in p.name]
    assert not [p for p in saved if PASSWORD.encode() in p.read_bytes()]  # sends.json, fleet state, events, sources


def test_the_after_run_action_waits_for_the_cache_step(cw):
    cw.defer_cache = True
    send = cw.create(config=zip_config(), after="stop")
    reach_cache(cw, send["id"])
    for _ in range(10):
        cw.tick(60)
    view = cw.view(send["id"])
    assert view["step"] == "cache" and view["countdown"] is None and not cw.market.of("stop")
    assert len(cw.jobs_deferred) == 1  # one worker, not one per tick
    cw.jobs_deferred.pop()()
    assert cw.view(send["id"])["step"] == "after"
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and cw.market.of("stop") == [("stop", 1)]


def test_a_cache_step_that_hangs_ends_at_its_deadline_with_a_warning_and_the_stop_goes_on(cw):
    cw.defer_cache = True
    send = cw.create(config=zip_config(), after="stop")
    reach_cache(cw, send["id"])
    cw.tick(send_module.CACHE_LIMIT + 1)
    view = cw.view(send["id"])
    assert view["step"] == "after" and "took longer" in " ".join(view["warnings"])
    assert "too long" in steps_of(view)["cache"]["text"]
    cw.jobs_deferred.pop()()  # the late worker sees the step is over and does nothing
    assert "pack_on_instance" not in kinds(cw) and hfzip.list_sources(cw.ds)[0]["cache"] is None
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and cw.market.of("stop") == [("stop", 1)]


def test_the_deadline_holds_across_a_restart(cw):
    cw.defer_cache = True
    send = cw.create(config=zip_config(), after="stop")
    reach_cache(cw, send["id"])
    cw.restart()
    cw.tick(send_module.CACHE_LIMIT + 1)
    assert cw.view(send["id"])["step"] == "after"


def test_a_failing_cache_is_tried_a_few_times_then_a_warning_and_the_send_ends_as_usual(cw):
    cw.files.pack_errors = [rulz_files.FilesError("ssh dropped", "ssh")] * 5
    done = cw.run_to_end(cw.create(config=zip_config(), after="stop")["id"])
    assert done["state"] == "done" and kinds(cw).count("pack_on_instance") == send_module.CACHE_TRIES
    assert any("cache of anna was not saved" in w for w in done["warnings"])
    assert cw.market.of("stop") == [("stop", 1)] and hfzip.list_sources(cw.ds)[0]["cache"] is None


def test_a_failure_that_is_not_a_dropped_connection_is_not_tried_again(cw):
    cw.files.pack_errors = [rulz_files.FilesError("no room", "remote")]
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert done["state"] == "done" and kinds(cw).count("pack_on_instance") == 1
    assert any("no room" in w for w in done["warnings"])


def test_no_cache_on_the_instance_is_nothing_to_save_and_no_warning(cw):
    cw.files.pack_errors = [rulz_files.FilesError("No cache there.", "empty")]
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert done["warnings"] == [] and "nothing to save" in steps_of(done)["cache"]["text"]
    assert "upload_pack" not in kinds(cw)


def test_a_run_that_did_not_reach_training_saves_nothing(cw):
    send = cw.create(config=zip_config(), after="leave")
    cw.until(lambda: cw.view(send["id"])["step"] == "run" and cw.view(send["id"])["run"])
    m = cw.machines["1"]
    m.jobs[m.running]["step"] = 0
    m.finish("error")
    done = cw.run_to_end(send["id"])
    assert "did not reach training" in steps_of(done)["cache"]["text"] and "pack_on_instance" not in kinds(cw)


def test_a_run_with_its_own_cache_folder_saves_nothing_and_says_why(cw):
    done = cw.run_to_end(cw.create(config=zip_config(cache_dir="mycache"), after="leave")["id"])
    assert "pack_on_instance" not in kinds(cw) and any("cache_dir" in w for w in done["warnings"])


def test_save_cache_turned_off_during_the_run_is_honoured(cw):
    send = cw.create(config=zip_config(), after="leave")
    hfzip.set_save_cache("anna", False, root=cw.ds)
    done = cw.run_to_end(send["id"])
    assert "turned off" in steps_of(done)["cache"]["text"] and "pack_on_instance" not in kinds(cw)


def test_without_save_cache_there_is_no_cache_step_and_no_cache_call(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    send = cw.create(config=zip_config(), after="stop")
    assert [s["key"] for s in send["steps"]] == [k for k in send_module.STEP_KEYS if k != "cache"]
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and kinds(cw) == ["fetch_from_repo", "unzip_on_instance"]
    raw = json.loads((cw.tmp / "sends.json").read_text(encoding="utf-8"))["sends"][0]
    assert "cache" not in raw["steps"] and "caches" not in raw and "cache_saved" not in raw


def test_a_send_saved_before_the_cache_step_existed_loads_and_finishes(cw):
    send = cw.create(config=zip_config(), after="stop")
    path = cw.tmp / "sends.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for s in data["sends"]:  # the shape of a record written before this change
        s["steps"].pop("cache")
        s.pop("caches")
    path.write_text(json.dumps(data), encoding="utf-8")
    cw.restart()
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and "stopped" in done["result"]
    assert [s["key"] for s in done["steps"]] == [k for k in send_module.STEP_KEYS if k != "cache"]
    assert "pack_on_instance" not in kinds(cw)


def test_the_instance_stopping_during_the_cache_step_ends_it(cw):
    cw.defer_cache = True
    send = cw.create(config=zip_config(), after="stop")
    reach_cache(cw, send["id"])
    cw.market.rows[1].update(status="exited", actual_status="exited", intended_status="stopped", billing=False)
    cw.tick()
    done = cw.view(send["id"])
    assert done["state"] == "done" and "not saved" in steps_of(done)["cache"]["text"]
    cw.jobs_deferred.pop()()
    assert "pack_on_instance" not in kinds(cw)


def test_a_dataset_already_saved_before_a_restart_is_not_saved_again(cw):
    cw.defer_cache = True
    send = cw.create(config=zip_config(), after="leave")
    reach_cache(cw, send["id"])
    path = cw.tmp / "sends.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sends"][0]["cache_saved"] = {"anna": "saved (1 MB)"}
    path.write_text(json.dumps(data), encoding="utf-8")
    cw.jobs_deferred.pop()()
    assert "pack_on_instance" not in kinds(cw) and "anna: saved (1 MB)" in steps_of(cw.view(send["id"]))["cache"][
        "text"]


def test_a_renamed_instance_folder_is_not_saved_from(cw):
    m = cw.machines["1"]
    m.datasets.append("anna")
    m.marks["anna"] = "0123456789abcdef"
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert "pack_on_instance" not in kinds(cw) and done["warnings"] == []
    assert f"another folder (anna_{ZSHA[:8]})" in steps_of(done)["cache"]["text"]


def test_the_upload_runs_after_the_step_so_the_stop_does_not_wait_for_it(cw):
    cw.defer_upload = True
    send = cw.create(config=zip_config(), after="stop")
    done = cw.run_to_end(send["id"])
    assert done["state"] == "done" and cw.market.of("stop") == [("stop", 1)]
    assert "anna: uploading to Hugging Face" in steps_of(done)["cache"]["text"] and "upload_pack" not in kinds(cw)
    staged = list((cw.tmp / send_module.UPLOADS).iterdir())
    assert len(staged) == 1 and len(cw.uploads) == 1
    cw.uploads.pop()()
    view = cw.view(send["id"])
    assert "anna: saved" in steps_of(view)["cache"]["text"] and view["warnings"] == []
    assert hfzip.list_sources(cw.ds)[0]["cache"]["sha256"] == PACK_SHA and not staged[0].exists()


def test_an_upload_that_fails_after_the_send_ended_is_a_warning_on_it(cw):
    cw.defer_upload = True
    send = cw.create(config=zip_config(), after="leave")
    cw.run_to_end(send["id"])

    def refused(*a, **k):
        raise rulz_files.FilesError("Hugging Face did not take the saved cache (HfHubHTTPError: 403)", "hf")

    cw.files.upload_pack = refused
    cw.uploads.pop()()
    view = cw.view(send["id"])
    assert view["state"] == "done" and any("cache of anna was not saved" in w and "403" in w for w in view["warnings"])
    assert "anna: not saved" in steps_of(view)["cache"]["text"] and hfzip.list_sources(cw.ds)[0]["cache"] is None
    assert list((cw.tmp / send_module.UPLOADS).iterdir()) == []


def test_a_pack_left_by_a_closed_program_is_removed_by_the_next(cw):
    cw.defer_upload = True
    cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert list((cw.tmp / send_module.UPLOADS).iterdir())
    cw.restart()
    cw.mgr.hold()
    assert list((cw.tmp / send_module.UPLOADS).iterdir()) == []
    cw.mgr.release()


def test_nothing_new_computed_since_the_saved_cache_was_placed_is_not_packed_again(cw):
    with_saved_cache(cw)
    m = cw.machines["1"]
    m.cache_marks = {"anna": "hfzip:" + CSHA}  # placed by this send's restore, or an earlier one
    m.listing, m.placed_listing = {"anna": "L1"}, {"anna": "L1"}
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert "cache unchanged" in steps_of(done)["cache"]["text"] and "pack_on_instance" not in kinds(cw)
    m.listing = {"anna": "L2"}  # the run computed something new
    cw.files.calls.clear()
    cw.run_to_end(cw.create(job="t2", config=zip_config(), after="leave")["id"])
    assert "pack_on_instance" in kinds(cw)


def test_a_protected_zip_whose_password_went_is_never_saved_unencrypted(cw):
    send = cw.create(config=zip_config(), after="leave")
    hfzip.set_password("anna", "", root=cw.ds)
    done = cw.run_to_end(send["id"])
    assert "pack_on_instance" not in kinds(cw) and "not saved: no password" in steps_of(done)["cache"]["text"]
    assert any("never uploaded unencrypted" in w for w in done["warnings"])


def test_a_zip_without_a_password_may_save_a_plain_pack(cw):
    hfzip.set_password("anna", "", root=cw.ds)
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert cw.files.pack_passwords == [None] and "anna: saved" in steps_of(done)["cache"]["text"]


# ---- restore

def with_saved_cache(w):
    hfzip.set_cache("anna", {"path": "anna.rulzcache.zip", "sha256": CSHA, "size": 1234, "commit": "d" * 40},
                    root=w.ds)


def test_a_saved_cache_is_put_back_right_after_the_dataset(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    with_saved_cache(cw)
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert done["state"] == "done" and done["warnings"] == []
    calls = cw.files.calls
    assert [c[0] for c in calls] == ["fetch_from_repo", "unzip_on_instance", "cache_mark", "fetch_from_repo",
                                     "unzip_on_instance", "place_cache"]
    dest = f"models/sent/{CSHA[:12]}/anna.rulzcache.zip"
    assert calls[3][1:] == (CSHA, dest)
    assert calls[4][1:] == (dest, "anna.rulzcache", "hfzip:" + CSHA)
    assert calls[5][1:] == ("anna", "anna.rulzcache")
    assert cw.files.passwords == [PASSWORD, PASSWORD]  # the DATASET's password, for both
    assert cw.machines["1"].cache_marks["anna"] == "hfzip:" + CSHA
    # a second send: the dataset and its cache are there; only the cache's mark is asked
    cw.files.calls.clear()
    cw.run_to_end(cw.create(job="t2", config=zip_config(), after="leave")["id"])
    assert [c[0] for c in cw.files.calls] == ["cache_mark"]


def test_putting_a_cache_back_has_a_time_budget_and_then_the_run_goes(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    with_saved_cache(cw)
    seen = []

    def slow(what):
        seen.append(what)
        if what == "fetch_from_repo" and seen.count("fetch_from_repo") == 2:  # the pack's download hangs
            cw.clock.t += send_module.RESTORE_LIMIT + 1

    cw.files.on_upload = slow
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert done["state"] == "done" and any("took longer than 20 minutes" in w for w in done["warnings"])
    assert "place_cache" not in kinds(cw)


def test_a_cache_made_in_another_folder_says_what_is_reused(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    with_saved_cache(cw)
    cw.files.root_same = False
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert "anna: the saved cache was made in another folder, so only face and body analysis and text features " \
           "are reused." in done["warnings"]
    assert 60 <= cw.files.place_timeouts[-1] <= send_module.RESTORE_LIMIT


def test_a_cache_that_cannot_be_put_back_is_a_warning_and_the_run_goes(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    with_saved_cache(cw)
    cw.files.mark_error = rulz_files.FilesError("The instance could not be reached after 10 tries.", "ssh")
    done = cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert done["state"] == "done" and cw.machines["1"].configs["t1"]["dataset_dir"] == "datasets/anna"
    assert any("saved cache of anna could not be put back" in w for w in done["warnings"])


def test_without_a_saved_cache_nothing_is_asked_about_it(cw):
    hfzip.set_save_cache("anna", False, root=cw.ds)
    cw.run_to_end(cw.create(config=zip_config(), after="leave")["id"])
    assert "cache_mark" not in kinds(cw)


# ---------------------------------------------------------------- the Datasets route

def test_the_hf_list_shows_save_cache_and_the_route_turns_it_on_and_off(tmp_path, monkeypatch):
    from test_app_datasets import World as W

    w = W(tmp_path, monkeypatch)
    w.call("POST", "/datasets/hf", {"rows": [{"link": "https://huggingface.co/datasets/me/sets/resolve/main/kiwi.zip",
                                              "name": "kiwi", "password": "pw"}], "download": False})
    src = w.call("GET", "/datasets/hf").json()["sources"][0]
    assert src["save_cache"] is False and src["cache"] is None
    out = w.call("PUT", "/datasets/hf/kiwi/save_cache", {"on": True}).json()
    assert out == {"name": "kiwi", "save_cache": True, "cache": None}
    hfzip.set_cache("kiwi", {"path": "kiwi.rulzcache.zip", "sha256": CSHA, "size": 1234, "commit": "d" * 40,
                             "saved": 1700000000.0}, root=w.root)
    src = w.call("GET", "/datasets/hf").json()["sources"][0]
    assert src["save_cache"] is True and src["cache"] == {"size": 1234, "commit": "d" * 40, "saved": 1700000000.0}
    assert w.call("PUT", "/datasets/hf/kiwi/save_cache", {"on": False}).json()["save_cache"] is False
    assert w.call("PUT", "/datasets/hf/kiwi/save_cache", {"on": "yes"}, ok=(400,)).json()["error"] == "bad_request"
    assert w.call("PUT", "/datasets/hf/nope/save_cache", {"on": True}, ok=(404,)).json()["error"] == "hf"
