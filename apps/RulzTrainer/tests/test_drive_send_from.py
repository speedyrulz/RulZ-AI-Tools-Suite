"""Send to vast.ai with files of the user's Google Drive (docs/drive-to-rentals-contract.md, sections 6 to 8): a
dataset's zip and a LoRA to continue from that the rental downloads, and a dataset's cache that it uploads after a run.
Google is the one of test_drive_google.py on this PC, the rental uploads with the real agent, everything else is
test_vast_send.py's."""
# ruff: noqa: F811 - the fixtures are test_drive_google.py's
import base64
import contextlib
import io
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_files  # noqa: E402
import rulz_fleet  # noqa: E402
import rulz_plan  # noqa: E402
import rulz_send as sm  # noqa: E402
import test_cache_reuse_send as tc  # noqa: E402
import test_drive_fleet as tf  # noqa: E402
import test_vast_send as ts  # noqa: E402
from test_cache_reuse_send import kinds, steps_of  # noqa: E402
from test_drive_agent import PROGRAM, at_once  # noqa: E402,F401
from test_vast_flow import limits as flow_limits  # noqa: E402
from test_drive_google import SECRETS, connected, google, only_this_pc, sha, upload  # noqa: E402,F401
from test_hfzip import needs_pyzipper  # noqa: E402

from rulztrainer import colab, drivelib, drivezip, hfzip, runplan, vastui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

PW = "pass-SENTINEL"
ZIP, LORA, SAVED = b"the zip " * 50, b"the lora " * 40, b"an older pack " * 9
PACK = b"packed cache " * 60
ONE = threading.RLock()


class Machine(ts.Machine):
    """An instance whose packs lie in a real output folder, from which the real agent uploads them."""

    pack, uploading, lose_put = PACK, 0, False

    def snapshot(self):
        return {**super().snapshot(), "drive_running": self.uploading}

    def packed(self, name):
        path = agent.cachepack_zip(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.pack)
        state = {"name": name, "state": "done", "path": f"output/_cachepack/{path.name}", "bytes": len(self.pack),
                 "sha256": sha(self.pack)}
        agent.write_json(agent.cachepack_paths(name)[0], state)
        return state

    def answer(self, args, config):
        if args[0] not in ("drive-hash", "drive-put", "drive-state", "cache-pack-state") or self.down:
            return super().answer(args, config)
        self.calls.append(tuple(args))
        out, err = io.StringIO(), io.StringIO()
        with ONE:
            agent.SENT_CONFIG = base64.b64encode(config or b"").decode("ascii")
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = agent.main(list(args))
            finally:
                agent.SENT_CONFIG = ""
        self.hook(args[0])
        if args[0] == "drive-put" and self.lose_put:
            return 255, b"", b""
        return code, json.loads(out.getvalue()) if code == 0 else None, err.getvalue().encode()


class Files(tc.CacheFiles):
    """CacheFiles whose downloads from Google Drive really lend a copy. arrived: {place on the instance: bytes}."""

    def __init__(self, google):
        super().__init__()
        self.google, self.arrived, self.drive_errors, self.lent = google, {}, [], 0
        self.on_fetch = lambda: None

    def target_for(self, path, **kw):
        out = super().target_for(path, **kw)
        return {**out, "sha256": sha(Path(path).read_bytes())} if Path(path).is_file() else out

    def pack_on_instance(self, *args, **kw):
        got = tc.bound("files.pack_on_instance", rulz_files.pack_on_instance, *args, **kw)
        super().pack_on_instance(*args, **kw)
        return got["remote"].machine.packed(got["name"])

    def fetch_from_drive(self, *args, **kw):
        got = tc.bound("files.fetch_from_drive", rulz_files.fetch_from_drive, *args, **kw)
        self.calls.append(("fetch_from_drive", got["dest"]))
        self.on_fetch()
        if self.drive_errors:
            raise self.drive_errors.pop(0)
        with got["drive"].lend(got["entry"]) as address:
            fid = address().partition("id=")[2].partition("&")[0]
            self.lent = max(self.lent, len(self.google.shared()))
            self.arrived[got["dest"]] = self.google.files[fid]["data"]
        if got["cancel"] and got["cancel"]():
            raise rulz_files.Cancelled()

    def fetch_zip(self, *args, **kw):
        got = tc.bound("files.fetch_zip", rulz_files.fetch_zip, *args, **kw)
        assert got["source"]["store"] == "drive"
        entry = got["entry_of"](got["source"]["uid"])
        if entry is None:
            raise rulz_files.FilesError("That zip is not in the list.", "local")
        assert entry["sha256"] == got["source"]["sha256"]
        self.fetch_from_drive(got["remote"], got["drive"], entry, got["dest"], progress=got["progress"],
                              cancel=got["cancel"], sleep=got["sleep"])


class World(ts.World):
    """The dataset "anna", whose zip is in Google Drive, and a manager. defer: marks whose workers wait in later."""

    def __init__(self, tmp_path, google):
        self.google, self.drive, self.defer, self.later = google, connected(google, rd.CONFIG), set(), []
        super().__init__(tmp_path)
        self.machines["1"] = m = Machine(1)
        m.hook = self.hook
        self.files = Files(google)
        self.mgr = self.new_manager()
        self.ds = self.root / "datasets"
        self.ds.mkdir()

    def new_fleet(self):
        fleet = super().new_fleet()
        fleet._drive = self.drive
        return fleet

    def new_manager(self):
        def run(iid, mark, func):
            if mark[0] in self.defer:
                self.later.append(func)
            else:
                func()
            return True

        return sm.SendManager(home=self.tmp, fleet=self.fleet, market=self.market, files=self.files, now=self.clock,
                              sleep=lambda s: self.sleeps.append(s), executor=run)

    @property
    def lib(self) -> drivelib.Library:
        return self.fleet.library

    def keep(self, kind, data, name, folder, **more):
        """A file of the library, whole at Google. Its uid."""
        up = self.drive.begin(f"{folder}/{name}", len(data), sha(data), marks={"rulz": kind, "uid": sha(data)[:16]})
        upload(self.google, up, data)
        return self.lib.add(kind, up.entry(), "ready", **more)

    def anna(self, data=ZIP, encrypted=False, save_cache=True, folder=False, cache=None):
        uid = self.keep("dataset", data, "anna.zip", "Datasets/anna", dataset="anna", root=str(self.ds))
        entry = {"store": "drive", "uid": uid, "path": "anna.zip", "size": len(data), "sha256": sha(data),
                 "encrypted": encrypted, "save_cache": save_cache}
        if folder:
            (self.ds / "anna").mkdir(exist_ok=True)
            (self.ds / "anna" / "1.png").write_bytes(b"png")
            entry["packed"] = {"digest": hfzip.folder_digest(self.ds / "anna")}
        if cache:
            entry["cache"] = {"uid": self.keep("cache", cache, "anna.rulzcache.zip", "Datasets/anna", at=1),  # (saved long before)
                              "sha256": sha(cache), "size": len(cache), "saved": 1.0}
        with drivezip._edit(self.ds) as sources:
            sources["anna"] = entry
        if encrypted:
            drivezip.set_password("anna", PW, root=self.ds)
        return uid

    def lora(self, name="face.safetensors", **more):
        return drivelib.lora_value(self.keep("lora", LORA, name, "LoRAs", **more), name)

    def cache(self):
        return drivezip.list_sources(self.ds, digests=False)[0]["cache"]

    def there(self, kind):
        return sorted(row["data"] for row in self.google.files.values() if row["props"].get("rulz") == kind)

    def clean(self):
        """Nothing is shared any more, and no secret or file id is in a file of this PC but the library's."""
        assert not self.google.shared() and not self.there("lent")
        ids = [fid for fid, row in self.google.files.items() if row["type"] != rd.FOLDER]
        for p in self.tmp.rglob("*"):
            if p.is_file() and p.name not in (rd.CONFIG.name, "drive_library.json", "zip_passwords.json") \
                    and "inst" not in p.parts:
                text = p.read_bytes().decode("utf-8", "replace")
                assert not [x for x in (*SECRETS, *ids, PW, "drive.usercontent") if x in text], p



@pytest.fixture
def dw(tmp_path, monkeypatch, google, at_once):
    root = tmp_path / "inst"
    (root / "output").mkdir(parents=True)
    monkeypatch.chdir(root)
    monkeypatch.setattr(agent, "DRIVE_PROGRAM", PROGRAM)
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    monkeypatch.setattr(drivezip, "_roots", {})
    monkeypatch.setattr(hfzip, "DATASETS_ROOT", tmp_path / "work" / "datasets")
    return World(tmp_path, google)


def cfg(**extra):
    return {"dataset_dir": "datasets/anna", "steps": 100, "output_dir": "C:/out", **extra}


def warned(view) -> str:
    return " ".join(view["warnings"])


# ---------------------------------------------------------------- the zip


def test_the_rental_downloads_the_zip_from_google_drive_and_unpacks_it(dw):
    dw.anna(encrypted=True, save_cache=False)
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "done" and done["warnings"] == [] and dw.sent == []
    assert list(dw.files.arrived.values()) == [ZIP] and dw.files.lent == 1
    assert dw.files.passwords == [PW] and dw.machines["1"].marks == {"anna": f"hfzip:{sha(ZIP)}"}
    dw.clean()


def test_a_drive_that_waits_is_asked_again_and_another_refusal_ends_the_send(dw):
    dw.anna(save_cache=False)
    dw.files.drive_errors = [rd.DriveError(k, "Not now.") for k in ("rate", "offline", "quota", "signed_out")]
    done = dw.run_to_end(dw.create(config=cfg(), after="leave")["id"])
    assert done["state"] == "done" and kinds(dw, "fetch_from_drive") == ["fetch_from_drive"] * 5
    dw.machines["1"].datasets.clear()
    dw.files.drive_errors = [rd.DriveError("gone", "It is no longer there.")]
    done = dw.run_to_end(dw.create(job="t2", config=cfg())["id"])
    assert done["state"] == "failed" and "no longer there" in done["error"]


def test_a_drive_that_waits_for_ever_ends_the_send(dw):
    dw.anna(save_cache=False)
    dw.files.drive_errors = [rd.DriveError("rate", "Google says: slower.") for _ in range(50)]
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "failed" and "slower" in done["error"] and 40 < len(dw.files.drive_errors) < 50


@pytest.mark.parametrize("kind", ["withheld", "expired"])
def test_a_zip_that_google_keeps_back_goes_up_as_the_folder_of_this_pc(dw, kind):
    dw.anna(folder=True, save_cache=False)
    before = (dw.ds / "anna" / "1.png").stat().st_mtime_ns
    dw.files.drive_errors = [rulz_files.FilesError("Google did not hand it out.", kind)]
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "done" and "sent from this PC" in warned(done)
    assert [s[1:3] for s in dw.sent] == [(["anna"], "datasets")] and not dw.files.arrived
    assert dw.machines["1"].marks["anna"].startswith("hfzip:") is False
    assert (dw.ds / "anna" / "1.png").stat().st_mtime_ns == before


def test_a_restart_in_the_middle_of_that_upload_goes_on_with_it(dw):
    dw.anna(folder=True, save_cache=False)
    dw.files.drive_errors = [rulz_files.FilesError("Google did not hand it out.", "withheld")]
    dw.die_at = "datasets"
    send = dw.create(config=cfg())
    with pytest.raises(ts.Died):
        dw.until(lambda: dw.sent)
    dw.restart()
    done = dw.run_to_end(send["id"])
    assert done["state"] == "done" and len(dw.sent) == 1 and not dw.mgr._raw(send["id"])["renames"]
    assert kinds(dw, "fetch_from_drive") == ["fetch_from_drive"]  # (Google is not asked again)


@pytest.mark.parametrize("change", ["no folder", "changed", "saved again"])
def test_without_the_same_folder_here_the_send_ends_with_googles_reason(dw, change):
    dw.anna(folder=change != "no folder", save_cache=False)
    send = dw.create(config=cfg())
    if change == "saved again":  # (the folder is that of another zip now: not what this send was made with)
        def again():
            (dw.ds / "anna" / "2.png").write_bytes(b"new")
            with drivezip._edit(dw.ds) as sources:
                sources["anna"].update(uid="b" * 16, sha256="b" * 64,
                                       packed={"digest": hfzip.folder_digest(dw.ds / "anna")})
        dw.files.on_fetch = again
    if change == "changed":  # (while Google is asked: before that, the plan itself takes the folder)
        dw.files.on_fetch = lambda: (dw.ds / "anna" / "2.png").write_bytes(b"new")
    dw.files.drive_errors = [rulz_files.FilesError("Google did not hand it out.", "withheld")]
    done = dw.run_to_end(send["id"])
    assert done["state"] == "failed" and "hand it out" in done["error"] and dw.sent == []


def test_a_cancel_ends_the_loan(dw):
    dw.anna(save_cache=False)
    send = dw.create(config=cfg())
    real = dw.files.google.shared
    dw.files.google.shared = lambda: [dw.mgr.cancel(send["id"]), *real()][1:] if dw.view(
        send["id"])["state"] != "cancelled" else real()
    for _ in range(12):
        dw.tick()
    dw.files.google.shared = real
    assert dw.view(send["id"])["state"] == "cancelled" and "unzip_on_instance" not in kinds(dw)
    dw.clean()


def test_a_cancel_that_the_drive_itself_reports_is_not_a_failure(dw):
    dw.anna(save_cache=False)
    send = dw.create(config=cfg())
    dw.files.on_fetch = lambda: dw.mgr.cancel(send["id"])
    dw.files.drive_errors = [rd.DriveError("cancelled", "Cancelled.")]
    for _ in range(12):
        dw.tick()
    view = dw.view(send["id"])
    assert view["state"] == "cancelled" and view["error"].startswith("Cancelled")
    assert dw.mgr._raw(send["id"])["fails"] == 0


def test_the_disk_is_asked_for_the_zip_its_files_and_the_lora(dw):
    dw.anna(save_cache=False)
    send = dw.create(config=cfg(resume_from=dw.lora()))
    need = 2 * len(ZIP) + len(LORA)
    dw.machines["1"].disk = (need * 1.1 - 1) / 1e9
    done = dw.run_to_end(send["id"])
    assert done["state"] == "failed" and "not enough disk" in done["error"] and not dw.files.arrived
    dw.machines["1"].disk = (need * 1.1 + 1) / 1e9
    assert dw.run_to_end(dw.create(job="t2", config=cfg(resume_from=dw.lora()))["id"])["state"] == "done"


def test_a_dataset_saved_to_google_drive_again_during_a_send_is_the_new_zip(dw):
    old = dw.anna(save_cache=False)
    send = dw.create(config=cfg())
    new = dw.anna(data=ZIP[::-1], save_cache=False)
    dw.restart()
    assert dw.mgr.drive_in_use(old) and not dw.mgr.drive_in_use(new)
    dw.mgr._plan(dw.mgr._raw(send["id"]))
    assert dw.mgr.drive_in_use(new)
    assert dw.run_to_end(send["id"])["state"] == "done" and list(dw.files.arrived.values()) == [ZIP[::-1]]


@needs_pyzipper
@pytest.mark.parametrize("other", ["pass-SENTINEL two", ""])
def test_a_dataset_saved_again_with_another_password_during_a_send_keeps_that_of_its_zip(dw, other):
    """The zip that the send's plan names, the cache that was packed with its password, and after the run a new cache:
    each with the password of its own zip."""
    folder = dw.ds / "anna"
    folder.mkdir()
    (folder / "1.png").write_bytes(b"png")

    def save(password, **more):
        return drivezip.save_dataset("anna", password, drive=dw.drive, library=dw.lib, root=dw.ds, **more)["uid"]

    old = save(PW)
    drivezip.set_save_cache("anna", True, dw.ds)
    drivezip.set_cache("anna", {"uid": dw.keep("cache", SAVED, "anna.rulzcache.zip", "Datasets/anna", at=1),  # (saved long before)
                                "sha256": sha(SAVED), "size": len(SAVED)}, dw.ds)
    mark, new = "hfzip:" + dw.lib.get(old)["sha256"], []

    def again():
        if not new:
            (folder / "2.png").write_bytes(b"new")
            new.append(save(other, in_use=dw.mgr.drive_in_use))
    dw.files.on_fetch = again
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "done" and new[0] != old, done["error"]
    assert dw.machines["1"].marks["anna"] == mark and dw.files.passwords == [PW, PW]
    if other:
        assert done["warnings"] == [] and dw.files.pack_passwords == [other]
        assert dw.cache()["uid"] == sha(PACK)[:16] and dw.lib.get(sha(PACK)[:16])["zip"] == new[0]
    else:  # (a cache of protected pictures never goes up open)
        assert "never uploaded unencrypted" in warned(done) and dw.files.pack_passwords == []
    drivezip.sweep(drive=dw.drive, library=dw.lib, in_use=dw.mgr.drive_in_use)
    assert dw.lib.get(old) is None and hfzip._passwords() == ({"drive:anna:": other} if other else {})


# ---------------------------------------------------------------- a LoRA to continue from


def lora_config(dw, value):
    return dw.config(resume_from=value)


def test_a_lora_of_google_drive_is_fetched_and_the_run_continues_from_it(dw):
    value = dw.lora()
    send = dw.create(config=lora_config(dw, value))
    done = dw.run_to_end(send["id"])
    dest = f"models/sent/{sha(LORA)[:12]}/face.safetensors"
    assert done["state"] == "done" and dw.files.arrived == {dest: LORA}
    assert dw.machines["1"].configs["t1"]["resume_from"] == dest
    dw.clean()


def test_a_restart_plans_without_google_and_with_what_was_checked(dw):
    value = dw.lora()
    send = dw.create(config=lora_config(dw, value))
    raw = dw.mgr._raw(send["id"])
    assert raw["links"][value] == {"store": "drive", "uid": sha(LORA)[:16], "name": "face.safetensors",
                                   "sha256": sha(LORA), "size": len(LORA)}
    dw.restart()
    asked = len(dw.google.requests)
    plan = dw.mgr._plan(dw.mgr._raw(send["id"]))
    assert not plan.blockers and len(dw.google.requests) == asked


def test_what_google_does_not_have_or_nobody_knows_is_not_sent(dw):
    value = dw.lora()
    row = dw.lib.get(sha(LORA)[:16])
    dw.google.files[row["id"]]["trashed"] = True
    for v, word in ((value, "trash"), ("drive-lora:0123456789abcdef/other.safetensors", "Google Drive")):
        with pytest.raises(sm.SendError) as e:
            dw.create(config=lora_config(dw, v))
        assert word in str(e.value) and row["id"] not in str(e.value)
    dw.drive.path.unlink()
    with pytest.raises(sm.SendError) as e:
        dw.create(config=lora_config(dw, value))
    assert "Google Drive" in str(e.value) and dw.mgr.sends() == []


def test_a_lora_removed_from_the_list_after_the_check_ends_the_send(dw):
    value = dw.lora()
    send = dw.create(config=lora_config(dw, value))
    dw.lib.drop(sha(LORA)[:16])
    done = dw.run_to_end(send["id"])
    assert done["state"] == "failed" and "face.safetensors" in done["error"] and not dw.files.arrived


@pytest.mark.parametrize("here", ["whole", "other bytes", ""])
def test_a_lora_that_google_keeps_back_goes_up_from_this_pc_when_it_is_here(dw, here):
    value = dw.lora(job="old run")
    if here:
        path = dw.root / "output" / "old run" / "face.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(LORA if here == "whole" else LORA[::-1])
    dw.files.drive_errors = [rulz_files.FilesError("Google did not hand it out.", "withheld")]
    done = dw.run_to_end(dw.create(config=lora_config(dw, value))["id"])
    ups = [c for c in dw.files.calls if c[0] == "upload_file"]
    if here == "whole":
        assert done["state"] == "done" and "sent from this PC" in warned(done), done["error"]
        assert ups == [("upload_file", str(path), f"models/sent/{sha(LORA)[:12]}/face.safetensors")]
    else:
        assert done["state"] == "failed" and "hand it out" in done["error"] and not ups


def of_a_run(dw, data=LORA, path="job1/face.safetensors"):
    """A LoRA that only a run's record names: (the setting's value, its entry, the run's key)."""
    dw.run_to_end(dw.create(job="job1", after="leave")["id"])
    key = dw.fleet.find_run("job1")["key"]
    return (*in_drive_files(dw, key, data, path), key)


def in_drive_files(dw, key, data, path="job1/face.safetensors"):
    """The run saves a file in Google Drive, over the one it saved there before; (its value, its entry)."""
    up = dw.drive.begin(f"1/{path}", len(data), sha(data), marks={"rulz": "lora", "uid": sha(data)[:16]})
    upload(dw.google, up, data)
    dw.fleet._drive_keep(key, path, {**up.entry(), "at": 5, "mtime": 5}, ["best"])
    return drivelib.lora_value(sha(data)[:16], up.name), up.entry()


def test_a_lora_that_its_run_replaces_waits_for_the_send_that_was_checked_with_it(dw):
    value, first, key = of_a_run(dw)
    send = dw.create(config=lora_config(dw, value))
    in_drive_files(dw, key, LORA[::-1])
    dw.fleet._drive_drop_old(key)
    assert first["id"] in dw.google.files
    dw.restart()
    done = dw.run_to_end(send["id"])
    assert done["state"] == "done" and done["warnings"] == [], done["error"]
    assert dw.files.arrived == {f"models/sent/{sha(LORA)[:12]}/face.safetensors": LORA}
    dw.fleet._drive_drop_old(key)
    assert first["id"] not in dw.google.files and "drive_old" not in dw.fleet.load_run(key)


@pytest.mark.parametrize("gone", ["the record", "the file"])
@pytest.mark.parametrize("here", [True, False])
def test_a_replaced_lora_that_is_gone_goes_up_from_this_pc_when_it_is_here(dw, here, gone):
    value, first, key = of_a_run(dw)
    if here:
        path = dw.fleet.pull_folder(dw.fleet.load_run(key)) / "face.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(LORA)
    send = dw.create(config=lora_config(dw, value))
    if gone == "the record":
        in_drive_files(dw, key, LORA[::-1])
        dw.fleet.update_run(key, lambda r: r.pop("drive_old"))
    dw.google.files.pop(first["id"])
    done = dw.run_to_end(send["id"])
    ups = [c for c in dw.files.calls if c[0] == "upload_file"]
    if here:
        assert done["state"] == "done" and "sent from this PC" in warned(done), done["error"]
        assert ups == [("upload_file", str(path), f"models/sent/{sha(LORA)[:12]}/face.safetensors")]
    else:
        assert done["state"] == "failed" and "Google Drive" in done["error"] and not ups


def test_a_workflow_does_not_take_files_of_google_drive(dw):
    for config in (lora_config(dw, dw.lora()), cfg()):
        dw.anna()
        with pytest.raises(sm.SendError, match="Use Send to vast.ai"):
            dw.mgr.rent_and_send("t1", config, dw.root, offer=ts.offer(), limits=flow_limits(), then="hold")
    assert dw.mgr.sends() == [] and not dw.market.of("rent")


def test_a_workflows_send_plans_the_folder_after_a_restart_too(dw):
    dw.anna(folder=True)
    s = {**dw.mgr._raw(dw.create(config=cfg())["id"]), "flow": {"key": "k"}}
    dw.mgr._plans.clear()
    assert [d["kind"] for d in dw.mgr._plan(s).datasets] == ["folder"]


def test_a_config_with_such_a_lora_can_be_set_up_for_a_send(dw):
    """What the page asks before Send to vast.ai is validate(): only a start on this PC is refused."""
    TrainConfig(**{"dataset_dir": str(dw.dataset()), "resume_from": dw.lora()}).validate()


def test_a_send_on_its_way_says_which_files_it_uses(dw):
    uid = dw.anna(cache=SAVED)
    send = dw.create(config=cfg())
    assert dw.mgr.drive_in_use(uid) and dw.mgr.drive_in_use(sha(SAVED)[:16]) and not dw.mgr.drive_in_use("0" * 16)
    dw.run_to_end(send["id"])
    assert not dw.mgr.drive_in_use(uid)


# ---------------------------------------------------------------- the saved cache comes back


def test_the_saved_cache_is_put_back_from_google_drive(dw):
    dw.anna(cache=SAVED, encrypted=True, save_cache=False)
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "done" and done["warnings"] == []
    assert list(dw.files.arrived.values()) == [ZIP, SAVED] and dw.files.passwords == [PW, PW]
    assert dw.machines["1"].cache_marks == {"anna": f"hfzip:{sha(SAVED)}"}
    dw.clean()


def test_a_cache_that_cannot_be_put_back_is_only_a_warning(dw):
    dw.anna(cache=SAVED, save_cache=False)
    dw.lib.drop(sha(SAVED)[:16])
    done = dw.run_to_end(dw.create(config=cfg())["id"])
    assert done["state"] == "done" and "could not be put back" in warned(done)


# ---------------------------------------------------------------- the cache after the run


def test_the_rental_uploads_the_cache_and_only_then_is_stopped(dw):
    dw.anna(encrypted=True, cache=SAVED)
    old = dw.lib.entry(sha(SAVED)[:16])["id"]
    done = dw.run_to_end(dw.create(config=cfg(), after="stop")["id"])
    assert done["state"] == "done" and done["warnings"] == []
    assert "anna: saved" in steps_of(done)["cache"]["text"]
    assert "pull_pack" not in kinds(dw) and dw.files.pack_passwords == [PW]
    uid, cache = sha(PACK)[:16], dw.cache()
    assert (cache["uid"], cache["sha256"], cache["size"]) == (uid, sha(PACK), len(PACK))
    item = dw.lib.get(uid)
    assert item["state"] == "ready" and not sm._unfinished(item)
    row = dw.google.files[item["id"]]
    assert row["data"] == PACK and row["props"] == {"rulz": "cache", "uid": uid}
    assert dw.google.path_of(item["id"]).endswith("Datasets/anna/anna.rulzcache.zip")
    assert old not in dw.google.files and dw.lib.get(sha(SAVED)[:16]) is None  # the one before it is gone
    assert dw.market.of("stop") == [("stop", 1)]
    dw.clean()


def test_an_old_pack_that_is_lent_waits_for_a_later_look(dw):
    dw.anna(cache=SAVED)
    old = dw.lib.entry(sha(SAVED)[:16])
    with dw.drive.lend(old) as address:
        address()
        done = dw.run_to_end(dw.create(config=cfg())["id"])
        assert done["state"] == "done" and dw.cache()["uid"] == sha(PACK)[:16] and old["id"] in dw.google.files
    dw.tick(sm.PACKS_EVERY + 1)
    assert old["id"] not in dw.google.files and dw.there("cache") == [PACK]


def test_the_same_pack_again_is_not_uploaded_again(dw):
    dw.anna()
    dw.run_to_end(dw.create(config=cfg(), after="leave")["id"])
    drivezip.set_cache("anna", None, root=dw.ds)
    puts = sum(r[0] == "PUT" for r in dw.google.requests)
    done = dw.run_to_end(dw.create(job="t2", config=cfg())["id"])
    assert "saved" in steps_of(done)["cache"]["text"] and dw.cache()["uid"] == sha(PACK)[:16]
    assert sum(r[0] == "PUT" for r in dw.google.requests) == puts and dw.there("cache") == [PACK]


def test_a_pack_the_library_names_but_google_lost_is_uploaded(dw):
    dw.anna()
    dw.run_to_end(dw.create(config=cfg(), after="leave")["id"])
    dw.google.files.pop(dw.lib.entry(sha(PACK)[:16])["id"])
    drivezip.set_cache("anna", None, root=dw.ds)  # (else it is put back and unchanged)
    done = dw.run_to_end(dw.create(job="t2", config=cfg())["id"])
    assert "saved" in steps_of(done)["cache"]["text"] and dw.there("cache") == [PACK]


@pytest.mark.parametrize("case", ["zip", "drive", "most"])
def test_a_pack_that_is_too_large_is_not_uploaded(dw, monkeypatch, case):
    dw.anna(data=b"zip" if case == "zip" else ZIP)
    if case == "drive":
        dw.google.quota = {"limit": "1000", "usage": str(1000 - len(PACK) + 1)}
    if case == "most":
        monkeypatch.setattr(sm, "PACK_MOST", len(PACK) - 1)
    # (the loan of the zip needs room too, so it is not what this is about)
    dw.files.fetch_zip = lambda *a, **k: None
    done = dw.run_to_end(dw.create(config=cfg(), after="stop")["id"])
    assert done["state"] == "done" and "not saved" in warned(done) and dw.there("cache") == []
    assert dw.lib.items("cache") == {} and dw.market.of("stop") == [("stop", 1)]


def test_an_encrypted_datasets_cache_is_not_packed_without_its_password(dw):
    dw.anna(encrypted=True)
    send = dw.create(config=cfg())
    dw.until(lambda: dw.view(send["id"])["step"] == "run")
    with hfzip.edit_passwords() as passwords:
        passwords.clear()
    done = dw.run_to_end(send["id"])
    assert "no password" in steps_of(done)["cache"]["text"] and "pack_on_instance" not in kinds(dw)


def test_trouble_with_google_is_tried_again_and_then_a_warning(dw):
    dw.anna()
    send = dw.create(config=cfg(), after="stop")
    dw.until(lambda: dw.view(send["id"])["step"] == "run")
    dw.google.fault("GET", "/drive/v3/about", 999, 429, "userRateLimitExceeded")
    done = dw.run_to_end(send["id"])
    assert done["state"] == "done" and "was not saved" in warned(done)
    assert kinds(dw).count("pack_on_instance") == sm.CACHE_TRIES and dw.market.of("stop") == [("stop", 1)]


def interrupted(dw, at):
    """A send whose program ended in its cache step, at an agent command of the pack or in a function's place."""
    dw.anna(cache=SAVED)
    send = dw.create(config=cfg(), after="stop")
    dw.until(lambda: dw.view(send["id"])["step"] == "run" and dw.view(send["id"])["run"])
    dw.die_at = at
    dw.finish_runs()
    with pytest.raises(ts.Died):
        dw.run_to_end(send["id"])
    dw.restart()
    return send["id"]


def test_a_program_that_ends_after_the_upload_began_finds_it_whole(dw):
    sid = interrupted(dw, "drive-put")
    item = dw.lib.get(sha(PACK)[:16])
    assert item["state"] == "uploading" and dw.cache()["uid"] == sha(SAVED)[:16]
    done = dw.run_to_end(sid)
    assert "saved" in steps_of(done)["cache"]["text"] and dw.cache()["uid"] == sha(PACK)[:16]
    assert kinds(dw).count("pack_on_instance") == 1 and dw.there("cache") == [PACK]
    assert dw.lib.entry(sha(PACK)[:16])["id"] == item["id"]
    dw.clean()


def test_an_upload_that_google_does_not_have_starts_again_without_packing_again(dw):
    sid = interrupted(dw, "drive-put")
    dw.google.files.pop(dw.lib.get(sha(PACK)[:16])["id"])
    for f in agent.FETCH_DIR.glob("drive-*.json"):  # (as after a reboot of the instance)
        f.unlink()
    done = dw.run_to_end(sid)
    assert "saved" in steps_of(done)["cache"]["text"] and dw.there("cache") == [PACK]
    assert kinds(dw).count("pack_on_instance") == 1


def test_an_upload_whose_pack_is_gone_is_packed_again(dw):
    sid = interrupted(dw, "drive-put")
    dw.google.files.pop(dw.lib.get(sha(PACK)[:16])["id"])
    agent.cachepack_zip("anna").unlink()
    done = dw.run_to_end(sid)
    assert "saved" in steps_of(done)["cache"]["text"] and dw.there("cache") == [PACK]
    assert kinds(dw).count("pack_on_instance") == 2


@pytest.mark.parametrize("where", ["set_cache", "remove"])
def test_a_program_that_ends_between_the_records_finishes_them(dw, monkeypatch, where):
    module, name = (drivezip, "set_cache") if where == "set_cache" else (rd.Drive, "remove")
    real, died = getattr(module, name), []

    def dies(*a, **k):
        if not died:
            died.append(1)
            raise ts.Died(name)
        return real(*a, **k)

    dw.anna(cache=SAVED)
    send = dw.create(config=cfg())
    dw.until(lambda: dw.view(send["id"])["step"] == "run" and dw.view(send["id"])["run"])
    monkeypatch.setattr(module, name, dies)
    dw.finish_runs()
    with pytest.raises(ts.Died):
        dw.run_to_end(send["id"])
    dw.restart()
    done = dw.run_to_end(send["id"])
    dw.tick(sm.PACKS_EVERY + 1)
    assert done["state"] == "done" and dw.cache()["uid"] == sha(PACK)[:16] and dw.there("cache") == [PACK]
    assert not any(sm._unfinished(i) for i in dw.lib.items("cache").values())


def late(dw):
    """A send whose hour for the cache ended while the instance still uploads the pack. arrive(): now it is whole."""
    sid = interrupted(dw, "drive-put")
    dw.defer = {"cache"}
    dw.machines["1"].uploading = 1
    fid = dw.lib.get(sha(PACK)[:16])["id"]
    row = dw.google.files.pop(fid)
    dw.arrive = lambda: dw.google.files.__setitem__(fid, row)
    dw.tick()
    dw.tick(sm.CACHE_LIMIT + 1)
    assert dw.view(sid)["step"] == "after"
    dw.later.pop()()  # its worker sees that and does nothing
    return sid


def test_when_the_hour_is_over_the_stop_goes_on_and_a_whole_pack_is_recorded_later(dw):
    sid = late(dw)
    done = dw.run_to_end(sid)
    assert done["state"] == "done" and dw.market.of("stop") == [("stop", 1)]  # (the upload holds it no longer)
    dw.arrive()
    dw.tick(sm.PACKS_EVERY + 1)
    view = dw.view(sid)
    assert dw.cache()["uid"] == sha(PACK)[:16] and dw.there("cache") == [PACK]
    assert "saved" in steps_of(view)["cache"]["text"] and "took longer" not in warned(view)


def test_an_older_pack_that_arrives_late_does_not_replace_a_newer_cache(dw):
    sid = late(dw)
    dw.run_to_end(sid)
    uid, newer = sha(PACK)[:16], sha(SAVED)[:16]
    dw.lib.update(newer, at=dw.lib.get(uid)["at"] + 60)  # (what a later send of the dataset saved)
    dw.arrive()
    dw.tick(sm.PACKS_EVERY + 1)
    assert dw.cache()["uid"] == newer and dw.there("cache") == [SAVED] and dw.lib.get(uid) is None


def test_a_send_goes_on_after_the_program_ended_in_a_lend(dw, monkeypatch):
    dw.anna()
    send, asked = dw.create(config=cfg()), []

    def ends(*a, **k):  # (what a loan says once the program is ending)
        asked.append(1)
        raise rd.DriveError("cancelled", "The download from Google Drive is over.")

    with monkeypatch.context() as m:
        m.setattr(dw.mgr.files, "fetch_zip", ends)
        dw.until(lambda: asked)
    assert dw.view(send["id"])["state"] not in ("failed", "cancelled")
    assert dw.run_to_end(send["id"])["state"] == "done"


def test_other_uploads_still_hold_the_stop(dw):
    sid = interrupted(dw, "drive-put")
    dw.defer = {"cache"}
    dw.machines["1"].uploading = 2
    for _ in range(5):
        dw.tick(sm.CACHE_LIMIT + 1)
    assert dw.view(sid)["state"] not in ("done", "failed") and not dw.market.of("stop")


def test_an_upload_that_never_arrives_is_given_up_after_a_day(dw):
    sid = late(dw)
    uid = sha(PACK)[:16]
    dw.run_to_end(sid)
    dw.tick(sm.PACKS_EVERY + 1)
    assert dw.lib.get(uid) is not None and dw.cache()["uid"] == sha(SAVED)[:16]
    dw.tick(sm.PACK_LOST)
    assert dw.lib.get(uid) is None and dw.cache()["uid"] == sha(SAVED)[:16] and dw.there("cache") == [SAVED]


def test_a_look_that_google_does_not_answer_loses_nothing(dw):
    sid = late(dw)
    dw.run_to_end(sid)
    dw.arrive()
    dw.google.fault("GET", "/drive/v3/files", 60, 429, "userRateLimitExceeded")
    dw.tick(sm.PACK_LOST * 2)
    assert dw.lib.get(sha(PACK)[:16])["unrecorded"] and not dw.mgr.errors
    dw.google.faults.clear()
    dw.tick(sm.PACKS_EVERY + 1)
    assert dw.cache()["uid"] == sha(PACK)[:16]


def test_a_pack_whose_dataset_was_removed_meanwhile_is_removed_too(dw):
    sid = late(dw)
    dw.run_to_end(sid)
    dw.arrive()
    drivezip.remove_source("anna", root=dw.ds)
    dw.tick(sm.PACKS_EVERY + 1)
    assert dw.lib.get(sha(PACK)[:16]) is None and PACK not in dw.there("cache")


@pytest.mark.parametrize("how", ["damaged", "held by another program"])
def test_a_record_that_cannot_be_read_is_not_a_dataset_that_is_gone(dw, monkeypatch, how):
    sid = late(dw)
    dw.run_to_end(sid)
    dw.arrive()
    path, uid = dw.ds / drivezip.SOURCES_FILE, sha(PACK)[:16]
    text, real = path.read_bytes(), Path.read_text

    def held(self, *a, **k):
        if self.name == path.name:
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **k)

    with monkeypatch.context() as m:
        if how == "damaged":
            path.write_bytes(b"{broken")
        else:
            m.setattr(Path, "read_text", held)
        for _ in range(2):
            dw.tick(sm.PACKS_EVERY + 1)
    item = dw.lib.get(uid)
    assert item["unrecorded"] and not item.get("unused") and dw.there("cache") == sorted([PACK, SAVED])
    path.write_bytes(text)
    dw.tick(sm.PACKS_EVERY + 1)
    assert dw.cache()["uid"] == uid and dw.there("cache") == [PACK] and not dw.lib.get(uid)["unrecorded"]


def test_a_pack_does_not_become_the_cache_of_another_zip_with_a_password(dw):
    dw.anna(encrypted=True)
    send = dw.create(config=cfg())
    dw.until(lambda: dw.view(send["id"])["step"] == "run" and dw.view(send["id"])["run"])
    dw.die_at = "drive-put"
    dw.finish_runs()
    with pytest.raises(ts.Died):
        dw.run_to_end(send["id"])
    dw.anna(data=ZIP[::-1], encrypted=True)
    dw.restart()
    done = dw.run_to_end(send["id"])
    assert done["state"] == "done" and dw.cache() is None and dw.there("cache") == []


def test_nothing_is_asked_of_google_when_no_pack_waits(dw):
    dw.anna(save_cache=False)
    asked = len(dw.google.requests)
    for _ in range(3):
        dw.tick(sm.PACKS_EVERY + 1)
    assert len(dw.google.requests) == asked


def test_a_hugging_face_dataset_keeps_its_cache_there(dw, monkeypatch):
    hfzip.add_source("hf://datasets/me/sets/bea.zip", "bea", "", root=dw.ds, check=False)
    hfzip._update(dw.ds, "bea", size=4000, sha256="d" * 64, commit="c" * 40)
    hfzip.set_save_cache("bea", True, root=dw.ds)
    send = dw.create(config=cfg(dataset_dir="datasets/bea"))
    assert not dw.mgr._raw(send["id"]).get("drive_uids")
    done = dw.run_to_end(send["id"])
    assert done["state"] == "done" and kinds(dw, "pull_pack") == ["pull_pack"] and dw.there("cache") == []


# ---------------------------------------------------------------- the planner


def planned(dw, config, **more):
    return rulz_plan.plan_send(config, dw.root, **more)


def reasons(plan) -> str:
    return " | ".join(b["reason"] for b in plan.blockers)


def test_the_plan_names_the_zip_and_its_cache_by_uid_only(dw):
    uid = dw.anna(encrypted=True, cache=SAVED)
    entry, = planned(dw, cfg()).datasets
    assert entry == {
        "path": "", "name": "anna", "kind": "hf_zip", "files": 0, "bytes": len(ZIP), "protected": True,
        "save_cache": True, "source": {
            "store": "drive", "repo_type": "drive", "repo_id": "", "path": "anna.zip", "commit": "", "uid": uid,
            "sha256": sha(ZIP), "size": len(ZIP), "encrypted": True,
            "cache": {"store": "drive", "uid": sha(SAVED)[:16], "path": "anna.rulzcache.zip", "sha256": sha(SAVED),
                      "size": len(SAVED)}}}


def test_a_changed_folder_goes_up_from_this_pc_and_the_plan_says_so(dw):
    dw.anna(folder=True)
    assert [d["kind"] for d in planned(dw, cfg()).datasets] == ["hf_zip"]
    (dw.ds / "anna" / "2.png").write_bytes(b"new")
    plan = planned(dw, cfg())
    assert [d["kind"] for d in plan.datasets] == ["folder"] and "Google Drive" in " ".join(plan.notes)


def test_an_encrypted_zip_without_its_password_is_a_blocker(dw):
    dw.anna(encrypted=True)
    with hfzip.edit_passwords() as passwords:
        passwords.clear()
    plan = planned(dw, cfg())
    assert "password" in reasons(plan) and not plan.datasets


def test_without_google_drive_the_folder_here_is_the_dataset(dw):
    dw.anna()
    plan = planned(dw, cfg(), drive=False)
    assert "Use Send to vast.ai" in reasons(plan) and not plan.datasets
    dw.anna(folder=True)
    plan = planned(dw, cfg(), drive=False)
    assert not plan.blockers and [d["kind"] for d in plan.datasets] == ["folder"]


def checked(name="face.safetensors", **more):
    return {"store": "drive", "uid": sha(LORA)[:16], "name": name, "sha256": sha(LORA), "size": len(LORA), **more}


def test_a_checked_lora_is_a_link_entry_and_the_setting_points_at_its_place(dw):
    value = drivelib.lora_value(sha(LORA)[:16], "face.safetensors")
    dest = f"models/sent/{sha(LORA)[:12]}/face.safetensors"
    plan = planned(dw, dw.config(resume_from=value), links={value: checked(id="FILEID", kind="x")})
    assert plan.files == [{"keys": ["resume_from"], "path": value, "name": "face.safetensors", "bytes": len(LORA),
                           "kind": "link", "standard": None, "dest": dest, "source": checked()}]
    assert plan.links == {value: checked()} and not plan.blockers
    assert rulz_plan.apply(plan, {})["resume_from"] == dest


@pytest.mark.parametrize("links, word", [
    ({}, "not checked"), ({"error": "It is in the trash"}, "in the trash"), (checked(sha256="0" * 64), "no usable"),
    (checked(size=0), "no usable"), (checked(store="hf"), "no usable")])
def test_a_lora_whose_check_gave_nothing_is_a_blocker(dw, links, word):
    value = drivelib.lora_value(sha(LORA)[:16], "face.safetensors")
    plan = planned(dw, dw.config(resume_from=value), links={value: links} if links else {})
    assert word in reasons(plan) and not plan.files


def test_a_pair_is_a_blocker(dw):
    value = drivelib.lora_value(sha(LORA)[:16], "face_high_noise.safetensors")
    plan = planned(dw, dw.config(resume_from=value), links={value: checked("face_high_noise.safetensors")})
    assert "pair" in reasons(plan) and not plan.files


@pytest.mark.parametrize("extra", [
    {"turbo_lora": "V"}, {"transformer_file": "V"}, {"sample_lora": "V"}, {"merge_loras": [{"path": "V"}]},
    {"dataset_dir": "V"}, {"race": True, "race_configs": [{"name": "a", "resume_from": "V"}]}])
def test_a_lora_of_google_drive_anywhere_else_is_a_blocker(dw, extra):
    value = drivelib.lora_value(sha(LORA)[:16], "face.safetensors")
    config = json.loads(json.dumps(dw.config(**extra)).replace('"V"', json.dumps(value)))
    plan = planned(dw, config, links={value: checked()})
    assert "Google Drive" in reasons(plan) and not plan.files, plan.blockers


# ---------------------------------------------------------------- where a file of Google Drive cannot be read


def test_the_line_is_the_same_in_both_places():
    assert runplan.DRIVE_LORA_LINE == rulz_plan.DRIVE_LORA_LINE


def test_a_run_on_this_pc_is_refused_before_anything_is_read():
    c = TrainConfig(resume_from="drive-lora:0123456789abcdef/face.safetensors")
    with pytest.raises(ValueError) as e:
        runplan.first_checks(c, wait=False)
    assert str(e.value) == rulz_plan.DRIVE_LORA_LINE


@pytest.mark.parametrize("local", ["refuse", "keep"])
def test_the_fleet_refuses_the_lora(dw, local):
    with pytest.raises(rulz_fleet.Refused) as e:
        dw.fleet.stage_files({"resume_from": "drive-lora:0123456789abcdef/face.safetensors"}, [], local)
    assert rulz_plan.DRIVE_LORA_LINE in str(e.value)


def test_the_fleet_sends_the_folder_of_a_drive_dataset_and_refuses_one_without(dw, monkeypatch):
    monkeypatch.setattr(rulz_fleet, "HF_DATASETS", dw.ds)
    dw.anna()
    config = {"dataset_dir": str(dw.ds / "anna"), "steps": 5}
    with pytest.raises(rulz_fleet.Refused, match="Google Drive zip dataset whose folder is not on this PC"):
        dw.fleet.plan("q", config)
    assert dw.fleet.plan("q", cfg())[0]["hf_zip"] == ["anna"]  # (the instance may have it: it is asked)
    dw.anna(folder=True)
    (dw.ds / "anna" / "2.png").write_bytes(b"new")
    entry = dw.fleet.plan("q", config, push=[dw.ds / "anna"])[0]
    assert "hf_zip" not in entry and entry["config"]["dataset_dir"] == "datasets/anna"



def test_colab_packs_the_folder_and_refuses_what_only_google_drive_has(dw):
    dw.anna()
    assert "Use Send to vast.ai" in reasons(colab.plan(cfg(), dw.root))
    dw.anna(folder=True)
    plan = colab.plan(cfg(), dw.root)
    assert [d["kind"] for d in plan.datasets] == ["folder"] and "zip" not in reasons(plan)
    plan = colab.plan(cfg(resume_from=dw.lora()), dw.root)
    assert rulz_plan.DRIVE_LORA_LINE.rstrip(".") in reasons(plan)


def test_colab_does_not_lay_a_protected_dataset_open(dw):
    dw.anna(folder=True, encrypted=True)
    assert "unencrypted" in reasons(colab.plan(cfg(), dw.root))


def test_the_send_dialog_says_where_it_comes_from(dw):
    dw.anna()
    value = dw.lora()
    plan = dw.mgr.preview(cfg(resume_from=value), dw.root)
    line = vastui.dataset_line(plan.datasets[0])
    assert "Google Drive zip" in line and "downloaded by the instance" in line and "Hugging Face" not in line
    assert vastui.dataset_upload_bytes(plan.datasets) == 0
    assert vastui.file_options(plan.files[0]) == [("link", "The instance downloads it from Google Drive")]


# ---------------------------------------------------------------- the Drive and the Fleet


def test_a_pack_is_asked_for_as_a_pack_and_a_job_as_a_job(dw):
    asked = []

    class Remote:
        def agent(self, *args, **kw):
            asked.append(args)
            return subprocess.CompletedProcess(args, 0, b'{"files": [], "missing": ["p"], "changed": []}', b"")

    for job in ("anna", rd.CachePack("anna")):
        rd.hash_files(Remote(), job, ["p"], sleep=lambda s: None)
    assert asked == [("drive-hash", "anna"), ("drive-hash", "--cachepack", "anna")]


def test_which_files_are_lent(dw):
    a, b = (dw.lib.entry(dw.keep("lora", data, name, "LoRAs")) for data, name in ((LORA, "a.safetensors"),
                                                                                  (LORA[::-1], "b.safetensors")))
    assert dw.drive.lent_of([a, b]) == set()
    other = rd.Drive(rd.CONFIG, google=dw.google.google, sleep=lambda s: None)
    with dw.drive.lend(a) as address:
        address()
        assert dw.drive.lent_of([a, b]) == {a["id"]} == other.lent_of([a, b])
        # a run's record of a replaced file has no checksum: the name decides
        assert other.lent_of([{k: a[k] for k in ("id", "name", "parent")}]) == {a["id"]}
        copy = next(iter(dw.google.shared()))
        dw.google.files[copy]["props"]["pc"] = "0" * 16  # as another PC lent it
        loan, = rd._LOANS
        loan.entry = b  # (and this program knows nothing of it)
        assert a["id"] in dw.drive.lent_of([a])
        loan.entry = a
    assert dw.drive.lent_of([a, b]) == set()


def test_the_loras_of_a_run_are_marked_and_its_other_files_are_not():
    row = {"path": "job1/a.safetensors", "sha256": sha(LORA)}
    assert rulz_fleet.drive_marks(row, {"loras"}) == {"rulz": "lora", "uid": sha(LORA)[:16]}
    assert rulz_fleet.drive_marks(row, {"best"}) and not rulz_fleet.drive_marks(row, {"states"})
    assert rulz_fleet.drive_marks({**row, "path": "job1/log.txt"}, {"loras"}) is None


@pytest.fixture
def fleet_world(tmp_path, monkeypatch, google, at_once):
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")
    return tf.World(tmp_path, monkeypatch, google)


def test_the_fleet_and_the_sends_mean_the_same_by_a_send_that_is_over():
    assert rulz_fleet.SENDS_OVER == sm.FINAL and not set(sm.LIVE) & set(sm.FINAL)


@pytest.mark.parametrize("send, stays", [
    ({"state": "going"}, True), ({"state": "waiting"}, True), ({"state": "interrupted"}, True),
    ({"state": "running", "queued": 5.0}, False), ({"state": "failed"}, False), ({"state": "cancelled"}, False),
    ({"state": "going", "drive_uids": ["0" * 16]}, False), ({"state": "going", "drive_uids": None}, False),
    ("no file", False), ("{broken", True), ('{"sends": [5]}', True)])
def test_a_replaced_lora_stays_while_a_send_names_it(fleet_world, send, stays):
    """The Fleet reads sends.json itself: it may run in a program without a SendManager."""
    w = fleet_world
    tf.to(w, loras="drive")
    w.fleet.set_download({"loras": "during", "states": "off"})
    key = w.start()
    w.m.put("job1/a.safetensors", LORA)
    w.look(400)
    first = w.rec(key)["drive_files"]["job1/a.safetensors"]
    path = w.fleet.home.parent / "sends.json"
    assert path == w.mgr.path
    path.unlink(missing_ok=True)
    if send != "no file":
        path.write_text(send if isinstance(send, str) else json.dumps(
            {"sends": [{"id": "s1", "drive_uids": [sha(LORA)[:16]], **send}]}), encoding="utf-8")
    w.m.put("job1/a.safetensors", LORA * 2, tf.OLD + 5)
    w.look(400)
    assert w.rec(key)["drive_files"]["job1/a.safetensors"]["id"] != first["id"]
    assert (first["id"] in w.google.files) is stays
    w.finish()  # (the run's last upload)
    assert (first["id"] in w.google.files) is stays
    if stays:  # (a run whose file only waits for a send does not look busy)
        locked, real = [], rulz_fleet.try_lock
        rulz_fleet.try_lock = lambda path: locked.append(path) or real(path)
        try:
            w.fleet._sweep_lent()
        finally:
            rulz_fleet.try_lock = real
        assert not locked and first["id"] in w.google.files
    path.unlink(missing_ok=True)
    w.fleet._sweep_lent()  # nothing is uploaded any more: the sweep of the loop removes it
    assert first["id"] not in w.google.files and "drive_old" not in w.rec(key)


def test_a_replaced_lora_of_a_run_is_removed_when_its_loan_is_over(fleet_world):
    w = fleet_world
    tf.to(w, loras="drive")
    w.fleet.set_download({"loras": "during", "states": "off"})
    key = w.start()
    w.m.put("job1/a.safetensors", LORA)
    w.look(400)
    first = w.rec(key)["drive_files"]["job1/a.safetensors"]
    assert w.google.files[first["id"]]["props"] == {"rulz": "lora", "uid": sha(LORA)[:16]}
    with w.drive.lend(first) as address:
        address()
        w.m.put("job1/a.safetensors", LORA * 2, tf.OLD + 5)
        w.look(400)
        assert first["id"] in w.google.files and [o["id"] for o in w.rec(key)["drive_old"]] == [first["id"]]
        w.google.fault("GET", "/drive/v3/files", 1, 500, "backendError")
    w.m.put("job1/b.safetensors", LORA * 3, tf.OLD + 9)
    w.look(400)
    w.finish()
    assert first["id"] not in w.google.files and "drive_old" not in w.rec(key)
