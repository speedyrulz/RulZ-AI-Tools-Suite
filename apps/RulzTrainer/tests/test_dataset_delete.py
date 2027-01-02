"""Delete dataset (Datasets tab): what may be deleted (dataset_delete_target), what blocks it right now
(dataset_delete_refusal), what the confirm dialog shows (dataset_delete_info), the delete itself (delete_dataset) and the
upload route that must never recreate a deleted dataset. Nothing here touches the real datasets folder or Recycle Bin."""
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

from fastapi.testclient import TestClient  # noqa: E402
from nicegui import app  # noqa: E402

import rulz_fleet  # noqa: E402
import webui  # noqa: E402
from rulztrainer import hfzip  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def _img(path: Path, caption: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), (200, 80, 40)).save(path)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return path


class FakeQueue:
    def __init__(self, waiting=(), error=None):
        self.waiting, self.error = list(waiting), error

    def snapshot(self, strict=False):
        if self.error:
            raise self.error
        return {"waiting": self.waiting, "paused": False, "recent": []}


def _entry(job, *paths, **cfg):
    config = TrainConfig(datasets=[{"path": str(p)} for p in paths], **cfg).to_dict()
    return {"id": job, "job": job, "config": config}


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "datasets"
    r.mkdir()
    monkeypatch.setattr(webui, "QUEUE", FakeQueue())
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: False)
    monkeypatch.setattr(webui, "hf_fetching", lambda root=None: set())
    monkeypatch.setattr(webui, "dataset_fleet_users", lambda path: [])  # never the real Fleet's state
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    monkeypatch.setattr(webui, "_upload_slots", {})
    monkeypatch.setattr(webui, "_running_run_paths", lambda: None)
    return r


@pytest.fixture
def bin_calls(monkeypatch):
    calls = []

    def fake_bin(path):
        calls.append(Path(path))
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", fake_bin)
    return calls


def _dataset(root: Path, name="anna") -> Path:
    ds = root / name
    _img(ds / "a.png", "first")
    _img(ds / "b.png")
    return ds


# ---------------------------------------------------------------- dataset_delete_target


def test_target_accepts_a_direct_child_and_returns_the_resolved_path(root, tmp_path):
    ds = _dataset(root)
    assert webui.dataset_delete_target(ds, root) == ds.resolve()
    assert webui.dataset_delete_target(str(ds) + os.sep, root) == ds.resolve()
    # a relative path is read from base (the WebUI folder)
    assert webui.dataset_delete_target("datasets/anna", root, tmp_path) == ds.resolve()


@pytest.mark.parametrize("make", ["outside", "root", "nested", "dot", "missing", "file", "parent"])
def test_target_refuses_what_is_not_a_direct_child(root, tmp_path, make):
    _dataset(root)
    (root / "anna" / "sub").mkdir()
    (root / ".hidden").mkdir()
    (root / "afile").write_text("x")
    (tmp_path / "elsewhere").mkdir()
    path = {"outside": tmp_path / "elsewhere", "root": root, "nested": root / "anna" / "sub", "dot": root / ".hidden",
            "missing": root / "nope", "file": root / "afile", "parent": tmp_path}[make]
    with pytest.raises(ValueError):
        webui.dataset_delete_target(path, root)
    assert path.exists() or make == "missing"


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_target_refuses_a_junction_and_leaves_the_other_folder(root):
    import _winapi

    b = _dataset(root, "b")
    link = root / "a"
    _winapi.CreateJunction(str(b), str(link))  # resolves to a direct child of the root, but not to root/a
    try:
        with pytest.raises(ValueError):
            webui.dataset_delete_target(link, root)
        assert b.is_dir() and (b / "a.png").is_file()
        assert webui.dataset_can_delete(link, root) is False
    finally:
        os.rmdir(link)  # removes the junction only


def test_target_refuses_a_symlink(root):
    b = _dataset(root, "b")
    link = root / "a"
    try:
        os.symlink(b, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks cannot be created here")
    with pytest.raises(ValueError):
        webui.dataset_delete_target(link, root)
    assert (b / "a.png").is_file()


# ---------------------------------------------------------------- dataset_delete_refusal


def test_no_refusal_for_an_idle_dataset(root):
    ds = _dataset(root)
    assert webui.dataset_delete_refusal(ds, root) is None
    assert webui.dataset_can_delete(ds, root) is True


def test_refusal_passes_on_the_targets_own_reason(root, tmp_path):
    assert "datasets folder itself" in webui.dataset_delete_refusal(root, root)
    assert webui.dataset_delete_refusal(root / "nope", root)


def test_refusal_for_the_running_run(root, monkeypatch):
    ds = _dataset(root)
    monkeypatch.setattr(webui, "_running_run_paths", lambda: [str(ds / "ref.png")])
    assert "run going on this PC" in webui.dataset_delete_refusal(ds, root)
    monkeypatch.setattr(webui, "_running_run_paths", lambda: [str(root / "other")])
    assert webui.dataset_delete_refusal(ds, root) is None

    def broken():
        raise ValueError("repeats")

    monkeypatch.setattr(webui, "_running_run_paths", broken)
    assert "cannot be read" in webui.dataset_delete_refusal(ds, root)


def test_refusal_for_a_queued_run(root, monkeypatch):
    ds, other = _dataset(root), _dataset(root, "other")
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("job_a", other), _entry("job_b", ds)]))
    why = webui.dataset_delete_refusal(ds, root)
    assert "job_b" in why and "job_a" not in why
    assert webui.dataset_delete_refusal(other, root) is not None


def test_refusal_for_a_queued_run_reading_inside_or_around_it(root, monkeypatch):
    ds = _dataset(root)
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("inside", ds / "sub")]))
    assert "inside" in webui.dataset_delete_refusal(ds, root)
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("around", root)]))
    assert "around" in webui.dataset_delete_refusal(ds, root)


def test_a_queued_run_on_another_dataset_is_no_refusal(root, monkeypatch, tmp_path):
    ds = _dataset(root)
    other = _dataset(tmp_path / "elsewhere", "anna2")
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("j", other), _entry("k", root / "anna_2")]))
    assert webui.dataset_delete_refusal(ds, root) is None


def test_an_unreadable_queue_refuses(root, monkeypatch):
    ds = _dataset(root)
    monkeypatch.setattr(webui, "QUEUE", FakeQueue(error=OSError("locked")))
    assert "queue cannot be read" in webui.dataset_delete_refusal(ds, root)


def test_a_queued_entry_with_a_broken_config_refuses_and_names_its_job(root, monkeypatch):
    ds = _dataset(root)
    broken = {"id": "x", "job": "broken_job", "config": {"no_such_setting": 1}}
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([broken]))
    why = webui.dataset_delete_refusal(ds, root)
    assert "broken_job" in why and "cannot be read" in why


def test_a_hugging_face_zip_dataset_refuses_and_gets_no_delete(root):
    ds = root / "anna"
    hfzip.add_source("https://huggingface.co/datasets/me/sets/resolve/main/anna.zip", "anna", "pw", root=root,
                     check=False)
    _dataset(root)  # the zip is unpacked
    assert "Forget" in webui.dataset_delete_refusal(ds, root)
    assert webui.dataset_can_delete(ds, root) is False
    assert webui.dataset_can_delete(_dataset(root, "plain"), root) is True


def test_a_download_of_the_same_name_refuses(root, monkeypatch):
    ds = _dataset(root, "Anna")
    monkeypatch.setattr(webui, "hf_fetching", lambda root=None: {"anna"})
    assert "being downloaded" in webui.dataset_delete_refusal(ds, root)


def test_a_fleet_run_still_sending_it_refuses(root, monkeypatch):
    ds = _dataset(root)
    monkeypatch.setattr(webui, "dataset_fleet_users", lambda path: ["fleet_job"])
    assert "fleet_job" in webui.dataset_delete_refusal(ds, root)


def test_fleet_users_read_the_fleets_queue_pushes(root, monkeypatch):
    ds, other = _dataset(root), _dataset(root, "other")
    state = {"queue": {"waiting": [{"job": "w", "push": [str(ds)]}, {"job": "n", "push": [str(other)]}],
                       "active": [{"job": "a", "push": [str(ds / "sub")]}]}}
    monkeypatch.undo()  # the fixture's stub for dataset_fleet_users is not wanted here
    monkeypatch.setattr(webui, "fleet", lambda: SimpleNamespace(check_state=lambda: None, read=lambda: state))
    monkeypatch.setattr(webui, "vastui", None)
    assert sorted(webui.dataset_fleet_users(ds)) == ["a", "w"]
    assert webui.dataset_fleet_users(root / "none") == []


# ---------------------------------------------------------------- dataset_delete_info


def test_info_counts_and_bytes(root):
    ds = root / "anna"
    _img(ds / "a.png", "caption a")
    _img(ds / "b.png")
    (ds / ".rulz_cache").mkdir()
    (ds / ".rulz_cache" / "check.json").write_text("{}" * 50)
    info = webui.dataset_delete_info(str(ds))
    want = sum(p.stat().st_size for p in ds.rglob("*") if p.is_file())
    assert (info["images"], info["captioned"], info["files"], info["bytes"]) == (2, 1, 4, want)
    assert info["recycle"] is (os.name == "nt")


# ---------------------------------------------------------------- delete_dataset


def test_delete_bins_the_resolved_folder_and_drops_its_upload_slots(root, bin_calls):
    ds, other = _dataset(root), _dataset(root, "other")
    mine = [webui.upload_slot(ds.resolve()), webui.upload_slot(str(ds))]
    kept = webui.upload_slot(other.resolve())
    assert webui.delete_dataset(ds, root) is True
    assert bin_calls == [ds.resolve()] and not ds.exists() and other.is_dir()
    assert not any(t in webui._upload_slots for t in mine) and kept in webui._upload_slots


def test_delete_returns_false_where_there_is_no_bin(root, monkeypatch):
    ds = _dataset(root)
    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", lambda p: shutil.rmtree(p) or False)
    assert webui.delete_dataset(ds, root) is False and not ds.exists()


def test_a_refusal_raises_and_deletes_nothing(root, bin_calls, monkeypatch):
    ds = _dataset(root)
    token = webui.upload_slot(ds.resolve())
    monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("queued", ds)]))
    with pytest.raises(ValueError, match="queued"):
        webui.delete_dataset(ds, root)
    with pytest.raises(ValueError):
        webui.delete_dataset(root, root)
    assert bin_calls == [] and (ds / "a.png").is_file() and token in webui._upload_slots


def test_a_failed_delete_raises_os_error_and_the_folder_stays(root, monkeypatch):
    ds = _dataset(root)

    def fail(path):
        raise OSError("in use")

    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", fail)
    with pytest.raises(OSError):
        webui.delete_dataset(ds, root)
    assert ds.is_dir()


# ---------------------------------------------------------------- an upload never recreates a deleted dataset


def _post(client, token, body=b"abc"):
    return client.post(f"/rz-upload/{token}", params={"name": "p.png", "offset": 0, "total": len(body),
                                                      "uid": "lzq81abc"}, content=body)


def test_a_piece_with_a_dropped_token_gets_404_and_no_folder(root, bin_calls):
    ds = _dataset(root)
    token = webui.upload_slot(ds.resolve())
    assert webui.delete_dataset(ds, root) is True
    r = _post(TestClient(app), token)
    assert r.status_code == 404 and "is gone" in r.json()["error"]
    assert not ds.exists()


def test_a_piece_in_flight_while_the_dataset_is_deleted_is_not_written(root, monkeypatch):
    ds = root / "late"
    folder = str(ds.resolve())

    class Flaky(dict):
        """The token is there when the request starts and gone once its body has been read."""

        def __init__(self):
            super().__init__({"tok": folder})
            self.reads = 0

        def get(self, key, default=None):
            self.reads += 1
            return folder if self.reads == 1 else None

    slots = Flaky()
    monkeypatch.setattr(webui, "_upload_slots", slots)
    written = []
    monkeypatch.setattr(webui, "write_upload_piece", lambda *a, **k: written.append(a))
    r = _post(TestClient(app), "tok")
    assert slots.reads == 2 and r.status_code == 404 and "is gone" in r.json()["error"]
    assert written == [] and not ds.exists()


def test_a_piece_with_a_live_token_is_still_written(root, monkeypatch):
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    ds = root / "live"
    ds.mkdir()
    token = webui.upload_slot(ds)
    r = _post(TestClient(app), token)
    assert r.status_code == 200 and r.json() == {"done": True, "have": 3}
    assert (ds / "p.png").read_bytes() == b"abc"


def test_write_slot_piece_with_a_dropped_token_raises_and_creates_no_folder(root, monkeypatch):
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    ds = root / "gone"
    ds.mkdir()
    token = webui.upload_slot(ds.resolve())
    webui._upload_slots.pop(token)
    with pytest.raises(webui.UploadSlotGone):
        webui.write_slot_piece(token, str(ds.resolve()), "p.png", 0, 3, b"abc", "lzq81abc")
    assert not (ds / "p.png").exists()
    live = webui.upload_slot(ds.resolve())
    webui.write_slot_piece(live, str(ds.resolve()), "p.png", 0, 3, b"abc", "lzq81abc")
    assert (ds / "p.png").read_bytes() == b"abc"


def test_delete_waits_for_a_piece_being_written_then_drops_the_token(root, bin_calls):
    import threading

    ds = _dataset(root)
    token = webui.upload_slot(ds.resolve())
    started, finished = threading.Event(), threading.Event()

    def delete():
        started.set()
        webui.delete_dataset(ds, root)
        finished.set()

    with webui._upload_slots_lock:  # a piece being written
        t = threading.Thread(target=delete)
        t.start()
        assert started.wait(2)
        assert not finished.wait(0.2) and token in webui._upload_slots and ds.is_dir()
    t.join(5)
    assert finished.is_set() and token not in webui._upload_slots and not ds.exists()
    with pytest.raises(webui.UploadSlotGone):
        webui.write_slot_piece(token, str(ds.resolve()), "p.png", 0, 3, b"abc", "lzq81abc")
    assert not ds.exists()


def test_links_are_seen_through(root, tmp_path, monkeypatch):
    ds = _dataset(root)
    link = tmp_path / "alias"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(ds), str(link))
    else:
        os.symlink(ds, link, target_is_directory=True)
    try:
        assert webui._reads_folder(link, ds) and webui._reads_folder(link / "sub", ds) and webui._reads_folder(tmp_path, ds)
        assert not webui._reads_folder(root / "other", ds)
        monkeypatch.setattr(webui, "QUEUE", FakeQueue([_entry("via_link", link)]))
        assert "via_link" in webui.dataset_delete_refusal(ds, root)
        monkeypatch.setattr(webui, "_running_run_paths", lambda: [str(link)])
        monkeypatch.setattr(webui, "QUEUE", FakeQueue())
        assert "run going" in webui.dataset_delete_refusal(ds, root)
    finally:
        if os.name == "nt":
            os.rmdir(link)
        else:
            link.unlink()


def test_a_relative_path_is_read_from_base(root, tmp_path):
    ds = _dataset(root)
    assert webui._reads_folder("datasets/anna", ds, tmp_path)
    assert not webui._reads_folder("datasets/anna", ds, tmp_path / "elsewhere")


def test_fleet_users_sends_use_their_own_root_and_bad_ones_are_named(root, monkeypatch):
    ds = _dataset(root)
    other_root = root.parent / "send_root"
    live = {"state": "going", "steps": {"datasets": {"state": "going"}}}
    sends = [
        {**live, "job": "bad", "config_in": {"no_such_setting": 1}, "root": str(other_root)},
        {**live, "job": "rel", "config_in": TrainConfig(datasets=[{"path": "datasets/anna"}]).to_dict(),
         "root": str(root.parent)},
        {**live, "job": "elsewhere", "config_in": TrainConfig(datasets=[{"path": "datasets/anna"}]).to_dict(),
         "root": str(other_root)},
        {"state": "done", "job": "old", "config_in": TrainConfig(datasets=[{"path": str(ds)}]).to_dict()},
        {**live, "steps": {"datasets": {"state": "done"}}, "job": "sent",
         "config_in": TrainConfig(datasets=[{"path": str(ds)}]).to_dict()},
    ]
    monkeypatch.undo()
    monkeypatch.setattr(webui, "fleet", lambda: (_ for _ in ()).throw(RuntimeError("no fleet")))
    monkeypatch.setattr(webui, "vastui", SimpleNamespace(SERVICES=SimpleNamespace(
        manager=SimpleNamespace(_all=lambda: sends))))
    users = webui.dataset_fleet_users(ds)
    assert "rel" in users and "elsewhere" not in users and "old" not in users and "sent" not in users
    assert any("cannot be read" in u and "bad" in u for u in users)


# ---------------------------------------------------------------- folders being deleted, copies from other pages


def test_a_token_issued_during_the_delete_is_refused(root, monkeypatch):
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    ds = _dataset(root)
    issued = []

    def fake_bin(path):  # another page opens the dataset while the move runs
        issued.append(webui.upload_slot(ds.resolve()))
        assert webui.write_slot_piece is not None
        with pytest.raises(webui.UploadSlotGone):  # refused at once: the folder is marked as being deleted
            webui.write_slot_piece(issued[0], str(ds.resolve()), "p.png", 0, 3, b"abc", "lzq81abc")
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", fake_bin)
    webui.delete_dataset(ds, root)
    assert not webui._deleting_folders and not ds.exists() and issued[0] in webui._upload_slots
    with pytest.raises(webui.UploadSlotGone):  # and after it: the folder is gone, an upload never recreates it
        webui.write_slot_piece(issued[0], str(ds.resolve()), "p.png", 0, 3, b"abc", "lzq81abc")
    assert not ds.exists()


def test_a_copy_into_a_deleted_dataset_is_refused_and_creates_nothing(root, bin_calls, tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    ds = _dataset(root)
    src = tmp_path / "src"
    _img(src / "n.png")
    webui.delete_dataset(ds, root)
    with pytest.raises(ValueError, match="no longer there"):
        webui.copy_into_dataset(src, ds)
    assert not ds.exists() and not webui._copies


def test_a_send_with_unreadable_steps_still_gets_its_config_checked(root, monkeypatch):
    ds = _dataset(root)
    cfg = TrainConfig(datasets=[{"path": str(ds)}]).to_dict()
    sends = [{"state": "going", "steps": ["not", "a", "dict"], "job": "odd", "config_in": cfg, "root": str(root.parent)},
             {"state": "done", "steps": [], "job": "ended", "config_in": cfg}]
    monkeypatch.setattr(webui, "fleet", lambda: (_ for _ in ()).throw(RuntimeError("no fleet")))
    monkeypatch.setattr(webui, "vastui", SimpleNamespace(SERVICES=SimpleNamespace(
        manager=SimpleNamespace(_all=lambda: sends))))
    monkeypatch.undo()
    monkeypatch.setattr(webui, "fleet", lambda: (_ for _ in ()).throw(RuntimeError("no fleet")))
    monkeypatch.setattr(webui, "vastui", SimpleNamespace(SERVICES=SimpleNamespace(
        manager=SimpleNamespace(_all=lambda: sends))))
    assert webui.dataset_fleet_users(ds) == ["odd"]


def test_a_token_for_a_dataset_folder_that_is_gone_is_refused_and_the_folder_not_created(root, monkeypatch):
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    ds = root / "vanished"
    token = webui.upload_slot(ds)
    with pytest.raises(webui.UploadSlotGone):
        webui.write_slot_piece(token, str(ds), "p.png", 0, 3, b"abc", "lzq81abc")
    assert not ds.exists()


def test_delete_marks_the_folder_while_it_is_being_moved_and_clears_it_after(root, monkeypatch):
    ds = _dataset(root)
    seen = []

    def fake_bin(path):
        seen.append(webui._real_key(ds) in webui._deleting_folders)
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", fake_bin)
    webui.delete_dataset(ds, root)
    assert seen == [True] and not webui._deleting_folders


def test_a_copy_under_way_refuses_the_delete_and_a_delete_refuses_a_copy(root, bin_calls, tmp_path):
    ds = _dataset(root)
    src = tmp_path / "src"
    _img(src / "n.png")
    with webui.copying_into(ds):
        assert "copy" in webui.dataset_delete_refusal(ds, root)
        with pytest.raises(ValueError, match="copy"):
            webui.delete_dataset(ds, root)
    assert ds.is_dir() and not webui._copies
    assert webui.copy_into_dataset(src, ds)["copied"] == 1 and not webui._copies
    webui._deleting_folders.add(webui._real_key(ds))
    try:
        with pytest.raises(ValueError, match="being deleted"):
            webui.copy_into_dataset(src, ds)
    finally:
        webui._deleting_folders.discard(webui._real_key(ds))
    assert not webui._copies
