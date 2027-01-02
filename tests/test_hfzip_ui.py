"""The Hugging Face zip dataset side of the WebUI and the send dialog: the dataset listing with saved sources, the
refusal of a local run on a source that is not on this PC, and the send dialog's byte sums. rulztrainer.hfzip is
replaced by a stand-in, so these tests need neither the module nor a network."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import vastui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def source(name, here=False, changed=False):
    return {"name": name, "repo_type": "dataset", "repo_id": "me/pics", "path": f"{name}.zip", "revision": "main",
            "link": "", "size": 5_000_000_000, "sha256": "ab", "commit": "cd", "here": here, "changed_here": changed,
            "has_password": True}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    mod = types.SimpleNamespace(sources=[], calls=[])
    mod.digest_calls = []

    def list_sources(r=None, digests=True):
        mod.digest_calls.append(digests)
        return [dict(s) for s in mod.sources]

    mod.list_sources = list_sources
    mod.busy = set()
    mod.fetching = lambda r=None: set(mod.busy)

    def source_containing(path, r=None):  # the interface of hfzip.source_containing (a stand-in)
        p = Path(path).resolve()
        for s in mod.sources:
            folder = (root / s["name"]).resolve()
            if p == folder or folder in p.parents:
                return dict(s)
        return None

    mod.source_containing = source_containing
    mod.scrub = lambda text: str(text).replace("SECRET", "<token>")
    mod.parse_link = lambda link: {"path": link.rsplit("/", 1)[-1].split("?")[0]}
    monkeypatch.setattr(webui, "_hfzip", lambda: mod)
    monkeypatch.setattr(webui, "DATASETS_ROOT", root)
    monkeypatch.setattr(webui, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)  # relative dataset paths resolve against the WebUI folder
    return mod, root


def test_known_datasets_lists_sources_not_on_this_pc(fake):
    mod, root = fake
    (root / "plain").mkdir()
    mod.sources = [source("zipped"), source("plain")]  # a source whose folder exists is listed once
    listed = webui.known_datasets(root=root)
    assert listed == ["datasets/plain", "datasets/zipped"]
    assert not (root / "zipped").exists()


def test_known_datasets_without_the_module(monkeypatch, fake):
    mod, root = fake
    (root / "plain").mkdir()
    monkeypatch.setattr(webui, "_hfzip", lambda: (_ for _ in ()).throw(ImportError("no hfzip")))
    assert webui.known_datasets(root=root) == ["datasets/plain"]


def test_marks_and_cards(fake):
    mod, root = fake
    (root / "here").mkdir()
    mod.sources = [source("gone"), source("here", here=True, changed=True)]
    marks = webui.hf_source_marks()
    assert marks[webui.DatasetPicker.key("datasets/gone")] == "on Hugging Face, not on this PC"
    assert marks[webui.DatasetPicker.key("datasets/here")] == "changed here since it was unzipped"
    cards = {c["name"]: c for c in webui.dataset_cards_counts(["datasets/gone", "datasets/here"])[0]}
    assert cards["gone"]["source"]["repo_id"] == "me/pics" and cards["gone"]["here"] is False
    assert cards["here"]["source"]["changed_here"] is True and cards["here"]["here"] is True


def test_local_run_blocked_when_a_source_is_not_here(fake):
    mod, root = fake
    (root / "ok").mkdir()
    mod.sources = [source("gone"), source("ok", here=True)]
    cfg = TrainConfig(datasets=[{"path": "datasets/ok"}, {"path": "datasets/gone"}])
    msg = webui.hf_run_block(cfg)
    assert "gone" in msg and "ok," not in msg and "Download here" in msg and "vast.ai" in msg
    assert webui.start_training(cfg) == msg
    ok, queued = webui.queue_run(cfg)
    assert not ok and queued.startswith("Not queued") and "gone" in queued
    assert webui.hf_run_block(TrainConfig(datasets=[{"path": "datasets/ok"}])) is None


def summary(**counts):
    """A datasets_summary-shaped dict: counts per folder that exists, and no images for a zip not on this PC."""
    return {"folder": "|".join(counts), "images": sum(counts.values()), "counts": dict(counts), "captioned": 0,
            "median_mp": None, "sample": [], "missing": [], "outliers": 0, "scanned": False}


def test_review_blocks_local_but_not_remote(fake):
    mod, root = fake
    mod.sources = [source("gone")]
    cfg = TrainConfig(datasets=[{"path": "datasets/gone"}])
    data = webui.datasets_summary(["datasets/gone"])  # a real summary: no folder, so no images
    assert data is not None and data["images"] == 0 and data["missing"] == ["datasets/gone"]
    local = webui.review_issues(cfg, None, data, 1)
    assert any(kind == "error" and "gone" in text and "Hugging Face" in text for kind, text in local)
    remote = webui.review_issues(cfg, None, data, 1, remote=True)
    assert not any(kind == "error" and ("gone" in text or "no images" in text) for kind, text in remote)


def test_review_remote_counts_only_the_folders_here(fake):
    mod, root = fake
    (root / "here").mkdir()
    mod.sources = [source("gone")]
    cfg = TrainConfig(datasets=[{"path": "datasets/gone"}, {"path": "datasets/here"}])
    empty = webui.review_issues(cfg, None, summary(**{"datasets/here": 0}), 1, remote=True)
    assert any(kind == "error" and "no images" in text for kind, text in empty)  # the folder that is here is empty
    full = webui.review_issues(cfg, None, summary(**{"datasets/here": 4}), 1, remote=True)
    assert not any(kind == "error" and "no images" in text for kind, text in full)


def test_review_zip_regularisation_folder_is_not_missing_remote(fake):
    mod, root = fake
    (root / "here").mkdir()
    mod.sources = [source("regs")]
    cfg = TrainConfig(datasets=[{"path": "datasets/here"}], reg_dir="datasets/regs")
    data = summary(**{"datasets/here": 3})
    remote = webui.review_issues(cfg, None, data, 1, remote=True)
    assert not any(kind == "error" and ("regs" in text or "Regularisation" in text) for kind, text in remote)
    local = webui.review_issues(cfg, None, data, 1)
    assert any(kind == "error" and "regs" in text and "Hugging Face" in text for kind, text in local)
    assert not any("Regularisation folder not found" in text for kind, text in local)


def test_run_block_sees_reg_dir_and_race_overrides(fake):
    mod, root = fake
    (root / "ok").mkdir()
    mod.sources = [source("regs"), source("raced"), source("raced2"), source("ok", here=True)]
    base = {"datasets": [{"path": "datasets/ok"}]}
    assert webui.hf_run_block(TrainConfig(**base)) is None
    reg = webui.hf_run_block(TrainConfig(**base, reg_dir="datasets/regs"))
    assert "regs" in reg and "ok," not in reg
    race = TrainConfig(**base, race=True, race_configs=[
        {"name": "a", "seed": 1}, {"name": "b", "reg_dir": "datasets/raced"},
        {"name": "c", "datasets": [{"path": "datasets/raced2"}, "datasets/ok"]}])
    msg = webui.hf_run_block(race, "Not queued")
    assert msg.startswith("Not queued") and "raced" in msg and "raced2" in msg
    ok, queued = webui.queue_run(race)
    assert not ok and "raced" in queued


def test_quick_listing_does_not_walk_folders(fake):
    """The page's thread asks list_sources without digests; the full walk is only for the cards and the marks."""
    mod, root = fake
    (root / "ok").mkdir()
    mod.sources = [source("gone"), source("ok", here=True)]
    cfg = TrainConfig(datasets=[{"path": "datasets/ok"}, {"path": "datasets/gone"}], reg_dir="datasets/gone")
    webui.known_datasets(root=root)
    webui.hf_missing_sources(["datasets/gone"])
    webui.hf_run_block(cfg)
    webui.review_issues(cfg, None, None, 1)
    webui.review_issues(cfg, None, None, 1, remote=True)
    webui.dataset_name_error("fresh")
    assert mod.digest_calls and not any(mod.digest_calls)
    mod.digest_calls.clear()
    webui.hf_source_marks()
    webui.dataset_cards_counts(["datasets/ok"])
    assert mod.digest_calls == [True, True]


def test_dataset_name_error_refuses_a_saved_zip_name(fake):
    mod, root = fake
    mod.sources = [source("Anna")]
    assert "Hugging Face zip dataset called Anna" in webui.dataset_name_error("Anna", root)
    assert "Hugging Face zip dataset called anna" in webui.dataset_name_error("anna", root)  # same folder on Windows
    assert webui.dataset_name_error("fresh", root) is None
    with pytest.raises(ValueError):
        webui.create_dataset("Anna", root)
    assert not (root / "Anna").exists()


def test_set_counts_drops_what_is_no_longer_listed_or_a_folder(tmp_path):
    keep, gone, unlisted = tmp_path / "keep", tmp_path / "gone", tmp_path / "unlisted"
    keep.mkdir()
    unlisted.mkdir()
    old = {str(keep): (4, 2), str(gone): (9, 9), str(unlisted): (1, 1)}
    live = webui.DatasetPicker.live_counts(old, {str(keep): (5, 3)}, [str(keep), str(gone)])
    assert live == {str(keep): (5, 3)}  # gone is no folder now, unlisted left the list
    assert webui.DatasetPicker.live_counts({}, {}, [str(keep)]) == {}


def test_hf_save_password_is_scrubbed_and_empty_removes(fake):
    mod, _ = fake
    saved = []

    def set_password(name, text):
        if text == "bad":
            raise ValueError("refused for SECRET")
        if text == "boom":
            raise OSError("disk SECRET")
        saved.append((name, text))

    mod.set_password = set_password
    assert webui.hf_save_password("a", "good") == "" and webui.hf_save_password("a", "") == ""
    assert saved == [("a", "good"), ("a", "")]  # an empty password is passed on: it removes the stored one
    assert webui.hf_save_password("a", "bad") == "refused for <token>"
    assert "SECRET" not in webui.hf_save_password("a", "boom")


def test_hf_run_uses_the_running_jobs_datasets(fake, monkeypatch, tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    TrainConfig(datasets=[{"path": "datasets/busy"}]).save(job / "config.yaml")
    monkeypatch.setattr(webui, "reattach_job", lambda: True)
    monkeypatch.setattr(webui, "_running", lambda: True)
    monkeypatch.setattr(webui, "_job_dir", job)
    assert webui.hf_run_uses("datasets/busy") and not webui.hf_run_uses("datasets/other")
    monkeypatch.setattr(webui, "_running", lambda: False)
    assert not webui.hf_run_uses("datasets/busy")
    monkeypatch.setattr(webui, "_running", lambda: True)
    (job / "config.yaml").write_text(": not yaml [", encoding="utf-8")
    assert webui.hf_run_uses("datasets/anything")  # unreadable config: treated as in use


def test_run_block_sees_subfolders_and_reference_files(fake, monkeypatch):
    mod, root = fake
    mod.sources = [source("gone"), source("sub"), source("refs")]
    cfg = TrainConfig(datasets=[{"path": "datasets/sub/part1"}], face_refs=["datasets/refs/a/face.png"])
    paths = webui.hf_run_dataset_paths(cfg)
    assert "datasets/sub/part1" in paths and "datasets/refs/a/face.png" in paths
    msg = webui.hf_run_block(cfg)
    assert "sub" in msg and "refs" in msg and "gone" not in msg
    only_ref = TrainConfig(datasets=[], body_refs=["datasets/refs/b.png"], race=True,
                           race_configs=[{"name": "a", "face_refs": ["datasets/gone/x.png"]}])
    assert set(webui.hf_missing_sources(webui.hf_run_dataset_paths(only_ref)).values()) == {"refs", "gone"}
    # without hfzip.source_containing the same match runs over the listing
    monkeypatch.delattr(mod, "source_containing")
    assert webui.hf_missing_sources(["datasets/sub/part1/x.jpg"]) == {"datasets/sub/part1/x.jpg": "sub"}
    assert webui.hf_missing_sources(["datasets/subtle"]) == {}  # a folder next to it is not inside it


def test_run_uses_sees_subfolders_and_reference_files(fake, monkeypatch, tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    TrainConfig(datasets=[{"path": "datasets/busy/part"}], face_refs=["datasets/refd/f.png"]).save(job / "config.yaml")
    monkeypatch.setattr(webui, "reattach_job", lambda: True)
    monkeypatch.setattr(webui, "_running", lambda: True)
    monkeypatch.setattr(webui, "_job_dir", job)
    assert webui.hf_run_uses("datasets/busy") and webui.hf_run_uses("datasets/refd")
    assert not webui.hf_run_uses("datasets/other") and not webui.hf_run_uses("datasets/bus")


def test_path_keys_match_the_send_plan():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
    from rulz_plan import PATH_KEYS

    assert set(webui.HF_RUN_PATH_KEYS) == PATH_KEYS
    assert set(vastui._PATH_SETTINGS) == PATH_KEYS - {"output_dir", "models_dir", "cache_dir"}


def test_local_run_refused_while_its_source_is_downloading(fake):
    mod, root = fake
    (root / "dl").mkdir()
    mod.sources = [source("dl", here=True), source("other", here=True)]
    (root / "other").mkdir()
    cfg = TrainConfig(datasets=[{"path": "datasets/other"}], face_refs=["datasets/dl/f.png"])
    assert webui.hf_run_block(cfg) is None
    mod.busy = {"DL"}  # names compare without case
    msg = webui.hf_run_block(cfg)
    assert msg == "Not started: dl is being downloaded; wait for it to finish."
    assert webui.start_training(cfg) == msg
    ok, queued = webui.queue_run(cfg)
    assert not ok and queued == "Not queued: dl is being downloaded; wait for it to finish."
    review = webui.review_issues(cfg, None, summary(**{"datasets/other": 3}), 1)
    assert any(kind == "error" and "being downloaded" in text for kind, text in review)
    remote = webui.review_issues(cfg, None, summary(**{"datasets/other": 3}), 1, remote=True)
    assert not any("being downloaded" in text for kind, text in remote)
    assert webui.hf_run_block(TrainConfig(datasets=[{"path": "datasets/other"}])) is None  # not this run's source


def test_fetching_without_the_helper_is_nothing(fake):
    mod, _ = fake
    del mod.fetching
    assert webui.hf_fetching() == set()
    mod.fetching = lambda r=None: (_ for _ in ()).throw(RuntimeError("x"))
    assert webui.hf_fetching() == set()


def test_default_name_from_link(fake):
    assert webui.hf_default_name("https://huggingface.co/datasets/me/pics/resolve/main/Anna Set.zip?download=true") \
        == "Anna Set"
    assert webui.hf_default_name("https://huggingface.co/datasets/me/pics/resolve/main/b/Bea.7z") == "Bea"
    assert webui.hf_default_name("garbage") == "garbage"  # the stand-in parser takes any text; the real one raises
    mod, _ = fake
    mod.parse_link = lambda link: (_ for _ in ()).throw(ValueError("no"))
    assert webui.hf_default_name("garbage") == ""


def test_vastui_sums():
    folder = {"name": "a", "kind": "folder", "files": 3, "bytes": 1000}
    zipped = {"name": "b", "kind": "hf_zip", "files": 0, "bytes": 5000, "source": {"repo_id": "me/pics"}}
    assert vastui.dataset_upload_bytes([folder, zipped]) == 1000
    assert vastui.dataset_disk_bytes([folder, zipped]) == 1000 + 10000
    assert vastui.dataset_upload_bytes([]) == 0
    line = vastui.dataset_line(zipped)
    assert "from Hugging Face (me/pics)" in line and "the instance downloads it, nothing uploads from this PC" in line
    assert vastui.dataset_line(folder).startswith("a \u00b7 3 files")


def test_send_refreshes_zip_sources_and_warns(monkeypatch):
    refreshed = []

    def refresh_source(name):
        refreshed.append(name)
        if name == "stale":
            raise ValueError("HTTP 500 at https://x.example/signed?token=1")

    mod = types.SimpleNamespace(
        source_for_path=lambda p: {"name": Path(p).name} if p.startswith("datasets/") and Path(p).name != "plain"
        else None, refresh_source=refresh_source,
        scrub=lambda text: str(text).replace("https://x.example/signed?token=1", "<address>"))
    monkeypatch.setattr(vastui, "_hfzip", lambda: mod)
    config = {"datasets": [{"path": "datasets/fresh"}, {"path": "datasets/stale"}, "datasets/fresh",
                           {"path": "datasets/plain"}], "reg_dir": "datasets/reg"}
    notes = vastui.refresh_hf_zips(config)
    assert refreshed == ["fresh", "stale", "reg"]  # each source once, the plain folder skipped
    assert notes == ["could not check stale on Hugging Face: HTTP 500 at <address>; "
                     "the last checked version is sent"]
    assert vastui.hf_config_paths({"dataset_dir": "datasets/one"}) == ["datasets/one"]
    monkeypatch.setattr(vastui, "_hfzip", lambda: (_ for _ in ()).throw(ImportError("none")))
    assert vastui.refresh_hf_zips(config) == []


def test_send_refreshes_sources_used_by_subfolder_or_reference_file(monkeypatch):
    refreshed = []

    def containing(p):  # datasets/<name>[/anything] is that source's
        parts = p.split("/")
        return {"name": parts[1]} if parts[0] == "datasets" and len(parts) > 1 and parts[1] != "plain" else None

    mod = types.SimpleNamespace(source_containing=containing, refresh_source=refreshed.append,
                                source_for_path=lambda p: None, scrub=str)
    monkeypatch.setattr(vastui, "_hfzip", lambda: mod)
    config = {"datasets": [{"path": "datasets/a/part1"}, "datasets/a/part2"], "face_refs": ["datasets/b/f.png"],
              "body_refs": ["datasets/plain/x.png", "datasets/c/y.png"], "dataset_dir": "datasets/d/sub",
              "race_configs": [{"name": "r", "reg_dir": "datasets/e/regs"}]}
    assert vastui.refresh_hf_zips(config) == []
    assert sorted(refreshed) == ["a", "b", "c", "d", "e"]  # each source once, the plain folder skipped


def _req(host, headers=()):
    return types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers=dict.fromkeys(headers, "x"))


def test_hf_page_is_remote_follows_the_local_viewer_check():
    assert webui.hf_page_is_remote(_req("127.0.0.1")) is False
    assert webui.hf_page_is_remote(_req("::1")) is False
    assert webui.hf_page_is_remote(_req("127.0.0.1", ["x-forwarded-for"])) is True  # a portal or tunnel
    assert webui.hf_page_is_remote(_req("192.168.1.5")) is True
    assert webui.hf_page_is_remote(None) is False
    assert "another machine" in webui.HF_REMOTE_PAGE_NOTE and "on its disk" in webui.HF_REMOTE_PAGE_NOTE
