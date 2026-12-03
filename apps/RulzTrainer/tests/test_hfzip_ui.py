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
    cards = {c["name"]: c for c in webui.dataset_cards(["datasets/gone", "datasets/here"])}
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
    webui.dataset_cards(["datasets/ok"])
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


def test_default_name_from_link(fake):
    assert webui.hf_default_name("https://huggingface.co/datasets/me/pics/resolve/main/Anna Set.zip?download=true") \
        == "Anna Set"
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


def _req(host, headers=()):
    return types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers=dict.fromkeys(headers, "x"))


def test_hf_page_is_remote_follows_the_local_viewer_check():
    assert webui.hf_page_is_remote(_req("127.0.0.1")) is False
    assert webui.hf_page_is_remote(_req("::1")) is False
    assert webui.hf_page_is_remote(_req("127.0.0.1", ["x-forwarded-for"])) is True  # a portal or tunnel
    assert webui.hf_page_is_remote(_req("192.168.1.5")) is True
    assert webui.hf_page_is_remote(None) is False
    assert "another machine" in webui.HF_REMOTE_PAGE_NOTE and "on its disk" in webui.HF_REMOTE_PAGE_NOTE
