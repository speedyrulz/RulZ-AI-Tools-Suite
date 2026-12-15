"""rulztrainer.modelstore: listing downloaded models on a rental, what a run needs, busy rules, deleting, the lock and
the setting. Everything runs in tmp_path (an explicit Hugging Face cache too: the default one is a real folder)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import modelstore as ms  # noqa: E402
from rulztrainer.train_queue import StartDeferred, TrainQueue  # noqa: E402

RENTAL = lambda: {"id": 1, "label": "C.1"}  # noqa: E731
HOME = lambda: None  # noqa: E731
BIG = 2000  # bytes; MIN_BYTES is set to 1000 for these tests
HF_REPO = 2 * BIG + 40  # _hf_repo: a blob, a real-file snapshot and refs/main (a 40-character commit)


needs_symlinks = pytest.mark.skipif(sys.platform == "win32", reason="symlinks: Linux CI (trainer-linux.yml)")


def _file(path: Path, size: int = BIG, age: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    if age is not None:
        t = time.time() - age
        os.utime(path, (t, t))
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "install"
    models = root / "models"
    cache = tmp_path / "hfcache"
    models.mkdir(parents=True)
    cache.mkdir()
    monkeypatch.setattr(ms, "MIN_BYTES", 1000)
    monkeypatch.setattr(ms, "_cmdlines", lambda: [])  # no other process on this "machine"
    monkeypatch.setitem(ms._RENTAL, "value", True)  # a rental: starts hold the lock
    ms._size_cache.clear()
    return {"root": root, "models": models, "cache": cache, "lock": tmp_path / "cleanup.lock"}


def _hf_repo(cache: Path, repo: str, size: int = BIG) -> Path:
    """A hub cache repo scan_cache_dir accepts: refs/main, a snapshot with a real file (no symlink), a blob."""
    d = cache / ("models--" + repo.replace("/", "--"))
    commit = "a" * 40
    (d / "refs").mkdir(parents=True)
    (d / "refs" / "main").write_text(commit)
    _file(d / "blobs" / ("b" * 40), size)
    _file(d / "snapshots" / commit / "model.safetensors", size)
    return d


def _list(s, **kw):
    return ms.list_entries(s["models"], s["cache"], root=s["root"], fresh=True, **kw)


def _ids(entries):
    return {e.id for e in entries}


def _delete(s, ids, configs=(), vast=RENTAL, **kw):
    return ms.delete(ids, s["models"], s["cache"], configs, root=s["root"], vast=vast, lock_file=s["lock"], wait=1.0,
                     **kw)


# ---------------------------------------------------------------- listing

def test_lists_each_kind_and_leaves_out_helpers_small_and_loose_things(store):
    m, c = store["models"], store["cache"]
    _file(m / "OpenMOSS-Team__MOSS-Image-Base" / "transformer" / "d.safetensors")
    _file(m / "someone__custom" / "model.gguf")
    _file(m / "tokenizer__MOSS-Image" / "big.safetensors")  # tokenizer helper
    _file(m / "strangers__fizgig" / "big.safetensors")
    for helper in ("adaface", "facenet", "sscd", ".rulz_compile"):
        _file(m / helper / "w.safetensors")
    _file(m / "facebook__sam3" / "model.safetensors")  # a helper repo by name
    _file(m / "org__small" / "tiny.safetensors", 100)  # under MIN_BYTES
    _file(m / "org__noweights" / "data.txt")  # no weight file
    _file(m / "loose.safetensors")  # loose file
    _hf_repo(c, "Comfy-Org/Krea-2")
    _hf_repo(c, "google/siglip2-base-patch16-384")  # helper
    _file(c / "datasets--x--y" / "blobs" / "z")  # not a model repo
    _file(m / "linked" / "abcdef123456" / "link.safetensors")
    _file(m / "linked" / "abcdef123456" / "link.safetensors.ok", 10)
    _file(m / "sent" / "0123456789ab" / "mine.safetensors")
    _file(m / "bucket" / "diffusion_models" / "big.safetensors")
    _file(m / "bucket" / "small.safetensors", 100)
    _file(m / "bucket" / ".rulz_compile" / "cache.bin")
    entries = _list(store)
    assert _ids(entries) == {"models:OpenMOSS-Team__MOSS-Image-Base", "models:someone__custom", "hf:Comfy-Org/Krea-2",
                             "linked:abcdef123456/link.safetensors", "sent:0123456789ab/mine.safetensors",
                             "bucket:diffusion_models/big.safetensors"}
    by = {e.id: e for e in entries}
    assert by["sent:0123456789ab/mine.safetensors"].redownloadable is False
    assert "cannot be downloaded again" in by["sent:0123456789ab/mine.safetensors"].note
    assert by["linked:abcdef123456/link.safetensors"].note == "from a link"
    assert by["linked:abcdef123456/link.safetensors"].size_bytes == BIG + 10  # its .ok record goes with it
    assert by["hf:Comfy-Org/Krea-2"].size_bytes == HF_REPO
    json.dumps([e.to_dict() for e in entries])  # the UI gets plain JSON


def test_known_is_an_allowlist_of_repo_ids_the_code_names(store):
    m, c = store["models"], store["cache"]
    _file(m / "OpenMOSS-Team__MOSS-Image-Base" / "t.safetensors")
    _file(m / "someone__custom" / "t.safetensors")
    _hf_repo(c, "krea/Krea-2-Turbo")
    known = {e.id: e.known for e in _list(store)}
    assert known == {"models:OpenMOSS-Team__MOSS-Image-Base": True, "models:someone__custom": False,
                     "hf:krea/Krea-2-Turbo": True}
    assert "minimaxai/minimax-h3" in ms.known_repo_ids()  # loader REPO constants read as text (# selector removed)


@needs_symlinks
def test_a_symlink_counts_zero_and_its_target_is_never_touched(store, tmp_path):
    outside = _file(tmp_path / "elsewhere" / "huge.safetensors", 5 * BIG)
    d = store["models"] / "someone__custom"
    _file(d / "real.safetensors")
    (d / "linked.safetensors").symlink_to(outside)
    (e,) = _list(store)
    assert e.size_bytes == BIG
    result = _delete(store, [e.id])
    assert result.deleted == [e.id] and result.freed_bytes == BIG
    assert outside.is_file() and outside.stat().st_size == 5 * BIG


# ---------------------------------------------------------------- what runs need

def _cfg(**kw):
    from rulztrainer.config import TrainConfig

    return TrainConfig(**kw)


def test_needed_by_the_new_pick_its_sampling_model_and_its_planned_files(store):
    m, c = store["models"], store["cache"]
    _file(m / "krea__Krea-2-Raw" / "t.safetensors")
    _file(m / "krea__Krea-2-Turbo" / "t.safetensors")
    _file(m / "Qwen__Qwen-Image-2.1" / "t.safetensors")
    _hf_repo(c, "Comfy-Org/MOSS-Image")
    _hf_repo(c, "Comfy-Org/Fibo-2.0")
    pick = _cfg(model_source="hf", model_path="krea/Krea-2-Raw", sample_model_path="krea/Krea-2-Turbo")
    needed, unresolved = ms.needed_reasons(pick, m, c, root=store["root"])
    assert not unresolved
    assert needed == {"models:krea__Krea-2-Raw": "the new model", "models:krea__Krea-2-Turbo": "the new model"}
    # single files: a MOSS-Image pick downloads Comfy-Org/MOSS-Image's files (comfy_files.planned_downloads)
    files_pick = _cfg(model_source="files", model_path="OpenMOSS-Team/MOSS-Image-Base")
    ids, unresolved = ms.needed_ids([files_pick], m, c, root=store["root"])
    assert "hf:Comfy-Org/MOSS-Image" in ids and "hf:Comfy-Org/Fibo-2.0" not in ids and not unresolved


def test_needed_by_a_path_inside_the_entry_but_not_by_the_models_folder_itself(store):
    m = store["models"]
    _file(m / "someone__custom" / "transformer" / "t.safetensors")
    _file(m / "other__model" / "t.safetensors")
    pick = _cfg(model_source="files", model_path="OpenMOSS-Team/MOSS-Image-Base",
                transformer_file="models/someone__custom/transformer/t.safetensors",
                text_encoder_file="x.safetensors", vae_file="y.safetensors")
    ids, _ = ms.needed_ids(pick, m, store["cache"], root=store["root"])
    assert "models:someone__custom" in ids and "models:other__model" not in ids  # models_dir "models" marks nothing


def test_queued_runs_are_needed_too_and_an_unreadable_queue_ticks_nothing(store):
    m, root = store["models"], store["root"]
    _file(m / "Qwen__Qwen-Image-2.1" / "t.safetensors")
    _file(m / "OpenMOSS-Team__MOSS-Image-SFT" / "t.safetensors")
    q = TrainQueue(root / "output" / "_queue.json")
    q.add(_cfg(job_name="later", model_source="hf", model_path="Qwen/Qwen-Image-2.1").to_dict())
    needed, unresolved = ms.needed_reasons([], m, store["cache"], root=root)
    assert needed == {"models:Qwen__Qwen-Image-2.1": "queued run later"} and not unresolved
    view = ms.checklist([], m, store["cache"], root=root, vast=RENTAL)
    rows = {r["id"]: r for r in view["entries"]}
    assert rows["models:Qwen__Qwen-Image-2.1"]["status"] == "needed by queued run later"
    assert rows["models:Qwen__Qwen-Image-2.1"]["selectable"] is False
    assert rows["models:OpenMOSS-Team__MOSS-Image-SFT"]["ticked"] is True  # known, not needed
    (root / "output" / "_queue.json").write_text("{broken", encoding="utf-8")
    view = ms.checklist([], m, store["cache"], root=root, vast=RENTAL)
    assert view["unresolved"] and not any(r["ticked"] or r["selectable"] for r in view["entries"])
    assert len(view["entries"]) == 2  # still listed, with why
    assert all(r["status"].startswith("cannot tell what the queued runs") for r in view["entries"])
    result = _delete(store, ["models:OpenMOSS-Team__MOSS-Image-SFT"])  # unresolved: nothing at all is deleted
    assert result.deleted == [] and result.error.startswith("Nothing was deleted: cannot tell what")
    assert (m / "OpenMOSS-Team__MOSS-Image-SFT").is_dir()


def test_a_config_that_does_not_load_is_unresolved(store, monkeypatch):
    _file(store["models"] / "OpenMOSS-Team__MOSS-Image-SFT" / "t.safetensors")

    def broken(cfg, models=None):
        raise ValueError("no plan")

    monkeypatch.setattr(ms, "_config_strings", broken)
    view = ms.checklist([{"job_name": "x"}], store["models"], store["cache"], root=store["root"], vast=RENTAL)
    assert view["unresolved"] == ["the new model (no plan)"]
    assert not any(r["ticked"] or r["selectable"] for r in view["entries"])


def test_default_ticks_only_known_model_and_hub_entries(store):
    m, c = store["models"], store["cache"]
    _file(m / "OpenMOSS-Team__MOSS-Image-SFT" / "t.safetensors")
    _file(m / "someone__custom" / "t.safetensors")
    _hf_repo(c, "Comfy-Org/Krea-2")
    _file(m / "linked" / "abcdef123456" / "l.safetensors")
    _file(m / "sent" / "0123456789ab" / "s.safetensors")
    _file(m / "bucket" / "b.safetensors")
    view = ms.checklist([], m, c, root=store["root"], vast=RENTAL)
    ticked = {r["id"] for r in view["entries"] if r["ticked"]}
    assert ticked == {"models:OpenMOSS-Team__MOSS-Image-SFT", "hf:Comfy-Org/Krea-2"}
    assert view["ticked_bytes"] == BIG + HF_REPO
    assert all(r["selectable"] for r in view["entries"])
    off = ms.checklist([], m, c, root=store["root"], vast=HOME)
    assert off["on_rental"] is False and not any(r["selectable"] or r["ticked"] for r in off["entries"])


def test_a_new_pick_with_an_empty_model_path_resolves_to_its_family(store):
    m = store["models"]
    _file(m / "krea__Krea-2-Raw" / "t.safetensors")
    _file(m / "Qwen__Qwen-Image-2.1" / "t.safetensors")
    for source in ("hf", "files"):  # (files: the planner refuses an empty pick; the family's repos are kept instead)
        needed, unresolved = ms.needed_reasons(_cfg(model_path="", model_arch="krea2", model_source=source), m,
                                               store["cache"], root=store["root"])
        assert unresolved == [] and set(needed) == {"models:krea__Krea-2-Raw"}, source


def _linked(models: Path, sha: str, name: str = "m.safetensors") -> Path:
    f = _file(models / "linked" / sha[:12] / name)
    (models / "linked" / sha[:12] / (name + ".ok")).write_text(json.dumps({"sha256": sha, "size": BIG}))
    return f


def test_a_link_needs_its_own_linked_file_and_an_unknown_link_keeps_them_all(store):
    m = store["models"]
    sha_a, sha_b = "a" * 64, "b" * 64
    _linked(m, sha_a)
    _linked(m, sha_b)
    link = "https://huggingface.co/org/repo/blob/" + "c" * 40 + "/m.safetensors"
    key = "https://huggingface.co/org/repo/resolve/" + "c" * 40 + "/m.safetensors"
    (m / "linked" / "links.json").write_text(json.dumps({"version": 1, "links": {
        key: {"sha256": sha_a, "size": BIG, "name": "m.safetensors", "link": key}}}), encoding="utf-8")
    pick = _cfg(model_source="files", model_path="OpenMOSS-Team/MOSS-Image-Base", transformer_link=link)
    needed, unresolved = ms.needed_reasons(pick, m, store["cache"], root=store["root"])
    assert set(needed) == {"linked:aaaaaaaaaaaa/m.safetensors"} and unresolved == []
    unpinned = _cfg(model_source="files", model_path="OpenMOSS-Team/MOSS-Image-Base",
                    transformer_link="https://huggingface.co/org/repo/blob/main/m.safetensors")
    needed, _ = ms.needed_reasons(unpinned, m, store["cache"], root=store["root"])
    assert set(needed) == {"linked:aaaaaaaaaaaa/m.safetensors", "linked:bbbbbbbbbbbb/m.safetensors"}
    # a model-link record (a dict with its sha256 and name) anywhere in a config means its file (here a race row's)
    record = {"job_name": "x", "model_source": "hf", "model_path": "OpenMOSS-Team/MOSS-Image-Base",
              "race_configs": [{"name": "r", "model_link": {"sha256": sha_b, "name": "m.safetensors", "size": BIG}}]}
    needed, _ = ms.needed_reasons(record, m, store["cache"], root=store["root"])
    assert set(needed) == {"linked:bbbbbbbbbbbb/m.safetensors"}


def test_a_bucket_file_a_config_names_is_needed(store):
    m = store["models"]
    _file(m / "bucket" / "diffusion_models" / "mine.safetensors")
    _file(m / "bucket" / "vae" / "other.safetensors")
    pick = _cfg(model_source="files", model_path="OpenMOSS-Team/MOSS-Image-Base",
                transformer_file=str(m / "bucket" / "diffusion_models" / "mine.safetensors"))
    needed, _ = ms.needed_reasons(pick, m, store["cache"], root=store["root"])
    assert set(needed) == {"bucket:diffusion_models/mine.safetensors"}


# ---------------------------------------------------------------- busy rules

def test_a_fresh_partial_is_downloading_and_a_stale_one_goes_with_the_entry(store):
    m = store["models"]
    _file(m / "linked" / "abcdef123456" / "a.safetensors.part", age=10)
    _file(m / "linked" / "bbbbbb123456" / "b.safetensors")
    _file(m / "linked" / "bbbbbb123456" / "b.safetensors.part", 500, age=3600)
    _file(m / "someone__custom" / "t.safetensors")
    _file(m / "someone__custom" / ".cache" / "huggingface" / "download" / "x.incomplete", 10, age=5)
    by = {e.id: e for e in _list(store)}
    assert by["linked:abcdef123456/a.safetensors"].busy == "downloading"
    assert by["models:someone__custom"].busy == "downloading"
    assert by["linked:bbbbbb123456/b.safetensors"].busy == ""
    result = _delete(store, ["linked:abcdef123456/a.safetensors", "linked:bbbbbb123456/b.safetensors",
                             "models:someone__custom"])
    assert result.deleted == ["linked:bbbbbb123456/b.safetensors"]
    assert result.freed_bytes == BIG + 500  # the stale part counted and removed
    assert dict(result.refused) == {"linked:abcdef123456/a.safetensors": "downloading",
                                    "models:someone__custom": "downloading"}
    assert not (m / "linked" / "bbbbbb123456").exists()
    assert (m / "linked" / "abcdef123456" / "a.safetensors.part").is_file()


def test_an_unfinished_upload_is_busy_for_a_day(store):
    m = store["models"]
    _file(m / "sent" / "0123456789ab" / "up.safetensors.part", age=5 * 3600)  # paused for hours: still going
    _file(m / "sent" / "fedcba987654" / "old.safetensors.part", age=30 * 3600)  # a day old: abandoned
    _file(m / "sent" / "aaaaaaaaaaaa" / "tree" / ".rulz_incoming" / "x.safetensors", age=3600)  # a folder's stage
    by = {e.id: e.busy for e in _list(store)}
    assert by == {"sent:0123456789ab/up.safetensors": "uploading from your PC (unfinished)",
                  "sent:fedcba987654/old.safetensors": "",
                  "sent:aaaaaaaaaaaa/tree": "uploading from your PC (unfinished)"}


def test_a_live_file_fetch_keeps_its_sent_file(store):
    m, root = store["models"], store["root"]
    _file(m / "sent" / "0123456789ab" / "f.safetensors.fpart", age=3600)  # quiet, but its fetcher still runs
    state = root / "output" / "_fetch" / "k.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"dest": "models/sent/0123456789ab/f.safetensors", "state": "running",
                                 "pid": os.getpid()}), encoding="utf-8")
    (e,) = _list(store)
    assert e.busy == "downloading"


def test_a_sent_zip_being_unpacked_is_busy(store):
    m, root = store["models"], store["root"]
    _file(m / "sent" / "0123456789ab" / "data.zip", age=3600)
    sha = "d" * 64
    _file(m / "sent" / ".ok" / "rec.json", 0).write_text(json.dumps(
        {"path": "models/sent/0123456789ab/data.zip", "size": BIG, "sha256": sha}), encoding="utf-8")
    state = root / "output" / "_fetch" / "unzip-k.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"name": "ds", "state": "running", "pid": os.getpid(), "mark": "hfzip:" + sha}),
                     encoding="utf-8")
    (e,) = _list(store)
    assert e.busy == "downloading"
    state.write_text(json.dumps({"name": "ds", "state": "done", "mark": "hfzip:" + sha}), encoding="utf-8")
    (e,) = _list(store)
    assert e.busy == ""


def test_bucket_files_wait_for_the_sync_whatever_its_marker_says(store, monkeypatch):
    m = store["models"]
    _file(m / "bucket" / "diffusion_models" / "big.safetensors")
    (m / "bucket" / ".download_complete").write_text("done")
    monkeypatch.setattr(ms, "_cmdlines", lambda: [(4242, ["bash", "scripts/vast/download_models.sh"])])
    (e,) = _list(store)
    assert e.busy == "the model bucket is still downloading"
    result = _delete(store, [e.id])
    assert result.deleted == [] and result.refused == [(e.id, "the model bucket is still downloading")]
    monkeypatch.setattr(ms, "_cmdlines", lambda: [(4242, ["hf", "buckets", "sync", "hf://buckets/x", "/w"])])
    assert ms.bucket_sync_alive()
    monkeypatch.setattr(ms, "_cmdlines", lambda: [])
    assert _delete(store, [e.id]).deleted == [e.id]


def test_a_running_job_test_or_model_process_refuses_the_whole_action(store, monkeypatch):
    import psutil

    m, root = store["models"], store["root"]
    _file(m / "someone__custom" / "t.safetensors")
    me = psutil.Process()
    (root / ".webui_job.json").write_text(json.dumps({"pid": me.pid, "create_time": me.create_time(),
                                                      "job_dir": str(root / "output" / "run1")}), encoding="utf-8")
    result = _delete(store, ["models:someone__custom"])
    assert result.deleted == [] and "a training job is running (run1)" in result.error
    assert (m / "someone__custom").is_dir()
    (root / ".webui_job.json").unlink()
    test = root / "output" / "_tests" / "t1"
    test.mkdir(parents=True)
    (test / "status.json").write_text(json.dumps({"state": "queued", "pid": None}), encoding="utf-8")
    assert ms.global_busy(root) == ["LoRA test t1 is running"]  # queued, no pid yet: starting
    (test / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    monkeypatch.setattr(ms, "_cmdlines", lambda: [(777, ["python", "-m", "rulztrainer.probeworker", "1234"]),
                                                  (778, ["python", "-m", "rulztrainer.train_queue"])])
    assert ms.global_busy(root) == ["a probe renderer is running (pid 777)"]

    def unreadable():
        raise RuntimeError("no /proc")

    monkeypatch.setattr(ms, "_cmdlines", unreadable)
    assert ms.global_busy(root)  # cannot tell: busy
    monkeypatch.setattr(ms, "_cmdlines", lambda: [])
    assert _delete(store, ["models:someone__custom"]).deleted == ["models:someone__custom"]


# ---------------------------------------------------------------- deleting

def test_off_a_rental_nothing_is_deleted(store):
    _file(store["models"] / "someone__custom" / "t.safetensors")
    result = _delete(store, ["models:someone__custom"], vast=HOME)
    assert result.deleted == [] and "only deleted on a vast.ai rental" in result.error
    assert (store["models"] / "someone__custom").is_dir()


def test_ids_only_unknown_ids_and_paths_are_refused(store, tmp_path):
    victim = _file(tmp_path / "victim.safetensors")
    _file(store["models"] / "someone__custom" / "t.safetensors")
    result = _delete(store, [str(victim), "models:../../victim.safetensors", "sent:../x", "models:nope"])
    assert result.deleted == [] and len(result.refused) == 4
    assert all("not in the list" in why for _, why in result.refused)
    assert victim.is_file()
    json.dumps(result.to_dict())


def test_needed_entries_are_refused(store):
    _file(store["models"] / "krea__Krea-2-Raw" / "t.safetensors")
    result = _delete(store, ["models:krea__Krea-2-Raw"],
                     configs=[_cfg(model_source="hf", model_path="krea/Krea-2-Raw")])
    assert result.refused == [("models:krea__Krea-2-Raw", "needed by the new model")]


@needs_symlinks
def test_a_symlinked_root_is_refused(store, tmp_path):
    outside = tmp_path / "outside"
    _file(outside / "abcdef123456" / "l.safetensors")
    (store["models"] / "linked").symlink_to(outside, target_is_directory=True)
    (e,) = _list(store)
    result = _delete(store, [e.id])
    assert result.deleted == [] and "symbolic link" in dict(result.refused)[e.id]
    assert (outside / "abcdef123456" / "l.safetensors").is_file()


def test_a_hub_repo_is_deleted_alone_even_when_a_fork_shares_its_commit(store):
    c = store["cache"]
    chosen, fork = _hf_repo(c, "org/model"), _hf_repo(c, "fork/model")  # (both name commit aaaa...)
    result = _delete(store, ["hf:org/model"])
    assert result.deleted == ["hf:org/model"] and result.freed_bytes == HF_REPO
    assert not chosen.exists() and (fork / "snapshots" / ("a" * 40) / "model.safetensors").is_file()


def _shared_repo(cache: Path, repo: str, files: dict[str, int], kind: str = "models") -> Path:
    """A repo as huggingface_hub 2.x leaves it: each large file once in <cache>/blobs/<2 hex>/<64 hex> with a .refs
    list of its users, the repo's own blob a relative link to it, and the snapshot a link to that blob.
    files: {a hex digit naming the content: bytes}."""
    store = cache / "blobs"
    store.mkdir(parents=True, exist_ok=True)
    (store / ".huggingface-shared-blobs").write_text("1\n")
    d = cache / (f"{kind}--" + repo.replace("/", "--"))
    snap = d / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    (d / "blobs").mkdir()
    (d / "refs").mkdir()
    (d / "refs" / "main").write_text("a" * 40)
    for digit, size in files.items():
        name, etag = digit * 64, "e" + digit * 39
        payload = store / name[:2] / name
        if not payload.exists():
            _file(payload, size)
        with open(payload.with_name(name + ".refs"), "a", encoding="utf-8") as f:
            f.write(f"{d.name}/blobs/{etag}\n")
        (d / "blobs" / etag).symlink_to(os.path.join("..", "..", "blobs", name[:2], name))
        (snap / f"{digit}.safetensors").symlink_to(os.path.join("..", "..", "blobs", etag))
    return d


def _payload(cache: Path, digit: str) -> Path:
    return cache / "blobs" / (digit * 2) / (digit * 64)


def _fake_sweep(f, *, cache_dir):
    """sweep_shared_blob's rule, for a huggingface_hub without it: gone only when no listed link is left."""
    refs = f.with_name(f.name + ".refs")
    if any((Path(cache_dir) / line).is_symlink() for line in refs.read_text().splitlines()):
        return 0
    size = f.stat().st_size
    f.unlink()
    refs.unlink()
    return size


@pytest.fixture(params=["library", "fake"])
def sweeper(request, monkeypatch):
    """The shared store's removal: the installed library's own when it has one, and a stand-in with the same rule."""
    if request.param == "fake":
        monkeypatch.setattr(ms, "_shared_sweeper", lambda: _fake_sweep)
    elif ms._shared_sweeper() is None:
        pytest.skip("this huggingface_hub has no shared store")


@needs_symlinks
def test_a_repo_in_the_shared_store_is_listed_at_its_size_and_deleted_with_its_files(store, sweeper):
    c = store["cache"]
    d = _shared_repo(c, "Comfy-Org/Krea-2", {"1": BIG, "2": 3 * BIG})
    _shared_repo(c, "facebook/sam3", {"3": BIG})  # a helper: never listed, never touched
    (e,) = _list(store)
    assert e.id == "hf:Comfy-Org/Krea-2" and e.known
    assert 4 * BIG <= e.size_bytes < 4 * BIG + 100
    result = _delete(store, [e.id])
    assert result.deleted == [e.id] and not result.failed
    assert result.freed_bytes == e.size_bytes
    assert not d.exists() and not _payload(c, "1").exists() and not _payload(c, "2").exists()
    assert _payload(c, "3").exists()
    assert _list(store) == []


@needs_symlinks
@pytest.mark.parametrize("other", ["models", "datasets"])
def test_a_shared_file_stays_while_another_repo_links_to_it(store, sweeper, other):
    c = store["cache"]
    _shared_repo(c, "org/one", {"1": BIG, "2": 3 * BIG})
    two = _shared_repo(c, "org/two", {"2": 3 * BIG}, kind=other)
    by = {e.id: e for e in _list(store)}
    assert BIG <= by["hf:org/one"].size_bytes < BIG + 100 and "shared with other downloads" in by["hf:org/one"].note
    if other == "models":  # all of it is shared: listed all the same, though deleting it alone frees nearly nothing
        assert by["hf:org/two"].size_bytes < 100
    result = _delete(store, ["hf:org/one"])
    assert result.deleted == ["hf:org/one"] and result.freed_bytes == by["hf:org/one"].size_bytes
    assert not _payload(c, "1").exists()
    assert (two / "snapshots" / ("a" * 40) / "2.safetensors").stat().st_size == 3 * BIG
    if other == "models":
        result = _delete(store, ["hf:org/two"])
        assert result.deleted == ["hf:org/two"] and result.freed_bytes >= 3 * BIG
        assert not _payload(c, "2").exists()


@needs_symlinks
def test_shared_files_that_cannot_be_removed_are_said(store, monkeypatch):
    c = store["cache"]
    d = _shared_repo(c, "org/one", {"1": BIG})
    monkeypatch.setattr(ms, "_shared_sweeper", lambda: None)
    result = _delete(store, ["hf:org/one"])
    assert not result.deleted and "hf cache rm" in result.failed[0][1] and result.freed_bytes == 0
    assert d.exists() and _payload(c, "1").exists()  # refused before anything was removed
    monkeypatch.setattr(ms, "_shared_sweeper", lambda: lambda f, cache_dir: 0)  # it keeps the file (no .refs, say)
    result = _delete(store, ["hf:org/one"])
    assert not result.deleted and "shared store" in result.failed[0][1]
    assert _payload(c, "1").exists() and result.freed_bytes < 100


@needs_symlinks
def test_a_link_the_shared_stores_own_list_does_not_name_keeps_the_file(store, sweeper):
    c = store["cache"]
    _shared_repo(c, "org/one", {"2": 3 * BIG})
    two = _shared_repo(c, "org/two", {"2": 3 * BIG})
    refs = _payload(c, "2").with_name("2" * 64 + ".refs")
    refs.write_text(refs.read_text().splitlines()[0] + "\n")  # only org/one, as after a copy of the cache
    result = _delete(store, ["hf:org/one"])
    assert result.deleted == ["hf:org/one"] and result.freed_bytes < 100
    assert (two / "snapshots" / ("a" * 40) / "2.safetensors").stat().st_size == 3 * BIG


@needs_symlinks
@pytest.mark.parametrize("missing", [".huggingface-shared-blobs", "refs"])
def test_shared_files_the_library_would_keep_are_refused_before_anything_is_removed(store, sweeper, missing):
    c = store["cache"]
    d = _shared_repo(c, "org/one", {"1": BIG})
    (_payload(c, "1").with_name("1" * 64 + ".refs") if missing == "refs" else c / "blobs" / missing).unlink()
    result = _delete(store, ["hf:org/one"])
    assert not result.deleted and "nothing was deleted" in result.failed[0][1] and result.freed_bytes == 0
    assert (d / "snapshots" / ("a" * 40) / "1.safetensors").exists()


@needs_symlinks
def test_a_closed_folder_in_the_shared_store_does_not_break_the_list(store, monkeypatch):
    c = store["cache"]
    _shared_repo(c, "org/closed", {"1": BIG})
    _shared_repo(c, "org/open", {"2": BIG})
    real = os.lstat

    def lstat(path, *a, **kw):
        if str(path) == str(_payload(c, "1")):
            raise PermissionError(13, "closed", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(ms.os, "lstat", lstat)
    assert _ids(_list(store)) == {"hf:org/open"}


@needs_symlinks
def test_a_blob_linking_outside_the_shared_store_is_not_counted_or_touched(store, tmp_path):
    c = store["cache"]
    d = _hf_repo(c, "org/one")
    outside = _file(tmp_path / "elsewhere" / ("4" * 64), 5 * BIG)
    (d / "blobs" / "x").symlink_to(outside)
    (e,) = _list(store)
    assert e.size_bytes == HF_REPO
    assert _delete(store, [e.id]).deleted == [e.id]
    assert outside.exists()


def test_one_entry_that_breaks_does_not_lose_the_others(store, monkeypatch):
    m = store["models"]
    _file(m / "aaa__one" / "t.safetensors")
    _file(m / "bbb__two" / "t.safetensors")
    real = ms._remove

    def remove(path):
        if "aaa__one" in str(path):
            raise RuntimeError("odd failure")
        real(path)

    monkeypatch.setattr(ms, "_remove", remove)
    result = _delete(store, ["models:aaa__one", "models:bbb__two"])
    assert result.deleted == ["models:bbb__two"] and result.failed == [("models:aaa__one", "RuntimeError: odd failure")]
    assert result.freed_bytes == BIG
    _file(m / "ccc__three" / "t.safetensors")
    _file(m / "ddd__four" / "t.safetensors")
    real_place = ms._safe_place

    def place(e, where):  # a check before the deletion itself breaks
        if "ccc__three" in e.path:
            raise ValueError("odd path")
        return real_place(e, where)

    monkeypatch.setattr(ms, "_safe_place", place)
    result = _delete(store, ["models:ccc__three", "models:ddd__four"])
    assert result.deleted == ["models:ddd__four"] and result.failed == [("models:ccc__three", "ValueError: odd path")]


def test_deletes_a_hub_repo_a_models_folder_a_sent_file_with_its_record_and_a_bucket_file(store):
    m, c = store["models"], store["cache"]
    repo = _hf_repo(c, "Comfy-Org/Krea-2")
    _file(m / "someone__custom" / "t.safetensors")
    sent = _file(m / "sent" / "0123456789ab" / "mine.safetensors")
    import hashlib

    record = m / "sent" / ".ok" / (hashlib.sha1(b"models/sent/0123456789ab/mine.safetensors").hexdigest()[:24]
                                   + ".json")
    _file(record, 10)
    _file(m / "bucket" / "vae" / "v.safetensors")
    ids = ["hf:Comfy-Org/Krea-2", "models:someone__custom", "sent:0123456789ab/mine.safetensors",
           "bucket:vae/v.safetensors"]
    result = _delete(store, ids)
    assert sorted(result.deleted) == sorted(ids) and result.failed == [] and result.refused == []
    assert result.freed_bytes == HF_REPO + 3 * BIG
    assert not repo.exists() and not (m / "someone__custom").exists() and not sent.exists() and not record.exists()
    assert not (m / "bucket" / "vae" / "v.safetensors").exists() and (m / "bucket").is_dir()
    assert _list(store) == []


# ---------------------------------------------------------------- the lock

def test_a_start_waits_while_a_cleanup_holds_the_lock(store):
    lock = store["lock"]
    held, release = threading.Event(), threading.Event()

    def cleaner():
        with ms.cleanup_lock(store["models"], lock_file=lock):
            held.set()
            release.wait(5)

    t = threading.Thread(target=cleaner)
    t.start()
    assert held.wait(5)
    assert ms.cleanup_running(lock)
    with pytest.raises(ms.CleanupBusy):
        with ms.start_guard(wait=0.2, lock_file=lock):
            pass
    started = []

    def starter():
        with ms.start_guard(wait=5, lock_file=lock):
            started.append(time.monotonic())

    s = threading.Thread(target=starter)
    s.start()
    time.sleep(0.3)
    assert started == []  # still waiting
    freed = time.monotonic()
    release.set()
    t.join(5)
    s.join(5)
    assert started and started[0] >= freed
    assert not ms.cleanup_running(lock)


def test_the_lock_holds_across_processes(store):
    lock = store["lock"]
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); from rulztrainer import modelstore;"
                               "from pathlib import Path\n"
                               "with modelstore.cleanup_lock(lock_file=Path(sys.argv[2])):\n"
                               "    print('held', flush=True); time.sleep(30)", str(ROOT), str(lock)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        assert ms.cleanup_running(lock)
        with pytest.raises(ms.CleanupBusy):
            with ms.start_guard(wait=0.3, lock_file=lock):
                pass
    finally:
        child.kill()
        child.wait(10)
    with ms.start_guard(wait=5, lock_file=lock):  # a dead holder frees it
        pass


def test_a_deletion_waits_for_a_start_and_says_so_when_it_cannot(store):
    _file(store["models"] / "someone__custom" / "t.safetensors")
    held, release = threading.Event(), threading.Event()

    def starter():  # (another thread: in one thread the lock is re-entrant)
        with ms.start_guard(wait=0, lock_file=store["lock"]):
            held.set()
            release.wait(5)

    t = threading.Thread(target=starter)
    t.start()
    assert held.wait(5)
    result = ms.delete(["models:someone__custom"], store["models"], store["cache"], root=store["root"],
                       vast=RENTAL, lock_file=store["lock"], wait=0.2)
    release.set()
    t.join(5)
    assert result.deleted == [] and "try again" in result.error


def test_cleanup_running_reads_a_state_file_and_never_takes_the_lock(store):
    lock = store["lock"]
    assert not ms.cleanup_running(lock)
    with ms.start_guard(wait=0, lock_file=lock):  # a start holds the lock: no deletion runs
        assert not ms.cleanup_running(lock)
    held, release = threading.Event(), threading.Event()

    def cleaner():
        with ms.cleanup_lock(lock_file=lock):
            held.set()
            release.wait(5)

    t = threading.Thread(target=cleaner)
    t.start()
    assert held.wait(5) and ms.cleanup_running(lock)
    release.set()
    t.join(5)
    assert not ms.cleanup_running(lock) and not lock.with_suffix(".json").exists()
    # a state file left by a crashed cleaner (a dead pid) is not a deletion
    lock.with_suffix(".json").write_text(json.dumps({"pid": 2 ** 22 + 12345, "started": time.time()}))
    assert not ms.cleanup_running(lock)
    # and looking never disturbs a start's own try
    with ms.start_guard(wait=0, lock_file=lock):
        pass


def test_the_lock_is_re_entrant_in_one_thread(store):
    lock = store["lock"]
    with ms.start_guard(wait=0, lock_file=lock):
        with ms.start_guard(wait=0, lock_file=lock):  # (the queue's tick holds it; the start inside takes it again)
            pass
        result = []
        t = threading.Thread(target=lambda: result.append(ms.cleanup_running(lock) or _try(lock)))
        t.start()
        t.join(5)
        assert result == ["busy"]  # still held for other threads after the inner hold ended


def _try(lock):
    try:
        with ms._hold(lock, 0):  # (the bare lock: a start would wait for another start)
            return "free"
    except ms.CleanupBusy:
        return "busy"


def test_off_a_rental_starts_and_activities_hold_nothing(store, monkeypatch):
    monkeypatch.setitem(ms._RENTAL, "value", False)
    with ms.cleanup_lock(lock_file=store["lock"]):  # (cannot happen off a rental: proves nothing waits on it)
        t0 = time.monotonic()
        with ms.start_guard(wait=5, lock_file=store["lock"]):
            pass
        with ms.activity("x", wait=5, lock_file=store["lock"], root=store["root"]):
            assert not (store["root"] / ms.ACTIVITY_NAME).exists()
        assert time.monotonic() - t0 < 1


def test_a_start_waits_for_another_start_without_calling_it_a_deletion(store):
    lock = store["lock"]
    held, release = threading.Event(), threading.Event()

    def tick():  # the WebUI's queue tick holds the lock for its whole length
        with ms.start_guard(wait=0, lock_file=lock):
            held.set()
            release.wait(10)

    t = threading.Thread(target=tick)
    t.start()
    assert held.wait(5)
    threading.Timer(1.5, release.set).start()
    t0 = time.monotonic()
    with ms.start_guard(wait=0.3, lock_file=lock, patient=True):  # an automatic start: no deletion, so it waits on
        waited = time.monotonic() - t0
    t.join(5)
    assert waited >= 1.0


def test_an_interactive_start_waits_only_its_wait_and_says_why(store):
    lock = store["lock"]
    held, release = threading.Event(), threading.Event()

    def other_start():
        with ms.start_guard(wait=0, lock_file=lock):
            held.set()
            release.wait(10)

    t = threading.Thread(target=other_start)
    t.start()
    assert held.wait(5)
    t0 = time.monotonic()
    with pytest.raises(ms.CleanupBusy) as busy:
        with ms.start_guard(wait=0.3, lock_file=lock):
            pass
    assert time.monotonic() - t0 < 2
    assert str(busy.value) == ms.START_BUSY_MESSAGE  # no deletion runs: never "being deleted"
    with pytest.raises(ms.CleanupBusy) as busy:
        with ms.activity("x", wait=0.3, lock_file=lock, root=store["root"]):
            pass
    assert str(busy.value) == ms.START_BUSY_MESSAGE
    release.set()
    t.join(5)
    with ms.cleanup_lock(lock_file=lock):  # a deletion: now the start says so
        done = []

        def try_start():
            try:
                with ms.start_guard(wait=0.2, lock_file=lock):
                    done.append("started")
            except ms.CleanupBusy as e:
                done.append(str(e))

        t = threading.Thread(target=try_start)
        t.start()
        t.join(5)
    assert done == [ms.BUSY_MESSAGE]


def test_an_activity_refuses_deletions_while_it_lasts_and_waits_for_one(store):
    _file(store["models"] / "someone__custom" / "t.safetensors")
    with ms.activity("a model download from the WebUI", lock_file=store["lock"], root=store["root"]):
        assert ms.global_busy(store["root"]) == ["a model download from the WebUI is running"]
        result = _delete(store, ["models:someone__custom"])
        assert result.deleted == [] and "a model download from the WebUI is running" in result.error
    assert ms.global_busy(store["root"]) == []
    with ms.cleanup_lock(lock_file=store["lock"]):
        t_result = []
        t = threading.Thread(target=lambda: t_result.append(_activity_try(store)))
        t.start()
        t.join(5)
    assert t_result == ["refused"]


def _activity_try(store):
    try:
        with ms.activity("x", wait=0.2, lock_file=store["lock"], root=store["root"]):
            return "ran"
    except ms.CleanupBusy:
        return "refused"


def test_the_queue_keeps_a_deferred_run_first_and_does_not_pause(tmp_path):
    q = TrainQueue(tmp_path / "q.json")
    q.add({"job_name": "a"})

    def busy(config):
        raise StartDeferred("models are being deleted")

    assert q.advance(False, busy) is None
    snap = q.snapshot()
    assert [e["job"] for e in snap["waiting"]] == ["a"] and snap["paused"] is False and snap["recent"] == []
    assert q.advance(False, lambda config: (True, "Started"))["job"] == "a"


# ---------------------------------------------------------------- settings, import

def test_settings_round_trip_and_keep_other_sections(tmp_path):
    path = tmp_path / ".rulz_settings.json"
    assert ms.load_settings(path) == {"ask_on_model_change": True}  # no file: ask
    path.write_text(json.dumps({"notify": {"x": 1}, "after_queue": {"do": "nothing"}}), encoding="utf-8")
    ms.save_settings({"ask_on_model_change": False}, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["notify"] == {"x": 1} and data["after_queue"] == {"do": "nothing"}
    assert ms.load_settings(path) == {"ask_on_model_change": False}
    ms.save_settings({"ask_on_model_change": True}, path)
    assert ms.load_settings(path) == {"ask_on_model_change": True}
    path.write_text(json.dumps({"model_cleanup": {"ask_on_model_change": "no"}}), encoding="utf-8")
    assert ms.load_settings(path) == {"ask_on_model_change": True}  # a broken value: ask


def test_importing_the_module_does_not_load_torch():
    code = "import sys; sys.path.insert(0, sys.argv[1]); import rulztrainer.modelstore; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stderr
