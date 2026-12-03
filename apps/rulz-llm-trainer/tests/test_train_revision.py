"""model.revision in a run: every hub download is of the pinned snapshot, the base identity records the commit it
resolved to, and a resume compares that commit, so pinning the commit an unpinned run used resumes it after the
repo moved on (the M1 carry-over), while another commit is refused. snapshot_download is faked (no network)."""
from __future__ import annotations

import shutil

import pytest

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import train
from test_train_support import make_cfg, stop_at, trainer_state

A, B = "a" * 40, "b" * 40


class FakeHub:
    """huggingface_hub.snapshot_download for one repo whose main branch points at `main`; `tags` name commits."""

    def __init__(self, root, model_dir):
        self.root, self.model_dir = root, model_dir
        self.main = A
        self.tags = {"v1": A}
        self.calls: list[tuple[str, str | None, bool]] = []
        self.local_lookups: list[str | None] = []  # local_files_only calls (the export's base lookup)

    def __call__(self, repo_id, allow_patterns=None, revision=None, local_files_only=False, **kw):
        if local_files_only:
            self.local_lookups.append(revision)
        else:
            self.calls.append((repo_id, revision, any("safetensors" in p for p in (allow_patterns or ()))))
        commit = self.tags.get(revision, revision) if revision else self.main
        snap = self.root / "snapshots" / commit
        if not snap.exists():
            shutil.copytree(self.model_dir, snap)
        return str(snap)


@pytest.fixture
def hub(tmp_path, tiny_model_dir, monkeypatch):
    import huggingface_hub

    fake = FakeHub(tmp_path / "hub" / "models--someone--tiny", tiny_model_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return fake


def _cfg(job, tiny_model_dir, re_jsonl, revision=None):
    return make_cfg(job, tiny_model_dir, re_jsonl, model={"path": "someone/tiny", "revision": revision},
                    train={"max_steps": 4, "eval_every": 0})


def test_pinned_commit_resumes_after_the_repo_moved_on(tmp_path, tiny_model_dir, re_jsonl, hub):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    base = trainer_state(ckptio.step_dir(job, 2))["base"]
    assert (base["kind"], base["repo"], base["revision"], base["pinned"]) == ("hub", "someone/tiny", A, None)
    hub.main = B  # a new commit on the repo's main branch
    with pytest.raises(train.ResumeRefused, match=r"revision aaaaaaaaaaaa -> bbbbbbbbbbbb"):
        train.run(cfg, resume=True)
    pinned = _cfg(job, tiny_model_dir, re_jsonl, revision=A)
    assert rcfg.training_hash(pinned) == rcfg.training_hash(cfg)  # the pin is not a training setting
    hub.calls.clear()
    res = train.run(pinned, resume=True)
    assert res["state"] == "done" and res["step"] == 4
    assert hub.calls and all(rev == A for _, rev, _ in hub.calls)  # every download of the pinned commit
    assert trainer_state(ckptio.step_dir(job, 4))["base"]["pinned"] == A
    # the run's export reads the local snapshot of the trained commit (not of main, which is now B)
    assert hub.local_lookups and all(rev == A for rev in hub.local_lookups)


def test_an_unpinned_runs_export_reads_the_commit_it_trained_on(tmp_path, tiny_model_dir, re_jsonl, hub):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl)
    assert train.run(cfg)["state"] == "done"
    assert hub.local_lookups == [A]
    meta = (job / "export" / "peft" / "adapter_config.json").read_text(encoding="utf-8")
    assert "snapshots" in meta and A in meta  # PEFT's base_model_name_or_path: the snapshot of commit A


def test_a_tag_resolves_to_its_commit_and_another_commit_is_refused(tmp_path, tiny_model_dir, re_jsonl, hub):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl, revision="v1")
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    assert trainer_state(ckptio.step_dir(job, 2))["base"]["revision"] == A
    # the weights were fetched by the commit the tag resolved to, not by the tag (it may move in between)
    assert any(weights and rev == A for _, rev, weights in hub.calls)
    hub.tags["v1"] = B  # the tag moved
    with pytest.raises(train.ResumeRefused, match="model weights changed"):
        train.run(cfg, resume=True)


def test_check_and_fit_check_read_the_pinned_tokenizer(tmp_path, tiny_model_dir, re_jsonl, hub):
    cfg = _cfg(tmp_path / "job", tiny_model_dir, re_jsonl, revision=A)
    hub.main = B
    tok = train.load_tokenizer(cfg.model)
    assert tok.name_or_path.endswith(A) and hub.calls[-1][1] == A
    hub.calls.clear()
    assert train.fit_check(cfg)["fits"] is True
    assert hub.calls and all(rev == A for _, rev, _ in hub.calls)
