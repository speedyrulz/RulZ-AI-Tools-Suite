"""model.revision and hub repos in a run: the repo is resolved to a commit ONCE per run, resume or fit check, and the
tokenizer, the weights, the recorded base identity and the export all use that commit, even when the branch moves
during the run; a resume continues on exactly the commit the checkpoint recorded (refused for another repo, another
pinned commit, or that commit not available). snapshot_download is faked (no network)."""
from __future__ import annotations

import shutil

import pytest

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import train
from test_train_support import make_cfg, status, stop_at, trainer_state

A, B = "a" * 40, "b" * 40
REPO = "someone/tiny"


class FakeHub:
    """huggingface_hub.snapshot_download for one repo whose main branch points at `main`; `tags` name commits (a
    branch name works the same). `move_main_to`: main moves to that commit right after the next download call (a push
    landing during the run). `unavailable`: commits that are not on disk and cannot be fetched."""

    def __init__(self, root, model_dir):
        self.root, self.model_dir = root, model_dir
        self.main = A
        self.tags = {"v1": A, "dev": A}
        self.move_main_to: str | None = None
        self.unavailable: set[str] = set()
        self.calls: list[tuple[str, str | None, bool]] = []
        self.local_lookups: list[str | None] = []  # local_files_only calls (the export's base lookup)

    def __call__(self, repo_id, allow_patterns=None, revision=None, local_files_only=False, **kw):
        if local_files_only:
            self.local_lookups.append(revision)
        else:
            self.calls.append((repo_id, revision, any("safetensors" in p for p in (allow_patterns or ()))))
        if repo_id != REPO:
            raise FileNotFoundError(f"no repo {repo_id}")
        commit = self.tags.get(revision, revision) if revision else self.main
        if commit in self.unavailable:
            raise FileNotFoundError(f"commit {commit} is not in the cache and the hub is offline")
        snap = self.root / "snapshots" / commit
        if not snap.exists():
            shutil.copytree(self.model_dir, snap)
        if self.move_main_to and not local_files_only:
            self.main, self.move_main_to = self.move_main_to, None
            self.tags["dev"] = self.main
        return str(snap)


@pytest.fixture
def hub(tmp_path, tiny_model_dir, monkeypatch):
    import huggingface_hub

    fake = FakeHub(tmp_path / "hub" / "models--someone--tiny", tiny_model_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return fake


def _cfg(job, tiny_model_dir, re_jsonl, revision=None, path=REPO):
    return make_cfg(job, tiny_model_dir, re_jsonl, model={"path": path, "revision": revision},
                    train={"max_steps": 4, "eval_every": 0})


def _files(job):
    return {p.relative_to(job).as_posix(): p.read_bytes() for p in sorted(job.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("revision", [None, "dev"], ids=["main", "named-branch"])
def test_the_branch_moving_during_a_run_changes_nothing(tmp_path, tiny_model_dir, re_jsonl, hub, revision):
    """main (or a named branch) moves right after the run resolved it: the tokenizer, the weights, the recorded
    identity and the export all stay on the first commit."""
    job = tmp_path / "job"
    hub.move_main_to = B
    res = train.run(_cfg(job, tiny_model_dir, re_jsonl, revision=revision))
    assert res["state"] == "done" and hub.main == B
    first, rest = hub.calls[0], hub.calls[1:]
    assert first == (REPO, revision, False)  # the one lookup of the branch
    assert rest and all(rev == A for _, rev, _ in rest)  # everything after it by the commit
    assert any(weights for _, _, weights in rest)  # the weights were fetched, by commit A
    base = trainer_state(ckptio.step_dir(job, 4))["base"]
    assert (base["kind"], base["repo"], base["revision"], base["pinned"]) == ("hub", REPO, A, revision)
    assert status(job)["base"]["revision"] == A
    assert hub.local_lookups == [A]  # the export's base: the snapshot of commit A
    meta = (job / "export" / "peft" / "adapter_config.json").read_text(encoding="utf-8")
    assert "snapshots" in meta and A in meta and B not in meta  # PEFT's base_model_name_or_path


@pytest.mark.parametrize("revision", [None, "dev", "v1", A], ids=["main", "branch", "tag", "commit"])
def test_resume_after_the_branch_moved_loads_the_recorded_commit(tmp_path, tiny_model_dir, re_jsonl, hub, revision):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl, revision=revision)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    assert trainer_state(ckptio.step_dir(job, 2))["base"]["revision"] == A
    hub.main = hub.tags["dev"] = hub.tags["v1"] = B  # the repo moved on
    hub.calls.clear()
    hub.local_lookups.clear()
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["step"] == 4
    assert hub.calls and all(rev == A for _, rev, _ in hub.calls)  # the branch is not even looked up
    assert hub.local_lookups == [A]
    assert trainer_state(ckptio.step_dir(job, 4))["base"]["revision"] == A
    if revision != A:
        assert "Resuming on commit aaaaaaaaaaaa" in (job / "train.log").read_text(encoding="utf-8")


def test_pinning_the_recorded_commit_later_is_the_same_run(tmp_path, tiny_model_dir, re_jsonl, hub):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    pinned = _cfg(job, tiny_model_dir, re_jsonl, revision=A)
    assert rcfg.training_hash(pinned) == rcfg.training_hash(cfg)  # the pin is not a training setting
    hub.main = B
    assert train.run(pinned, resume=True)["state"] == "done"
    assert trainer_state(ckptio.step_dir(job, 4))["base"]["pinned"] == A


def test_resume_is_refused_for_another_commit_another_repo_or_a_commit_that_is_gone(tmp_path, tiny_model_dir,
                                                                                   re_jsonl, hub):
    job = tmp_path / "job"
    cfg = _cfg(job, tiny_model_dir, re_jsonl)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    before = _files(job)
    with pytest.raises(train.ResumeRefused, match=r"model.revision bbbb.* is another commit than the aaaaaaaaaaaa"):
        train.run(_cfg(job, tiny_model_dir, re_jsonl, revision=B), resume=True)
    with pytest.raises(train.ResumeRefused, match=r"model.revision bbbbbbb is another commit"):  # a short hash too
        train.run(_cfg(job, tiny_model_dir, re_jsonl, revision="bbbbbbb"), resume=True)
    with pytest.raises(train.ResumeRefused, match=r"it trained on someone/tiny, model.path is now other/tiny"):
        train.run(_cfg(job, tiny_model_dir, re_jsonl, path="other/tiny"), resume=True)
    hub.unavailable.add(A)
    with pytest.raises(train.ResumeRefused, match=r"commit a{40} of someone/tiny, the one this run trained on, is not "
                                                  r"on disk and cannot be fetched"):
        train.run(cfg, resume=True)
    assert _files(job) == before  # every refusal left the job dir as it was


def test_fit_check_resolves_once_and_uses_that_commit(tmp_path, tiny_model_dir, re_jsonl, hub):
    hub.move_main_to = B
    ans = train.fit_check(_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    assert ans["fits"] is True and ans["commit"] == A and ans["revision"] is None
    assert hub.calls[0] == (REPO, None, False) and all(rev == A for _, rev, _ in hub.calls[1:])


def test_check_and_fit_check_read_the_pinned_tokenizer(tmp_path, tiny_model_dir, re_jsonl, hub):
    cfg = _cfg(tmp_path / "job", tiny_model_dir, re_jsonl, revision=A)
    hub.main = B
    tok = train.load_tokenizer(cfg.model)
    assert tok.name_or_path.endswith(A) and hub.calls[-1][1] == A
    hub.calls.clear()
    assert train.fit_check(cfg)["fits"] is True
    assert hub.calls and all(rev == A for _, rev, _ in hub.calls)
