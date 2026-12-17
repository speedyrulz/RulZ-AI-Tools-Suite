"""Publish to Hugging Face: what is staged, the model card, the refusals, and the upload calls (a fake HfApi; no
network)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import conftest  # noqa: F401
from rulzmusic import publish


def make_run(tmp_path: Path, family: str = "acestep15", rights: str = "own", samples: bool = True,
             runs: Path | None = None) -> Path:
    run = (runs or tmp_path / "runs") / "my-style"
    run.mkdir(parents=True)
    dataset = tmp_path / "secret-music-folder"
    dataset.mkdir()
    (dataset / "a.wav").write_bytes(b"x")
    (dataset / "a.json").write_text(json.dumps({"caption": "dream pop", "custom_tag": "rulzpop"}), encoding="utf-8")
    (dataset / "a.lyrics.txt").write_text("[Verse]\nsecret lyric line", encoding="utf-8")
    model = {"variant": "base", "adapter": "lora", "rank": 8, "alpha": 16.0, "max_seconds": 30.0}
    if family == "stableaudio3":
        model = {"variant": "small-music-base", "adapter": "lora", "rank": 16, "alpha": 16.0}
    cfg = {"family": family, "name": "my-style", "dataset": str(dataset), "output_dir": str(run),
           "model": model, "train": {"steps": 300, "lr": 1e-4, "grad_accum": 4, "ema_decay": 0.999}}
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    meta = {"trainer": "RulZ Music Trainer", "steps": "300", "rights_source": rights, "rights_note": "bought stems"}
    save_file({"w": torch.zeros(2)}, str(run / "my-style.safetensors"), metadata=meta)
    save_file({"w": torch.zeros(2)}, str(run / "my-style-chosen.safetensors"), metadata={**meta, "steps": "150"})
    (run / "my-style.workflow.json").write_text("{}", encoding="utf-8")
    if family == "stableaudio3":
        save_file({"w": torch.zeros(2)}, str(run / "my-style_sa3.safetensors"))
        (run / "my-style.NOTICE.txt").write_text("Powered by Stability AI", encoding="utf-8")
        (run / "my-style.LICENSE.md").write_text("licence", encoding="utf-8")
    if samples:
        (run / "samples" / "step-000300").mkdir(parents=True)
        (run / "samples" / "step-000150").mkdir(parents=True)
        rows = []
        for step in (150, 300):
            for name in ("in_style", "instrumental"):
                path = run / "samples" / f"step-{step:06d}" / f"{name}.wav"
                path.write_bytes(b"RIFF")
                rows.append({"step": step, "name": name, "path": path.relative_to(run).as_posix()})
        (run / "status.json").write_text(json.dumps({"samples": rows}), encoding="utf-8")
    return run


def test_lora_files_leave_out_the_sa3_copy(tmp_path):
    run = make_run(tmp_path, "stableaudio3")
    assert set(publish.lora_files(run)) == {"my-style.safetensors", "my-style-chosen.safetensors"}


def test_stage_and_card_for_acestep(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "out"
    files = publish.stage(run, "my-style.safetensors", "someone/my-style", out)
    assert files == ["README.md", "my-style.safetensors", "my-style.workflow.json"]
    card = (out / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nbase_model: ACE-Step/acestep-v15-base\n")
    assert "rulzpop" in card and "| Steps | 300 |" in card and "| Weight average (EMA decay) | 0.999 |" in card
    assert "**own**" in card and "bought stems" not in card  # the rights note only when asked
    for private in ("secret-music-folder", str(tmp_path), "secret lyric line", "dream pop"):
        assert private not in card  # no local paths, no lyrics, no captions
    assert not (out / "samples").exists()


def test_samples_of_the_loras_step_and_the_rights_note_when_asked(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "out"
    files = publish.stage(run, "my-style-chosen.safetensors", "someone/x", out, include_samples=True, rights_note=True)
    assert "samples/in_style.wav" in files and (out / "samples" / "instrumental.wav").is_file()
    assert publish.sample_files(run, 150)[0].parent.name == "step-000150"
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "| Steps | 150 |" in card and "(samples/in_style.wav)" in card and "> bought stems" in card


def test_stable_audio_3_goes_with_its_licence_and_notice(tmp_path):
    run = make_run(tmp_path, "stableaudio3", samples=False)
    out = tmp_path / "out"
    files = publish.stage(run, "my-style.safetensors", "someone/sa3", out)
    assert {"my-style.NOTICE.txt", "my-style.LICENSE.md", "my-style_sa3.safetensors", "LICENSE.md"} <= set(files)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "license: other\nlicense_name: stability-ai-community\nlicense_link: LICENSE.md\n" in card
    assert "base_model: stabilityai/stable-audio-3-small-music-base" in card and "Powered by Stability AI" in card


@pytest.mark.parametrize("repo", ["", "noslash", "a/b/c", "user/ bad", "../x"])
def test_bad_repository_names_are_refused(tmp_path, repo):
    run = make_run(tmp_path)
    with pytest.raises(publish.PublishError, match="user/name"):
        publish.stage(run, "my-style.safetensors", repo, tmp_path / "out")


def test_unknown_rights_and_foreign_files_are_refused(tmp_path):
    run = make_run(tmp_path, rights="unknown")
    with pytest.raises(publish.PublishError, match="Rights"):
        publish.stage(run, "my-style.safetensors", "someone/x", tmp_path / "out")
    with pytest.raises(publish.PublishError, match="not a LoRA of this run"):
        publish.stage(run, "../other.safetensors", "someone/x", tmp_path / "out")


def test_publish_creates_a_private_repo_and_uploads_the_staged_folder(tmp_path):
    run = make_run(tmp_path)

    class Api:
        calls = []

        def create_repo(self, repo_id, **kw):
            self.calls.append(("create", repo_id, kw))
            return f"https://huggingface.co/{repo_id}"

        def upload_folder(self, **kw):
            self.calls.append(("upload", sorted(p.name for p in Path(kw["folder_path"]).iterdir()), kw["repo_id"]))

    api = Api()
    result = publish.publish(run, "my-style.safetensors", "someone/my-style", api=api)
    assert result["url"] == "https://huggingface.co/someone/my-style"
    assert api.calls[0] == ("create", "someone/my-style", {"private": True, "exist_ok": True, "repo_type": "model"})
    assert api.calls[1] == ("upload", ["README.md", "my-style.safetensors", "my-style.workflow.json"],
                            "someone/my-style")


def test_cli_dry_run(tmp_path, capsys):
    run = make_run(tmp_path)
    assert publish.main([str(run), "my-style.safetensors", "someone/x", "--dry-run", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "README.md").is_file()
    assert publish.main([str(run), "nope.safetensors", "someone/x", "--dry-run", str(tmp_path / "e")]) == 1


# ---- the card on the Try it page
pytest.importorskip("nicegui.testing.user_simulation")
from test_audit_webui import anyio_backend, env, simulate  # noqa: E402,F401


@pytest.mark.anyio
async def test_the_publish_card_previews_and_publishes_after_a_confirmation(env, monkeypatch):
    out = env["state"].output_root()
    run = make_run(Path(env["tmp"]), runs=out)
    calls = []

    def fake_publish(run_dir, lora, repo, private, samples, note):
        calls.append((Path(run_dir).name, lora, repo, private, samples, note))
        return {"url": f"https://huggingface.co/{repo}", "files": ["README.md", lora]}

    monkeypatch.setattr(publish, "publish", fake_publish)
    async with simulate() as user:
        await user.open("/tryit")
        await user.should_see("Publish to Hugging Face")
        await user.should_see(marker="publish-run", retries=50)
        for _ in range(100):
            sel = next(iter(user.find(marker="publish-lora").elements))
            if sel.value:
                break
            await __import__("asyncio").sleep(0.05)
        assert sel.value == "my-style-chosen.safetensors" or sel.value == "my-style.safetensors"
        sel.set_value("my-style.safetensors")
        next(iter(user.find(marker="publish-repo").elements)).set_value("someone/my-style")
        user.find(marker="publish-preview").click()
        await user.should_see("Uploads: README.md, my-style.safetensors, my-style.workflow.json", retries=100)
        user.find(marker="publish-go").click()
        await user.should_see(marker="publish-confirm", retries=100)
        assert calls == []  # nothing goes up before the confirmation
        user.find(marker="publish-confirm").click()
        await user.should_see("Published to https://huggingface.co/someone/my-style", retries=100)
    assert calls == [("my-style", "my-style.safetensors", "someone/my-style", True, False, False)]
    assert run.is_dir()
