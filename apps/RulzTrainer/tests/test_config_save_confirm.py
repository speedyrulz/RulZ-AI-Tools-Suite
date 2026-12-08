"""Save config asks before it writes over a config file that is already there: the wizard's Save config and the
Config file row's Save both go through webui.save_config_file, which writes a new file at once and replaces an
existing one only after a yes."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


class Asker:
    """Takes confirm_replace_config's place: answers each question with `answer` and keeps the paths asked about."""

    def __init__(self, answer: bool):
        self.answer = answer
        self.asked: list[str] = []

    async def __call__(self, path: str) -> bool:
        self.asked.append(path)
        return self.answer


def _save(cfg, path, asker) -> bool:
    return asyncio.run(webui.save_config_file(cfg, str(path), confirm=asker))


def test_a_new_file_is_written_without_asking(tmp_path):
    asker = Asker(False)
    target = tmp_path / "configs" / "jobA.yaml"
    assert _save(TrainConfig(job_name="jobA"), target, asker) is True
    assert asker.asked == []
    assert TrainConfig.load(str(target)).job_name == "jobA"


def test_an_existing_file_stays_as_it_was_after_a_no(tmp_path):
    target = tmp_path / "jobA.yaml"
    TrainConfig(job_name="jobA").save(target)
    before = target.read_bytes()
    asker = Asker(False)
    assert _save(TrainConfig(job_name="jobB"), target, asker) is False
    assert asker.asked == [str(target)]
    assert target.read_bytes() == before


def test_an_existing_file_is_replaced_after_a_yes(tmp_path):
    target = tmp_path / "jobA.yaml"
    TrainConfig(job_name="jobA").save(target)
    asker = Asker(True)
    assert _save(TrainConfig(job_name="jobB"), target, asker) is True
    assert asker.asked == [str(target)]
    assert TrainConfig.load(str(target)).job_name == "jobB"


def test_the_same_job_saved_again_is_asked_about_too(tmp_path):
    """The owner's choice: every existing file asks, the same job's own file included."""
    target = tmp_path / "jobA.yaml"
    TrainConfig(job_name="jobA").save(target)
    asker = Asker(True)
    assert _save(TrainConfig(job_name="jobA", steps=1234), target, asker) is True
    assert asker.asked == [str(target)]
    assert TrainConfig.load(str(target)).steps == 1234


def test_a_relative_path_is_checked_in_the_working_folder(tmp_path, monkeypatch):
    """As cfg.save opens it: configs/<job>.yaml under the folder the Trainer runs in."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    TrainConfig(job_name="jobA").save(tmp_path / "configs" / "jobA.yaml")
    asker = Asker(False)
    assert _save(TrainConfig(job_name="jobB"), "configs/jobA.yaml", asker) is False
    assert asker.asked == ["configs/jobA.yaml"]
    assert TrainConfig.load(str(tmp_path / "configs" / "jobA.yaml")).job_name == "jobA"


def test_a_folder_at_the_path_is_not_asked_about(tmp_path):
    folder = tmp_path / "jobA.yaml"
    folder.mkdir()
    asker = Asker(True)
    with pytest.raises(OSError):
        _save(TrainConfig(job_name="jobA"), folder, asker)
    assert asker.asked == []


class _Box:
    def __init__(self, value):
        self.value = value


class _Form:
    def __init__(self, cfg):
        self.cfg = cfg

    def to_config(self):
        return self.cfg


class _Wizard:
    """What Wizard.save reads: the form and the Save as box."""

    def __init__(self, cfg, save_as: str):
        self.f = _Form(cfg)
        self.cfg_path = _Box(save_as)


@pytest.mark.parametrize("answer", [False, True])
def test_the_wizard_save_config_asks_before_it_replaces(tmp_path, monkeypatch, answer):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    TrainConfig(job_name="jobA").save(tmp_path / "configs" / "jobA.yaml")
    asker = Asker(answer)
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(webui, "confirm_replace_config", asker)
    monkeypatch.setattr(webui.ui, "notify", lambda message, **kw: notes.append((str(message), kw.get("type", ""))))
    asyncio.run(webui.Wizard.save(_Wizard(TrainConfig(job_name="jobB"), "configs/jobA.yaml")))
    assert asker.asked == ["configs/jobA.yaml"]
    assert TrainConfig.load(str(tmp_path / "configs" / "jobA.yaml")).job_name == ("jobB" if answer else "jobA")
    assert notes == ([("Saved configs/jobA.yaml", "positive")] if answer else [])


def test_the_wizard_save_config_writes_a_new_file_without_asking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    asker = Asker(False)
    notes: list[str] = []
    monkeypatch.setattr(webui, "confirm_replace_config", asker)
    monkeypatch.setattr(webui.ui, "notify", lambda message, **kw: notes.append(str(message)))
    asyncio.run(webui.Wizard.save(_Wizard(TrainConfig(job_name="jobB"), "")))  # an empty box: the job's own file
    assert asker.asked == []
    assert TrainConfig.load(str(tmp_path / "configs" / "jobB.yaml")).job_name == "jobB"
    assert notes == ["Saved configs/jobB.yaml"]
