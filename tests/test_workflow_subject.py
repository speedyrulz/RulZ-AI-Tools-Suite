"""A workflow's training and LoRA test, from the settings of an earlier run (jobs_train, jobs_test): its sample prompts
without the flags only the trainer reads, its trigger word also when it is set on the dataset, and nothing that says who
that run's subject was. CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import jobs_common, jobs_test, jobs_train  # noqa: E402


def _earlier_run(tmp_path, monkeypatch, text: str) -> Path:
    monkeypatch.setattr(jobs_common, "ROOT", tmp_path)
    d = tmp_path / "output" / "elena_v3"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(text, encoding="utf-8")
    return d / "config.yaml"


def test_a_workflow_test_offers_a_runs_prompts_without_their_flags(tmp_path, monkeypatch):
    _earlier_run(tmp_path, monkeypatch, "job_name: elena_v3\ntrigger_word: ohwx\nsample_prompts:\n"
                 "- ohwx, a photo in a park --seed 77\n- ohwx, a photo in a park --d 5\n- a cat -- happy\n")
    [found] = jobs_test.options()["prompts"]
    assert found["value"] == {"prompts": [{"text": "{trigger}, a photo in a park", "kind": "both"},
                                          {"text": "a cat -- happy", "kind": "both"}], "seeds": [77, 5]}
    jobs_test.prompts_of(found["value"])  # what `check` and `run` accept


def test_a_workflow_test_keeps_its_two_seeds_for_prompts_without_one(tmp_path, monkeypatch):
    _earlier_run(tmp_path, monkeypatch, "job_name: elena_v3\ndatasets:\n- path: D:/data/elena\n  trigger: ohwx\n"
                 "sample_prompts:\n- ohwx, a photo in a park\n- ohwx at sea --seed 99999999999\n- ' --seed x'\n")
    [found] = jobs_test.options()["prompts"]
    assert found["value"] == {"prompts": [{"text": "{trigger}, a photo in a park", "kind": "both"},
                                          {"text": "{trigger} at sea", "kind": "both"}], "seeds": [1, 2]}


def test_a_workflow_test_does_not_grow_with_every_prompts_own_seed(tmp_path, monkeypatch):
    """A test renders every prompt on every seed: twenty prompts with a seed each would be four hundred pictures."""
    _earlier_run(tmp_path, monkeypatch, "sample_prompts:\n" + "".join(f"- prompt {i} --seed {i}\n" for i in range(20)))
    [found] = jobs_test.options()["prompts"]
    assert len(found["value"]["prompts"]) == 20 and found["value"]["seeds"] == [0, 1, 2, 3]


def _spec(tmp_path, texts) -> dict:
    source = SimpleNamespace(items=[], summary={"config": {"file": "config.yaml", "sha256": "0"}},
                             file=lambda name, sha: tmp_path / name, path=lambda item: tmp_path / "x")
    job = SimpleNamespace(source=source, request={"workflow": "w"}, settings={
        "prompts": {"value": {"prompts": [{"text": t, "kind": "both"} for t in texts], "seeds": [1]}},
        "trigger": "mira", "strengths": [1.0], "references": []})
    return jobs_test.Test(job).spec()


def test_a_workflow_test_never_renders_a_flag(tmp_path):
    """A step approved before the flags were taken out of the list still holds them."""
    assert _spec(tmp_path, ["{trigger}, a photo in a park --seed 77", "a cat -- happy"])["prompts"] == [
        "mira, a photo in a park", "a cat -- happy"]


def test_a_workflow_training_is_offered_without_the_last_subject(tmp_path, monkeypatch):
    path = _earlier_run(tmp_path, monkeypatch, "job_name: elena_v3\ndatasets:\n- path: D:/data/elena\n  trigger: ohwx\n"
                        "steps: 3000\nisolation: true\nisolation_class: man\nisolation_kind: person\n"
                        "probe_subject: a tall man\nsample_prompts:\n- ohwx in a park --seed 3\n")
    _, value = jobs_train.offered(path)
    assert value == {"steps": 3000, "isolation": True, "sample_prompts": ["{trigger} in a park --seed 3"]}
    # a workflow approved before still names them: they are the old subject's, so they do not reach this one's training
    old = {"config": {"value": {**value, "isolation_class": "man", "isolation_kind": "person",
                                "probe_subject": "a tall man"}}, "trigger": "mira"}
    cfg, notes = jobs_train.build(old, str(tmp_path / "data"), "mira_v1")
    assert (cfg.isolation, cfg.isolation_class, cfg.isolation_kind, cfg.probe_subject) == (True, "", "auto", "")
    assert cfg.sample_prompts == ["mira in a park --seed 3"] and any("isolation_class" in n for n in notes)
