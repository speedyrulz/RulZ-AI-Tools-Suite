"""Fixes of the 2026-12-22 audit that touch two areas at once."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rulztrainer import history as H
from rulztrainer import race as R
from rulztrainer import trainer as T


@pytest.mark.parametrize("resolutions", [1, 3])
def test_crop_weight_counts_once_whatever_the_resolutions(resolutions):
    items = [SimpleNamespace(key="a.png#face_crop", category="face_crop") for _ in range(resolutions)]
    items += [SimpleNamespace(key="a.png", category="image")]
    items += [SimpleNamespace(key=f"b.mp4#{c}", category=c) for c in ("clip", "audio", "selftrain")]  # no crops
    got = {}
    fake = SimpleNamespace(batcher=SimpleNamespace(items=items, set_weights=lambda w: got.update(w)), curriculum_w=None,
                           cfg=SimpleNamespace(crop_augment="face", crop_augment_weight=0.5), loss_watch=None)
    T.Trainer._refresh_batcher_weights(fake)
    assert got == {"a.png#face_crop": 0.5}


def _relay(pick=False):
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, follow=True, total_steps=200, pick=pick)
    s.record(0, 40.0, step=200)
    s.record(1, 60.0, step=200)
    return s


def test_a_drop_that_ends_a_relays_last_round_ends_the_race():
    s = _relay()
    s.drop(2)
    assert s.done and s.pending == [] and s.just_dropped == [0] and s.finished == {0} and s.current == 1
    assert s.history[-1]["final"] and s.state()["winner"] == "b"
    early = R.RaceSchedule(["a", "b", "c"], warmup=0, follow=True, total_steps=400)
    early.record(0, 40.0, step=200)
    early.record(1, 60.0, step=200)
    early.drop(2)  # not the last round: the race goes on
    assert not early.done and early.pending == [0, 1] and early.just_dropped == []


@pytest.mark.parametrize("pick", [False, True])
def test_the_trainer_saves_who_leaves_with_that_drop(tmp_path, pick):
    s = _relay(pick)
    variants = [SimpleNamespace(name=n, idx=i, alive=True, state={"step": 200}) for i, n in enumerate("abc")]
    calls = []
    fake = SimpleNamespace(job_dir=tmp_path, race=SimpleNamespace(schedule=s, variants=variants, active=variants[2]))
    fake._race_drop = lambda v: calls.append(("drop", v.name))
    fake._race_activate = lambda v: calls.append(("activate", v.name))
    fake._race_wait_pick = lambda: s.choose(0)
    fake._race_finish = lambda: calls.append(("finish",))
    fake._race_report = lambda: None
    (tmp_path / "RACE_DROP").write_text("c\n")
    assert T.Trainer._race_manual_drops(fake, 150, [], []) is True
    win, out = ("a", "b") if pick else ("b", "a")
    assert calls == [("drop", "c"), ("drop", out), ("activate", win), ("finish",)]


def _gold_status():
    scale = {"face": [20.0, 60.0], "body": [80.0, 90.0], "gold": [10.0, 50.0], "span": {"face": 1.0, "body": 1.0},
             "curve": {"face": 1.0, "body": 1.0}}
    return {"probes": [
        {"step": 0, "face": 20.0, "body": 80.0, "gold": 10.0, "gold_select": True, "gold_name": "adaface",
         "scale": scale},
        {"step": 100, "face": 50.0, "body": 85.0, "gold": 20.0, "gold_select": True, "gold_name": "adaface"},
        {"step": 200, "face": 30.0, "body": 85.0, "gold": 40.0, "gold_select": True, "gold_name": "adaface"}]}


def test_the_history_keeps_the_face_that_judged_the_run():
    raw = H.probe_raw(_gold_status())
    assert raw["records"][2]["gold"] == 40.0 and raw["records"][2]["gold_name"] == "adaface"
    out = H.rescore({"probe_raw": raw, "config": {"probe_ema": 0.0}}, 1.0, 1.0, 1.0, 1.0, 0.7, 0.3)
    assert max(out["combined"], key=lambda p: p[1])[0] == 200  # AdaFace's best, as the run chose
    assert max(out["face"], key=lambda p: p[1])[0] == 100  # the face series stays ArcFace's, as probe_series
    for r in raw["records"]:  # a run without the gold face, and a record saved before: ArcFace's
        for k in ("gold", "gold_select", "gold_name"):
            r.pop(k)
    out = H.rescore({"probe_raw": raw, "config": {"probe_ema": 0.0}}, 1.0, 1.0, 1.0, 1.0, 0.7, 0.3)
    assert max(out["combined"], key=lambda p: p[1])[0] == 100


def test_a_race_recorded_by_an_older_version_keeps_its_units_and_optimizer():
    from rulztrainer.app.subruns import config_settings

    out = config_settings({"every_unit": "epochs", "save_every": 10, "optimizer": "keel", "race": True,
                           "race_configs": [{"name": "a", "lora_rank": 8}, {"name": "b"}]}, "a")
    assert out["save_every_unit"] == "epochs" and out["optimizer"] == "keel5" and out["lora_rank"] == 8


@pytest.mark.parametrize("same_folder, alive, told", [(False, False, True), (True, False, False), (False, True, False)])
def test_a_run_that_ended_as_another_started_is_told(tmp_path, monkeypatch, same_folder, alive, told):
    import webui

    a = tmp_path / "a"
    a.mkdir()
    (a / "status.json").write_text(json.dumps({"done": True, "stage": "finished", "step": 9}))
    b = a if same_folder else tmp_path / "b"
    sent = []
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "_running", lambda: True)
    monkeypatch.setattr(webui, "_job_pid", lambda: 222)
    monkeypatch.setattr(webui, "_process_created", lambda pid: 5.0 if pid == 222 or alive else None)
    monkeypatch.setattr(webui, "notify_post", sent.append)
    monkeypatch.setattr(webui.rulz_jobnotes, "post_local_end", lambda *a: None)
    monkeypatch.setattr(webui.QUEUE, "advance", lambda *a: None)
    monkeypatch.setattr(webui, "slow_notify", lambda: None)
    monkeypatch.setattr(webui.JOB, "job_dir", b)
    monkeypatch.setattr(webui.JOB, "watched", {"pid": 111, "job_dir": a, "created": 1.0, "created_pid": 111})
    webui._queue_tick_locked()
    webui._queue_tick_locked()  # told once
    assert [e.get("job") for e in sent if e.get("kind") != "queue_empty"] == (["a"] if told else [])
    assert webui.JOB.watched["pid"] == 222
