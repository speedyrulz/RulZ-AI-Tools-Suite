"""M10 on vast.ai: the fine-tune delta is a download kind (agent listing, fleet kinds and defaults, the destroy
raise), exports may be folders, and `finetune.resume` is planned, sent and rewritten like a checkpoint to resume from."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts" / "vast"))
sys.path.insert(0, str(APP))

import music_plan  # noqa: E402
import rulz_fleet  # noqa: E402
import rulz_send  # noqa: E402
from music_plan import apply, plan_send  # noqa: E402
from test_vast_agent import agent_run, install, listed, write_run  # noqa: E402,F401
from test_vast_plan import REMOTE, base_config, make_dataset  # noqa: E402
from test_vast_send import world  # noqa: E402,F401


# ---------------------------------------------------------------- download kinds
def _fine_tune_run(root, job="ft", name="n"):
    d = write_run(root, job, "done", exports={
        "delta": "finetune-delta.safetensors", f"{name}-ft-r64.safetensors": f"{name}-ft-r64.safetensors",
        f"{name}-ft-r64_peft": f"{name}-ft-r64_peft"})  # a returned export may be a folder (ACE-Step's PEFT folder)
    files = {"run_config.json": json.dumps({"name": name}), "finetune-delta.safetensors": "d",
             f"{name}-ft-r64.safetensors": "l", f"{name}-ft-r64_peft/adapter_config.json": "{}",
             f"{name}-ft-r64_peft/adapter_model.safetensors": "a", "train.log": "log"}
    for rel, text in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return d


def test_the_agent_lists_the_delta_as_its_own_kind_and_the_exports_with_folders(install):
    _fine_tune_run(install)
    assert listed("ft", "--what", "delta")[0] == {"ft/finetune-delta.safetensors"}
    exports = listed("ft", "--what", "exports")[0]
    assert "ft/n-ft-r64.safetensors" in exports and "ft/n-ft-r64_peft/adapter_config.json" in exports
    assert "ft/n-ft-r64_peft/adapter_model.safetensors" in exports
    assert "ft/finetune-delta.safetensors" not in exports  # named in status exports, but only the delta kind fetches it
    assert "ft/finetune-delta.safetensors" in listed("ft", "--what", "all")[0]
    assert "ft/finetune-delta.safetensors" in listed("ft", "--what", "tree")[0]  # the destroy check sees it
    assert "ft/finetune-delta.safetensors" not in listed("ft")[0]  # logs only by default


def test_a_run_without_a_delta_lists_nothing_for_that_kind(install):
    write_run(install, "plain", "done")
    assert listed("plain", "--what", "delta")[0] == set()


def test_the_fleet_knows_the_kind_off_by_default_and_destroy_raises_it():
    assert "delta" in rulz_fleet.DOWNLOAD_KINDS
    assert rulz_fleet.DEFAULT_SETTINGS["download"]["delta"] == "off"
    raised = rulz_send.kinds_for("destroy", dict(rulz_fleet.DEFAULT_SETTINGS["download"]))
    assert raised["delta"] == "end" and raised["checkpoints"] == "end"
    assert rulz_send.kinds_for("stop", {}) == {}


def test_the_webui_fleet_page_and_watchers_share_the_kind():
    from rulzmusic.webui import fleet_page, watchers  # noqa: F401

    assert list(fleet_page.DOWNLOAD_KINDS) == list(rulz_fleet.DOWNLOAD_KINDS)
    assert fleet_page.fleet_download_defaults(rulz_fleet.DOWNLOAD_KINDS, {"delta": "end"}) == ["delta"]


# ---------------------------------------------------------------- finetune.resume
def _delta(tmp_path) -> Path:
    p = tmp_path / "old" / "finetune-delta.safetensors"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"d" * 50)
    return p


def test_the_delta_to_continue_from_is_planned_as_an_upload_and_rewritten(tmp_path):
    ds = make_dataset(tmp_path)
    delta = _delta(tmp_path)
    cfg = base_config(ds, finetune={"enabled": True, "resume": str(delta)})
    plan = plan_send(cfg, tmp_path)
    assert not plan.blockers and "finetune.resume" in music_plan.PATH_KEYS
    entry = next(f for f in plan.files if "finetune.resume" in f["keys"])
    assert entry["standard"] is None and entry["bytes"] == 50 and entry["kind"] == "file"
    with pytest.raises(ValueError):  # a delta has no standard download: it needs a choice
        apply(plan, {})
    out = apply(plan, {str(delta.resolve()): {"how": "upload", "remote": REMOTE + "finetune-delta.safetensors"}})
    assert out["finetune"]["resume"] == REMOTE + "finetune-delta.safetensors"
    assert out["finetune"]["enabled"] is True
    with pytest.raises(ValueError):
        apply(plan, {str(delta.resolve()): {"how": "standard"}})


def test_a_missing_delta_a_race_and_resume_from_with_a_fine_tune_are_blockers(tmp_path):
    ds = make_dataset(tmp_path)
    plan = plan_send(base_config(ds, finetune={"enabled": True, "resume": str(tmp_path / "nope")}), tmp_path)
    assert [b["key"] for b in plan.blockers] == ["finetune.resume"]
    race = {"name": "r1", "setting": "rank", "values": [4, 8]}
    plan = plan_send({**base_config(ds, finetune={"enabled": True}, probes={"seeds": [1], "held_out": [], "neutral": "x",
                                                                         "scores": ["clap"], "device": "auto"},
                                    samples={"every": 0}), "race": race}, tmp_path)
    assert any(b["key"] == "race" and "full fine-tune" in b["reason"] for b in plan.blockers)
    plan = plan_send(base_config(ds, finetune={"enabled": True}, resume_from=str(_delta(tmp_path))), tmp_path)
    assert plan.blockers and "finetune.resume" in plan.blockers[0]["reason"]


def test_the_send_uploads_the_delta_and_the_instance_reads_where_it_landed(world):
    delta = world.root / "finetune-delta.safetensors"
    delta.write_bytes(b"d" * 100)
    cfg = world.config(finetune={"enabled": True, "resume": str(delta)})
    send = world.create(config=cfg, choices={str(delta.resolve()): {"how": "upload"}})
    assert world.run_to_end(send["id"])["state"] == "done"
    sent = world.files.calls[0]
    assert sent[0] == "upload_file" and sent[2].startswith("models/sent/") and sent[2].endswith("/finetune-delta.safetensors")
    on_instance = world.machines["1"].configs["t1"]
    assert on_instance["finetune"]["resume"] == sent[2] and on_instance["finetune"]["enabled"] is True
