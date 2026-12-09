"""The three controls this machine fills (device, devices, text_encoder_device): one function (rules.device_entries)
for the classic page's three lines, the headless form and the control spec's neutral entries. The real page is built
in its own process (tests/golden/record_model_rules.py --devices) with webui._gpus() faked to no GPU, one and two: CI
has no GPU, so only this test can see the page and the function part. The draft takes them from Hooks.gpus, and PATCH
takes them."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.app import draft, rules  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

RECORDER = ROOT / "tests" / "golden" / "record_model_rules.py"


def test_the_function():
    d = TrainConfig().devices
    assert rules.device_entries(["cpu"], d) == {"device": {"value": "cpu", "options": ["cpu"]},
                                                "devices": {"value": d},
                                                "text_encoder_device": {"value": "auto", "options": ["auto", "cpu"]}}
    two = rules.device_entries(["cuda:0", "cuda:1", "cuda:2"], d)
    assert two["device"] == {"value": "cuda:0", "options": ["cuda:0", "cuda:1", "cuda:2"]}
    assert two["devices"] == {"value": "cuda:0,cuda:1"}
    assert two["text_encoder_device"]["options"] == ["auto", "cuda:0", "cuda:1", "cuda:2", "cpu"]
    assert rules.device_entries(["cuda:0"], d)["devices"] == {"value": d}


def test_the_control_spec_holds_the_neutral_entries():
    spec = {c["key"]: c for c in rules.load_spec()["controls"]}
    neutral = rules.device_entries(["cpu"], TrainConfig().devices)
    for key in ("device", "text_encoder_device"):
        assert {k: spec[key][k] for k in ("value", "options")} == neutral[key]
    assert spec["devices"]["value"] == neutral["devices"]["value"]


def test_the_real_page_and_the_headless_form_with_no_one_and_two_gpus(tmp_path):
    out = tmp_path / "devices.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(RECORDER), "--devices", str(out)], cwd=str(ROOT), env=env,
                          timeout=600, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    found = json.loads(out.read_text(encoding="utf-8"))
    assert set(found) == {"cpu", "cuda:0", "cuda:0,cuda:1"}
    for gpus, seen in found.items():
        assert seen["page"] == seen["headless"] == seen["entries"], gpus
    assert found["cuda:0,cuda:1"]["page"]["devices"] == {"value": "cuda:0,cuda:1"}


@pytest.mark.parametrize("gpus", [["cpu"], ["cuda:0"], ["cuda:0", "cuda:1"]])
def test_the_draft_holds_this_machines_values_and_patch_takes_them(gpus):
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda line: None, gpus=lambda: list(gpus))
    body = d.get()
    want = rules.device_entries(gpus, TrainConfig().devices)
    for key in rules.DEVICE_KEYS:
        assert body["values"][key] == want[key]["value"], key
        if "options" in want[key]:
            assert [v for v, _ in body["fields"][key]["options"]] == want[key]["options"], key
    assert body["config"]["device"] == gpus[0]
    # devices shows with 2+ GPUs only (rules.VISIBLE), the Training GPU with a single one: never both on the page
    status, out = d.patch({"id": d.id, "rev": 0, "set": {"device": gpus[-1], "text_encoder_device": "cpu",
                                                         "devices": "cuda:1,cuda:0"}})
    assert status == 200 and out["skipped"] == [{"key": "devices", "reason": "hidden"}], out.get("skipped")
    assert out["values"]["device"] == gpus[-1] and out["values"]["text_encoder_device"] == "cpu"
    assert out["values"]["devices"] == want["devices"]["value"]
    status, out = d.patch({"id": d.id, "rev": out["rev"], "set": {"devices": "cuda:1,cuda:0",
                                                                  "multi_gpu": "data_parallel"}})
    assert status == 200 and out["skipped"] == [], out.get("skipped")  # (multi_gpu first: the page's order)
    assert out["values"]["devices"] == "cuda:1,cuda:0" and not out["fields"]["device"]["visible"]
    assert all(out["fields"][k]["yours"] for k in rules.DEVICE_KEYS)
    status, out = d.patch({"id": d.id, "rev": out["rev"], "set": {"device": "cuda:9"}})
    assert out["skipped"] == [{"key": "device", "reason": "not one of its choices"}]


def test_the_real_hooks_give_the_draft_this_machines_gpus(monkeypatch):
    monkeypatch.setattr(webui, "_gpus", lambda: ["cuda:0", "cuda:1"])
    hooks = webui.new_ui_hooks()
    assert hooks.gpus() == ["cuda:0", "cuda:1"]
