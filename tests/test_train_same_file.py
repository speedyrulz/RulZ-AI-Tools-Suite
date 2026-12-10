"""The same-file proof ([A6], phase 3 release 2, server stage 3b): the classic page's Save, Download, the config.yaml
its Start writes and the config its Add to queue stores, against the new UI's draft/save, draft/config.yaml, the
config.yaml POST /draft/start writes and the config POST /draft/queue stores, for the same case: equal byte for byte
(tests/golden/train_same_file.py runs both sides in NiceGUI's user simulation, in a process of its own; its docstring
says what is faked)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "train_same_file.py"
CASES = ["default", "custom_path", "loaded_type_unnamed_path", "pinned_2b_corner", "hull_clip", "emptied_box", "race",
         "race_long_number", "merge_loras", "several_datasets", "video_family", "two_gpus", "transformer_link"]
FILES = ("save", "download", "start", "queue")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("same_file") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=1200,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["errors"] == [] and data["background"] == [], data
    return data["cases"]


def line(text: str, key: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(f"{key}:"))


@pytest.mark.parametrize("name", CASES)
def test_the_same_file_on_both_pages(run, name):
    case = run[name]
    assert "error" not in case, case
    files = {f"{side}.{kind}": case[side][kind] for side in ("classic", "new") for kind in FILES}
    assert all(isinstance(v, str) and v for v in files.values()), [k for k, v in files.items() if not v]
    ref = files["classic.save"]
    assert {k for k, v in files.items() if v != ref} == set()
    assert case["new"]["start_answer"][0] == 200 and case["new"]["queue_answer"][0] == 200
    assert case["classic"]["start_ok"] and case["classic"]["queue_ok"]


def test_what_the_cases_hold(run):
    """Each case holds what it is about (else equal files would prove nothing)."""
    save = {n: run[n]["classic"]["save"] for n in CASES}
    assert line(save["custom_path"], "model_path") == "model_path: acme/some-model"
    assert line(save["loaded_type_unnamed_path"], "model_arch") == "model_arch: krea2"
    assert line(save["pinned_2b_corner"], "model_arch") == "model_arch: auto"  # (stage 2b: auto in both)
    assert line(save["hull_clip"], "hull_clip") == "hull_clip: 3.0"
    assert line(save["video_family"], "train_frames") == "train_frames: 17"
    assert line(save["two_gpus"], "multi_gpu") == "multi_gpu: data_parallel"
    # the GPU fake took effect on both sides (devices is the same default everywhere; the device follows the GPUs)
    assert line(save["two_gpus"], "device") == "device: cuda:0" and line(save["default"], "device") == "device: cpu"
    assert line(save["race"], "race") == "race: true" and "merge_loras: []" not in save["merge_loras"]
    assert save["several_datasets"].count("- path: ") == 2
    assert line(save["transformer_link"], "transformer_link") == \
        "transformer_link: https://civitai.com/api/download/models/12345?type=Model"


def test_an_emptied_box_says_its_default_on_both(run):
    case = run["emptied_box"]
    text = "Empty boxes use their defaults: lora_rank = 16"
    assert ["warning", text] in case["classic"]["start_notices"] and ["warning", text] in case["classic"]["queue_notices"]
    assert case["new"]["start_answer"][2] == case["new"]["queue_answer"][2] == [{"level": "warning", "message": text}]


def test_the_link_token_is_in_no_file(run):
    case = run["transformer_link"]
    assert not any("SECRET_TOKEN" in (v or "") for side in ("classic", "new") for v in case[side].values()
                   if isinstance(v, str))


def test_a_long_race_number_before_and_after_the_reload(run):
    """The classic page parses a typed race row at full precision until a reload formats it (6 significant digits,
    as a PATCH does at once): the proof compares the page after the reload; before it, the classic file differs."""
    case = run["race_long_number"]
    assert "  learning_rate: 0.000123457\n" in case["classic"]["save"]
    assert "  learning_rate: 0.000123456789\n" in case["classic"]["before_reload_text"]
    assert case["classic"]["before_reload_text"] != case["new"]["save"]
