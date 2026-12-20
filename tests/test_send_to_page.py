"""Send to on the real classic page (tests/golden/send_to_page.py, run in a process of its own like test_visibility_live):
the line for a folder another RulZ app sent, Use as dataset and Dismiss, the page that is not on this PC, a page without the
service, and the Files box's Send to RulZ Render with its refusals. The send folder is a temporary one, the launcher is
never started (the page's `start` records), and explorer.exe is made impossible to start. No GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "send_to_page.py"

EXPECTED = [
    "no service: no line", "no service: no Send to RulZ Render button",
    "remote page: no line", "remote page: no button", "remote page: the entry still waits",
    "local page: the line shows", "local page: Use as dataset and Dismiss",
    "Use as dataset: the folder is added to the ticked ones", "Use as dataset: no other setting changed",
    "Use as dataset: the Train tab is shown", "Use as dataset: says what it did", "Use as dataset: the inbox is empty",
    "Use as dataset: the line is gone",
    "refusal: the line shows", "refusal: another tab is open first", "refusal: the app's own words", "refusal: the entry is still there",
    "refusal: the tab did not change", "refusal: the line stays", "Dismiss: the entry is gone", "Dismiss: the line is gone",
    "message: shown", "message: no Use as dataset", "message: dismissed",
    "files: the button is there beside Copy to ComfyUI", "files: an expert pair is refused", "files: a delta file is refused",
    "files: a file that is not a LoRA is refused", "files: the refusals copied nothing and asked nothing", "files: copied",
    "files: asked the launcher once", "files: the request", "files: says so", "files: the same file again is fine",
    "files: a different file asks the replace question first", "files: Keep both sends the new name",
    "files: no launcher, no button", "files: no launcher, says so",
    "click: the clicked file was copied, not the new pick", "click: the request names the clicked file",
    "folder: the name is below the folder the copy used",
    "slow add: the clicked button went with the refresh", "slow add: the answer is shown", "slow add: the inbox is empty",
    "cancel before the add: the entry comes back", "cancel after the add: the entry does not come back",
    "a later step fails: the entry does not come back", "a later step fails: says the folder is in the list",
    "no error was raised on the page",
]


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("sendto_page") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_the_classic_page_takes_a_sent_folder_and_sends_a_lora(page):
    assert page["failures"] == [], page["failures"]
    missing = [name for name in EXPECTED if name not in page["checks"]]
    assert not missing, f"checks the script did not make: {missing}"
    for name in EXPECTED:
        assert page["checks"][name] not in (False, None), name
