"""The screens audit of 2027-01-02: the after-queue action "Run a command" is not saved without a command."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import power  # noqa: E402
from test_app_runs_api import isolated_home, post, world  # noqa: E402,F401


def test_run_a_command_needs_a_command(world, tmp_path):
    after = power.AfterQueue()
    world.hooks.after_queue, world.hooks.settings_file = (lambda: after), tmp_path / "s.json"
    for body in ({"action": "command"}, {"action": "command", "command": "  "}):
        r = post(world, "/settings/after", body, method="PUT")
        assert r.status_code == 400 and r.json()["message"] == "Type the command first."
    assert after.action == power.load(tmp_path / "s.json")["action"] == "nothing"
    r = post(world, "/settings/after", {"action": "command", "command": "echo done"}, method="PUT")
    assert r.status_code == 200 and after.command == "echo done"
    # another action needs none
    assert post(world, "/settings/after", {"action": "sleep"}, method="PUT").status_code == 200
