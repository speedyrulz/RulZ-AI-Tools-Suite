"""2.2.6: the ~/.bashrc import keeps rows in place, an option ComfyUI no longer has is explained, and a
server whose configuration was deleted can be stopped by name or id."""
from __future__ import annotations

import json

import pytest
from PySide6.QtWidgets import QApplication

import ui_support
from rulz_comfy_launcher import control, rcl
from rulz_comfy_launcher.command import merge_env, unknown_arguments
from rulz_comfy_launcher.detachedrun import records_path
from rulz_comfy_launcher.instance import InstanceManager, State
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.options import Catalog, OptionSpec
from rulz_comfy_launcher.ui.options_panel import OptionsPanel
from test_control import FakeTarget


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# -- ~/.bashrc import -----------------------------------------------------------
def test_imported_variables_keep_their_place_and_new_ones_are_appended():
    rows = [["CUDA_HOME", "/old"], ["PATH", "$CUDA_HOME/bin:$PATH"]]
    assert merge_env(rows, [["NEW", "1"], ["CUDA_HOME", "/new"]]) == [
        ["CUDA_HOME", "/new"], ["PATH", "$CUDA_HOME/bin:$PATH"], ["NEW", "1"]]
    assert rows == [["CUDA_HOME", "/old"], ["PATH", "$CUDA_HOME/bin:$PATH"]]   # not edited in place


def test_a_name_in_several_rows_keeps_only_the_first():
    rows = [["A", "1"], ["B", "$A"], ["A", "2"], ["C", "3"], ["C", "4"]]
    assert merge_env(rows, [["A", "9"]]) == [["A", "9"], ["B", "$A"], ["C", "3"], ["C", "4"]]


# -- options ComfyUI does not know ------------------------------------------------
ERROR = "main.py: error: unrecognized arguments: --foo 5 --bar=1"


def test_unknown_arguments_line():
    assert unknown_arguments(ERROR) == ["--foo", "--bar"]
    assert unknown_arguments("main.py: error: unrecognized arguments: stray") == ["stray"]
    assert unknown_arguments("main.py: error: argument --port: invalid int value") == []
    assert unknown_arguments("log: " + ERROR) == []


def run_server(manager, detached=False, windows=False, code=2, stopped=False):
    """One run of a fake server that prints argparse's error in pieces and ends with ``code``."""
    profile = Profile(name="A", restart_on_crash=True)
    inst = manager.instance(profile.id) or manager._make_instance("p1", detached, windows)
    inst.profile, inst.catalog = profile, Catalog([])
    inst.exit_code, inst._stop_requested = None, False
    inst._set_state(State.STARTING)
    for chunk in ("usage: main.py [-h]\r\nmain.py: error: unrecogn", "ized arguments: --fo", "o\r\n"):
        inst.output.emit("p1", chunk)
    inst.exit_code, inst._stop_requested = code, stopped
    inst._set_state(State.STOPPED if stopped else State.FAILED)
    return inst


def watched(manager):
    seen = {"log": "", "unknown": [], "restarts": []}
    manager.output.connect(lambda _p, text: seen.__setitem__("log", seen["log"] + text))
    manager.unknown_option.connect(seen["unknown"].append)
    manager.restart_scheduled.connect(lambda *a: seen["restarts"].append(a))
    return seen


@pytest.mark.parametrize("detached,windows", [(False, False), (True, False), (False, True)])
def test_an_unknown_option_is_explained_and_not_restarted(qapp, detached, windows):
    manager = InstanceManager()
    seen = watched(manager)
    run_server(manager, detached, windows)
    assert seen["log"].count("This ComfyUI does not know --foo. It may have been removed by an update. "
                             "Untick it under ComfyUI options") == 1
    assert "Not restarted: it would fail the same way again." in seen["log"]
    assert seen["unknown"] == ["p1"] and seen["restarts"] == []
    assert not manager.is_busy("p1")


@pytest.mark.parametrize("code,stopped", [(1, False), (2, True)])
def test_other_ends_get_no_hint(qapp, code, stopped):
    manager = InstanceManager()
    seen = watched(manager)
    run_server(manager, code=code, stopped=stopped)
    assert "does not know" not in seen["log"] and seen["unknown"] == []
    assert len(seen["restarts"]) == (0 if stopped else 1)


def test_the_error_of_an_earlier_run_is_forgotten(qapp):
    manager = InstanceManager()
    seen = watched(manager)
    inst = run_server(manager, code=1)
    manager.stop("p1")   # the scheduled restart
    inst._set_state(State.STARTING)
    inst.exit_code = 2
    inst._set_state(State.FAILED)
    assert seen["unknown"] == []


def test_the_window_reads_the_option_list_again(qapp, tmp_path, monkeypatch):
    profile = Profile(name="A")
    window = ui_support.make_window(tmp_path, monkeypatch, [profile])
    try:
        asked = []
        monkeypatch.setattr(window, "_request_catalog", lambda p, by_user: asked.append((p, by_user)))
        window.manager.unknown_option.emit(profile.id)
        assert asked == [(window.store.profiles[0], False)]
    finally:
        ui_support.close_window(window)


# -- servers whose configuration was deleted ---------------------------------------
def orphaned(*real):
    target = FakeTarget(list(real))
    target.orphans = [Profile(id="0123abcd", name="Gone")]
    return target


@pytest.mark.parametrize("name", ["0123abcd", "gone", " Gone (configuration deleted) ",
                                  "0123ABCD (configuration deleted)"])
def test_stop_reaches_an_orphan(name):
    target = orphaned(Profile(name="Other"))
    answer = control.handle(target, {"cmd": "stop", "name": name}, control.SOURCE_RCL)
    assert answer["code"] == control.OK and answer["id"] == "0123abcd"
    assert target.calls == [("stop", "0123abcd")]


def test_a_real_configuration_wins_over_an_orphan_of_the_same_name():
    real = Profile(name="Gone")
    target = orphaned(real)
    control.handle(target, {"cmd": "stop", "name": "Gone"}, control.SOURCE_HTTP)
    control.handle(target, {"cmd": "stop", "name": "0123abcd"}, control.SOURCE_HTTP)
    assert target.calls == [("stop", real.id), ("stop", "0123abcd")]


@pytest.mark.parametrize("name", ["0123abcd", "Gone", "Gone (configuration deleted)"])
def test_start_never_accepts_an_orphan(name):
    target = orphaned()
    answer = control.handle(target, {"cmd": "start", "name": name}, control.SOURCE_RCL)
    assert answer["code"] == control.UNKNOWN_NAME and target.calls == []


def test_the_window_offers_its_orphans_under_the_instance_id(qapp, tmp_path, monkeypatch):
    window = ui_support.make_window(tmp_path, monkeypatch, [Profile(name="A")])
    try:
        inst = type("Inst", (), {"profile_id": "p9", "profile": Profile(name="Gone")})()
        monkeypatch.setattr(window, "_orphans", lambda: [inst])
        assert [(p.id, p.name) for p in window.control_orphans()] == [("p9", "Gone")]
    finally:
        ui_support.close_window(window)


def test_rcl_knows_the_listed_name_of_a_deleted_one_without_a_launcher(tmp_path):
    config = tmp_path / "config.json"
    records_path(config).write_text(json.dumps({"servers": {"p9": {"name": "Gone"}}}), encoding="utf-8")
    assert rcl.servers_left_running(config, "Gone (configuration deleted)")


# -- path example ---------------------------------------------------------------
def test_the_path_example_follows_runs_in(qapp):
    spec = OptionSpec(name="--output-directory", kind="value", type="path", category="Folders")
    panel = OptionsPanel()
    panel.set_options({}, Catalog([spec]))
    panel._ensure_built("Folders")
    edit = panel._rows["--output-directory"].edit
    assert edit.placeholderText().startswith("Linux path")
    panel.set_windows(True)
    assert edit.placeholderText() == "Windows path, for example D:\\output"
    panel.set_windows(False)
    assert edit.placeholderText().startswith("Linux path")
