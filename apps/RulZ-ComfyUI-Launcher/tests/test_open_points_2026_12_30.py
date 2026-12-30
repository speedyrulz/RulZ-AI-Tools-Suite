"""In a group of radio buttons, Tab stops at the ticked one and the arrow keys move within the group.
Offscreen Qt; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from rulz_comfy_launcher.model import GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_SELECT, GpuRef, Profile
from test_audit_2026_12_30_uiux2 import window  # noqa: F401
from test_control import qapp  # noqa: F401
from ui_support import sample_gpus

MODES = (GPU_AUTO, GPU_CPU, GPU_LEAST)   # "Selected GPUs" comes first: Tab always stopped there


def profile(mode=GPU_SELECT, gpus=()):
    return Profile(name="First", port=8188, gpu_mode=mode, gpus=[GpuRef(uuid=u, name=u) for u in gpus])


def press(qapp, key):
    QTest.keyClick(qapp.focusWidget(), key)
    qapp.processEvents()
    return qapp.focusWidget()


def before(widget):
    """The control Tab comes from when it enters the group that starts with ``widget``."""
    widget = widget.previousInFocusChain()
    while not (widget.focusPolicy() & Qt.FocusPolicy.TabFocus and widget.isVisible() and widget.isEnabled()):
        widget = widget.previousInFocusChain()
    return widget


def open_window(qapp, window, first):
    w = window(profiles=[first])
    selector = w.editor.gpus
    selector.set_gpus(sample_gpus())
    qapp.processEvents()
    return selector


@pytest.mark.parametrize("mode", MODES)
def test_tab_stops_once_in_the_gpu_choices_at_the_ticked_one(qapp, window, mode):
    selector = open_window(qapp, window, profile(mode))
    choices = list(selector._mode_buttons.values())
    ticked = selector._mode_buttons[mode]
    before(choices[0]).setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is ticked
    after = press(qapp, Qt.Key.Key_Tab)
    assert after not in choices
    if mode == GPU_LEAST:   # the cards can be ticked in this mode, and their rows were made after the window
        assert after is next(iter(selector._rows.values()))["check"]
    assert press(qapp, Qt.Key.Key_Backtab) is ticked


def test_the_arrow_keys_move_the_tick_and_tab_follows_it(qapp, window):
    selector = open_window(qapp, window, profile(GPU_AUTO))
    buttons = selector._mode_buttons
    start = before(buttons[GPU_SELECT])
    start.setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is buttons[GPU_AUTO]
    for key, mode in ((Qt.Key.Key_Right, GPU_CPU), (Qt.Key.Key_Right, GPU_LEAST), (Qt.Key.Key_Left, GPU_CPU),
                      (Qt.Key.Key_Left, GPU_AUTO), (Qt.Key.Key_Left, GPU_SELECT), (Qt.Key.Key_Right, GPU_AUTO),
                      (Qt.Key.Key_Right, GPU_CPU)):
        assert press(qapp, key) is buttons[mode]
        assert buttons[mode].isChecked() and selector._profile.gpu_mode == mode
    start.setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is buttons[GPU_CPU]


def test_tab_stops_at_the_ticked_primary_card(qapp, window):
    selector = open_window(qapp, window, profile(gpus=("GPU-bbbb", "GPU-aaaa")))   # the second row is primary
    first, second = selector._rows.values()
    assert second["primary"].isChecked()
    # Tab goes on from the ticked mode to the rows, which were made while "Least used" was not a Tab stop.
    selector._mode_buttons[GPU_SELECT].setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is first["check"]
    first["check"].setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is second["check"]
    assert press(qapp, Qt.Key.Key_Tab) is second["primary"]
    # The arrows move the choice, and the Tab stop goes with it.
    assert press(qapp, Qt.Key.Key_Up) is first["primary"]
    assert first["primary"].isChecked() and selector._profile.gpus[0].uuid == "GPU-aaaa"
    first["check"].setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is first["primary"]
    assert press(qapp, Qt.Key.Key_Tab) is second["check"]
    assert press(qapp, Qt.Key.Key_Tab) not in (second["primary"], first["primary"])


def test_the_tab_stops_follow_when_another_configuration_is_shown(qapp, window):
    selector = open_window(qapp, window, profile(gpus=("GPU-aaaa", "GPU-bbbb")))
    selector.set_profile(profile(GPU_LEAST))
    qapp.processEvents()
    before(selector._mode_buttons[GPU_SELECT]).setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is selector._mode_buttons[GPU_LEAST]
    selector.set_profile(profile(gpus=("GPU-bbbb", "GPU-aaaa")))
    qapp.processEvents()
    first, second = selector._rows.values()
    first["check"].setFocus()
    assert press(qapp, Qt.Key.Key_Tab) is second["check"]
    assert press(qapp, Qt.Key.Key_Tab) is second["primary"]
