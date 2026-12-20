"""Release 1.5.0: the "Least used GPU" choice and the idle-stop setting. Offscreen; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher.command import (
    build_launch_script, preview_command, resolve_least_gpu, taken_gpu_uuids, validate,
    validate_together,
)
from rulz_comfy_launcher.gpus import GpuInfo, pick_least_used
from rulz_comfy_launcher.model import (
    GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_MODES, GPU_SELECT, GpuRef, Profile,
)
from rulz_comfy_launcher.ui.widgets import GpuSelector


def gpu(index, free_gb, total_gb=24, name="NVIDIA GeForce RTX 4090"):
    total = total_gb * 1024
    return GpuInfo(index=index, uuid=f"GPU-{index}", name=name, memory_used=total - int(free_gb * 1024),
                   memory_total=total)


def ref(index):
    return GpuRef(uuid=f"GPU-{index}", name=f"card {index}")


CARDS = [gpu(0, 10), gpu(1, 22.1), gpu(2, 5)]


# -- pick_least_used ---------------------------------------------------------
def test_picks_most_free_and_words_the_reason():
    card, reason = pick_least_used(CARDS, [], set())
    assert card.index == 1
    assert reason == "Picked GPU 1 (NVIDIA GeForce RTX 4090): 22.1 GB free, the most of the free cards."


def test_skips_taken_cards():
    card, _ = pick_least_used(CARDS, [], {"GPU-1"})
    assert card.index == 0


def test_tie_goes_to_lowest_index():
    card, _ = pick_least_used([gpu(2, 8), gpu(0, 8), gpu(1, 8)], [], set())
    assert card.index == 0


def test_allowed_list_limits_the_choice():
    card, _ = pick_least_used(CARDS, ["GPU-0", "GPU-2"], set())
    assert card.index == 0


def test_all_taken_picks_most_free_anyway_and_says_so():
    card, reason = pick_least_used(CARDS, ["GPU-0", "GPU-2"], {"GPU-0", "GPU-2", "GPU-1"})
    assert card.index == 0
    assert reason.startswith("Every allowed card is already used by this launcher; picked GPU 0")
    assert reason.endswith("the most.")


def test_taken_card_outside_allowed_does_not_matter():
    card, _ = pick_least_used(CARDS, ["GPU-0"], {"GPU-1"})
    assert card.index == 0


def test_none_present():
    card, reason = pick_least_used(CARDS, ["GPU-9"], set())
    assert card is None and reason
    card, reason = pick_least_used([], [], set())
    assert card is None and reason


# -- resolve_least_gpu -------------------------------------------------------
def least(allowed=()):
    return Profile(name="L", gpu_mode=GPU_LEAST, gpus=[ref(i) for i in allowed])


def test_resolve_least_gives_selected_snapshot():
    p = least()
    snap, reason = resolve_least_gpu(p, CARDS, set())
    assert snap is not p
    assert snap.gpu_mode == GPU_SELECT and snap.id == p.id
    assert [g.uuid for g in snap.gpus] == ["GPU-1"] and snap.gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert "GPU 1" in reason
    assert p.gpu_mode == GPU_LEAST    # the saved profile is untouched


@pytest.mark.parametrize("mode", [GPU_AUTO, GPU_SELECT, GPU_CPU])
def test_resolve_other_modes_unchanged(mode):
    p = Profile(gpu_mode=mode, gpus=[ref(0)])
    assert resolve_least_gpu(p, CARDS, set()) == (p, "")
    assert resolve_least_gpu(p, [], set()) == (p, "")


def test_resolve_without_readings():
    snap, reason = resolve_least_gpu(least(), [], set())
    assert snap is None
    assert reason == ("No GPU readings are available, so no card could be picked. "
                      "Check that nvidia-smi works, or pick a GPU by name.")


def test_resolve_allowed_card_gone():
    snap, reason = resolve_least_gpu(least([9]), CARDS, set())
    assert snap is None and reason


# -- taken_gpu_uuids ---------------------------------------------------------
def test_taken_uuids_per_mode():
    active = [Profile(gpu_mode=GPU_SELECT, gpus=[ref(0)]), Profile(gpu_mode=GPU_CPU),
              least([1])]
    assert taken_gpu_uuids(active, CARDS) == {"GPU-0"}
    assert taken_gpu_uuids([Profile(gpu_mode=GPU_AUTO)], CARDS) == {"GPU-0", "GPU-1", "GPU-2"}
    assert taken_gpu_uuids([], CARDS) == set()


# -- preview, validate -------------------------------------------------------
def test_preview_least(catalog):
    text = preview_command(least(), catalog)
    assert text.startswith("CUDA_DEVICE_ORDER=PCI_BUS_ID ")
    assert "--cuda-device '(picked at start)'" in text


def test_validate_least(catalog):
    assert not [i for i in validate(least(), catalog) if "GPU" in i.message]
    assert not [i for i in validate(least(), catalog, CARDS) if "GPU" in i.message]
    assert not [i for i in validate(least([0]), catalog, CARDS) if "GPU" in i.message]
    gone = [i for i in validate(least([9]), catalog, CARDS) if i.level == "warning"]
    assert len(gone) == 1 and "Least used GPU" in gone[0].message
    assert not [i for i in validate(least([9]), catalog, CARDS) if i.level == "error"]


def test_validate_together_with_least(catalog):
    a, b = least(), least()
    a.port, b.port = 8188, 8189
    sel = Profile(name="S", port=8190, gpu_mode=GPU_SELECT, gpus=[ref(0)])
    issues = validate_together([a, b, sel], [])
    assert not [i for i in issues if "GPU" in i.message]


# -- launch script safety net ------------------------------------------------
def test_launch_script_unresolved_least(catalog):
    script = build_launch_script(least(), catalog)
    assert "--cuda-device" not in script.replace("(picked", "")
    assert "RCL_GPU_ARGS=()" in script
    assert "No card was picked" in script


def test_launch_script_resolved_is_ordinary_select(catalog):
    snap, _ = resolve_least_gpu(least(), CARDS, set())
    script = build_launch_script(snap, catalog)
    assert "GPU-1" in script and "RCL_GPU_ARGS=(--cuda-device" in script
    assert "No card was picked" not in script


# -- model -------------------------------------------------------------------
def test_mode_and_idle_round_trip():
    assert GPU_LEAST in GPU_MODES
    p = least([0, 2])
    p.idle_stop_minutes = 45
    q = Profile.from_dict(p.to_dict())
    assert q.gpu_mode == GPU_LEAST and [g.uuid for g in q.gpus] == ["GPU-0", "GPU-2"]
    assert q.idle_stop_minutes == 45


@pytest.mark.parametrize("raw, expected", [
    (None, 0), (0, 0), (-5, 0), (5000, 1440), (1440, 1440), ("x", 0), (True, 0), (12.9, 12),
    (float("nan"), 0),
])
def test_idle_stop_validation(raw, expected):
    data = Profile().to_dict()
    data["idle_stop_minutes"] = raw
    assert Profile.from_dict(data).idle_stop_minutes == expected


def test_old_config_loads():
    data = Profile().to_dict()
    del data["idle_stop_minutes"]
    p = Profile.from_dict(data)
    assert p.idle_stop_minutes == 0 and p.gpu_mode == GPU_AUTO
    assert Profile.from_dict({"gpu_mode": "bogus"}).gpu_mode == GPU_AUTO


# -- GpuSelector -------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_selector_least_mode_keeps_selection(qapp):
    sel = GpuSelector()
    p = Profile(gpu_mode=GPU_SELECT, gpus=[ref(0), ref(1)])
    sel.set_gpus(CARDS)
    sel.set_profile(p)
    changes = []
    sel.changed.connect(lambda: changes.append(1))

    sel._mode_buttons[GPU_LEAST].setChecked(True)
    assert p.gpu_mode == GPU_LEAST and changes
    assert [g.uuid for g in p.gpus] == ["GPU-0", "GPU-1"]
    assert sel._rows["GPU-2"]["check"].isEnabled()           # the list stays usable as "allowed"
    sel._rows["GPU-2"]["check"].setChecked(True)
    assert [g.uuid for g in p.gpus] == ["GPU-0", "GPU-1", "GPU-2"]

    sel._mode_buttons[GPU_SELECT].setChecked(True)
    assert p.gpu_mode == GPU_SELECT and len(p.gpus) == 3
    sel._mode_buttons[GPU_CPU].setChecked(True)
    assert not sel._rows["GPU-0"]["check"].isEnabled()
    sel._mode_buttons[GPU_LEAST].setChecked(True)
    assert len(p.gpus) == 3
    assert "any card" not in sel._hint.text()


def test_selector_least_hint_with_nothing_ticked(qapp):
    sel = GpuSelector()
    p = Profile(gpu_mode=GPU_LEAST)
    sel.set_gpus(CARDS)
    sel.set_profile(p)
    assert sel._mode_buttons[GPU_LEAST].isChecked()
    assert "any card" in sel._hint.text()
