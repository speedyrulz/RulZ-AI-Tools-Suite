"""A config file that names a choice the page does not list (optimizer: prodigy, lr_scheduler: weird, ...): the setting
goes back to what the page holds without the file, the owner is told once per setting, and nothing holds None where a
choice belongs (the Wizard's refresh and the review panel raised "'NoneType' object has no attribute 'lower'" on an
empty Optimizer select). The classic Load / upload (Form.load_with_undo on the headless form, as
test_config_files_classic.py's real page runs it) and the new UI's draft/load (as test_app_train_routes.py drives it)
share the one rule in Form._load_config."""
import dataclasses
import os
import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient  # noqa: F401  (the route fixture below needs it importable)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import config as config_module  # noqa: E402
from rulztrainer.app import configfiles  # noqa: E402
from rulztrainer.config import TrainConfig, effective_optimizer  # noqa: E402
from test_app_train_routes import Train  # noqa: E402, F401  (the app the route tests build)

OPTIMIZER_NOTICE = "Optimizer: prodigy is not one this version has; set to adamw8bit."


def config_text(**fields) -> str:
    return yaml.safe_dump({**TrainConfig(job_name="from_file").to_dict(), **fields}, sort_keys=False)


def classic_load(text: str, name: str = "mine.yaml"):
    """What the classic page's upload does: parse the file, load_with_undo on the form, the sentence."""
    form = webui.headless_form()
    cfg, missing, unknown = TrainConfig.parse_report(text, name)
    form.load_with_undo(cfg)
    return form, configfiles.loaded_message("upload", name, cfg, missing, unknown)


def warnings(form) -> list[str]:
    return [m for m, kw in form.notices if kw.get("type") == "warning"]


# ---------------------------------------------------------------- the classic page's Load / upload

def test_classic_load_puts_an_unlisted_optimizer_back_and_says_so_once():
    form, done = classic_load(config_text(optimizer="prodigy"))
    assert form.w["optimizer"].value == "adamw8bit"
    assert warnings(form) == [OPTIMIZER_NOTICE]
    assert done["message"] == "Loaded mine.yaml"  # (the sentence is the load's; the notice is the page's)
    assert form.to_config().optimizer == "adamw8bit"
    assert form._base.optimizer == "adamw8bit"  # (the loaded config follows the form: nothing outside the list kept)


def test_a_listed_optimizer_loads_as_it_was_with_no_notice():
    form, _ = classic_load(config_text(optimizer="prodigyplus"))
    assert form.w["optimizer"].value == "prodigyplus" and warnings(form) == []


def test_a_default_config_and_the_example_load_without_a_notice():
    for cfg in (TrainConfig(), TrainConfig.load(str(ROOT / "configs" / "example.yaml"))):
        form = webui.headless_form()
        form.load_with_undo(cfg)
        assert form.notices == [], form.notices


def test_the_wizard_refresh_and_the_review_no_longer_raise_on_the_loaded_form():
    """The faults the empty select caused: config.effective_optimizer (the Wizard's alpha_lr_note) and validate() (the
    review panel) on what the form reads back after the load."""
    form, _ = classic_load(config_text(optimizer="prodigy"))
    cfg = form.to_config()
    assert effective_optimizer(cfg)[0] == "adamw8bit"
    differing = dataclasses.replace(cfg, lora_alpha=float(cfg.lora_rank) * 2)  # (the Wizard's note needs alpha != rank)
    note = config_module.alpha_lr_note(differing, None)
    assert note is not None and isinstance(note[0], str)
    try:
        cfg.validate()  # (the review panel: it may refuse the empty form's datasets, never a None)
    except ValueError as e:
        assert "NoneType" not in str(e) and "optimizer" not in str(e)


def test_the_run_itself_still_refuses_the_value_the_file_named():
    """The file is not changed and the run would refuse prodigy: what the load did is the page's own value."""
    cfg, _missing, _unknown = TrainConfig.parse_report(config_text(optimizer="prodigy"), "mine.yaml")
    with pytest.raises(ValueError):
        cfg.validate()


def test_the_undo_of_such_a_load_puts_back_what_the_page_held_before():
    form, _ = classic_load(config_text(optimizer="adafactor"))
    cfg, _m, _u = TrainConfig.parse_report(config_text(optimizer="prodigy"), "mine.yaml")
    form.load_with_undo(cfg)()  # (the load, then its Undo)
    assert form.w["optimizer"].value == "adafactor"


def single_choices(form) -> list[str]:
    """Every control of the classic form that holds one of a list of options and that a config field fills."""
    fields = set(TrainConfig.__dataclass_fields__)
    out = []
    for key, widget in form.w.items():
        options = getattr(widget, "options", None)
        if (options is not None and not getattr(widget, "multiple", False) and key in fields
                and key not in webui.MACHINE_CHOICES and key not in webui.QUANT_CHOICES
                and key not in ("model_source",)):
            out.append(key)
    return out


def test_every_choice_list_the_form_fills_from_a_config_is_put_back():
    keys = single_choices(webui.headless_form())
    assert {"optimizer", "lr_scheduler", "network_type", "transformer_quant", "text_encoder_quant", "loss_type",
            "timestep_sampling", "lora_save_dtype", "crop_augment", "body_backend"} <= set(keys)
    failures = []
    for key in keys:
        form = webui.headless_form()
        cfg = TrainConfig()
        setattr(cfg, key, "no_such_choice")
        try:
            form.load_with_undo(cfg)
        except Exception as e:  # noqa: BLE001
            failures.append((key, f"raised {type(e).__name__}: {e}"))
            continue
        shown = form.w[key].value
        if shown is None or shown == "no_such_choice":
            failures.append((key, "holds", shown))
        mine = [m for m in warnings(form) if "no_such_choice" in m]
        if len(mine) != 1:
            failures.append((key, "notices", warnings(form)))
    assert failures == []


def test_several_unlisted_choices_are_each_named_once():
    form, _ = classic_load(config_text(optimizer="prodigy", lr_scheduler="weird", network_type="zzz"))
    assert sorted(warnings(form)) == sorted([
        OPTIMIZER_NOTICE, "LR schedule: weird is not one this version has; set to constant.",
        "Adapter: zzz is not one this version has; set to LoRA."])


def test_a_gpu_this_computer_lacks_is_left_to_its_own_rule():
    """device / text_encoder_device name this computer's GPUs: a config of another computer names others as a matter
    of course, so these two never get the notice (and keep what the form did with them before)."""
    form, _ = classic_load(config_text(device="cuda:3"))
    assert not [m for m in warnings(form) if "cuda:3" in m]


@pytest.mark.parametrize("key, written, listed", [("optimizer", "AdaFactor", "adafactor"),
                                                  ("lr_scheduler", "Cosine", "cosine"),
                                                  ("network_type", "LoKr", "lokr")])
def test_a_choice_that_differs_only_in_case_is_the_listed_one_without_a_notice(key, written, listed):
    """TrainConfig.validate() compares the optimizer lower-cased, so `AdaFactor` is a good value: it becomes the listed
    spelling, nothing is said, and the loaded config has the listed spelling too. (At HEAD the select was empty.)"""
    form, _ = classic_load(config_text(**{key: written}))
    assert form.w[key].value == listed and warnings(form) == []
    assert getattr(form._base, key) == listed and getattr(form.to_config(), key) == listed


def load_family(preset_word: str | None = None, arch: str | None = None):
    name = next(k for k in webui.MODEL_PRESETS if (preset_word in k if preset_word else
                TrainConfig(model_path=webui.MODEL_PRESETS[k]).arch_name() == arch))
    cfg = TrainConfig(model_path=webui.MODEL_PRESETS[name])
    form = webui.headless_form()
    form.load_with_undo(cfg)
    return cfg, form


@pytest.mark.parametrize("word, arch, empty", [("T2V-A14B", "wan22_14b", ["model_file_quant"]),
                                               (None, "ltx2", ["model_file_quant", "text_encoder_file_quant"])])
def test_the_download_format_selects_are_left_as_before_for_a_family_without_the_default(word, arch, empty):
    """tests/golden/model_rules.json records that after a Load these two selects end empty for such families: they are
    no part of the unlisted-choice rule (no replacement, no notice, the loaded config untouched)."""
    cfg, form = load_family(word, arch)
    assert cfg.arch_name() == arch and cfg.model_file_quant == cfg.text_encoder_file_quant == "int8_convrot"
    for key in empty:
        assert form.w[key].value is None and getattr(form._base, key) == "int8_convrot"
    assert warnings(form) == []


# ---------------------------------------------------------------- the new UI's draft/load

@pytest.fixture
def train(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return Train(tmp_path)


def test_draft_load_of_a_file_puts_the_optimizer_back_and_says_so(train, tmp_path):
    p = tmp_path / "prodigy.yaml"
    p.write_text(config_text(optimizer="prodigy"), encoding="utf-8")
    out = train.post("/draft/load", path=str(p)).json()
    assert out["draft"]["values"]["optimizer"] == "adamw8bit"
    assert out["draft"]["notices"] == [{"type": "warning", "message": OPTIMIZER_NOTICE}]
    assert out["loaded"]["message"] == f"Loaded {p}"  # (the file was complete: nothing appended)
    cfg = train.ui.draft().config()
    assert cfg.optimizer == "adamw8bit" and effective_optimizer(cfg)[0] == "adamw8bit"
    assert train.get()["values"]["optimizer"] == "adamw8bit"
    assert [m for m in train.get()["notices"] if "Optimizer" in m["message"]] == []  # (told once, with the load)


def test_draft_load_of_an_upload_does_the_same(train):
    out = train.post("/draft/load", name="mine.yaml", text=config_text(optimizer="prodigy", lr_scheduler="weird")).json()
    assert out["draft"]["values"]["optimizer"] == "adamw8bit" and out["draft"]["values"]["lr_scheduler"] == "constant"
    assert sorted(n["message"] for n in out["draft"]["notices"]) == sorted(
        [OPTIMIZER_NOTICE, "LR schedule: weird is not one this version has; set to constant."])
    assert train.ui.draft().config().lr_scheduler == "constant"


def test_draft_load_keeps_a_listed_optimizer_and_says_nothing(train):
    out = train.post("/draft/load", name="mine.yaml", text=config_text(optimizer="prodigyplus")).json()
    assert out["draft"]["values"]["optimizer"] == "prodigyplus" and out["draft"]["notices"] == []


def test_draft_saved_after_such_a_load_holds_the_page_value(train, tmp_path):
    """The saved settings (draft file, and the config a Save writes) never hold prodigy."""
    train.post("/draft/load", name="mine.yaml", text=config_text(optimizer="prodigy"))
    saved = tmp_path / "out.yaml"
    r = train.post("/draft/save", path=str(saved))
    assert r.status_code == 200, r.text
    assert yaml.safe_load(saved.read_text(encoding="utf-8"))["optimizer"] == "adamw8bit"
    assert "prodigy\"" not in (tmp_path / ".webui_draft.json").read_text(encoding="utf-8")
    assert os.path.exists(tmp_path / ".webui_draft.json")
