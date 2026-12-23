"""Stage 2b B2: a loaded config's model type stays with the run (the headless classic form, webui.headless_form).

The rule for what to_config() writes (rules.written_arch): the loaded type while it is in force AND the path does not
already say it (the path's family only, rules.preset_arch); otherwise "auto", as before. So a preset path, or a Custom
path whose name tells the same family, writes auto exactly as before (the LoRA tester, the render recipe and the
same-settings hashes compare model_arch as raw text), and a Custom path that tells no family (or another one) writes
the type. Everything the page shows or keeps for a family follows the effective family (the type in force, else the
path's). The single-file fields never end the type: a file of another family is refused by the trainer (detect_arch).
The roll-backs (Open in Train's and Continue's Undo, a failed config upload) put back the type from before."""
import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import archs  # noqa: E402
from rulztrainer.app import rules  # noqa: E402
from rulztrainer.config import TrainConfig, family_named_in  # noqa: E402

CUSTOM = rules.CUSTOM
NO_FAMILY = "me/my-finetune"  # a Custom path whose name tells no family


def loaded(**fields) -> webui.Form:
    f = webui.headless_form()
    f.from_config(TrainConfig(**fields))
    f.rules.settle()
    return f


def switch(f: webui.Form, key: str, value) -> None:
    f.w[key].value = value
    f.rules.settle()


# ---- the rule
def test_written_arch_writes_the_type_only_where_the_path_does_not_say_it():
    assert rules.written_arch(("krea2", CUSTOM, NO_FAMILY), CUSTOM, NO_FAMILY) == "krea2"
    assert rules.written_arch(("krea2", CUSTOM, "krea/Krea-2-Raw"), CUSTOM, "krea/Krea-2-Raw") == "auto"
    preset = next(p for p, path in webui.MODEL_PRESETS.items() if path == "krea/Krea-2-Raw")
    assert rules.written_arch(("krea2", preset, ""), preset, "") == "auto"
    # a path that tells another family than the type: written (it differs)
    assert rules.written_arch(("qwen_image21", CUSTOM, "krea/Krea-2-Raw"), CUSTOM, "krea/Krea-2-Raw") == "qwen_image21"
    # not in force (the path typed away), none, an unknown type: auto
    assert rules.written_arch(("krea2", CUSTOM, NO_FAMILY), CUSTOM, NO_FAMILY + "2") == "auto"
    assert rules.written_arch(None, CUSTOM, NO_FAMILY) == "auto"
    assert rules.written_arch(("future_model", CUSTOM, NO_FAMILY), CUSTOM, NO_FAMILY) == "auto"


def test_a_custom_path_that_tells_no_family_writes_the_type_and_the_identity_preset_keeps_it():
    f = loaded(model_path=NO_FAMILY, model_arch="krea2", model_source="files",
               transformer_file="D:/models/krea2_raw_bf16.safetensors")
    assert f.to_config().model_arch == "krea2"
    switch(f, "preset_toggle", True)
    assert f.to_config().model_arch == "krea2" and f.effective_family() == "krea2"
    switch(f, "preset_toggle", False)
    assert f.to_config().model_arch == "krea2"
    # the file renamed: the type is written, so the file's name no longer decides the family
    switch(f, "transformer_file", "D:/models/my_model.safetensors")
    cfg = f.to_config()
    assert (cfg.model_arch, cfg.arch_name()) == ("krea2", "krea2")


def test_a_path_that_tells_the_family_writes_auto_and_the_whole_config_is_as_before():
    typed = loaded(model_path="krea/Krea-2-Raw", model_arch="krea2").to_config()
    plain = loaded(model_path="krea/Krea-2-Raw").to_config()
    assert typed.model_arch == "auto"
    assert typed.to_dict() == plain.to_dict()


def test_a_path_that_tells_another_family_writes_the_type():
    f = loaded(model_path="D:/models/krea2-merge", model_arch="qwen_image21")
    assert f.to_config().model_arch == "qwen_image21" and f.effective_family() == "qwen_image21"


def test_save_then_load_keeps_the_type():
    f = loaded(model_path=NO_FAMILY, model_arch="wan22_5b", train_frames=17, sample_frames=17, probe_frames=9)
    saved = f.to_config()
    cfg, _, _ = TrainConfig.parse_report(saved.to_yaml(), "saved.yaml")
    g = webui.headless_form()
    g.from_config(cfg)
    g.rules.settle()
    again = g.to_config()
    assert again.model_arch == "wan22_5b" and (again.train_frames, again.sample_frames) == (17, 17)
    assert again.to_dict() == saved.to_dict()


def test_the_path_typed_away_writes_auto_and_typed_back_the_type():
    f = loaded(model_path=NO_FAMILY, model_arch="krea2")
    switch(f, "model_path", NO_FAMILY + "2")
    assert f.to_config().model_arch == "auto" and f.effective_family() == "moss_image"
    switch(f, "model_path", NO_FAMILY)
    assert f.to_config().model_arch == "krea2" and f.effective_family() == "krea2"


def test_an_unknown_type_is_never_written():
    """A type this version lacks (kept as the engine holds it, e.g. from a newer version's saved page) is never in
    force, so never written. (A config that names one cannot be loaded at all: from_config refuses it, as before.)"""
    f = loaded(model_path=NO_FAMILY)
    f.explicit_arch = ("future_model", CUSTOM, NO_FAMILY)
    assert f.effective_family() == "moss_image" and f.to_config().model_arch == "auto"


# ---- what follows the effective family
def test_the_blocks_and_the_current_family_follow_the_type():
    f = loaded(model_path=NO_FAMILY, model_arch="krea2")
    assert f.rules.n_blocks() == rules.N_BLOCKS["krea2"] and f.current_family() == "krea2"
    assert loaded(model_path=NO_FAMILY, model_arch="anima").rules.n_blocks() == 28
    # Anima 2.9B: the 40-block name rule stays on the path's name
    assert loaded(model_path="me/ft-2.9b", model_arch="anima").rules.n_blocks() == 40
    assert rules.family_blocks(CUSTOM, NO_FAMILY) == rules.N_BLOCKS["moss_image"]  # (no family given: the path's)
    assert rules.family_blocks(CUSTOM, NO_FAMILY, "krea2") == rules.N_BLOCKS["krea2"]


def test_the_sample_pictures_of_a_loaded_type_are_kept():
    """The start / end pictures (Wan 2.2 I2V-A14B, MiniMax H3's FL2VA base) follow the type: before B2 the path's
    family (MOSS-Image) dropped them from the config."""
    f = loaded(model_path=NO_FAMILY, model_arch="wan22_14b_i2v", sample_start_images=["D:/a.png"])
    assert f.to_config().sample_start_images == ["D:/a.png"]
    f = loaded(model_path=NO_FAMILY, model_arch="minimax_h3", sample_start_images=["D:/a.png"],
               sample_end_images=["D:/b.png"])
    cfg = f.to_config()
    assert (cfg.sample_start_images, cfg.sample_end_images) == (["D:/a.png"], ["D:/b.png"])


def test_the_visibility_family_is_the_effective_one_when_given():
    values = {"model_preset": CUSTOM, "model_path": NO_FAMILY}
    assert rules.visibility_family(values) == "moss_image"
    assert rules.visibility_family(values, "krea2") == "krea2"
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25")
    assert rules.model_state(f.rules).family == "ltx25"
    assert rules.visible("audio_loss_weight", f.snapshot(), f.effective_family())


# ---- D3: the single-file fields never end the type
@pytest.fixture
def header_from_name(monkeypatch):
    """A single file's header, told by its name (no real file on disk)."""
    monkeypatch.setattr(archs, "arch_from_transformer_file",
                        lambda path: family_named_in(str(path)) if str(path).endswith(".safetensors") else None)


@pytest.mark.parametrize("name, refused", [
    ("moss_image_base_bf16", "moss_image"), ("krea2_raw_bf16", None), ("krea2_turbo_fp8", None), ("my_model", None),
    ("qwen_image_2.1_bf16", "qwen_image21")])
def test_a_single_file_keeps_the_type_and_another_familys_file_is_refused_by_the_trainer(header_from_name, name,
                                                                                         refused):
    f = loaded(model_path=NO_FAMILY, model_arch="krea2", model_source="files",
               transformer_file="D:/models/krea2_raw_bf16.safetensors")
    switch(f, "transformer_file", f"D:/models/{name}.safetensors")
    cfg = f.to_config()
    assert (cfg.model_arch, f.effective_family(), cfg.arch_name()) == ("krea2", "krea2", "krea2")
    if refused is None:
        assert archs.detect_arch(cfg, None).name == "krea2"
    else:
        with pytest.raises(ValueError) as e:
            archs.detect_arch(cfg, None)
        assert str(e.value) == f"model_arch is 'krea2' but D:/models/{name}.safetensors holds a {refused} model"


def test_the_model_source_switched_keeps_the_type():
    f = loaded(model_path=NO_FAMILY, model_arch="krea2", model_source="files",
               transformer_file="D:/models/krea2_raw_bf16.safetensors")
    switch(f, "model_source", rules.HF_SOURCE)
    assert f.to_config().model_arch == "krea2"
    switch(f, "model_source", rules.FILE_SOURCE)
    assert f.to_config().model_arch == "krea2"


# ---- D4: the roll-backs put back the type from before
def test_undo_after_opening_a_record_of_the_same_path_puts_the_earlier_type_back():
    """ltx25 loaded on a path that tells no family, a krea2 record of the same path opened, Undo (Open in Train's and
    Continue's put_back): to_config() writes ltx25 with LTX-2.5's values. Before B2 the opened type stayed in force on
    the restored fields (Krea 2 over LTX-2.5's values)."""
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25")
    ltx = f.to_config()
    assert ltx.model_arch == "ltx25" and any(t.startswith("audio_") for t in ltx.resolved_lora_targets())
    before, base, arch = f.snapshot(), f.__dict__.get("_base"), f.explicit_arch
    f.from_config(TrainConfig(model_path=NO_FAMILY, model_arch="krea2", job_name="opened"))
    f.rules.settle()
    assert f.to_config().model_arch == "krea2"
    f.roll_back(before, arch, base=base)
    f.rules.settle()
    back = f.to_config()
    assert back.model_arch == "ltx25" and f.effective_family() == "ltx25"
    assert back.to_dict() == ltx.to_dict()


def test_a_failed_upload_rolled_back_puts_the_earlier_type_back():
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25")
    ltx = f.to_config()
    before, arch = f.snapshot(), f.explicit_arch
    real = f.sync_video_data_preset

    def broken(*a, **k):
        raise ValueError("simulated")

    f.sync_video_data_preset = broken  # (from_config raises after it set the opened type)
    with pytest.raises(ValueError):
        f.from_config(TrainConfig(model_path="D:/runs/other", model_arch="krea2", job_name="uploaded"))
    f.sync_video_data_preset = real
    assert not f.in_load()  # (the load's scope ended though it failed)
    f.roll_back(before, arch)
    f.rules.settle()
    assert f.to_config().model_arch == "ltx25" and f.to_config().model_path == ltx.model_path


def test_a_roll_back_puts_the_settings_without_a_field_back_before_the_restore():
    """Form.roll_back sets _base (the loaded settings the page has no field for) inside its scope and before the
    restore, so the restore's change handlers and the end listeners (the Wizard's refresh) read to_config() with the
    earlier config's, never the opened one's."""
    f = loaded(model_path=NO_FAMILY, model_arch="krea2", hull_clip=3.0, job_name="a")
    assert f.to_config().hull_clip == 3.0
    before, base, arch = f.snapshot(), f.__dict__.get("_base"), f.explicit_arch
    f.from_config(TrainConfig(model_path=NO_FAMILY, model_arch="krea2", hull_clip=5.0, job_name="b"))
    f.rules.settle()
    assert f.to_config().hull_clip == 5.0
    seen = []
    f.load_end_listeners.append(lambda: seen.append(("end", f.to_config().hull_clip)))
    f.w["job_name"].on_value_change(lambda _: seen.append(("job_name", f.to_config().hull_clip)))
    f.roll_back(before, arch, base=base)
    f.rules.settle()
    assert ("end", 3.0) in seen and ("job_name", 3.0) in seen, seen
    assert all(v == 3.0 for _, v in seen), seen
    assert f.to_config().hull_clip == 3.0


# ---- stage 2b B4: Form.load_with_undo, the one load with a roll-back of Load, upload, Continue and Open in Train
def test_load_with_undo_returns_the_roll_back_for_the_undo_button():
    """A load that works: the opened config is in, and the returned function puts back the values, the type, the
    loaded settings without a field and to_config() from before (Open in Train's and Continue's Undo)."""
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25", hull_clip=3.0, job_name="a")
    was = f.to_config().to_dict()
    undo = f.load_with_undo(TrainConfig(model_path=NO_FAMILY, model_arch="krea2", hull_clip=9.0, job_name="b"))
    f.rules.settle()
    assert (f.to_config().model_arch, f.to_config().hull_clip) == ("krea2", 9.0)
    undo()
    f.rules.settle()
    assert f.to_config().to_dict() == was and f.effective_family() == "ltx25"


@pytest.mark.parametrize("earlier", [True, False])
def test_load_with_undo_rolls_a_failed_load_back_and_raises(earlier):
    """from_config fails after it set the opened model (lora_rank text, inside its widget loop): the error is raised
    again after the roll-back; the values, to_config(), the type and _base (the earlier load's, or none) are those
    from before."""
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25", hull_clip=3.0) if earlier else webui.headless_form()
    before, was, base = f.snapshot(), f.to_config().to_dict(), f.__dict__.get("_base")
    seen = []
    real = f.roll_back
    f.roll_back = lambda *a, **k: (seen.append(f.w["model_path"].value), real(*a, **k))
    with pytest.raises(ValueError):
        f.load_with_undo(TrainConfig(model_path="ideogram-ai/ideogram-4-fp8", model_arch="krea2", lora_rank="abc"))
    f.rules.settle()
    assert seen == ["ideogram-ai/ideogram-4-fp8"]  # (the model had changed when it was rolled back)
    assert f.snapshot() == before and f.to_config().to_dict() == was and not f.in_load()
    assert (f.__dict__.get("_base") is None) is (base is None)
    if earlier:
        assert f.__dict__["_base"].hull_clip == 3.0 and f.__dict__["_base"] is not base  # (the copy taken before)


def test_load_with_undo_runs_each_undo_keeper_after_the_roll_back():
    """The pairs registered in undo_keepers (the setup Wizard's record on the page): take() with the snapshot, and
    put_back(what it took) after the roll-back's load scope has ended, on a failed load and on the returned Undo."""
    f = loaded(model_path=NO_FAMILY, model_arch="ltx25")
    calls = []
    f.undo_keepers = [(lambda: "taken", lambda kept: calls.append((kept, f.in_load())))]
    undo = f.load_with_undo(TrainConfig(model_path=NO_FAMILY, model_arch="krea2"))
    assert calls == []
    undo()
    assert calls == [("taken", False)]
    with pytest.raises(ValueError):
        f.load_with_undo(TrainConfig(model_path=NO_FAMILY, lora_rank="abc"))
    assert calls == [("taken", False), ("taken", False)]


def test_a_keeper_that_raises_leaves_the_loads_error_and_the_other_keepers_run():
    """B4 fix 1: a put_back that raises in a failed load's roll-back: the load's own error is raised (the message
    names it), the roll-back's is reported (rules._report), and every other keeper still runs; on the Undo, every
    keeper runs and the first error is raised."""
    from rulztrainer.app import rules as form_rules

    f = loaded(model_path=NO_FAMILY, model_arch="ltx25", hull_clip=3.0)
    before, calls, reported = f.snapshot(), [], []

    def broken(kept):
        calls.append(("broken", kept))
        raise RuntimeError("the keeper broke")

    f.undo_keepers = [(lambda: 1, broken), (lambda: 2, lambda kept: calls.append(("second", kept)))]
    form_rules.ERROR_SINKS.append(reported.append)
    try:
        with pytest.raises(ValueError, match="abc"):
            f.load_with_undo(TrainConfig(model_path="ideogram-ai/ideogram-4-fp8", lora_rank="abc"))
    finally:
        form_rules.ERROR_SINKS.remove(reported.append)
    f.rules.settle()
    assert calls == [("broken", 1), ("second", 2)]
    assert [str(e) for e in reported] == ["the keeper broke"]
    assert f.snapshot() == before and not f.in_load()
    undo = f.load_with_undo(TrainConfig(model_path=NO_FAMILY, model_arch="krea2"))
    with pytest.raises(RuntimeError, match="the keeper broke"):
        undo()
    f.rules.settle()
    assert calls[2:] == [("broken", 1), ("second", 2)] and f.snapshot() == before


def test_every_roll_back_error_is_reported_and_a_failing_sink_never_replaces_the_loads_error():
    """B4, Codex's second look: two keepers that raise are both reported (not only the first), and an error sink that
    raises itself does not put its error in place of the load's."""
    from rulztrainer.app import rules as form_rules

    f = loaded(model_path=NO_FAMILY, model_arch="ltx25", hull_clip=3.0)
    before, reported = f.snapshot(), []

    def broken(text):
        def put_back(kept):
            raise RuntimeError(text)
        return put_back

    def sink_that_breaks(e):
        raise OSError("the log is gone")

    f.undo_keepers = [(lambda: 1, broken("first keeper")), (lambda: 2, broken("second keeper"))]
    # (rules._report calls the sinks in order: the one that collects first, then the one that raises)
    form_rules.ERROR_SINKS.extend([reported.append, sink_that_breaks])
    try:
        with pytest.raises(ValueError, match="abc"):
            f.load_with_undo(TrainConfig(model_path="ideogram-ai/ideogram-4-fp8", lora_rank="abc"))
    finally:
        form_rules.ERROR_SINKS.remove(sink_that_breaks)
        form_rules.ERROR_SINKS.remove(reported.append)
    f.rules.settle()
    assert sorted(str(e) for e in reported) == ["first keeper", "second keeper"], reported
    assert f.snapshot() == before and not f.in_load()


@pytest.mark.parametrize("path", ["D:/models/Z-Image", "D:/models/Anima", "D:/models/LTX-2.5", "D:/models/LTX-2.3",
                                  "D:/models/Wan2.2-TI2V-5B", "D:/models/Wan2.2-T2V-A14B", "D:/models/Wan2.2-I2V-A14B",
                                  "D:/models/FLUX.2-klein-base-4B"])
def test_known_limit_a_neutral_single_file_name_hides_the_paths_family_and_auto_is_still_written(path):
    """KNOWN LIMIT, an older fault of TrainConfig.arch_name() (not B2's; pinned, not fixed): it reads the model path
    and the single file as one text, and these families are told by the last path part only (of FLUX.2 Klein only the
    4B-or-9B choice is: it reads as the 9B), so a neutral file name (my_model.safetensors) hides the path's family
    from it. written_arch compares the type with the path's family (preset_arch), which the path tells: auto is
    written, as for the same load without the type, and the page's family is the path's in both. The two configs
    still differ where from_config takes a family's values from the LOADED
    config's arch_name() (the quant options, the default LoRA targets): the typed config names its family, the plain
    one reads MOSS-Image (Klein 9B for the 4B). That is the same before B2 (measured on a copy of 36e4eaa2's code) and
    is the same older fault; pinned key by key, so a change shows."""
    family = rules.preset_arch(CUSTOM, path)
    assert family in {"zimage", "anima", "ltx25", "ltx2", "wan22_5b", "wan22_14b", "wan22_14b_i2v", "flux2_klein4b"}
    fields = dict(model_path=path, model_source="files", transformer_file="D:/models/my_model.safetensors")
    f_typed, f_plain = loaded(**fields, model_arch=family), loaded(**fields)
    typed, plain = f_typed.to_config(), f_plain.to_config()
    assert typed.model_arch == plain.model_arch == "auto"
    assert typed.arch_name() == plain.arch_name() == ("flux2_klein" if family == "flux2_klein4b" else "moss_image")
    assert f_typed.effective_family() == f_plain.effective_family() == family
    differ = {k for k, v in typed.to_dict().items() if plain.to_dict()[k] != v}
    assert differ == KNOWN_LIMIT_DIFFER[family], sorted(differ)


# (the download format selects the family has no default file in stay empty on the page, but to_config now saves their
# default, not null: they no longer differ between the typed and the plain config)
KNOWN_LIMIT_DIFFER = {"zimage": set(), "anima": set(), "ltx25": {"lora_targets"}, "ltx2": {"lora_targets"},
                      "wan22_5b": set(), "wan22_14b": set(), "wan22_14b_i2v": set(), "flux2_klein4b": set()}


def test_the_load_scope_runs_its_end_listeners_once_and_reports_errors():
    f = webui.headless_form()
    heard, reported = [], []
    f.load_end_listeners += [lambda: 1 / 0, lambda: heard.append(f.in_load())]
    rules.ERROR_SINKS.append(reported.append)
    try:
        with f.load_scope():
            with f.load_scope():
                assert f.in_load()
            assert heard == []
        f.from_config(TrainConfig())
    finally:
        rules.ERROR_SINKS.remove(reported.append)
    assert heard == [False, False] and len(reported) == 2


# ---- D6: a consistent config of each family on a Custom path brings no review error its preset path does not
def _review_errors(cfg: TrainConfig) -> set[str]:
    return {text.replace(cfg.model_path, "<path>") for kind, text in webui.review_issues(cfg, "character", None, 1)
            if kind == "error"}


@pytest.mark.parametrize("preset", sorted({next(p for p in webui.MODEL_PRESETS if rules.preset_arch(p) == fam)
                                           for fam in {rules.preset_arch(p) for p in webui.MODEL_PRESETS}}))
@pytest.mark.parametrize("hf", [True, False])
def test_a_custom_path_brings_no_review_error_the_preset_path_does_not(preset, hf):
    """From Hugging Face: none. On the preset's own source (single files where it has them) the one extra error is the
    repo id of one's own with no file set, refused for any model with or without a type (MOSS-Image's own, auto,
    alike), which is not the type's to answer for."""
    family = rules.preset_arch(preset)
    f = webui.headless_form()
    switch(f, "model_preset", preset)
    if hf and f.w["model_source"].value != rules.HF_SOURCE:
        switch(f, "model_source", rules.HF_SOURCE)
    on_preset = f.to_config()
    record = dataclasses.replace(on_preset, model_arch=family)  # (record-shaped: the trainer names the family)
    custom = loaded(**{**record.to_dict(), "model_path": NO_FAMILY}).to_config()
    assert custom.model_arch == (family if family != "moss_image" else "auto")
    assert custom.arch_name() == family
    new = _review_errors(custom) - _review_errors(on_preset)
    if not hf and custom.model_source != rules.HF_SOURCE:
        new.discard("No single-file download for <path>: pick one of the listed models, set the diffusion model file, "
                    "or use the Hugging Face source")
    assert not new, (family, sorted(new))
