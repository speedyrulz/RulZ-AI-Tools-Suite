"""The classic Train tab's Model rules, recorded on the real page: what happens to the form when a user picks another
model, changes the turbo mode or the optimizer, loads a config or reloads the page.

It builds the page headless with NiceGUI's user simulation (no browser, no GPU), runs SCENARIOS on it and either
writes the recording (--write: tests/golden/model_rules.json, or --out PATH) or compares with it (--check: a readable
difference per scenario step, exit 1 on any). tests/test_model_rules_golden.py runs --check.

"fresh" is a fresh page: to_config() where it differs from TrainConfig(), the settings the model restricts
(family_limited), what is greyed out, and the choices of the restricted settings and the two download format selects.
Per step it records, after the page has settled (read twice, equal), what differs from the fresh page:
- cfg: to_config().to_dict() (or the error to_config raised)
- snapshot: the widgets' raw values (Form.snapshot()), the download formats among them, except a value cfg already
  shows under the same name
- family_limited: the settings the model restricts now; limited_enabled: those of them left enabled (only their
  choices are cut; the others are greyed out)
- disabled, enabled: any other setting greyed out, or no longer greyed out (those restricted before the step, the
  prodigyplus locks)
- options: the choices of any setting (the download formats among them)
- notices: the ui.notify messages (type, text; the settings a "... reset: not available for" message names sorted,
  as they come in a set's order); errors: what a change handler raised (NiceGUI logs it and carries on)
- changed_by_reload (reload steps): the values the reloaded page holds that the page before it did not

A user's change is a widget's .value set inside the page's client: the same path NiceGUI's own User.click / type take,
and the one every on_value_change handler hangs on. Numbers are set as floats, as the browser's change event sends
them. The "both_paths" scenario runs once that way and once through NiceGUI's User API, and records a failure if the
two differ. A change the user could not make (a control greyed out or hidden, a value not in its list) is a failure
too, and so is a step that changes nothing (the value is already there).

Machine-dependent widgets (EXCLUDED, EXCLUDED_OPTIONS) are left out; every state file the page reads or writes is
redirected into a temporary folder. An intended change to the model rules: run
`python tests/golden/record_model_rules.py --write` and review the golden's diff in the PR.

--headless runs the same scenarios on the headless form instead (webui.headless_form(): the same Form and rules engine
over rules.Control stand-ins, no page, no NiceGUI user simulation); --check --headless compares it with the same
golden. A reload there is snapshot(), the loaded config (base_state()) and the rules engine's page_state() -> JSON (as
persist() writes them) -> a new headless form -> restore_base(), restore(), then restore_page_state(), as the page's
restore_page does; the Advanced switch is the
engine's `advanced` state there (the page sets it from its switch). The "both_paths" scenario runs once (there is no
browser for its User API run).

The scenarios marked "added in 4.74.0" were recorded on the code before the rules engine took Alpha-follows-Rank, the
Identity preset switch and Split the region sweeps' greying over (the older steps came out byte for byte the same);
"prodigyplus_reload" was recorded first on the code before the engine's page state kept the values prodigyplus holds
(the user's values came back only after that fix: the two steps that leave prodigyplus after a reload changed).
"load_reload" (added in 4.74.1) was recorded first on the code before the page saved the loaded config with the form
(after its first reload the loaded settings without a field fell back to their defaults). "save_path_reload" (added in
4.74.2) records the wizard's Save as path over reloads; the page's Save as follows the job name only from the wizard's
review, which a page that never opened that step does not run, so the rename after a reload is checked by
tests/test_webui_form_state.py on the headless form. "reload_flags", "explicit_arch_reload" and "finetune_load" (added
in phase 3) were recorded first on the code before the fixes they show (a reload kept nothing the model rules set by
themselves; a load or reload ran the fine-tune rule); with them came the fresh page's own limits (every step on the
default model gained them, every other one the settings that model greys out and the step's does not), the settings'
labels in a reset notice, and a recorder failure for a control that lists a choice twice.

--dump-controls writes rulztrainer/app/form_controls.json, the control spec the headless form is built from: every
Form.w and Form.extras key of the fresh classic page in order (kind, value, choices, greyed out) and the rules
engine's wiring in the order the page made it. The real-page run checks the page against that file every time (the
check is not part of the recording) and fails with the command to regenerate it."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2]  # apps/RulzTrainer
GOLDEN = Path(__file__).resolve().with_name("model_rules.json")
REGENERATE = ("An intended change to the model rules: run `python tests/golden/record_model_rules.py --write` and "
              "review the golden's diff in the PR.")
SPEC = APP / "rulztrainer" / "app" / "form_controls.json"
REGENERATE_SPEC = ("The classic page's controls changed: run `python tests/golden/record_model_rules.py "
                   "--dump-controls` and review the diff of rulztrainer/app/form_controls.json in the PR.")

# widgets whose value or choices depend on the machine, not on the rules (left out of every record)
EXCLUDED = {
    "device": "the Training GPU select holds this machine's GPUs (cpu without one; CUDA_VISIBLE_DEVICES=-1 here)",
}
EXCLUDED_OPTIONS = {
    "text_encoder_device": "auto, this machine's GPUs, then cpu (each once)",
}
LOOPS = ("outbox loop", "refresh bindings")  # NiceGUI's own tasks that run as long as a page or the app
QUANT = ("model_file_quant", "text_encoder_file_quant")

# ---------------------------------------------------------------- the scenarios
# A scenario starts on a fresh page; each step is one user action, recorded after it. Actions:
#   ("set", key, value)    a user's change of the form widget `key` (Form.w)
#   ("extra", key, value)  a user's change of a page control that is not a setting (Form.extras: the Training data menu)
#   ("type", key, text)    `text` typed into a text box one character at a time (each keystroke a change)
#   ("load", {field: value})  a config loaded into the form (Load / Upload: Form.from_config of TrainConfig(**fields))
#   ("reload",)            the page opened again: it restores what its last persist() saved, as a browser reload does
#   ("advanced", on)       the Train tab's Advanced switch turned on or off (the wizard's own is bound to it); on the
#                          headless form, the rules engine's `advanced` state, which the page sets from that switch
#   ("tick", path, on)     a person's click on a dataset's tick in the Train tab's list (its row added first when the
#                          list lacks it): the browser's own event, which a value set by the program never sends; on
#                          the headless form, its datasets control's user_tick(path, on)
CUSTOM = "Custom path / repo id"
HF = "Hugging Face repo / diffusers folder"
FILES = "Single safetensors files (ComfyUI)"
KREA_TURBO = "loras/krea2_turbo_lora_rank_64_bf16.safetensors"
FIBO_TURBO = "loras/fibo_2.0_turbo_lora_avg_rank_270_bf16.safetensors"
WAN_TURBO = "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/{}_noise_model.safetensors"


def preset(name):
    return ("set", "model_preset", name)


def turbo(name, *modes):
    return [preset(name)] + [("set", "turbo_mode", m) for m in modes]


SCENARIOS: list[tuple[str, list[tuple]]] = [
    # every preset reached by a switch, each one from another family (MOSS-Image-SFT: a variant of the fresh page's
    # MOSS-Image-Base)
    ("all_presets", [preset(p) for p in (
        "MOSS-Image-SFT", "FIBO-2.0-dev", "Wan 2.2 TI2V-5B", "Krea-2-Turbo", "LTX-2.3", "Qwen-Image-2.1-Turbo",
        "MiniMax-H3-FL2VA", "FLUX-3-Klein-Base", "PAN-2", "FLUX-2-Klein-9B", "Wan 2.2 I2V-A14B", "FLUX-2-Klein-4B-Base",
        "LTX-2.5", "Z-Image-Turbo", "MiniMax-H3-Ref2VA", "Anima", "Wan 2.2 T2V-A14B", "Ideogram-4", "Ideogram-4.6", "P-H3-Image",
        "MiniMax-H3-Image", "SDXL-Base-1.0", "FIBO-2.0-edit-turbo", "Krea-2-Raw", "Qwen-Image-2.1", "FLUX-3-Klein",
        "FLUX-2-Klein-9B-Base", "FLUX-2-Klein-4B", "Z-Image", "Anima-2.9B", "MOSS-Image-Base")]),
    # variants of one family keep the user's targets and sample steps; another family does not
    ("same_family_variants", [
        ("set", "target_q", False), preset("MOSS-Image-SFT"), preset("Krea-2-Raw"),
        ("set", "target_text_fusion", False), ("set", "sample_steps", 10), preset("Krea-2-Turbo"), preset("Krea-2-Raw"),
        preset("Qwen-Image-2.1"), preset("Qwen-Image-2.1-Turbo"), preset("FIBO-2.0-edit-turbo"), preset("FIBO-2.0-dev"),
        preset("FLUX-3-Klein"), preset("FLUX-3-Klein-Base"), preset("FLUX-2-Klein-9B-Base"), preset("FLUX-2-Klein-9B"),
        preset("FLUX-2-Klein-4B-Base"), preset("FLUX-2-Klein-4B"), preset("Z-Image"), preset("Z-Image-Turbo"),
        preset("Anima-2.9B"), preset("Anima"), preset("MiniMax-H3-Ref2VA"), preset("MiniMax-H3-FL2VA")]),
    # Ideogram 4 starts with turbo none and gives auto back on leaving; the user's auto stays; a reload in between
    ("ideogram_krea_turbo", [
        preset("Ideogram-4"), preset("Krea-2-Raw"), preset("Ideogram-4"), ("set", "turbo_mode", "auto"),
        preset("Krea-2-Raw"), preset("Ideogram-4"), ("reload",), preset("Krea-2-Raw"), preset("Ideogram-4")]),
    # Ideogram 4.6 has no turbo LoRA (turbo_mode stays auto and attaches nothing), samples 12 steps at CFG 1, and moving
    # between it, Ideogram 4 and another family moves the sample defaults along
    ("ideogram46_switches", [
        preset("Ideogram-4.6"), preset("Ideogram-4"), preset("Ideogram-4.6"), preset("Krea-2-Raw"),
        preset("Ideogram-4.6"), ("reload",), preset("Ideogram-4")]),
    # LTX-2.5 reads Hugging Face only: it moves the model source there and back; the user's choice stays; a reload in
    # between (it moves them back after it too: in phase 3 the step that put single files back by hand after the reload
    # went); a Custom path typed (through LTX-2.3 on the way) and pasted, from single files
    ("ltx25_source_custom", [
        preset("LTX-2.5"), preset("MOSS-Image-Base"), preset("LTX-2.5"), preset("Krea-2-Raw"),
        ("set", "model_source", HF), preset("LTX-2.5"), preset("MOSS-Image-Base"), ("set", "model_source", FILES),
        preset("LTX-2.5"), ("reload",), preset("MOSS-Image-Base"), preset(CUSTOM),
        ("type", "model_path", "me/ltx-2.5-ft"), preset("MOSS-Image-Base"), preset(CUSTOM),
        ("set", "model_path", "my/krea-2-finetune"), preset("LTX-2.5")]),
    # SDXL against a Klein; Keel, prodigyplus and fine-tuning across them; blocks typed
    ("sdxl_klein_optimizers", [
        preset("SDXL-Base-1.0"), preset("FLUX-2-Klein-9B"), preset("SDXL-Base-1.0"), ("set", "optimizer", "keel5"),
        ("set", "sample_steps", 6), preset("FLUX-2-Klein-9B"), ("set", "keel_face_gain", 0.5), preset("SDXL-Base-1.0"),
        ("set", "optimizer", "adamw8bit"), ("set", "optimizer", "prodigyplus"), preset("FLUX-2-Klein-9B"),
        ("set", "optimizer", "adamw8bit"), ("type", "lora_blocks", "0-3"), ("set", "finetune", True),
        preset("SDXL-Base-1.0"), preset("FLUX-2-Klein-9B")]),
    # the Wan 2.2 experts against the 5B; the Training data menu; the two experts' turbo files
    ("wan_experts", [
        preset("Wan 2.2 T2V-A14B"), preset("Wan 2.2 TI2V-5B"), preset("Wan 2.2 T2V-A14B"),
        ("extra", "video_data_preset", "photos"), ("set", "turbo_mode", "file"),
        ("set", "turbo_lora", WAN_TURBO.format("high")), ("set", "turbo_lora_2", WAN_TURBO.format("low")),
        preset("Wan 2.2 I2V-A14B"), preset("Wan 2.2 TI2V-5B"), ("extra", "video_data_preset", "mixed"),
        preset("Wan 2.2 T2V-A14B")]),
    # MiniMax H3 (video) against the H3 image models, PAN-2 and LTX-2.3
    ("h3_video_image", [
        preset("MiniMax-H3-FL2VA"), preset("P-H3-Image"), preset("MiniMax-H3-FL2VA"),
        ("extra", "video_data_preset", "photos"), preset("MiniMax-H3-Image"), preset("MiniMax-H3-Ref2VA"),
        ("extra", "video_data_preset", "video"), preset("PAN-2"), preset("LTX-2.3")]),
    # turbo none, auto and file on every model with a turbo LoRA, each left in another mode for the next switch; a
    # Krea 2 turbo file named for FIBO 2.0
    ("turbo_modes", [
        *turbo("Krea-2-Raw", "none", "file"), ("set", "turbo_lora", FIBO_TURBO), *turbo("FIBO-2.0-dev", "auto", "none"),
        *turbo("Qwen-Image-2.1", "file", "auto"), *turbo("MiniMax-H3-FL2VA", "none", "file"),
        *turbo("FLUX-2-Klein-9B", "file", "none"), *turbo("Ideogram-4", "auto", "file"),
        *turbo("Wan 2.2 T2V-A14B", "none", "auto"), *turbo("Wan 2.2 I2V-A14B", "file", "none"),
        *turbo("LTX-2.3", "auto", "file"), *turbo("LTX-2.5", "none", "auto"), *turbo("SDXL-Base-1.0", "file", "none"),
        *turbo("MOSS-Image-Base", "auto", "file"), ("set", "turbo_lora", KREA_TURBO), preset("Krea-2-Raw"),
        preset("Qwen-Image-2.1")]),
    # a saved config of each family loaded, then another model picked
    ("loads", [step for load, switch in (
        ({"model_path": "OpenMOSS-Team/MOSS-Image-SFT", "sample_steps": 20, "lora_targets": ["q", "k", "v", "o"]},
         "FIBO-2.0-dev"),
        ({"model_path": "briaai/Fibo-2.0-dev", "turbo_lora": ""}, "Krea-2-Raw"),
        ({"model_path": "krea/Krea-2-Turbo", "turbo_lora": KREA_TURBO}, "Qwen-Image-2.1"),
        ({"model_path": "Qwen/Qwen-Image-2.1", "finetune": True}, "SDXL-Base-1.0"),
        ({"model_path": "black-forest-labs/flux-3-image-klein-base", "lora_blocks": "0-5"}, "FLUX-2-Klein-9B"),
        ({"model_path": "black-forest-labs/FLUX.2-klein-base-9B", "optimizer": "prodigyplus"}, "FLUX-2-Klein-4B-Base"),
        ({"model_path": "black-forest-labs/FLUX.2-klein-base-4B", "optimizer": "keel5"}, "Z-Image"),
        ({"model_path": "Tongyi-MAI/Z-Image-Turbo", "zimage_variant": "turbo"}, "Anima"),
        ({"model_path": "circlestone-labs/Anima", "model_source": "hf"}, "LTX-2.5"),
        ({"model_path": "MiniMaxAI/MiniMax-H3", "train_frames": 17}, "P-H3-Image"),
        ({"model_path": "ideogram-ai/ideogram-4-fp8", "turbo_lora": "auto"}, "Krea-2-Raw"),
        ({"model_path": "PrunaAI/P-H3-Image"}, "MiniMax-H3-Image"),
        ({"model_path": "MiniMaxAI/MiniMax-H3-Image"}, "MiniMax-H3-FL2VA"),
        ({"model_path": "IFM/PAN2"}, "Wan 2.2 TI2V-5B"),
        ({"model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"}, "Wan 2.2 T2V-A14B"),
        ({"model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "soup_files": ["a.safetensors", "b.safetensors"],
          "noise_files": ["c.safetensors"]}, "Wan 2.2 I2V-A14B"),
        ({"model_path": "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "turbo_lora": "",
          "turbo_lora_2": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors"},
         "Wan 2.2 T2V-A14B"),
        ({"model_path": "Lightricks/LTX-2.3"}, "LTX-2.5"),
        ({"model_path": "Lightricks/LTX-2.5-Diffusers", "model_source": "files"}, "MOSS-Image-Base"),
        ({"model_path": "stabilityai/stable-diffusion-xl-base-1.0", "optimizer": "keel5", "keel_face_gain": 0.5,
          "finetune": True}, "FLUX-2-Klein-9B"),  # two settings SDXL refuses: one notice names both
    ) for step in (("load", load), preset(switch))]),
    # (added in 4.74.0, recorded on the code before the rules engine) Alpha follows Rank while the Advanced switch is
    # off (the wizard's rule, through its bound copy of Rank); the Advanced state survives a reload
    ("rank_alpha", [("set", "lora_rank", 32), ("advanced", True), ("set", "lora_rank", 64), ("reload",),
                    ("set", "lora_rank", 8), ("advanced", False), ("set", "lora_rank", 24)]),
    # the Identity preset switch after a change of the user's: on, a reload (the settings from before it are the
    # page's own state, saved with the form), off brings them back; and once more without a reload
    ("identity_preset", [("set", "learning_rate", 0.0002), ("set", "preset_toggle", True), ("reload",),
                         ("set", "preset_toggle", False), ("set", "preset_toggle", True),
                         ("set", "preset_toggle", False)]),
    ("identity_preset_plain", [("set", "preset_toggle", True), ("set", "preset_toggle", False)]),
    # Split the region sweeps is greyed out without Region sweeps on the second GPU (a reload between), also when a
    # model that restricts the second GPU (Wan 2.2 A14B) turns that off, and after it lets it go again
    ("sweep_split", [("set", "sweep_async", True), ("reload",), ("set", "sweep_async", False),
                     ("set", "sweep_async", True), preset("Wan 2.2 T2V-A14B"), preset("MOSS-Image-Base")]),
    # (added in 4.74.0, recorded first on the code before the fix) prodigyplus locks learning rate, weight average and
    # max grad norm and gives the user's values back when it is left, also over a reload (the values it holds are the
    # engine's page state, saved with the form); a second time over two reloads
    ("prodigyplus_reload", [("set", "learning_rate", 0.0003), ("set", "max_grad_norm", 2.0), ("set", "lora_ema", 0.95),
                            ("set", "optimizer", "prodigyplus"), ("reload",), ("set", "optimizer", "adamw"),
                            ("set", "optimizer", "prodigyplus"), ("reload",), ("reload",),
                            ("set", "optimizer", "adamw8bit")]),
    # (added in 4.74.1, recorded first on the code before the fix) a loaded config's settings that the Train tab has no
    # field for (LoRA dropout, the minimum bucket side, the caption extension) stay over a reload: the loaded config is
    # saved with the form; a field's own value still wins, and a model switch keeps them too
    ("load_reload", [("load", {"model_path": "krea/Krea-2-Raw", "lora_dropout": 0.1, "min_bucket_side": 384,
                               "caption_ext": ".caption"}), ("reload",), ("set", "learning_rate", 0.0002),
                     preset("FIBO-2.0-dev"), ("reload",), ("reload",)]),
    # the wizard's Save as path over a reload: the job's own default follows a rename after it, a typed one stays
    ("save_path_reload", [("set", "job_name", "jobA"), ("reload",), ("set", "job_name", "jobB"),
                          ("extra", "wizard_cfg_path", "configs/mine.yaml"), ("reload",), ("set", "job_name", "jobC")]),
    # (added in phase 3, recorded first on the code before the fix) what a model set by itself is kept over a reload:
    # LTX-2.5 moved the source to Hugging Face, so leaving it gives single files back; Ideogram 4 moved the turbo mode
    # to none, so leaving it gives auto back (a fresh page reads single files and the model's turbo LoRA)
    ("reload_flags", [preset("LTX-2.5"), ("reload",), preset("MOSS-Image-Base"), preset("Ideogram-4"), ("reload",),
                      preset("Krea-2-Raw")]),
    # (added in phase 3, recorded first on the code before the fix) a loaded config's model_arch names the family of a
    # custom path the name does not tell; a reload keeps it, so picking that family's preset changes no layers
    ("explicit_arch_reload", [("load", {"model_path": "me/my-finetune", "model_arch": "krea2"}), ("reload",),
                              preset("Krea-2-Raw")]),
    # (added in phase 3, recorded first on the code before the fix) a video model_arch on such a path: its frame
    # settings, which the family the path names refuses, stay over two reloads
    ("explicit_arch_video_reload", [("load", {"model_path": "me/my-finetune", "model_arch": "wan22_5b",
                                              "train_frames": 17, "sample_frames": 17, "probe_frames": 9}),
                                    ("reload",), ("reload",)]),
    # (added in phase 3, recorded first on the code before the fix) a loaded model_arch is kept while another model is
    # picked, and in force again when the loaded model fields come back: with a reload between, as without one
    ("explicit_arch_away_back", [("load", {"model_path": "me/my-finetune", "model_arch": "krea2"}),
                                 preset("MOSS-Image-Base"), preset(CUSTOM)]),
    ("explicit_arch_away_reload_back", [("load", {"model_path": "me/my-finetune", "model_arch": "krea2"}),
                                        preset("MOSS-Image-Base"), ("reload",), preset(CUSTOM)]),
    # (added in phase 3, recorded first on the code before the fix) the rules that change values follow a loaded
    # model_arch: an optimizer change keeps a video family's frames; turbo none follows the family's sample defaults
    # (the config is loaded with the defaults' 12 / 1.0, not Krea 2's turbo 8 / 1.0, so they stay; the default model's
    # rule moved them to its 25 / 3.5 before the fix)
    ("explicit_arch_rules", [("load", {"model_path": "me/my-finetune", "model_arch": "wan22_5b", "train_frames": 17,
                                       "sample_frames": 17, "probe_frames": 9}),
                             ("set", "optimizer", "adamw8bit"),
                             ("load", {"model_path": "me/my-finetune", "model_arch": "krea2"}),
                             ("set", "turbo_mode", "none")]),
    # (added in phase 3, recorded first on the code before the fix) the fine-tune rule is a user's change only: a reload
    # or a load with fine-tune on runs it not (no notice; the loaded values stand), also over prodigyplus, whose held
    # values a load leaves alone
    ("finetune_load", [("set", "finetune", True), ("set", "learning_rate", 0.0002), ("set", "optimizer", "adamw"),
                       ("reload",), ("set", "finetune", False),
                       ("load", {"model_path": "krea/Krea-2-Raw", "finetune": True, "learning_rate": 0.0003,
                                 "optimizer": "adamw"}),
                       ("set", "finetune", False), ("set", "optimizer", "prodigyplus"),
                       ("load", {"model_path": "krea/Krea-2-Raw", "finetune": True, "optimizer": "prodigyplus",
                                 "learning_rate": 1.0, "lora_ema": 0.0, "max_grad_norm": 0.0}),
                       ("set", "optimizer", "adamw")]),
    # (added in phase 3 release 2, recorded first on the code before the move into the engine) a person's tick of a
    # dataset, after everything was unticked, that was not among the last picks clears the last run's subject settings
    # (the regularisation folder, Isolation, the references outside the new dataset) with a notice; ticking the same
    # dataset again, or one beside a picked one, does not
    ("new_training", [("tick", "datasets/anna", True), ("set", "reg_dir", "reg/women"), ("set", "isolation", True),
                      ("set", "face_refs", "datasets/bob/a.png\nother/b.png"), ("tick", "datasets/anna", False),
                      ("tick", "datasets/bob", True), ("set", "isolation", True), ("tick", "datasets/bob", False),
                      ("tick", "datasets/bob", True), ("tick", "datasets/anna", True)]),
    # a load that ticks a dataset clears nothing; a person's tick of a new one after it does
    ("new_training_load", [("tick", "datasets/anna", True), ("tick", "datasets/anna", False),
                           ("load", {"dataset_dir": "datasets/carl", "reg_dir": "reg/men"}),
                           ("tick", "datasets/carl", False), ("tick", "datasets/dora", True)]),
    # (added in phase 3 release 2) the Identity preset after a loaded model_arch for a custom path: the preset reloads
    # the form from to_config(), which since stage 2b B2 writes the type in force (the path names no family), so the
    # type and its frames are kept (before B2 it wrote auto and the type ended)
    ("explicit_arch_identity", [("load", {"model_path": "me/my-finetune", "model_arch": "wan22_5b", "train_frames": 17,
                                          "sample_frames": 17, "probe_frames": 9}),
                                ("set", "preset_toggle", True), ("set", "preset_toggle", False),
                                ("set", "optimizer", "adamw8bit")]),
]

# the scenario run once through .value and once through NiceGUI's User API (UserInteraction): both must record alike
BOTH_PATHS = ("both_paths", [preset("Krea-2-Raw"), ("set", "target_ffn_down", False), ("set", "turbo_mode", "none"),
                             ("set", "optimizer", "prodigyplus"), preset("SDXL-Base-1.0"),
                             ("set", "optimizer", "adamw8bit"), preset("Qwen-Image-2.1"), ("set", "finetune", True),
                             preset("MOSS-Image-Base")])


# ---------------------------------------------------------------- the page, headless
def setup_environment() -> Path:
    """Before nicegui or webui is imported: no GPU, NiceGUI's test mode, and a temporary home, APPDATA, vast.ai and
    trainer state, NiceGUI storage and working folder (a fresh page reads relative paths, such as the default dataset
    folder and the output folder, from it)."""
    tmp = Path(tempfile.mkdtemp(prefix="rulz_model_rules_"))
    for sub in ("cwd", "home", "appdata", "nicegui", "state", "trainer_home", "vast_home"):
        (tmp / sub).mkdir()
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "-1",
        # without it NiceGUI's reset touches context.client, which flips it into script mode
        "PYTEST_CURRENT_TEST": os.environ.get("PYTEST_CURRENT_TEST") or "record_model_rules.py (call)",
        "NICEGUI_STORAGE_PATH": str(tmp / "nicegui"),  # not the working folder: the reset removes it
        "HOME": str(tmp / "home"), "USERPROFILE": str(tmp / "home"), "APPDATA": str(tmp / "appdata"),
        "HF_HOME": str(tmp / "home" / "hf"), "RULZ_TRAINER_HOME": str(tmp / "trainer_home"),
        "RULZ_VAST_HOME": str(tmp / "vast_home"), "RULZ_VAST_MACHINES_FILE": str(tmp / "vast_home" / "machines.json"),
        # no Send to folder and no job notes folder: set and blank (never the real %APPDATA%\RulZ AI Tools Suite)
        "RULZ_SEND_DIR": "", "RULZ_EVENTS_DIR": "",
    })
    for name in ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RULZ_VAST_KEY", "CONTAINER_ID",
                 "VAST_CONTAINERLABEL", "CONTAINER_API_KEY", "RULZ_TAILSCALE"):
        os.environ.pop(name, None)
    os.chdir(tmp / "cwd")
    sys.path.insert(0, str(APP))
    return tmp


RESETS = re.compile(r"^(.+) reset: (not available for .+)$")
FIELD_NAME = re.compile(r"^[a-z0-9_]+$")


def normalized_notice(text: str) -> str:
    """A notice as recorded: a "... reset: not available for" message that names TrainConfig fields (as the rules did
    before phase 3, joined with ", " in a set's order, which changes with the hash seed) has them sorted; one that
    names the settings' labels (joined with "; " in the page's order: a label may hold ", ") is kept as it is."""
    reset = RESETS.match(text)
    if reset:
        names = reset.group(1).split(", ")
        if all(FIELD_NAME.match(n) for n in names):
            return f"{', '.join(sorted(names))} reset: {reset.group(2)}"
    return text


class Notices:
    """Takes ui.notify's place (and the simulated user's, which keeps the text only): (type, text) of each message
    (contains() is the User API's)."""

    def __init__(self):
        self.messages: list[str] = []
        self.seen: list[list] = []

    def __call__(self, message, **kwargs):
        text = str(message)
        self.messages.append(text)
        self.seen.append([kwargs.get("type"), normalized_notice(text)])

    def contains(self, needle) -> bool:
        return isinstance(needle, str) and any(needle in m for m in self.messages)


def plain(value):
    """A JSON value (tuples as lists); anything else is a recording error, not a repr with an address in it."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    raise TypeError(f"not a plain value: {type(value).__name__}")


def option_keys(widget):
    options = getattr(widget, "options", None)
    if options is None:
        return None
    return [plain(k) for k in (options.keys() if isinstance(options, dict) else options)]


def repeated_choices(form) -> list[str]:
    """A failure for each control of the fresh page that lists a choice twice (the machine-dependent ones included:
    their list is checked, not recorded)."""
    out = []
    for key, widget in {**form.w, **form.extras}.items():
        keys = option_keys(widget) or []
        twice = sorted({json.dumps(k) for k in keys if keys.count(k) > 1})
        if twice:
            out.append(f"{key}: lists {', '.join(twice)} twice")
    return out


# ---------------------------------------------------------------- the control spec (rulztrainer/app/form_controls.json)
COMPOSITE_UI_KINDS = {"DatasetPicker": "datasets", "RaceRows": "race_rows", "MergeLoraRows": "merge_rows"}
# a text box's browse button (path_field's, or one of its own beside it, as the config file's): its icon says which
BROWSE_ICONS = {"description": "file", "folder_open": "folder"}
STATIC_PROPS = ("min", "max", "step", "placeholder")  # (no control has a suffix or a rows count: stage 2c, measured)


def browse_kind(widget) -> str | None:
    """"file" / "folder": the text box's own row holds an icon-only browse button beside it (path_field's, class
    rz-path, or the config file's own), else None."""
    from nicegui import ui

    slot = getattr(widget, "parent_slot", None)
    if slot is None or not isinstance(slot.parent, ui.row):
        return None
    for button in slot.children:  # (beside the box only: not a button inside another field's row in the same box)
        if isinstance(button, ui.button) and not getattr(button, "text", "") \
                and button.props.get("icon") in BROWSE_ICONS:
            return BROWSE_ICONS[button.props["icon"]]
    return None


def ui_kind(kind: str, widget) -> str:
    """The page-facing kind the schema serves (the new page draws the control by it): number, text, textarea, select,
    radio, switch, checkbox, datasets, race_rows, merge_rows, file, folder (a text box with a browse button)."""
    from nicegui import ui

    if kind == "other":
        return COMPOSITE_UI_KINDS[type(widget).__name__]
    if kind == "input":
        return "textarea" if isinstance(widget, ui.textarea) else browse_kind(widget) or "text"
    return kind


def page_label(key: str, kind: str, widget) -> str:
    """The control's label on the fresh page (a check box's or switch's text); a control the page shows without one
    (the model source radio, the composites) takes its setting's label in the settings list."""
    from rulztrainer.app import rules

    label = getattr(widget, "text", "") if kind in ("checkbox", "switch") else widget.props.get("label", "") \
        if isinstance(getattr(widget, "props", None), dict) else ""
    return str(label or rules.setting_label(key))


def row_fields(widget) -> dict[str, dict]:
    """A row of the page's own row editor, read off the page: a second editor of the same class made in the editor's
    box (no change handler: the form never hears of it), one row added, each of its fields' kind, label, number limits
    and choices read, and the scratch editor deleted. The editor itself is not touched."""
    with widget.box:
        scratch = type(widget)()
    try:
        scratch.add()
        row = scratch.rows[-1]
        fields = ({"path": row["path"], "strength": row["strength"], "expert": row["expert"]} if isinstance(row, dict)
                  else {"name": row[1]})  # (a race row: its name box; its settings are the race's, below)
        out = {}
        for name, field in fields.items():
            kind = control_entry(name, "row", field)["kind"]
            item = {"kind": ui_kind(kind, field), "label": page_label(name, kind, field)}
            for prop in STATIC_PROPS:
                if field.props.get(prop) not in (None, ""):
                    item[prop] = plain(field.props[prop])
            options = getattr(field, "options", None)
            if isinstance(options, dict):
                item["option_pairs"] = [[plain(k), plain(v)] for k, v in options.items()]
            out[name] = item
        return out
    finally:
        scratch.box.delete()


def rows_of(kind: str, form, widget) -> dict | None:
    """What a row of a row editor holds, for the new page's row editor: a Merge LoRAs row's file, strength and expert
    and a race row's name, as the page's row editor draws them (row_fields: a rename on the page changes the spec,
    which CI compares); and the settings a race row may change (race.ALLOWED, in the order race.RACE_KEYS lists
    them), each drawn by the form's own control of that name, or, with none, by a type from TrainConfig's default
    (number, switch, text, names, numbers) and its label in the settings list (lora_targets: the layer groups the
    config writes)."""
    from rulztrainer import race
    from rulztrainer.app import rules
    from rulztrainer.config import TrainConfig

    if kind == "merge_rows":
        return row_fields(widget)
    if kind != "race_rows":
        return None
    defaults = TrainConfig()
    settings = {}
    for key in dict.fromkeys(k for keys in race.RACE_KEYS.values() for k in keys):
        if key in form.w or key in form.extras:
            settings[key] = {"control": True}
            continue
        default = getattr(defaults, key)
        item = {"type": "switch" if isinstance(default, bool) else "number" if isinstance(default, (int, float))
                else "text" if isinstance(default, str) else
                "numbers" if isinstance(default, list) and default and all(isinstance(v, (int, float)) for v in default)
                else "names", "label": rules.setting_label(key)}
        if key == "lora_targets":
            item["choices"] = list(rules.TARGETS) + list(rules.EXTRA_TARGETS)
        settings[key] = item
    return {**row_fields(widget), "settings": settings}


def control_entry(key: str, where: str, widget, form=None) -> dict:
    """One control of the fresh page: kind (rules.KINDS), value, choices (a list, or [key, label] pairs for a dict:
    JSON has no other keys than strings), multiple, greyed out; a composite widget (kind "other") by its class. And
    what never changes with the form's state, which the schema serves (stage 2c): ui_kind (the page-facing kind), the
    label, min / max / step / placeholder where the control has them, and rows_of for a row editor."""
    from nicegui import ui
    from nicegui.elements.choice_element import ChoiceElement

    kind = ("radio" if isinstance(widget, ui.radio) else "select" if isinstance(widget, ChoiceElement)
            else "number" if isinstance(widget, ui.number) else "switch" if isinstance(widget, ui.switch)
            else "checkbox" if isinstance(widget, ui.checkbox) else "input" if isinstance(widget, ui.input)
            else "other")
    entry: dict = {"key": key, "in": where, "kind": kind}
    if kind == "other":
        entry["class"] = type(widget).__name__
    entry["ui_kind"] = ui_kind(kind, widget)
    entry["label"] = page_label(key, kind, widget)
    props = getattr(widget, "props", None)
    if kind != "other" and isinstance(props, dict):
        for name in STATIC_PROPS:
            if props.get(name) not in (None, ""):
                entry[name] = plain(props[name])
    rows = rows_of(entry["ui_kind"], form, widget) if form is not None else None
    if rows is not None:
        entry["rows_of"] = rows
    reason = EXCLUDED.get(key) or EXCLUDED_OPTIONS.get(key)
    if reason:  # neutral: as on a PC without a GPU (the golden's run), whatever this machine has
        from rulztrainer.app.rules import device_entries
        from rulztrainer.config import TrainConfig

        entry["machine"] = reason
        entry.update(device_entries(["cpu"], TrainConfig().devices)[key])
    else:
        entry["value"] = plain(widget.value)
        options = getattr(widget, "options", None)
        if isinstance(options, dict):
            entry["option_pairs"] = [[plain(k), plain(v)] for k, v in options.items()]
        elif options is not None:
            entry["options"] = plain(list(options))
    if getattr(widget, "multiple", False):
        entry["multiple"] = True
    if not getattr(widget, "enabled", True):
        entry["enabled"] = False
    return entry


def control_spec(form) -> dict:
    controls = [control_entry(k, where, w, form) for where, items in (("w", form.w), ("extras", form.extras))
                for k, w in items.items()]
    return {"about": "The classic Train tab's controls as a fresh page builds them (CUDA_VISIBLE_DEVICES=-1), in "
                     "Form.w then Form.extras order, and the rules engine's wiring in the order build_page made it: "
                     "webui.headless_form() builds its controls from this. Generated by "
                     "tests/golden/record_model_rules.py --dump-controls; the golden test checks it against the page.",
            "controls": controls, "wiring": [[role, list(keys)] for role, keys in form.rules.wired]}


def spec_text(spec: dict) -> str:
    """One control (one wiring call) per line, so a change reads as a one-line diff."""
    lines = ["{", f' "about": {json.dumps(spec["about"])},', ' "controls": [']
    lines += [f"  {json.dumps(c, ensure_ascii=False)}," for c in spec["controls"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += [" ],", ' "wiring": [']
    lines += [f"  {json.dumps(w, ensure_ascii=False)}," for w in spec["wiring"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += [" ]", "}"]
    return "\n".join(lines) + "\n"


def spec_problems(form) -> list[str]:
    """Where the page now differs from the committed spec (keys, their order, kind, value, choices, greyed out, the
    wiring); a machine-dependent control by its kind only."""
    try:
        committed = json.loads(SPEC.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {SPEC.name}: {e}"]
    now = control_spec(form)
    out = []
    old = {(c["in"], c["key"]): c for c in committed.get("controls", [])}
    new = {(c["in"], c["key"]): c for c in now["controls"]}
    for where_key in new.keys() - old.keys():
        out.append(f"{where_key[1]} ({where_key[0]}): on the page, not in the spec")
    for where_key in old.keys() - new.keys():
        out.append(f"{where_key[1]} ({where_key[0]}): in the spec, no longer on the page")
    same = [k for k in new if k in old]
    if same != [k for k in old if k in new]:
        out.append("the controls are in another order")
    for k in same:
        a, b = old[k], new[k]
        for field in sorted(set(a) | set(b)):
            if a.get(field) != b.get(field):
                out.append(f"{k[1]} ({k[0]}) {field}: spec {json.dumps(a.get(field))}, page {json.dumps(b.get(field))}")
    if committed.get("wiring") != now["wiring"]:
        out.append(f"the rules engine's wiring differs: spec {json.dumps(committed.get('wiring'))}, page "
                   f"{json.dumps(now['wiring'])}")
    return out


class Recorder:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        import webui
        from nicegui import app, background_tasks, ui
        from rulztrainer import machine, measured
        from rulztrainer.config import TrainConfig
        from rulztrainer.train_queue import TrainQueue

        self.webui, self.ui, self.app, self.tasks, self.TrainConfig = webui, ui, app, background_tasks, TrainConfig
        os.chdir(tmp / "cwd")  # (webui changes to its own folder on import)
        state = tmp / "state"
        webui.SETTINGS_FILE = state / ".rulz_settings.json"
        webui.PROBE_PRESETS_FILE = state / "probe_presets.json"
        webui.DATASETS_ROOT = state / "datasets"
        webui.COMPARE_DIR = state / "_compare"
        webui.JOB.job_file = state / ".webui_job.json"
        webui.QUEUE = TrainQueue(state / "_queue.json")
        webui.AUTOSTOP = machine.AutoStop(state / "_autostop.json")
        measured.RECORD_FILE = state / "_vram_measured.json"
        webui.gpu_stats = lambda: []  # nvidia-smi: the wizard's GPU cards and recommendations follow this machine
        self.forms: list = []
        init = webui.Form.__init__

        def track(form, *args, **kwargs):
            init(form, *args, **kwargs)
            self.forms.append(form)

        webui.Form.__init__ = track
        self.defaults = TrainConfig().to_dict()
        self.pages = 0
        self.user = None
        self.client = None
        self.form = None
        self.fresh: dict | None = None  # the first fresh page: snapshot, enabled, options
        self.fresh_cfg: dict = {}  # its to_config().to_dict()
        self.notices = Notices()
        self.errors: list[str] = []  # raised by a handler during the step's action
        self.background: list[str] = []  # raised later, in a task or timer (reported, not recorded)
        self.in_action = False
        self.failures: list[str] = []
        self.spec_problems: list[str] = []  # the page against rulztrainer/app/form_controls.json (not recorded)
        self.spec: dict | None = None  # --dump-controls: the fresh page's control spec
        self.timings: list[tuple[str, float]] = []  # (page or step, seconds), for --verbose

    # ---- pages
    def on_exception(self, e) -> None:
        text = f"{type(e).__name__}: {e}"
        (self.errors if self.in_action else self.background).append(text)

    async def new_page(self, reload: bool = False) -> None:
        """A fresh page, with a settings file of its own (persist() writes one, and the next page would restore it).
        reload: the page opened again on the same file, once its persist() has saved the form as it is."""
        self.pages += 1
        t0 = time.monotonic()
        if reload:
            await self.saved()
        if self.client is not None:  # first: its timers stop with it (its persist() would save into the new file)
            self.client.delete()
            await asyncio.sleep(0.05)
        if not reload:
            self.webui.FORM_FILE = self.tmp / "state" / f"form_{self.pages}.json"
        start = len(self.forms)
        self.client = await self.user.open("/")
        made = [f for f in self.forms[start:] if "model_preset" in f.w]
        if len(made) != 1:
            raise RuntimeError(f"expected one Form on the page, found {len(made)}")
        self.form = made[0]
        self.user.notify = self.notices  # (re-set: NiceGUI 3.x puts user.notify into ui.notify on every access)
        self.ui.notify = self.notices
        await asyncio.sleep(0.6)  # the page's own start-up timers (the wizard's GPU look, 0.2 s)
        await self.settle(set())
        self.timings.append((f"page {self.pages}", time.monotonic() - t0))
        if reload:
            return
        self.notices.seen.clear()
        state = self.page_state()
        if self.fresh is None:
            self.fresh = state
            self.fresh_cfg = self.form.to_config().to_dict()
            self.failures.extend(repeated_choices(self.form))
        elif state != self.fresh:
            changed = sorted(k for k in state["snapshot"] if state["snapshot"][k] != self.fresh["snapshot"].get(k))
            self.failures.append(f"page {self.pages} did not start fresh: {changed}")

    async def saved(self) -> None:
        """Until the page's persist() timer (0.4 s) has written the page as it is now: the form, and the rules engine's
        page state with it. The form alone is not enough: a model can set one of its flags while the form ends on the
        values an earlier save holds (LTX-2.5 picked again after the user's own Hugging Face choice), and that older
        file would pass, so the reload would start without the flag."""
        want = json.loads(json.dumps(self.form.snapshot(), default=str))
        engine = json.loads(json.dumps(self.form.rules.page_state(), default=str))
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            await asyncio.sleep(0.05)
            try:
                state = json.loads(self.webui.FORM_FILE.read_text(encoding="utf-8"))
                if state.get("form") == want and all(state.get(k) == v for k, v in engine.items()):
                    return
            except (OSError, ValueError, AttributeError):
                pass
        self.failures.append(f"page {self.pages - 1} did not save its form for the reload")

    def page_state(self) -> dict:
        f = self.form
        snap = {k: plain(v) for k, v in f.snapshot().items() if k not in EXCLUDED}
        enabled = {k: bool(getattr(w, "enabled", True)) for k, w in f.w.items()}
        options = {k: option_keys(w) for k, w in f.w.items() if option_keys(w) is not None
                   and k not in EXCLUDED and k not in EXCLUDED_OPTIONS}
        return {"snapshot": snap, "enabled": enabled, "options": options}

    async def settle(self, before: set) -> None:
        """Until the tasks the step started are done (never done, so not waited for: a timer's loop, a page's outbox
        loop and NiceGUI's binding refresh)."""
        end = time.monotonic() + 10.0
        while True:
            await asyncio.sleep(0.02)
            left = [t for t in self.tasks.running_tasks
                    if t not in before and not t.done() and not t.get_name().startswith(LOOPS)
                    and not getattr(t.get_coro(), "__qualname__", "").endswith("_run_in_loop")]
            if not left:
                return
            if time.monotonic() > end:
                self.failures.append(f"did not settle: {sorted(t.get_name() for t in left)}")
                return

    # ---- one step
    def record(self, full: bool = False) -> dict:
        """What differs from the fresh page (full: the fresh page itself, against TrainConfig())."""
        f = self.form
        out: dict = {}
        base = self.defaults if full else self.fresh_cfg
        try:
            cfg = f.to_config().to_dict()
            out["cfg"] = {k: plain(v) for k, v in cfg.items() if k not in EXCLUDED and v != base.get(k)}
        except Exception as e:  # noqa: BLE001 - the form holds what to_config refuses: recorded
            out["cfg_error"] = f"{type(e).__name__}: {e}"
        state = self.page_state()
        fresh = self.fresh
        if not full:  # (a value cfg already shows under the same name is not repeated)
            shown = out.get("cfg", {})
            out["snapshot"] = {k: v for k, v in state["snapshot"].items()
                               if fresh["snapshot"].get(k, "<none>") != v and not (k in shown and shown[k] == v)}
        limited = set(f.family_limited)
        out["family_limited"] = sorted(limited)
        # enabled state: of the limited settings, those left enabled (only their choices are cut); of every other
        # setting (those limited before the step and the prodigyplus locks among them), where it differs from the
        # fresh page's. Choices: of every setting, where they differ (full: the limited ones and the formats)
        enabled, fresh_enabled = state["enabled"], fresh["enabled"]
        out["limited_enabled"] = [k for k in sorted(limited) if enabled.get(k, True)]
        out["disabled"] = [k for k in sorted(enabled) if k not in limited and not enabled[k]
                           and (full or fresh_enabled[k])]
        out["enabled"] = [k for k in sorted(enabled) if k not in limited and enabled[k] and not full
                          and not fresh_enabled[k]]
        out["options"] = {k: v for k, v in state["options"].items() if (
            (k in f.family_limited or k in QUANT) if full else v != fresh["options"].get(k))}
        return {k: v for k, v in out.items() if v not in ({}, [])}

    async def step(self, action: tuple, via: str = "value") -> dict:
        kind = action[0]
        t0 = time.monotonic()
        before = set(self.tasks.running_tasks)
        self.notices.seen.clear()
        self.errors.clear()
        label = describe(action)
        if kind == "reload":
            was = self.page_state()["snapshot"]
            self.in_action = True
            try:
                await self.new_page(reload=True)
            finally:
                self.in_action = False
            out = await self.after(label, before)
            now = self.page_state()["snapshot"]
            changed = {k: [was.get(k), now.get(k)] for k in sorted(set(was) | set(now)) if was.get(k) != now.get(k)}
            if changed:
                out["changed_by_reload"] = changed
            self.timings.append((label, time.monotonic() - t0))
            return out
        f = self.form
        with self.action_context():
            self.in_action = True
            try:
                if kind == "load":
                    fields = {"device": f.w["device"].value, **action[1]}  # saved on this machine
                    f.from_config(self.TrainConfig(**fields))
                elif kind == "advanced":
                    self.set_advanced(bool(action[1]), label)
                elif kind == "tick":
                    self.tick(f.w["datasets"], action[1], bool(action[2]), label)
                elif kind == "type":
                    widget = f.w[action[1]]
                    self.check_user_can(widget, None, label)
                    widget.value = ""
                    for i in range(len(action[2])):
                        widget.value = action[2][:i + 1]
                else:
                    widget = f.w[action[1]] if kind == "set" else f.extras[action[1]]
                    self.check_user_can(widget, action[2], label)
                    if widget.value == browser_value(widget, action[2]):
                        self.failures.append(f"{label}: the control already holds that value (a step that does "
                                             "nothing)")
                    if via == "user":
                        self.user_change(widget, action[2])
                    else:
                        widget.value = browser_value(widget, action[2])
            finally:
                self.in_action = False
        out = await self.after(label, before)
        self.timings.append((label, time.monotonic() - t0))
        return out

    def action_context(self):
        """A user's change runs inside the page's client (its handlers' ui calls need it)."""
        return self.client

    def set_advanced(self, on: bool, label: str) -> None:
        """The Train tab's Advanced switch, as a person flips it (the wizard's switch, bound to it, follows)."""
        from nicegui import ui

        def in_wizard(element) -> bool:
            while element is not None:
                if isinstance(element, ui.tab_panel) and element.props.get("name") == "Wizard":
                    return True
                slot = element.parent_slot
                element = slot.parent if slot is not None else None
            return False

        found = [e for e in self.client.elements.values()
                 if isinstance(e, ui.switch) and e.text == "Advanced" and not in_wizard(e)]
        if len(found) != 1:
            raise RuntimeError(f"expected one Advanced switch on the Train tab, found {len(found)}")
        if bool(found[0].value) == on:
            self.failures.append(f"{label}: the switch is already {'on' if on else 'off'}")
        found[0].value = on

    def tick(self, picker, path: str, on: bool, label: str) -> None:
        """A person's click on a dataset's tick: the checkbox's "update:model-value" listeners in the order they were
        added, with the new value, as the browser sends it (its own handler sets the value first, then the picker's
        user event runs). NiceGUI's User API click() dispatches only "click" listeners, so it never sends this."""
        from nicegui import events

        use = picker.ensure(path)["use"]  # (a folder the list shows: these are made up, so the row is added)
        self.check_user_can(use, None, label)
        if bool(use.value) == on:
            self.failures.append(f"{label}: the tick is already {'on' if on else 'off'} (a step that does nothing)")
        sent = 0
        for listener in list(use._event_listeners.values()):  # pylint: disable=protected-access
            # (NiceGUI keeps the type in camel case: update:modelValue)
            if listener.element_id == use.id and listener.type in ("update:model-value", "update:modelValue"):
                events.handle_event(listener.handler,
                                    events.GenericEventArguments(sender=use, client=self.client, args=on))
                sent += 1
        if sent < 2:  # the checkbox's own value handler and the picker's user event
            self.failures.append(f"{label}: the tick has {sent} update:model-value listener(s), not the 2 expected")

    async def after(self, label: str, before: set) -> dict:
        await self.settle(before)
        first = self.record()
        await self.settle(set(self.tasks.running_tasks))
        second = self.record()
        if first != second:
            self.failures.append(f"{label}: two reads differ")
        if self.notices.seen:
            first["notices"] = [list(n) for n in self.notices.seen]
        if self.errors:
            first["errors"] = list(self.errors)
        return {"step": label, **first}

    def check_user_can(self, widget, value, label) -> None:
        """A user cannot change a control that is greyed out or hidden, or pick a value its list lacks."""
        if not getattr(widget, "enabled", True):
            self.failures.append(f"{label}: the control is disabled")
        element = widget
        while element is not None:  # hidden by its own visibility binding or a container's (not a section's pane,
            if not element.visible and "rz-pane" not in element.classes:  # which the side menu opens)
                self.failures.append(f"{label}: the control is hidden")
                break
            slot = element.parent_slot
            element = slot.parent if slot is not None else None
        options = option_keys(widget)
        if options is not None and value is not None and value not in options and not isinstance(value, list):
            self.failures.append(f"{label}: not one of its choices")

    def user_change(self, widget, value) -> None:
        """The same change through NiceGUI's User API (a select: open it, click the option's label)."""
        from nicegui import ui
        from nicegui.testing.user_interaction import UserInteraction

        if isinstance(widget, (ui.select, ui.radio)):
            options = widget.options
            target = options[value] if isinstance(options, dict) else value
            if isinstance(widget, ui.select):
                UserInteraction(self.user, {widget}, target).click()  # opens it
            UserInteraction(self.user, {widget}, target).click()
        elif isinstance(widget, (ui.checkbox, ui.switch)):
            if bool(widget.value) != bool(value):
                UserInteraction(self.user, {widget}, None).click()
        elif isinstance(widget, (ui.input, ui.number)):
            UserInteraction(self.user, {widget}, None).clear().type(str(value))
        else:
            raise TypeError(f"no User API change for {type(widget).__name__}")

    # ---- the whole run
    def device_controls(self, form) -> dict:
        """The three controls this machine fills, as `form` holds them (rules.DEVICE_KEYS)."""
        from rulztrainer.app.rules import DEVICE_KEYS

        out = {}
        for key in DEVICE_KEYS:
            widget = form.w[key]
            out[key] = {"value": plain(widget.value)}
            options = getattr(widget, "options", None)
            if options is not None:
                out[key]["options"] = plain(list(options))
        return out

    async def devices(self) -> dict:
        """--devices: a fresh page with webui._gpus() faked to no GPU, one and two, against rules.device_entries and the
        headless form given the same GPUs (CI has no GPU, so only this sees a difference in those three controls)."""
        from rulztrainer.app.rules import device_entries

        out = {}
        real = self.webui._gpus
        try:
            for gpus in (["cpu"], ["cuda:0"], ["cuda:0", "cuda:1"]):
                self.webui._gpus = lambda gpus=gpus: list(gpus)
                await self.new_page()
                out[",".join(gpus)] = {
                    "page": self.device_controls(self.form),
                    "headless": self.device_controls(self.webui.headless_form(gpus=list(gpus))),
                    "entries": device_entries(gpus, self.TrainConfig().devices)}
        finally:
            self.webui._gpus = real
        return out

    async def run(self, dump_controls: bool = False, devices: bool = False) -> dict:
        from nicegui.testing.user_simulation import user_simulation

        timing = {}
        t0 = time.monotonic()
        async with user_simulation(root=lambda: self.webui.build_page(local=True)) as user:
            self.user = user
            # the page's localStorage reads (last tab, look, Monitor view) would each wait 3 s for an answer
            user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
                lambda m: "dark" if "rulz.theme" in m.group(1) else None
            self.app.on_exception(self.on_exception)
            if devices:
                return await self.devices(), timing
            await self.new_page()
            timing["first_page"] = round(time.monotonic() - t0, 1)
            if dump_controls:
                self.spec = control_spec(self.form)
                return {}, timing
            self.spec_problems = spec_problems(self.form)
            out = {"fresh": self.record(full=True), "scenarios": {}}
            for i, (name, steps) in enumerate(SCENARIOS + [BOTH_PATHS]):
                if i:
                    await self.new_page()
                out["scenarios"][name] = [await self.step(a) for a in steps]
            name, steps = BOTH_PATHS
            await self.new_page()
            via_user = [await self.step(a, via="user") for a in steps]
            if via_user != out["scenarios"][name]:
                bad = next(i for i, (a, b) in enumerate(zip(via_user, out["scenarios"][name])) if a != b)
                self.failures.append(f"{name}: the User API path differs from the .value path at step {bad + 1}")
        timing["total"] = round(time.monotonic() - t0, 1)
        timing["pages"] = self.pages
        out["failures"] = list(self.failures)
        return out, timing


class HeadlessRecorder(Recorder):
    """The same scenarios on webui.headless_form(): the same Form and rules engine over rules.Control stand-ins, no
    page and no NiceGUI user simulation. A reload is what persist() writes (snapshot() and the engine's page_state()
    through JSON) restored into a new headless form, as restore_page does: the form, then the engine's page state (the
    Advanced state, the settings from before the Identity preset, the values prodigyplus holds); the rest of
    restore_page is the page's own (the wizard's goal and set-up flag, the preset note). The work a page runs later on
    its event loop (the wizard review's Save as path) runs when the step settles. A handler's exception is recorded as on the page (rules.ERROR_SINKS)."""

    def __init__(self, tmp: Path):
        super().__init__(tmp)
        from rulztrainer.app import rules

        rules.ERROR_SINKS.append(self.on_exception)

    async def new_page(self, reload: bool = False) -> None:
        self.pages += 1
        t0 = time.monotonic()
        saved = None
        if reload:  # persist(): json.dumps(page_state(), indent=1, default=str); restore_page puts the loaded config
            # back, then the form, then the engine's own page state (the Advanced switch, the settings from before the
            # Identity preset)
            saved = json.loads(json.dumps({"form": self.form.snapshot(), "base": self.form.base_state(),
                                           **self.form.rules.page_state()}, indent=1, default=str))
        self.form = self.webui.headless_form(notify=self.notices)
        if saved is not None:
            self.form.restore_base(saved["base"])
            self.form.restore(saved.get("form") or {}, explicit_arch=saved.get("explicit_arch"))
            self.form.rules.restore_page_state(saved)
        await self.settle(set())
        self.timings.append((f"page {self.pages}", time.monotonic() - t0))
        if reload:
            return
        self.notices.seen.clear()
        state = self.page_state()
        if self.fresh is None:
            self.fresh = state
            self.fresh_cfg = self.form.to_config().to_dict()
        elif state != self.fresh:
            changed = sorted(k for k in state["snapshot"] if state["snapshot"][k] != self.fresh["snapshot"].get(k))
            self.failures.append(f"page {self.pages} did not start fresh: {changed}")

    async def settle(self, before: set) -> None:
        self.form.rules.settle()

    def action_context(self):
        import contextlib

        return contextlib.nullcontext()

    def set_advanced(self, on: bool, label: str) -> None:
        """The engine's Advanced state (the page sets it from its Advanced switch)."""
        if self.form.rules.advanced == on:
            self.failures.append(f"{label}: the switch is already {'on' if on else 'off'}")
        self.form.rules.set_advanced(on)

    def tick(self, picker, path: str, on: bool, label: str) -> None:
        """A person's click on a dataset's tick: the datasets control's user_tick (its row added when it has none)."""
        row = picker.rows.get(picker.key(path))
        if row is not None and bool(row["use"]) == on:
            self.failures.append(f"{label}: the tick is already {'on' if on else 'off'} (a step that does nothing)")
        picker.user_tick(path, on)

    def check_user_can(self, widget, value, label) -> None:
        """Greyed out or not one of its choices (a Control does not follow the page's visibility bindings)."""
        if not getattr(widget, "enabled", True):
            self.failures.append(f"{label}: the control is disabled")
        options = option_keys(widget)
        if options is not None and value is not None and value not in options and not isinstance(value, list):
            self.failures.append(f"{label}: not one of its choices")

    async def run(self, dump_controls: bool = False) -> dict:
        timing = {}
        t0 = time.monotonic()
        await self.new_page()
        timing["first_page"] = round(time.monotonic() - t0, 1)
        out = {"fresh": self.record(full=True), "scenarios": {}}
        for i, (name, steps) in enumerate(SCENARIOS + [BOTH_PATHS]):  # (no User API run of both_paths: no browser)
            if i:
                await self.new_page()
            out["scenarios"][name] = [await self.step(a) for a in steps]
        timing["total"] = round(time.monotonic() - t0, 1)
        timing["pages"] = self.pages
        out["failures"] = list(self.failures)
        return out, timing


def browser_value(widget, value):
    """What the browser's change event sends: a number box (or the headless form's number Control) sends a float."""
    from nicegui import ui

    number = isinstance(widget, ui.number) or (type(widget).__name__ == "Control" and widget.kind == "number")
    if number and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def describe(action: tuple) -> str:
    kind = action[0]
    if kind in ("set", "extra"):
        return f"{action[1]}={action[2]}"
    if kind == "advanced":
        return f"Advanced={'on' if action[1] else 'off'}"
    if kind == "type":
        return f"{action[1]} typed {action[2]}"
    if kind == "tick":
        return f"{'tick' if action[2] else 'untick'} {action[1]}"
    if kind == "load":
        return "load " + ", ".join(f"{k}={v}" for k, v in sorted(action[1].items()))
    return kind


# ---------------------------------------------------------------- the golden file
def dumps(value, indent: int = 0) -> str:
    """JSON with sorted keys, one key per line; a list on one line, except a scenario's list of steps."""
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(k)}: {dumps(value[k], indent + 1)}" for k in sorted(value)]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and any(isinstance(v, dict) and "step" in v for v in value):
        return "[\n" + ",\n".join(inner + dumps(v, indent + 1) for v in value) + "\n" + pad + "]"
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def compare(golden: dict, now: dict) -> list[str]:
    """Readable differences: per scenario step, each record field that changed ("(absent)": not recorded, so as on a
    fresh page, or no notices)."""
    out = []
    absent = object()

    def show(value) -> str:
        return "(absent)" if value is absent else json.dumps(value)

    def fields(where: str, a: dict, b: dict) -> None:
        for key in sorted(set(a) | set(b)):
            av, bv = a.get(key, absent), b.get(key, absent)
            if key == "step" or av == bv:
                continue
            if isinstance(av, dict) or isinstance(bv, dict):
                av, bv = ({} if v is absent else v for v in (av, bv))
                for k in sorted(set(av) | set(bv)):
                    x, y = av.get(k, absent), bv.get(k, absent)
                    if x != y:
                        out.append(f"{where} {key}.{k}: golden {show(x)}, now {show(y)}")
            elif key in ("family_limited", "limited_enabled", "disabled", "enabled"):  # lists of setting names
                av, bv = ([] if v is absent else v for v in (av, bv))
                out.append(f"{where} {key}: now also {json.dumps([k for k in bv if k not in av])}, "
                           f"no longer {json.dumps([k for k in av if k not in bv])}")
            else:
                out.append(f"{where} {key}: golden {show(av)}, now {show(bv)}")

    fields("fresh page:", golden.get("fresh", {}), now.get("fresh", {}))
    gs, ns = golden.get("scenarios", {}), now.get("scenarios", {})
    for name in sorted(set(gs) | set(ns)):
        if name not in ns or name not in gs:
            out.append(f"scenario {name}: {'gone' if name not in ns else 'new'}")
            continue
        a, b = gs[name], ns[name]
        for i in range(max(len(a), len(b))):
            if i >= len(a) or i >= len(b):
                out.append(f"{name} step {i + 1}: {'gone' if i >= len(b) else 'new'}")
                continue
            where = f"{name} step {i + 1} ({b[i].get('step')}):"
            if a[i].get("step") != b[i].get("step"):
                out.append(f"{where} the golden's step is {a[i].get('step')}")
            fields(where, a[i], b[i])
    if golden.get("failures") != now.get("failures"):
        out.append(f"failures: golden {golden.get('failures')}, now {now.get('failures')}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help=f"write the recording to {GOLDEN.name}")
    mode.add_argument("--out", type=Path, help="write the recording to this file instead")
    mode.add_argument("--check", action="store_true", help="compare with the golden; exit 1 on any difference")
    mode.add_argument("--dump-controls", action="store_true",
                      help=f"write the fresh page's control spec to rulztrainer/app/{SPEC.name}")
    mode.add_argument("--devices", type=Path,
                      help="write the device controls of fresh pages with no, one and two GPUs faked (and of the "
                           "headless form given the same, and rules.device_entries) to this JSON file")
    ap.add_argument("--headless", action="store_true",
                    help="run the scenarios on the headless form (webui.headless_form) instead of the page")
    ap.add_argument("--verbose", action="store_true", help="also print the slowest pages and steps")
    args = ap.parse_args(argv)
    if args.headless and (args.write or args.dump_controls or args.devices):
        ap.error("--headless records with --check or --out only: the golden and the spec come from the real page")
    out_path = args.out.resolve() if args.out else None
    t0 = time.monotonic()
    tmp = setup_environment()
    try:
        recorder = (HeadlessRecorder if args.headless else Recorder)(tmp)
        imported = round(time.monotonic() - t0, 1)
        if args.devices:
            found, _timing = asyncio.run(recorder.run(devices=True))
            args.devices.write_text(json.dumps(found, indent=1), encoding="utf-8", newline="\n")
            return 0
        recording, timing = asyncio.run(recorder.run(dump_controls=args.dump_controls))
    finally:
        os.chdir(APP)
        for _ in range(20):  # a lock file a page's worker thread still holds open cannot go yet on Windows
            shutil.rmtree(tmp, ignore_errors=True)
            if not tmp.exists():
                break
            time.sleep(0.25)
    import nicegui

    if args.dump_controls:
        text = spec_text(recorder.spec)
        SPEC.write_text(text, encoding="utf-8", newline="\n")
        print(f"NiceGUI {nicegui.__version__}: wrote {SPEC} ({len(recorder.spec['controls'])} controls, "
              f"{len(recorder.spec['wiring'])} wiring calls); import {imported} s, page {timing['first_page']} s")
        return 0
    steps = sum(len(s) for s in recording["scenarios"].values())
    where = "the headless form" if args.headless else f"NiceGUI {nicegui.__version__}"
    print(f"{where}: {len(recording['scenarios'])} scenarios, {steps} steps, {timing['pages']} "
          f"pages; import {imported} s, first page {timing['first_page']} s, run {timing['total']} s", flush=True)
    if args.verbose:
        for what, seconds in sorted(recorder.timings, key=lambda x: -x[1])[:12]:
            print(f"  {seconds:5.2f} s  {what}")
        steps_time = sum(s for w, s in recorder.timings if not w.startswith("page "))
        print(f"  steps {steps_time:.1f} s, pages {sum(s for w, s in recorder.timings if w.startswith('page ')):.1f} s")
    for text in sorted(set(recorder.background)):
        print(f"(a background task raised: {text})", flush=True)
    for line in recorder.spec_problems:
        print(f"control spec: {line}")
    if recorder.spec_problems:
        print(f"{len(recorder.spec_problems)} differences between the page and {SPEC.name}. {REGENERATE_SPEC}")
    text = dumps(recording) + "\n"
    if args.write or out_path:
        target = out_path or GOLDEN
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {target} ({text.count(chr(10))} lines, {len(text.encode('utf-8'))} bytes)")
        return 1 if recording["failures"] or recorder.spec_problems else 0
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    diffs = compare(golden, json.loads(text))
    for line in diffs[:200]:
        print(line)
    if len(diffs) > 200:
        print(f"... and {len(diffs) - 200} more")
    if diffs:
        print(f"\n{len(diffs)} differences from {GOLDEN.name}" + (" on the headless form" if args.headless else "")
              + f". {REGENERATE}")
        return 1
    print(f"the recording{' of the headless form' if args.headless else ''} matches {GOLDEN.name}")
    return 1 if recorder.spec_problems else 0


if __name__ == "__main__":
    sys.exit(main())
