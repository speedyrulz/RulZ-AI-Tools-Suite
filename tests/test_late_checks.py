"""Settings that used to pass the checks at Start and fail only after the trainer had started (rulztrainer.latechecks,
run by runplan.first_checks, and the optimizer rule in TrainConfig.validate): each is refused before the
start with a message naming its setting, and the working settings next to it are not. CPU only: the layouts are meta
builds, no weights are read and nothing is downloaded."""
import copy
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs, latechecks, runplan  # noqa: E402
from rulztrainer.config import ARCH_NAMES, COMFY_DIFFUSION_FILES, MODEL_PRESETS, TrainConfig  # noqa: E402
from rulztrainer.lora import KINDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KREA = dict(model_arch="krea2", model_path="krea/Krea-2-Raw")
ZIMAGE = dict(model_arch="zimage", model_path="Tongyi-MAI/Z-Image")
FIBO = dict(model_arch="fibo2", model_path="briaai/Fibo-2.0-dev")
# validate() allows only these network types on these families (their LoRA files are kohya's plain layout)
PLAIN_ONLY = {"anima": ("lora", "psoft", "hra"), "sdxl": ("lora", "psoft", "hra")}


@pytest.fixture(autouse=True)
def quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture
def ds(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d


def make(ds, **kw):
    base = dict(dataset_dir=str(ds), trigger_word="ohwx", output_dir=str(ds.parent / "out"))
    base.update(kw)
    return TrainConfig(**base)


def refusal(cfg, wait=None):
    """first_checks' refusal on a copy (None: it passes)."""
    try:
        runplan.first_checks(copy.deepcopy(cfg), wait=wait)
    except ValueError as e:
        return str(e)
    return None


def family_setup(fam):
    """A published model of the family: its single-file download, else its Hugging Face repo."""
    for path in COMFY_DIFFUSION_FILES:
        if archs.guess_arch_name(TrainConfig(model_path=path)) == fam:
            return dict(model_source="files", model_path=path)
    for path in MODEL_PRESETS.values():
        if archs.guess_arch_name(TrainConfig(model_path=path, model_source="hf")) == fam:
            return dict(model_source="hf", model_path=path)
    return {"model_source": "hf", "model_path": {"pan2": "IFM/PAN2", "ltx25": "Lightricks/LTX-2.5-Diffusers",
                                                  "ostris_mgit": "ostris/ostris_mgit_preview",
                                                  "sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}.get(fam, "x/y")}


def race(ds, rows, **kw):
    return make(ds, race=True, probe_every=50, face_refs=[str(ds)], probe_face_prompt="a photo of ohwx",
                race_configs=rows, **kw)


# ---------------------------------------------------------------- neighbours that work


def test_default_config_and_example_yaml_pass(ds):
    assert refusal(make(ds)) is None
    cfg = TrainConfig.load(ROOT / "configs" / "example.yaml")
    cfg.dataset_dir, cfg.output_dir = str(ds), str(ds.parent / "out")
    assert refusal(cfg) is None


@pytest.mark.parametrize("fam", ARCH_NAMES)
def test_every_family_with_its_defaults_passes(ds, fam):
    setup = family_setup(fam)
    assert refusal(make(ds, model_arch=fam, **setup)) is None
    assert refusal(make(ds, model_arch="auto", **setup)) is None


@pytest.mark.parametrize("fam", [f for f in ARCH_NAMES if f != "sdxl"])  # (SDXL's first build imports diffusers)
def test_every_network_type_that_works_passes(ds, fam):
    setup = family_setup(fam)
    for kind in PLAIN_ONLY.get(fam, KINDS):
        if fam == "krea2" and kind in ("boft", "glora", "hra"):
            continue  # (refused: test_layer_shapes)
        assert refusal(make(ds, model_arch=fam, network_type=kind, **setup)) is None, (fam, kind)


def test_guessed_family_is_not_refused(ds, tmp_path):
    custom = tmp_path / "my_model.safetensors"
    custom.write_bytes(b"not a safetensors file")
    # model_arch auto with a file whose header cannot be read: the family is a guess from the names
    cfg = make(ds, model_source="files", transformer_file=str(custom), model_path="IFM/PAN2",
               network_type="boft", lora_blocks="900-950", multi_gpu="model_split",
               split_plan="cuda:0=0-5;cuda:1=6-10", high_noise_downscale=0.5)
    assert refusal(cfg) is None
    # an explicit family with a custom file: its layout may differ from the reference, so no layout refusals
    assert refusal(make(ds, transformer_file=str(custom), network_type="boft", lora_blocks="900-950", **KREA)) is None


def test_custom_folder_or_repo_is_not_the_reference_layout(ds, tmp_path):
    folder = tmp_path / "my_krea2_variant"
    folder.mkdir()
    for path in (str(folder), "someone/krea2-40-blocks"):
        cfg = make(ds, model_arch="krea2", model_source="hf", model_path=path, network_type="boft",
                   lora_blocks="30-39", multi_gpu="model_split", split_plan="cuda:0=0-30;cuda:1=31-39",
                   id_align=True, id_align_layer=35, face_refs=[str(ds)])
        assert refusal(cfg) is None, path
    # model_arch set by hand on another family's published model: not this family's layout either
    assert refusal(make(ds, model_arch="zimage", model_source="hf", model_path="krea/Krea-2-Raw",
                        lora_blocks="900-950")) is None


def test_resume_keeps_its_layout(ds, tmp_path):
    lora = tmp_path / "old.safetensors"
    lora.write_bytes(b"x")
    assert refusal(make(ds, resume_from=str(lora), lora_blocks="none", **ZIMAGE)) is None


# ---------------------------------------------------------------- item 1: downloads the family has no file for


def test_downloads_the_family_has_no_file_for(ds):
    why = refusal(make(ds, model_arch="moss_image", model_file_quant="fp8"))
    assert why and "model_file_quant 'fp8'" in why
    why = refusal(make(ds, model_arch="pan2", model_path="IFM/PAN2", model_source="files"))
    assert why and "text_encoder_file" in why and "vae_file" in why
    why = refusal(make(ds, model_arch="krea2", model_path="someone/unknown-model", model_source="files"))
    assert why and "model_path" in why
    assert refusal(make(ds, model_arch="moss_image", model_file_quant="bf16")) is None
    assert refusal(make(ds, model_arch="pan2", model_path="IFM/PAN2", model_source="hf")) is None


# ---------------------------------------------------------------- item 2: layer shapes


def test_layer_shapes(ds):
    for kind, words in (("boft", "even number of output channels"), ("glora", "GLoRA rank 16"),
                        ("hra", "HRA rank 16 is larger than the 12 input features")):
        why = refusal(make(ds, network_type=kind, **KREA))
        assert why and words in why and "network_type" in why and "text_fusion.projector" in why, kind
    assert refusal(make(ds, network_type="hra", lora_rank=12, **KREA)) is None
    # without the text fusion's layer (blocks only, which have no small layers): it wraps
    assert refusal(make(ds, network_type="boft", lora_targets=["q", "k", "v", "o"], **KREA)) is None


def test_layer_shapes_in_a_race(ds):
    why = refusal(race(ds, [{"name": "plain"}, {"name": "rot", "network_type": "boft"}], **KREA))
    assert why and why.count("race configuration 'rot'") == 1 and "network_type boft" in why
    why = refusal(race(ds, [{"name": "a", "network_type": "lora"}, {"name": "b", "network_type": "lora"}],
                       network_type="glora", **KREA))
    assert why and "network_type glora" in why  # (the run wraps every row's layers with its own kind first)
    assert refusal(race(ds, [{"name": "a"}, {"name": "b", "lora_rank": 8}], **KREA)) is None


# ---------------------------------------------------------------- item 3: targets and blocks


def test_blocks_that_select_nothing(ds):
    for blocks in ("none", "900-950"):
        why = refusal(make(ds, lora_blocks=blocks, **ZIMAGE))
        assert why and why.startswith("No LoRA modules selected") and "lora_blocks" in why, blocks
    why = refusal(make(ds, lora_blocks="none", finetune=True, optimizer="adafactor", **ZIMAGE))
    assert why and why.startswith("No layers selected to fine-tune")
    why = refusal(make(ds, lora_targets=["nothing_here"]))
    assert why and "lora_targets ['nothing_here']" in why
    # Krea 2 keeps layers outside its blocks: lora_blocks none still trains them
    assert refusal(make(ds, lora_blocks="none", **KREA)) is None
    assert refusal(make(ds, lora_blocks="0-5", **ZIMAGE)) is None
    # still_lora_blocks replace lora_blocks when the dataset has no clips: one layout that selects something is enough
    assert refusal(make(ds, lora_blocks="none", still_lora_blocks="0-5", **ZIMAGE)) is None


def test_blocks_that_cannot_be_read(ds):
    for blocks in ("abc", "10-"):
        why = refusal(make(ds, lora_blocks=blocks))
        assert why and f"lora_blocks {blocks!r} cannot be read" in why, blocks
        assert refusal(make(ds, lora_blocks=blocks, model_arch="auto", transformer_link="")) is not None
    for blocks in ("", "all", "even", "odd", "0-9,20", "41-0"):
        assert refusal(make(ds, lora_blocks=blocks)) is None, blocks


def test_race_row_that_selects_nothing(ds):
    why = refusal(race(ds, [{"name": "a"}, {"name": "empty", "lora_blocks": "none"}], **ZIMAGE))
    assert why and why.count("race configuration 'empty'") == 1 and "no LoRA modules selected" in why
    why = refusal(race(ds, [{"name": "a"}, {"name": "bad", "lora_blocks": "abc"}]))
    assert why and why.count("race configuration 'bad'") == 1
    assert refusal(race(ds, [{"name": "a"}, {"name": "b", "lora_blocks": "0-5"}], **ZIMAGE)) is None


# ---------------------------------------------------------------- item 4: probes off


def test_step_up_and_race_need_a_probe_prompt(ds):
    kw = dict(probe_every=50, face_refs=[str(ds)])
    why = refusal(make(ds, resolution_step_up=True, resolutions=[1.0, 2.0], **kw))
    assert why and "probe_face_prompt" in why and "resolution_step_up" in why
    assert refusal(make(ds, resolution_step_up=True, resolutions=[1.0, 2.0], probe_face_prompt="ohwx", **kw)) is None
    cfg = race(ds, [{"name": "a"}, {"name": "b", "lora_rank": 8}])
    cfg.probe_face_prompt = ""
    why = refusal(cfg)
    assert why and "configuration race" in why and "probe_body_prompt" in why
    cfg.probe_body_prompt = "ohwx, full body"
    assert refusal(cfg) is None
    # LoRA Isolation with two or more people probes each person with their own prompts (the data decides)
    assert refusal(make(ds, resolution_step_up=True, resolutions=[1.0, 2.0], isolation=True, **kw)) is None


# ---------------------------------------------------------------- item 5: smaller latents


def test_high_noise_downscale_by_family(ds):
    why = refusal(make(ds, model_arch="wan22_14b_i2v", model_source="hf",
                       model_path="Wan-AI/Wan2.2-I2V-A14B-Diffusers", high_noise_downscale=0.5))
    assert why and "high_noise_downscale" in why
    why = refusal(make(ds, model_arch="ostris_mgit", model_source="hf", model_path="ostris/ostris_mgit_preview",
                       high_noise_downscale=0.5))
    assert why and "high_noise_downscale" in why
    for fam in ("ltx2", "minimax_h3", "moss_image"):
        assert refusal(make(ds, model_arch=fam, high_noise_downscale=0.5, **{
            k: v for k, v in family_setup(fam).items()})) is None, fam


# ---------------------------------------------------------------- item 6: split plan


def test_split_plan(ds):
    kw = dict(multi_gpu="model_split", devices="cuda:0,cuda:1")
    why = refusal(make(ds, split_plan="nonsense", **kw))
    assert why and "split_plan 'nonsense' cannot be read" in why
    why = refusal(make(ds, split_plan="cuda:0=0-30;cuda:1=20-41", **kw))
    assert why and "assigned twice" in why and "split_plan" in why
    why = refusal(make(ds, split_plan="cuda:0=0-20", **kw))
    assert why and "unassigned" in why
    assert refusal(make(ds, split_plan="cuda:0=0-20;cuda:1=21-41", **kw)) is None
    assert refusal(make(ds, split_plan="", **kw)) is None
    # one device: the trainer turns model_split off and never reads the plan
    assert refusal(make(ds, split_plan="nonsense", multi_gpu="model_split", devices="cuda:0")) is None
    assert refusal(make(ds, split_plan="nonsense")) is None


# ---------------------------------------------------------------- item 7: alignment blocks


def test_alignment_blocks(ds):
    why = refusal(make(ds, id_align=True, id_align_layer=99, face_refs=[str(ds)]))
    assert why and "id_align_layer 99" in why
    assert refusal(make(ds, id_align=True, id_align_layer=-1, face_refs=[str(ds)])) is None
    assert refusal(make(ds, id_align=True, id_align_layer=41, face_refs=[str(ds)])) is None
    for spec in ("99", "a,b", "-1"):
        why = refusal(make(ds, attn_localize=True, attn_localize_layers=spec))
        assert why and "attn_localize_layers" in why, spec
    assert refusal(make(ds, attn_localize=True, attn_localize_layers="10,21")) is None
    assert refusal(make(ds, attn_localize=True)) is None
    why = refusal(make(ds, attn_localize=True, attn_localize_layers="5", **FIBO))
    assert why and "[6, 14, 22, 30, 38]" in why
    assert refusal(make(ds, attn_localize=True, attn_localize_layers="6,14", **FIBO)) is None
    assert refusal(make(ds, attn_localize=True, **FIBO)) is None


# ---------------------------------------------------------------- item 8: optimizer numbers


def test_optimizer_numbers(ds):
    for kw, words in ((dict(learning_rate=-1e-4), "learning_rate of 0 or more"),
                      (dict(weight_decay=-0.1), "weight_decay of 0 or more"),
                      (dict(optimizer="adamw8bit", learning_rate=-1e-4), "optimizer adamw8bit"),
                      (dict(optimizer="muon", weight_decay=-0.1), "optimizer muon"),
                      (dict(optimizer="came", learning_rate=0.0), "optimizer came needs a learning_rate above 0"),
                      (dict(finetune=True, optimizer="adafactor", finetune_step_in_backward=True, learning_rate=0.0),
                       "finetune_step_in_backward")):
        why = refusal(make(ds, **kw))
        assert why and words in why, kw
    for kw in (dict(learning_rate=0.0), dict(optimizer="adafactor", learning_rate=0.0),
               dict(optimizer="automagic3", learning_rate=0.0), dict(finetune=True, optimizer="adamw",
                                                                     weight_decay=-0.1, learning_rate=1e-6),
               dict(optimizer="came", learning_rate=1e-5)):
        assert refusal(make(ds, **kw)) is None, kw


def test_optimizer_numbers_in_a_race(ds):
    why = refusal(race(ds, [{"name": "a"}, {"name": "neg", "learning_rate": -1e-4}]))
    assert why and why.count("race configuration 'neg'") == 1 and "learning_rate" in why


# ---------------------------------------------------------------- item 10: isolation trigger


def test_isolation_needs_a_trigger(ds):
    why = refusal(make(ds, isolation=True, trigger_word=""))
    assert why and "trigger_word" in why
    why = refusal(make(ds, isolation=True, trigger_word="   "))
    assert why and "trigger_word is blank" in why
    assert refusal(make(ds, isolation=True)) is None
    assert refusal(make(ds, isolation=True, trigger_word="", dataset_dir="",
                        datasets=[{"path": str(ds), "trigger": "ohwx"}])) is None


# ---------------------------------------------------------------- item 11: edit pictures on another family


def test_edit_pictures_need_fibo(ds):
    (ds / "control").mkdir()
    why = refusal(make(ds, dataset_dir="", trigger_word="ohwx", model_path="krea/Krea-2-Raw",
                       datasets=[{"path": str(ds), "control_dir": "control"}]))
    assert why and "control_dir" in why and "Krea 2" in why
    assert refusal(make(ds, dataset_dir="", model_path="briaai/Fibo-2.0-edit-turbo",
                        datasets=[{"path": str(ds), "control_dir": "control"}])) is None


# ---------------------------------------------------------------- waiting, speed


def _h3_header_file(path, gate=False):
    """A file with the keys an H3 diffusion model is told by (tiny tensors), and FastH3's extra layer with gate."""
    import torch
    from safetensors.torch import save_file

    keys = ["video_patch_proj.weight", "audio_patch_proj.weight", "condition_proj.weight"]
    if gate:
        keys.append("blocks.0.attn.to_gate_compress.weight")
    save_file({k: torch.zeros(2, 2) for k in keys}, str(path))
    return str(path)


def _h3_folder(path, gate=True, sub="transformer"):
    """A diffusers MiniMax H3 folder down to what tells the family and FastH3 (with gate): sub's config and index."""
    names = ["patch_embed.weight", "transformer_blocks.0.attn.to_q.weight"]
    if gate:
        names.append("transformer_blocks.0.attn.to_gate_compress.weight")
    (path / sub).mkdir(parents=True)
    (path / sub / "config.json").write_text('{"_class_name": "MiniMaxH3Transformer3DModel"}', encoding="utf-8")
    (path / sub / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "diffusion_pytorch_model-00001-of-00001.safetensors" for k in names}}),
        encoding="utf-8")
    return str(path)


def test_a_fasth3_file_is_refused_before_the_start(ds, tmp_path):
    """The trainer reads the diffusion model only after the captions and pictures are cached: a FastH3 file (H3 with a
    sparse-attention layer in every block) is refused by its header at Start instead."""
    fast = _h3_header_file(tmp_path / "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", gate=True)
    plain = _h3_header_file(tmp_path / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    h3 = dict(model_arch="minimax_h3", model_path="MiniMaxAI/MiniMax-H3")
    assert refusal(make(ds, transformer_file=plain, **h3)) is None
    for arch in ("minimax_h3", "auto"):  # auto: the header says H3
        text = refusal(make(ds, transformer_file=fast, **{**h3, "model_arch": arch}))
        assert text and text.startswith("transformer_file: ") and "FastH3" in text, text
    text = refusal(make(ds, transformer_file=plain, sample_model_path=fast, **h3))
    assert text and text.startswith("sample_model_path: ") and "FastH3" in text, text
    # with the Hugging Face source the file is not read; a local folder's transformer/ is
    assert refusal(make(ds, transformer_file=fast, model_source="hf", **h3)) is None
    folder = _h3_folder(tmp_path / "FastVideo-FastH3-8-Step-V2")
    for arch in ("minimax_h3", "auto"):  # auto: what the page writes for a folder of one's own
        text = refusal(make(ds, model_arch=arch, model_path=folder, model_source="hf"))
        assert text and text.startswith("model_path: ") and "FastH3" in text, (arch, text)
    # another family's run never reads the file for this
    assert refusal(make(ds, **KREA)) is None


def test_a_fasth3_folder_is_told_when_the_family_is_not_known(ds, tmp_path):
    """model_arch auto and a folder: the family is known only once the trainer runs, FastH3's own layer already here.
    An ordinary folder passes, and its index is read once, not at every settings change."""
    from rulztrainer.h3 import fasth3

    plain = _h3_folder(tmp_path / "my-h3", gate=False)
    fast = _h3_folder(tmp_path / "FastVideo-FastH3-8-Step-V2")
    omni = _h3_folder(tmp_path / "FastVideo-FastH3-Omni-8-Step-V1", sub="transformer_ref")  # it has no transformer/
    hf = dict(model_arch="auto", model_source="hf")
    assert refusal(make(ds, model_path=plain, **hf)) is None
    assert refusal(make(ds, model_path=str(tmp_path), **hf)) is None  # (a folder that holds no model)
    assert refusal(make(ds, model_path="someone/some-model", **hf)) is None
    for key, kw in (("model_path", dict(model_path=omni)), ("model_path", dict(model_path=omni + "#ref2va")),
                    ("model_path", dict(model_path=omni, model_arch="minimax_h3")),
                    ("sample_model_path", dict(model_path=plain, sample_model_path=fast)),
                    ("sample_model_path", dict(model_path=plain, sample_model_path=omni)),
                    ("sample_model_path", dict(model_path=plain, sample_model_path=omni, model_arch="minimax_h3"))):
        text = refusal(make(ds, **{**hf, **kw}))
        assert text and text.startswith(key + ": ") and "FastH3" in text, (kw, text)
    # a fine-tune ignores the sampling model
    assert refusal(make(ds, model_path=plain, sample_model_path=fast, finetune=True, **hf)) is None
    fasth3._has_gate.cache_clear()
    for _ in range(3):
        assert refusal(make(ds, model_path=plain, **hf)) is None
    assert fasth3._has_gate.cache_info().misses == 1


@pytest.mark.parametrize("arch,suffix,sub", [("auto", "", "transformer"), ("minimax_h3", "", "transformer"),
                                              ("minimax_h3", "#ref2va", "transformer_ref")])
def test_a_downloaded_fasth3_repo_stops_the_run_before_the_dataset_is_read(ds, tmp_path, monkeypatch, arch, suffix, sub):
    """A repo id is a folder only once the trainer has downloaded it: refused then, not by the loader after the face
    analysis and the caching."""
    from rulztrainer import trainer as T

    class Read(Exception):
        """The run got as far as the dataset."""

    def scan(*a, **k):
        raise Read

    cfg = make(ds, model_arch=arch, model_path="someone/few-step" + suffix, model_source="hf", device="cpu",
               models_dir=str(tmp_path / "models"))
    assert refusal(cfg) is None
    monkeypatch.setattr(T, "scan_dataset", scan)
    family = archs.arch_by_name("moss_image" if arch == "auto" else arch)
    for name, gate, stop in (("fast", True, ValueError), ("plain", False, Read)):
        folder = _h3_folder(tmp_path / name, gate=gate, sub=sub)
        if sub != "transformer":  # the repository's other checkpoint is not the one asked for
            _h3_folder(tmp_path / name, gate=not gate)
        monkeypatch.setattr(family._loading, "resolve_model_dir", lambda *a, _dir=folder, **k: Path(_dir))
        with pytest.raises(stop) as e:
            T.Trainer(copy.deepcopy(cfg))._run()
        assert not gate or str(e.value).startswith("model_path: ") and "FastH3" in str(e.value), str(e.value)


def test_no_wait_gives_no_refusal_until_built(ds, monkeypatch):
    gate = threading.Event()
    real = latechecks._model

    def slow(family):
        gate.wait(10)
        return real(family)

    monkeypatch.setattr(latechecks, "_model", slow)
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())  # (nothing built by the tests before this one)
    monkeypatch.setattr(latechecks, "_models", OrderedDict())
    cfg = make(ds, network_type="boft", lora_blocks="0-5", **KREA)
    assert refusal(cfg, wait=False) is None
    assert refusal(cfg, wait=0.05) is None
    gate.set()
    assert refusal(cfg) is not None  # (waits for the build)


def test_first_checks_stays_fast_after_the_first_call(ds):
    cfgs = [make(ds), make(ds, network_type="hra", lora_rank=12, **KREA), make(ds, lora_blocks="0-9", **ZIMAGE),
            race(ds, [{"name": "a"}, {"name": "b", "lora_rank": 8}], **KREA)]
    for cfg in cfgs:
        refusal(cfg)
    copies = [copy.deepcopy(c) for c in cfgs for _ in range(50)]
    start = time.perf_counter()
    for c in copies:
        runplan.first_checks(c)
    per_call = (time.perf_counter() - start) / len(copies)
    assert per_call < 0.02, per_call  # (about 1 ms on a desktop CPU; a slow CI runner gets room)


def test_pages_never_wait_for_a_model_build(ds, monkeypatch):
    """Every call of first_checks that a page request or a page event waits on (the new UI's draft issues and conflicts,
    the classic and new UI's blocking, the model link's some_family_passes) returns while the meta build it needs is
    still running (the conflicts one after the 0.3 s it gives a build, conflicts.WAIT); only the trainer's own call
    waits for it."""
    import webui
    from rulztrainer.app import conflicts
    from rulztrainer.app.draft import Draft

    state = {"gate": threading.Event(), "started": threading.Event()}
    real = latechecks._model

    def slow(family):
        gate = state["gate"]  # (this build's own gate: the one worker thread takes the builds one after the other)
        state["started"].set()
        gate.wait(20)
        return real(family)

    monkeypatch.setattr(latechecks, "_model", slow)
    monkeypatch.setattr(webui, "link_families", lambda: ("krea2",))
    cfg = make(ds, network_type="boft", lora_blocks="0-5", **KREA)  # (BOFT on Krea 2's odd layers: a refusal once built)

    def fresh():
        state["gate"].set()  # (lets the build of the call before finish, so this one's is the next on the worker)
        state["gate"], state["started"] = threading.Event(), threading.Event()
        monkeypatch.setattr(latechecks, "_jobs", OrderedDict())  # (nothing built by the tests before this one)
        monkeypatch.setattr(latechecks, "_models", OrderedDict())

    calls = {
        "draft issues": lambda: Draft._issues(copy.deepcopy(cfg)),
        "conflicts.refusal": lambda: conflicts.refusal(cfg),
        "webui.blocking": lambda: webui.blocking(cfg),
        "webui.some_family_passes": lambda: webui.some_family_passes(cfg),
    }
    try:
        for name, call in calls.items():
            fresh()
            begin = time.perf_counter()
            call()
            took = time.perf_counter() - begin
            assert state["started"].wait(5), f"{name}: the check never reached the model build"
            assert not state["gate"].is_set() and took < 5, (name, took)
    finally:
        state["gate"].set()
    assert refusal(cfg) is not None  # (the trainer's own call waits for the build, and then refuses)


def test_watch_counts_the_rules_skipped_for_want_of_a_build(ds, monkeypatch):
    gate = threading.Event()
    real = latechecks._model

    def slow(family):
        gate.wait(20)
        return real(family)

    monkeypatch.setattr(latechecks, "_model", slow)
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())  # (nothing built by the tests before this one)
    monkeypatch.setattr(latechecks, "_models", OrderedDict())
    monkeypatch.setattr(latechecks, "_failed_at", {})
    cfg = make(ds, network_type="boft", lora_blocks="0-5", **KREA)
    try:
        with latechecks.watch() as outer:
            with latechecks.watch() as seen:
                assert refusal(cfg, wait=False) is None
            assert seen.pending and seen.later >= 1
            assert outer.later == seen.later  # (scopes nest: the outer counts the inner's)
        with latechecks.watch() as plain:  # (a config no rule of which needs a build: nothing is skipped)
            assert refusal(make(ds), wait=False) is None
        assert not plain.pending and plain.later == 0
        assert refusal(cfg, wait=False) is None  # (no scope open: nothing to count, nothing raised)
    finally:
        gate.set()
    assert refusal(cfg) is not None  # (the trainer's own call waits for the build, and then refuses)
    with latechecks.watch() as done:  # (built: the same ask is final)
        assert refusal(cfg, wait=False) is not None
    assert not done.pending


def pass_time():
    """RETRY_AFTER has gone by for every job that raised (no sleeping: the failures are dated earlier)."""
    for key in list(latechecks._failed_at):
        latechecks._failed_at[key] -= latechecks.RETRY_AFTER + 1


def test_a_build_that_raised_is_tried_again_after_a_while_and_never_refuses(ds, monkeypatch):
    calls = []
    real = latechecks._model

    def flaky(family):
        calls.append(family)
        if len(calls) == 1:
            raise RuntimeError("the first build broke")
        return real(family)

    monkeypatch.setattr(latechecks, "_model", flaky)
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())
    monkeypatch.setattr(latechecks, "_models", OrderedDict())
    monkeypatch.setattr(latechecks, "_failed_at", {})
    monkeypatch.setattr(latechecks, "RETRY_AFTER", 600.0)
    cfg = make(ds, network_type="boft", lora_blocks="0-5", **KREA)
    assert refusal(cfg) is None  # (the build raised: no refusal, even for the trainer's own call)
    assert len(calls) == 1
    with latechecks.watch() as seen:  # (a failure is not "not ready yet": nothing for a caller to wait for)
        assert refusal(cfg, wait=False) is None
        assert refusal(cfg) is None
    assert len(calls) == 1 and not seen.pending  # (and not built again at every ask)
    pass_time()
    assert refusal(cfg) is not None  # (built again: it works now)
    assert len(calls) == 2
    assert refusal(cfg) is not None and len(calls) == 2  # (and kept)
    assert not latechecks._failed_at


def test_a_job_that_keeps_failing_is_retried_at_most_once_per_window(ds, monkeypatch):
    calls = []

    def broken(family):
        calls.append(family)
        raise RuntimeError("always")

    monkeypatch.setattr(latechecks, "_model", broken)
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())
    monkeypatch.setattr(latechecks, "_models", OrderedDict())
    monkeypatch.setattr(latechecks, "_failed_at", {})
    monkeypatch.setattr(latechecks, "RETRY_AFTER", 600.0)
    cfg = make(ds, network_type="boft", lora_blocks="0-5", **KREA)
    for _ in range(20):
        assert refusal(cfg) is None
    assert len(calls) == 1
    pass_time()
    for _ in range(20):
        assert refusal(cfg) is None
    assert len(calls) == 2


# ---------------------------------------------------------------- an empty quant select (null in a saved config)

WAN5B = dict(model_source="files", model_path="Wan-AI/Wan2.2-TI2V-5B-Diffusers")  # (bf16 files only: no int8_convrot)


def test_a_loaded_config_leaves_the_quant_select_empty_and_it_is_saved_as_the_default(ds):
    """Load of a config whose family has no file in the default format (model_file_quant int8_convrot, Wan 2.2 5B has
    bf16 only) leaves the select empty (QUANT_CHOICES, tests/golden/model_rules.json); the config it then saves used to
    hold null, which the run refused after its start ("model_file_quant None: ... has bf16")."""
    import webui

    form = webui.headless_form()
    form._load_config(make(ds, **WAN5B))
    assert form.w["model_file_quant"].value is None  # (the page's own way, left alone)
    cfg = form.to_config()
    assert (cfg.model_file_quant, cfg.text_encoder_file_quant) == ("int8_convrot", "int8_convrot")
    assert refusal(cfg) is None


def test_an_empty_quant_in_a_config_takes_its_default_and_the_run_plan_holds(ds):
    from rulztrainer.comfy_files import planned_downloads
    from rulztrainer.config import QUANT_FIELDS

    cfg = make(ds, model_file_quant=None, text_encoder_file_quant="", transformer_quant=None, text_encoder_quant=" ",
               sample_model_quant=None, **WAN5B)
    with pytest.raises(ValueError, match="model_file_quant None"):
        planned_downloads(cfg)  # (what the trainer's download step did with the null)
    assert refusal(cfg) is None
    after = copy.deepcopy(cfg)
    runplan.first_checks(after)
    defaults = {f.name: f.default for f in TrainConfig.__dataclass_fields__.values() if f.name in QUANT_FIELDS}
    assert {k: getattr(after, k) for k in QUANT_FIELDS} == defaults
    assert defaults["model_file_quant"] == "int8_convrot"
    assert ("transformer_file", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors") in planned_downloads(after)
    # a quant that is set is left alone (and a wrong one is still refused: model_file_quant fp8_scaled has no 5B file)
    why = refusal(make(ds, model_file_quant="fp8_scaled", **WAN5B))
    assert why and "model_file_quant 'fp8_scaled'" in why
