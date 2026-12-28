"""Work the training core does once instead of every time, or not at all, with the answers unchanged: the text encoder a
prompt cache needs, the encoded I2V start picture, the maps' LoRA-off forwards, the sweep's kept noise, the render's
step counter in status.json, a resumed average's copy, and the rank and alpha every saved file names."""
import dataclasses
import json
import os
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from rulztrainer import dataset as D
from rulztrainer import lora as L
from rulztrainer import regionsweep as RS
from rulztrainer import trainer as T
from rulztrainer import trainmaps as TM
from rulztrainer.config import TrainConfig
from rulztrainer.race import Variant
from rulztrainer.trainer import RenderJob, SampleSlot
from test_ema import _trainer, lora
from test_regionsweep import FakeArch
from test_run_safety import _go, _job, rig  # noqa: F401  (rig: a fixture)
from test_trainmaps import ToyModel, _probes

# ---------------------------------------------------------------- item 3: only the text encoder that is missing files


def _text_setup(tmp_path):
    """A run whose sampling model reads its prompts with a text encoder of its own; `loaded` names each one loaded."""
    cfg = TrainConfig(dataset_dir=str(tmp_path / "set"), output_dir=str(tmp_path / "out"), job_name="job",
                      sample_prompts=["a cat"], probe_every=0)

    def sampling_cfg(c):  # (another length read: files of its own)
        return dataclasses.replace(c, max_token_length=c.max_token_length + 1)

    scfg = sampling_cfg(cfg)
    assert D.text_cache_path(scfg, "a cat") != D.text_cache_path(cfg, "a cat")
    D.text_cache_path(cfg, "").parent.mkdir(parents=True, exist_ok=True)
    D.text_cache_path(scfg, "").parent.mkdir(parents=True, exist_ok=True)
    loaded = []

    class Encoder(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value, self.w = value, torch.nn.Parameter(torch.zeros(1))

    def get_text_encoder(c, model_dir):
        loaded.append("main" if c is cfg else "sampling")
        return Encoder(1.0 if c is cfg else 2.0), None

    trainer = SimpleNamespace(
        cfg=cfg, model_dir=None, isolation=None, status=SimpleNamespace(update=lambda **kw: None),
        arch=SimpleNamespace(sampling_text_cfg=sampling_cfg, get_text_encoder=get_text_encoder,
                             get_vae=lambda c, d: VAE(),
                             encode_prompts=lambda te, tok, texts, max_length, images=None: [
                                 torch.full((3, 4), te.value) for _ in texts],
                             default_negative="bad", preview_negative=lambda cfg, frames=1: "bad", snap_frames=lambda n: 1, supports_video=False, latent_tag=""),
        _samples_on=lambda: True, _reward_probes=lambda: False, _person_probe_prompts=lambda: [],
        _trigger_off_prompts=lambda cfg, items: [], negative_prompt=lambda what="still": "bad",
        _setup_reference_images=lambda cfg: [], side_devices=lambda: [],
        _extra_text_encoders=lambda te, tok, items, prompts, devices, secs: [(te, tok, "cpu")])
    return trainer, cfg, scfg, loaded


def test_prepare_cache_loads_only_the_text_encoder_whose_files_are_missing(tmp_path):
    trainer, cfg, scfg, loaded = _text_setup(tmp_path)

    def value(c, prompt):
        return float(load_file(str(D.text_cache_path(c, prompt)))["embeds"].mean())

    T.Trainer.prepare_cache(trainer, [])
    assert loaded == ["main", "sampling"]
    for missing, want in ((scfg, ["sampling"]), (cfg, ["main"])):
        loaded.clear()
        D.text_cache_path(missing, "a cat").unlink()
        T.Trainer.prepare_cache(trainer, [])
        assert loaded == want
        assert value(cfg, "a cat") == value(cfg, "bad") == 1.0 and value(scfg, "a cat") == value(scfg, "bad") == 2.0
    loaded.clear()
    T.Trainer.prepare_cache(trainer, [])
    assert loaded == []
    cfg.recache = True  # asked for: both again, whatever is there
    T.Trainer.prepare_cache(trainer, [])
    assert loaded == ["main", "sampling"]


# ---------------------------------------------------------------- items 5 and 14: the sweep's pictures


def test_a_sweep_keeps_its_pictures_but_not_their_noise():
    RS.clear_cache()
    probe = {"key": "p", "held": False, "parts": torch.full((7, 3, 4), 255, dtype=torch.uint8),
             "load": lambda: (torch.zeros(1, 4, 3, 4), torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))}

    class Echo(torch.nn.Module):
        def forward(self, latents, t, embeds, mask):
            return latents.float() * t.view(-1, 1, 1, 1) / 1000

    first = RS.forward_readings(Echo(), "cpu", [probe])
    kept = [t for entry in RS._cache.values() for t in entry[1]]
    held = sum(t.numel() * t.element_size() for entry in RS._cache.values()
               for t in _tensors(entry[1]))
    assert len(kept) == 3 and held == 4 * 12 * 4 + 2 * 4 * 4 + 2  # latents, text, mask: no noise per level
    assert RS._cache_bytes == held + len(RS.SIGMAS) * 4 * 12 * 4  # the limit counts what it did: no more pictures kept
    assert repr(RS.forward_readings(Echo(), "cpu", [probe])) == repr(first)
    RS.clear_cache()


def _tensors(data):
    for t in data:
        yield from _tensors(t) if isinstance(t, (list, tuple)) else (t,)


def test_the_trainer_and_the_worker_load_a_sweep_picture_the_same_way(tmp_path):
    lat, txt = tmp_path / "a.lat", tmp_path / "a.txt"
    save_file({"latent": torch.arange(48.0).reshape(4, 3, 4).to(torch.bfloat16)}, str(lat))
    save_file({"embeds": torch.ones(2, 4)}, str(txt))
    latents, embeds, mask = RS.load_picture(FakeArch(), lat, str(txt))
    assert latents.shape == (1, 4, 3, 4) and latents.dtype == torch.float32
    assert torch.equal(latents.flatten(), torch.arange(48.0))
    assert embeds.shape == (1, 2, 4) and mask.shape == (1, 2)
    assert not hasattr(T.Trainer, "_pair_files")


# ---------------------------------------------------------------- item 6: the maps' LoRA-off forwards


def _capture(maps, model, step, injected=None):
    before = model.calls
    maps.capture(step, step / 10, model, {"l": model.lora} if injected is None else injected, "cpu")
    return model.calls - before


def _maps(tmp_path, off=False):
    probes = _probes()
    if off:
        probes[0]["off"] = {"embeds": torch.full((1, 3, 4), 0.25), "mask": torch.ones(1, 3, dtype=torch.bool)}
    maps = TM.TrainingMaps(tmp_path, probes, every=10)
    maps.start(0, resume=False)
    return maps


def _rows(folder):
    return [json.loads(x)["maps"] for x in (TM.maps_dir(folder) / "maps.jsonl").read_text("utf-8").splitlines()]


@pytest.mark.parametrize("off, first, later", [(False, 6, 3), (True, 12, 6)])
def test_lora_off_predictions_are_made_once(tmp_path, off, first, later):
    model, maps = ToyModel(), _maps(tmp_path / "kept", off)
    assert _capture(maps, model, 0) == 3  # before training: nothing to compare
    assert [_capture(maps, model, s) for s in (10, 20)] == [first, later]
    model.lora_delta = 0.25  # the LoRA learned: the kept half stands, the maps follow
    assert _capture(maps, model, 30) == later
    rows = _rows(tmp_path / "kept")
    for step, row in zip((20, 30), rows[2:]):  # the same maps as a capture that makes every prediction itself
        fresh, other = _maps(tmp_path / f"fresh{step}", off), ToyModel()
        other.lora_delta = 0.5 if step == 20 else 0.25
        _capture(fresh, other, step)
        assert _rows(tmp_path / f"fresh{step}")[0] == row
    assert rows[2] != rows[3] and model.lora.multiplier == 1.0


def test_lora_off_predictions_follow_the_model(tmp_path):
    maps, first, second = _maps(tmp_path), ToyModel(), ToyModel()
    _capture(maps, first, 10)
    assert _capture(maps, second, 20) == 6  # another model: its own predictions
    assert _capture(maps, second, 30) == 3


def test_lora_off_predictions_past_the_limit_are_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(TM, "OFF_BYTES", 2 * 4 * 12 * 4, raising=False)  # room for two of the three noise levels
    maps, model = _maps(tmp_path), ToyModel()
    _capture(maps, model, 10)
    assert _capture(maps, model, 20) == 4
    assert _rows(tmp_path)[0] == _rows(tmp_path)[1]


def test_a_model_with_noise_of_its_own_keeps_no_predictions(tmp_path, monkeypatch):
    from rulztrainer.h3 import model as H3

    monkeypatch.setattr(H3, "placeholder_seed", lambda model: 5)
    monkeypatch.setattr(H3, "same_placeholder_noise", lambda model, seed: nullcontext())
    maps, model = _maps(tmp_path), ToyModel()
    assert [_capture(maps, model, s) for s in (10, 20)] == [6, 6]


# ---------------------------------------------------------------- item 7: the I2V start picture


class VAE(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


def _start_rig(path, colour=(40, 40, 40), age=60.0):
    _write_picture(path, colour, age)
    encoded = []

    def condition_latent(vae, pixels, frames, height, width):
        encoded.append((frames, height, width))
        return torch.full((1, 20, (frames - 1) // 4 + 1, height // 8, width // 8), float(pixels.mean()))

    trainer = T.Trainer.__new__(T.Trainer)
    trainer.arch = SimpleNamespace(condition_latent=condition_latent)
    return trainer, encoded


def _write_picture(path, colour, age):
    Image.new("RGB", (64, 64), colour).save(path, format="BMP")  # (every colour the same number of bytes)
    os.utime(path, (time.time() - age,) * 2)


def test_a_start_picture_is_encoded_once(tmp_path):
    path = tmp_path / "a.png"
    trainer, encoded = _start_rig(path)
    vae = VAE()
    first = trainer._start_condition(vae, str(path), 5, 64, 64)
    want = first.clone()
    first.zero_()  # each caller's copy is its own
    second = trainer._start_condition(VAE(), str(path), 5, 64, 64)  # (another GPU's copy of the same VAE)
    second.zero_()
    assert torch.equal(trainer._start_condition(vae, str(path), 5, 64, 64), want) and len(encoded) == 1
    still = trainer._start_condition(vae, str(path), 1, 64, 64)
    assert still.shape == (1, 20, 8, 8) and len(encoded) == 2  # a picture instead of a clip
    trainer._start_condition(vae, str(path), 5, 32, 64)
    trainer._start_condition(vae.to(torch.float64), str(path), 5, 64, 64)
    assert len(encoded) == 4  # another size, another precision


def test_a_replaced_start_picture_is_encoded_again(tmp_path):
    path = tmp_path / "a.png"
    trainer, encoded = _start_rig(path)
    old = trainer._start_condition(VAE(), str(path), 5, 64, 64)
    _write_picture(path, (200, 200, 200), 30.0)
    new = trainer._start_condition(VAE(), str(path), 5, 64, 64)
    assert len(encoded) == 2 and float(new.mean()) > float(old.mean())
    path.unlink()
    with pytest.raises(FileNotFoundError):
        trainer._start_condition(VAE(), str(path), 5, 64, 64)


def test_a_start_picture_rewritten_within_one_tick_is_read_again(tmp_path):
    path = tmp_path / "a.png"
    trainer, encoded = _start_rig(path, age=0.0)
    stamp = path.stat()
    old = trainer._start_condition(VAE(), str(path), 5, 64, 64)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(path, format="BMP")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert (path.stat().st_mtime_ns, path.stat().st_size) == (stamp.st_mtime_ns, stamp.st_size)
    assert float(trainer._start_condition(VAE(), str(path), 5, 64, 64).mean()) > float(old.mean())


def test_only_the_last_start_pictures_are_kept(tmp_path):
    trainer, encoded = _start_rig(tmp_path / "0.png")
    paths = [tmp_path / f"{i}.png" for i in range(T.START_CONDITIONS + 1)]
    for p in paths:
        _write_picture(p, (40, 40, 40), 60.0)
        trainer._start_condition(VAE(), str(p), 5, 64, 64)
    assert len(trainer._start_conditions) == T.START_CONDITIONS
    trainer._start_condition(VAE(), str(paths[-1]), 5, 64, 64)
    assert len(encoded) == len(paths)
    trainer._start_condition(VAE(), str(paths[0]), 5, 64, 64)  # the oldest had to go
    assert len(encoded) == len(paths) + 1


# ---------------------------------------------------------------- item 9: the step counter in status.json


def _render(tmp_path, monkeypatch, steps, seconds_a_step):
    """One picture rendered in `steps` steps on a clock of its own. Returns every stage status.json was written
    with, and what the status held after each step."""
    clock = [1000.0]
    monkeypatch.setattr(T.time, "monotonic", lambda: clock[0])
    status = T.Status(tmp_path / "status.json")
    written, held, write = [], [], status.write
    status.write = lambda: (written.append(status.data["stage"]), write())

    class Arch:
        name = "pan2"
        supports_video = False

        def pad_embeds(self, rows):
            return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

        def sample(self, *a, progress, **kw):
            for k in range(steps):
                clock[0] += seconds_a_step
                progress(k + 1, steps)
                held.append(status.data["stage"])
            return torch.zeros(1, 4, 2, 2)

        def decode_latents(self, vae, lat):
            return torch.zeros(1, 3, 8, 8)

    _, inj = lora()
    trainer = _trainer(tmp_path, inj, None, decay=0)
    trainer.arch, trainer.status, trainer.sample_graphs = Arch(), status, set()
    text = tmp_path / "text.safetensors"
    save_file({"embeds": torch.zeros(3, 4)}, str(text))
    job = RenderJob("p", 64, 64, steps, 1.0, 0, tmp_path / "x.png", "probe")
    job.text_path = text
    trainer._render_round([SampleSlot(object(), "cpu", None)], [job], torch.ones(1, 3, 4),
                          torch.ones(1, 3, dtype=torch.bool), T._Board(status, ""))
    return written, held


def test_fast_steps_do_not_write_the_status_each_time(tmp_path, monkeypatch):
    written, held = _render(tmp_path, monkeypatch, 20, 0.1)
    assert held == [f"probe | step {k}/20" for k in range(1, 21)]  # the status itself always knows
    assert written[:2] == ["probe | step 0/20", "probe | step 1/20"]
    assert written[-2:] == ["probe | step 20/20", "probe done"]
    assert len(written) <= 11  # 22 texts in 2 seconds: every 0.3 s, and the ends
    assert json.loads((tmp_path / "status.json").read_text("utf-8"))["stage"] == "probe done"


def test_slow_steps_are_all_written(tmp_path, monkeypatch):
    written, _ = _render(tmp_path, monkeypatch, 5, 1.0)
    assert written == [f"probe | step {k}/5" for k in range(6)] + ["probe done"]


def test_a_noted_stage_starts_its_clock_and_goes_out_with_the_next_write(tmp_path):
    status = T.Status(tmp_path / "status.json")
    status.update(stage="training", stage_since=1.0, stage_frac=0.5)
    status.note(stage="probe | step 2/9")
    assert status.data["stage_since"] > 1.0 and status.data["stage_frac"] is None
    since = status.data["stage_since"]
    assert json.loads((tmp_path / "status.json").read_text("utf-8"))["stage"] == "training"
    status.note(stage="probe | step 3/9")
    status.update(step=4)
    out = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert (out["stage"], out["step"], out["stage_since"]) == ("probe | step 3/9", 4, since)


# ---------------------------------------------------------------- item 10: a resumed state's copies


@pytest.mark.parametrize("later", [0.9, 0.0])
def test_a_resumed_states_copies_are_let_go_once_loaded(rig, monkeypatch, later):  # noqa: F811
    from rulztrainer.ema import LoraEMA

    cfg, _, _ = rig
    cfg.lora_ema, cfg.steps, cfg.save_state = 0.9, 2, True
    first = _go(cfg)
    images, loaded = first.ema.images, []
    real = LoraEMA.load_state_dict
    monkeypatch.setattr(LoraEMA, "load_state_dict", lambda self, sd: (real(self, sd), loaded.append(self.images))[0])
    at_setup, setup = [], T.Trainer._setup_alignment
    monkeypatch.setattr(T.Trainer, "_setup_alignment",
                        lambda self, *a: (at_setup.append(self.resumed_alignment), setup(self, *a))[1])
    state = max(_job(cfg).glob("state_*"))
    saved = torch.load(state / "train_state.pt", weights_only=False)
    torch.save({**saved, "id_aligner": {"w": torch.zeros(2)}}, state / "train_state.pt")  # (as an id_align run's)
    again = _go(TrainConfig.from_dict({**cfg.to_dict(), "resume_state": str(state), "steps": 3, "lora_ema": later}))
    assert loaded == ([images] if later else [])  # the average goes on from the state's
    assert len(at_setup) == 1 and at_setup[0] is not None  # the projectors are there for the one place that reads them
    assert again.resumed_ema is None and again.resumed_alignment is None


# ---------------------------------------------------------------- item 11: the rank and alpha a file names


def _race_meta(tmp_path, monkeypatch, kind):
    """The metadata _race_drop hands to save_lora for a dropped configuration of this kind (rank 4, alpha 2)."""
    cfg = TrainConfig(job_name="t", output_dir=str(tmp_path), network_type=kind, lora_rank=4, lora_alpha=2.0,
                      lokr_factor=6, oft_block_size=16, oft_constraint=0.5)
    v = Variant(0, "B", cfg, {}, [])
    v.state = {"step": 3}
    v.view = lambda use_average=True: {}
    _, inj = lora()
    tr = _trainer(tmp_path, inj, None, decay=0)
    tr.arch = SimpleNamespace(lora_file_view=lambda x: x, lora_format="comfy", name="x")
    tr.race = SimpleNamespace(base_cfg=cfg, active=None, schedule=SimpleNamespace(
        finished=set(), manual=set(), stale=set(), drifted=set(), dropped={0: 1}, patience=1, drift_probes=1))
    tr.race_parallel = False
    tr._merge_meta = tr._lora_init_meta = lambda *a: {}
    tr._race_sweep_publish = lambda *a, **k: None
    got = []
    monkeypatch.setattr(T, "arch_metadata", lambda arch: {})
    monkeypatch.setattr(T.lora_mod, "save_lora", lambda view, path, metadata=None, **kw: got.append(metadata))
    tr._race_drop(v)
    return cfg, got[0]


OLD_RACE_ALPHA = {"lokr": "1.0", "oft": "0.5", "boft": "0.5", "hra": "4.0"}  # (else the alpha asked for)


@pytest.mark.parametrize("kind", L.KINDS)
def test_a_dropped_race_file_names_the_rank_and_alpha_of_a_run(tmp_path, monkeypatch, kind):
    cfg, meta = _race_meta(tmp_path, monkeypatch, kind)
    key = L.meta_kind(kind)
    want = {"ss_network_dim": {"lokr": "6", "oft": "16", "boft": "16"}.get(key, "4"),
            "ss_network_alpha": "4.0" if key in ("delora", "psoft") else OLD_RACE_ALPHA.get(key, "2.0")}
    assert {k: meta[k] for k in want} == want
    run = T.Trainer.__new__(T.Trainer)
    run.cfg, run.arch, run.race, run.ema = cfg, None, None, None
    saved = run._save_meta(3)
    assert {k: saved[k] for k in want} == want
    assert meta == {**saved, "rulztrainer_race": "B: "}  # the same record as a step checkpoint's, and its name
