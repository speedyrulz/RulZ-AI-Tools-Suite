"""Ostris MGIT through the real training loop (Trainer.run): a tiny checkpoint with the real file's tensor names, real
pictures, the model's own image tokenizer, text table and sampler, on the CPU. Only three things are stood in for: the
prompt tokenizer (it would be downloaded), SigLIP 2 (a tiny random one) and the likeness scores.

SITES, at the end, is the list of every place in rulztrainer/ that mixes noise into latents or reads a prediction as a
velocity, and what each does for this family."""
import dataclasses
import importlib.util
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulztrainer import archs
from rulztrainer import dataset as D
from rulztrainer import lora as L
from rulztrainer import trainer as T
from rulztrainer.config import TIMESTEP_SAMPLINGS, TrainConfig
from rulztrainer.mgit import codes as C
from rulztrainer.mgit import loading as M
from rulztrainer.mgit import losses as ML

FIXTURES = Path(__file__).parent / "fixtures" / "mgit"
spec = importlib.util.spec_from_file_location("mgit_tiny", FIXTURES / "tiny.py")
tiny = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tiny)

MGIT = archs.arch_by_name("ostris_mgit")


@pytest.fixture(autouse=True)
def one_thread():
    """Tensors this small run many times slower on several threads that have to share the CPU."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


class Words:
    """A prompt tokenizer of the tiny word table: a letter is a token."""

    def encode(self, text, add_special_tokens=False):
        return [1 + ord(c) % (tiny.VOCAB - 2) for c in text.replace(M.BOI_TOKEN, "\x01")]

    def decode(self, ids):
        return "x" * len(ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "[" + messages[0]["content"] + "]"

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def picture(path: Path, seed: int, size=(96, 64)) -> None:
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 255, (4, 6, 3), dtype=np.uint8))
    coarse.resize(size, Image.BICUBIC).save(path)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny.write(tmp_path_factory.mktemp("mgit") / "ostris_mgit_tiny.safetensors")


@pytest.fixture
def rig(tmp_path, monkeypatch, checkpoint):
    """(cfg, log): a run on the tiny model. log collects what every training step did (batch pictures, sigmas, the
    model's inputs)."""
    root = tmp_path / "set"
    root.mkdir()
    for i in range(3):
        picture(root / f"{i}.png", i)
        (root / f"{i}.txt").write_text(f"photo {i}", encoding="utf-8")
    cfg = TrainConfig(dataset_dir=str(root), output_dir=str(tmp_path / "out"), job_name="job", device="cpu",
                      model_arch="ostris_mgit", model_source="files", transformer_file=str(checkpoint),
                      transformer_quant="none", resolution=80, min_bucket_side=32, steps=6, save_every=0,
                      sample_every=0, lora_rank=2, lora_alpha=2.0, optimizer="adamw", learning_rate=1e-3,
                      warmup_steps=0, compile_model=False, caption_dropout=0.0, save_state=False,
                      timestep_sampling="reference", mgit_first_step_chance=0.0,
                      mgit_feature_weight=0.001)  # (the tiny SigLIP's features are large)
    monkeypatch.setattr(M, "get_tokenizer", lambda cfg, model_dir=None: Words())
    monkeypatch.setattr("rulztrainer.comfy_files.resolve_downloads", lambda c, progress=None: c)
    monkeypatch.setattr(T.Trainer, "_save_history", lambda self, state="running": None)
    real_feature_loss = ML.FeatureLoss
    monkeypatch.setattr(ML, "FeatureLoss", lambda device, dtype=torch.float32, encoder=None: real_feature_loss(
        device, dtype=torch.float32, encoder=tiny.siglip()))
    seen = SimpleNamespace(batches=[], sigmas=[], inputs=[], codes=[], orders=[], refs=[], maps=[], extras=[])
    real_map = type(MGIT).loss_map

    def loss_map(self, cfg, model, pred, target, model_input, latents, noise, sigma, refs=None, tools=None):
        out = real_map(self, cfg, model, pred, target, model_input, latents, noise, sigma, refs=refs, tools=tools)
        if sigma is not None:
            seen.sigmas.append(sigma.clone())
            seen.inputs.append(model_input.clone())
            seen.codes.append(latents.clone())
            seen.orders.append(noise.clone())
            seen.refs.append(None if refs is None else refs.clone())
            seen.maps.append(out[0].detach().clone())
            seen.extras.append(None if out[1] is None else out[1].detach().clone())
        return out

    monkeypatch.setattr(type(MGIT), "loss_map", loss_map)
    real_load = T.load_batch

    def load_batch(batch, *a, **k):
        seen.batches.append([Path(it.image).name for it in batch])
        return real_load(batch, *a, **k)

    monkeypatch.setattr(T, "load_batch", load_batch)
    return cfg, seen


def job(cfg) -> Path:
    return Path(cfg.output_dir) / cfg.job_name


def status(cfg) -> dict:
    return json.loads((job(cfg) / "status.json").read_text(encoding="utf-8"))


def go(cfg):
    tr = T.Trainer(dataclasses.replace(cfg))
    tr.run()
    st = status(cfg)
    assert st["stage"] == "finished" and st["step"] == cfg.steps, st.get("error")
    assert st.get("skipped_steps", 0) == 0 and "side_job_error" not in st
    return tr


def items(cfg):
    return {it.image.name: it for it in D.scan_dataset(dataclasses.replace(cfg))}


def same_steps(a, b) -> None:
    """Two records of training steps hold the same pictures, shares, orders and model inputs, bit for bit."""
    for key in ("sigmas", "inputs", "codes", "orders"):
        xs, ys = getattr(a, key), getattr(b, key)
        assert len(xs) == len(ys) and all(torch.equal(x, y) for x, y in zip(xs, ys)), key


def snapshot(seen) -> SimpleNamespace:
    out = SimpleNamespace(**{k: list(v) for k, v in vars(seen).items()})
    for v in vars(seen).values():
        v.clear()
    return out


def tensors(path) -> dict:
    return load_file(str(path))


def equal_files(a, b) -> bool:
    x, y = tensors(a), tensors(b)
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def pixels(it) -> torch.Tensor:
    x = np.asarray(D.load_image_fit(it.image, it.width, it.height)).copy()
    return (torch.from_numpy(x).permute(2, 0, 1).float() / 127.5 - 1)[None]


# ---------------------------------------------------------------- the run


def test_a_run_learns_one_picture(rig):
    cfg, _ = rig
    for name in ("1", "2"):
        (Path(cfg.dataset_dir) / f"{name}.png").unlink()
    cfg.steps, cfg.learning_rate, cfg.lora_rank, cfg.lora_alpha = 60, 5e-3, 16, 16.0
    go(cfg)
    losses = status(cfg)["losses"]
    assert np.mean(losses[-10:]) < 0.6 * np.mean(losses[:10])


def test_what_the_model_is_given_and_what_is_logged(rig):
    """The codes are the tokenizer's, fp32 all the way; the input is mgit.codes.corrupt of them with the Halton order;
    the log's loss is the cross-entropy alone and the feature loss stands beside it."""
    cfg, seen = rig
    cfg.steps = 8
    go(cfg)
    vae = M.load_tokenizer_file(cfg.transformer_file, "cpu")
    cached = {}
    for name, it in items(cfg).items():
        cached[name] = tensors(it.latent_path)["latent"]
        assert cached[name].dtype == torch.float32
        assert torch.equal(cached[name], M.encode_images(vae, pixels(it))[0])
        feats = tensors(M.features_path(it.latent_path))["features"]
        want = ML.FeatureLoss("cpu").features(pixels(it))[0].float()
        assert torch.allclose(feats.float(), want, atol=1e-2, rtol=1e-2)
    st = status(cfg)
    assert len(seen.inputs) == 8 and len(st["losses"]) == 8 and len(st["feature_losses"]) == 8
    steps = zip(seen.batches, seen.sigmas, seen.inputs, seen.codes, seen.orders)
    for i, (batch, sigma, given, codes, order) in enumerate(steps):
        assert given.dtype == codes.dtype == order.dtype == torch.float32
        assert torch.equal(codes[0], cached[batch[0]])
        n = codes[0].numel()
        assert torch.equal(order[0].flatten().sort().values, torch.arange(n).float())
        assert torch.equal(given, C.corrupt(codes, order, sigma))
        assert int((given == -1).sum()) == min(n, max(1, round(float(sigma) * n)))
        assert st["losses"][i] == pytest.approx(float(seen.maps[i].mean()), rel=1e-5)
        assert st["feature_losses"][i] == pytest.approx(float(seen.extras[i].mean()), rel=1e-5, abs=1e-9)
        assert (float(seen.extras[i]) > 0) == (float((given != -1).float().mean()) >= cfg.mgit_feature_cutoff)
    assert any(v > 0 for v in st["feature_losses"])
    log = (job(cfg) / "train.log").read_text(encoding="utf-8")
    assert re.search(r"step 5/8 loss .*\| feature \d", log)


def test_code_numbers_that_bf16_cannot_hold_survive_the_cache_and_the_batch(rig):
    cfg, _ = rig
    cfg.mgit_feature_weight = 0.0
    codes = torch.tensor([12345.0, 63999.0, 32769.0, 257.0, 0.0, 1.0])[torch.arange(8 * 24) % 6].view(8, 4, 6)
    batch = list(items(cfg).values())
    for it in batch:
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"latent": codes}, str(it.latent_path))
        it.text_path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.zeros(3, tiny.DIM, dtype=torch.bfloat16)}, str(it.text_path))
    loaded = D.load_batch(batch, cfg, random.Random(0))
    latents = loaded[0]
    assert latents.dtype == torch.float32 and torch.equal(latents[1], codes)
    order = MGIT.draw_noise(latents, torch.Generator().manual_seed(1))
    given, target = MGIT.corrupt(latents, order, torch.full((3,), 0.5))
    known = given != -1
    assert target is None and given.dtype == torch.float32 and torch.equal(given[known], latents[known])
    assert getattr(loaded, "condition", None) is None


def test_the_loss_per_picture_adds_up_to_ostris_batch_loss(rig):
    """The feature loss is kept per picture so that the trainer can weight pictures; its batch mean is the term of
    mgit.losses.feature_term, ostris' mse x the share of the pictures that took part."""
    cfg, _ = rig
    cfg.mgit_feature_weight, cfg.mgit_feature_cutoff = 0.7, tiny.CUTOFF
    model = M.load_transformer_file(cfg.transformer_file, "cpu", "none", dtype=torch.float32)
    tools = MGIT.loss_tools(cfg, None, "cpu")
    data = tiny.inputs()
    codes = M.to_house(data["indices"])
    order = MGIT.draw_noise(codes, torch.Generator().manual_seed(2))
    embeds, mask = torch.randn(2, 5, tiny.DIM), torch.ones(2, 5, dtype=torch.bool)
    feats = tools[1].features(data["images"])

    def both(shares):
        given, _ = MGIT.corrupt(codes, order, torch.tensor(shares))
        states = model(given, torch.zeros(2), embeds, mask).float()
        sq, extra = MGIT.loss_map(cfg, model, states, None, given, codes, order, None, refs=feats, tools=tools)
        want, digits = ML.code_loss_map(model, states, given, codes, digits=True)
        term = ML.feature_term(*tools, given, codes, digits, feats, tiny.CUTOFF)
        assert torch.equal(sq, want) and extra.shape == (2,)
        assert float(extra.mean()) == pytest.approx(0.7 * float(term.term), rel=1e-4)
        return extra, term

    extra, term = both(list(tiny.SHARES))  # only the first has enough known codes
    assert term.share == 0.5 and float(extra[0]) > 0 and float(extra[1]) == 0.0
    extra, term = both([0.3, 0.5])  # two that take part: decoded one by one here, together there
    assert term.share == 1.0 and bool((extra > 0).all())
    # the memory calibration's step: its share lets every picture take part, so it measures the decode with a gradient
    cal = MGIT.calibration_sigma(cfg)
    assert 1 - cal >= tiny.CUTOFF
    given, _ = MGIT.corrupt(codes, order, torch.full((2,), cal))
    states = model(given, torch.zeros(2), embeds, mask).float().requires_grad_(True)
    MGIT.calibration_loss(cfg, model, states, given, codes, refs=feats, tools=tools).backward()
    assert bool(states.grad.abs().sum() > 0)


def test_a_resumed_run_takes_the_same_next_steps(rig):
    """One picture: a resumed run walks the set in a new order (the trainer's rule for every family), everything else
    it draws goes on where the state left it (the flips, dropped captions, shares and code orders)."""
    cfg, seen = rig
    for name in ("1", "2"):
        (Path(cfg.dataset_dir) / f"{name}.png").unlink()
    cfg.steps, cfg.save_state, cfg.save_state_every, cfg.keep_states = 8, True, 4, 0
    cfg.flip_augment, cfg.caption_dropout, cfg.mgit_first_step_chance = True, 0.3, 0.3
    go(cfg)
    whole = snapshot(seen)
    other = dataclasses.replace(cfg, job_name="resumed", resume_state=str(job(cfg) / "state_000004"))
    go(other)
    part = snapshot(seen)
    same_steps(SimpleNamespace(**{k: v[4:] for k, v in vars(whole).items()}), part)
    assert status(other)["losses"][-4:] == pytest.approx(status(cfg)["losses"][-4:], rel=1e-6)
    assert equal_files(job(cfg) / "job.safetensors", job(other) / "resumed.safetensors")


def test_an_out_of_memory_retry_trains_the_same_batch(rig, monkeypatch):
    cfg, seen = rig
    cfg.steps, cfg.gradient_accumulation, cfg.flip_augment = 5, 2, True
    go(cfg)
    whole = snapshot(seen)
    first = (job(cfg) / "job.safetensors").rename(job(cfg).parent / "first.safetensors")
    monkeypatch.setattr(T.Trainer, "_shrink_kept_blocks", lambda self: True)
    real, calls = type(MGIT).loss_map, [0]

    def once(self, *a, **k):
        out = real(self, *a, **k)
        calls[0] += 1
        if calls[0] == 6:  # step 3's second batch: its first has run its backward already
            raise torch.OutOfMemoryError("full")
        return out

    monkeypatch.setattr(type(MGIT), "loss_map", once)
    go(cfg)
    again = snapshot(seen)
    assert len(again.inputs) == 12 and whole.batches == again.batches  # (no new pictures were drawn)
    for key in ("sigmas", "inputs", "codes", "orders", "refs"):
        v = getattr(again, key)
        assert all(torch.equal(v[4 + i], v[6 + i]) for i in range(2)), key
        del v[4:6]
    same_steps(whole, again)
    assert equal_files(first, job(cfg) / "job.safetensors")


def test_a_run_is_the_same_with_and_without_its_caches(rig):
    """The LoRA's starting weights come from torch's global stream: building the tokenizer and SigLIP 2 to fill the
    caches must not use it up, or the same config trains another LoRA the second time."""
    cfg, _ = rig
    cfg.steps = 2
    go(cfg)
    first = (job(cfg) / "job.safetensors").rename(job(cfg).parent / "first.safetensors")
    go(cfg)  # (everything is cached now)
    assert equal_files(first, job(cfg) / "job.safetensors")


def test_batches_and_accumulation(rig):
    cfg, seen = rig
    cfg.batch_size, cfg.gradient_accumulation, cfg.steps = 2, 2, 4
    go(cfg)
    st = status(cfg)
    assert len(seen.inputs) == 8 and any(x.shape[0] == 2 for x in seen.inputs)
    for i in range(4):
        ce = [float(m.mean()) for m in seen.maps[2 * i: 2 * i + 2]]
        feature = [float(e.mean()) for e in seen.extras[2 * i: 2 * i + 2]]
        assert st["losses"][i] == pytest.approx(sum(ce) / 2, rel=1e-5)
        assert st["feature_losses"][i] == pytest.approx(sum(feature) / 2, rel=1e-5, abs=1e-9)


def test_a_flipped_picture_brings_its_own_features(rig):
    cfg, seen = rig
    cfg.flip_augment, cfg.steps = True, 12
    go(cfg)
    plain = flipped = 0
    by_name = items(cfg)
    for batch, codes, refs in zip(seen.batches, seen.codes, seen.refs):
        it = by_name[batch[0]]
        a, b = (tensors(p)["latent"] for p in (it.latent_path, it.latent_flip_path))
        assert not torch.equal(a, b)
        path = it.latent_path if torch.equal(codes[0], a) else it.latent_flip_path
        assert torch.equal(codes[0], tensors(path)["latent"])
        feats = {p: tensors(M.features_path(p))["features"] for p in (it.latent_path, it.latent_flip_path)}
        assert not torch.equal(*feats.values())
        assert torch.equal(refs[0], feats[path].float())
        plain, flipped = plain + (path == it.latent_path), flipped + (path != it.latent_path)
    assert plain and flipped


def test_region_weights_weight_the_cross_entropy(rig, monkeypatch):
    from rulztrainer import regions as R

    cfg, seen = rig
    cfg.region_weights, cfg.region_prior_weight, cfg.steps = True, 0.0, 4
    monkeypatch.setattr(T.Trainer, "_ensure_face_detector", lambda self: object())
    monkeypatch.setattr(R, "analyze_faces", lambda its, *a, **k: {
        str(it.image.resolve()): {"W": 96, "H": 64, "bbox": [8, 8, 40, 40], "det": 0.9} for it in its})
    monkeypatch.setattr("rulztrainer.bodysim.available", lambda *a, **k: (False, "not here"))
    go(cfg)
    st = status(cfg)
    by_name = items(cfg)
    for i, batch in enumerate(seen.batches):
        w = R.load_region_map(by_name[batch[0]].region_path).weight
        assert w.max() > w.min()
        assert st["losses"][i] == pytest.approx(float((seen.maps[i] * w).mean()), rel=1e-4)


def test_regularisation_pictures_loss_watch_dropout_and_weight_noise(rig, tmp_path):
    cfg, seen = rig
    reg = tmp_path / "reg"
    reg.mkdir()
    for i in range(3):
        picture(reg / f"other{i}.png", 50 + i)
        (reg / f"other{i}.txt").write_text(f"someone {i}", encoding="utf-8")
    cfg = dataclasses.replace(cfg, reg_dir=str(reg), reg_weight=0.5, steps=14, loss_watch=True, per_image_lr=True,
                              caption_dropout=0.5, weight_noise=0.01)
    tr = go(cfg)
    names = {n for b in seen.batches for n in b}
    assert any(n.startswith("other") for n in names) and any(not n.startswith("other") for n in names)
    st = status(cfg)
    for i, (batch, extra) in enumerate(zip(seen.batches, seen.extras)):
        if batch[0].startswith("other"):  # reg_weight on both parts of the loss
            assert st["losses"][i] == pytest.approx(0.5 * float(seen.maps[i].mean()), rel=1e-5)
            assert st["feature_losses"][i] == pytest.approx(0.5 * float(extra.mean()), rel=1e-5, abs=1e-9)
    assert tr.loss_watch is not None


@pytest.mark.parametrize("mode", TIMESTEP_SAMPLINGS)
def test_every_timestep_sampling_mode_trains(rig, mode):
    cfg, seen = rig
    cfg.timestep_sampling, cfg.steps, cfg.mgit_feature_weight = mode, 3, 0.0
    if mode == "reference":
        cfg.mgit_first_step_chance = 1.0
    tr = go(cfg)
    assert tr.loss_tools == {} and "feature_losses" not in status(cfg)
    sigmas = torch.cat(seen.sigmas)
    assert len(sigmas) == 3 and bool(((sigmas > 0) & (sigmas <= 1)).all())
    if mode == "reference":
        assert bool((sigmas == 1).all()) and all(bool((x == -1).all()) for x in seen.inputs)


def test_the_weight_average_is_what_is_saved(rig):
    cfg, _ = rig
    cfg.steps, cfg.save_state, cfg.learning_rate = 6, True, 5e-3
    tr = go(cfg)
    assert tr.ema is not None
    raw = tensors(job(cfg) / "state_000006" / "lora.safetensors")
    saved = tensors(job(cfg) / "job.safetensors")
    assert set(raw) == set(saved)
    key = next(k for k in saved if "lora_B" in k)
    assert not torch.allclose(raw[key].float(), saved[key].float(), rtol=1e-3, atol=0)


# ---------------------------------------------------------------- the LoRA file


def test_the_lora_file_has_ai_toolkits_names_and_loads_back(rig):
    cfg, _ = rig
    cfg.steps, cfg.save_state = 3, True
    tr = go(cfg)
    stems = [f"self_attn.{p}_proj" for p in "qkvo"] + [f"mlp.{p}_proj" for p in ("gate", "up", "down")]
    want = {f"diffusion_model.language_model.layers.{i}.{s}.lora_{ab}.weight"
            for i in range(tiny.DEPTH) for s in stems for ab in "AB"}
    saved, state = job(cfg) / "job.safetensors", job(cfg) / "state_000003" / "lora.safetensors"
    assert set(tensors(saved)) == want and set(tensors(state)) == want
    with safe_open(str(saved), "pt") as f:
        assert f.metadata()["modelspec.architecture"] == "ostris-mgit"
    # the trainer's own reader, and a sampling-only LoRA's (extra LoRAs, merge_loras): every layer, the same change
    model = M.load_transformer_file(cfg.transformer_file, "cpu", "none", dtype=torch.float32)
    names = MGIT.lora_module_names(model, MGIT.default_targets, None)
    injected = L.inject_lora(model, 2, 2.0, list(MGIT.default_targets), names=names)
    assert set(injected) == set(names) and len(names) == 7 * tiny.DEPTH
    assert L.load_lora_weights(injected, state) == len(injected)
    live = tr.replicas[0][1]
    for n, m in injected.items():
        for part, p in m.adapter_params().items():
            assert torch.equal(p, live[n].adapter_params()[part])
    call = (torch.full((1, 3, 4, 6), -1.0), torch.zeros(1), torch.randn(1, 4, tiny.DIM),
            torch.ones(1, 4, dtype=torch.bool))
    plain = M.load_transformer_file(cfg.transformer_file, "cpu", "none", dtype=torch.float32)
    with torch.no_grad():
        base = plain(*call)
        assert L.attach_extra_lora(plain, str(state), rename=MGIT.lora_module_name) == len(names)
        L.set_extras_enabled(plain, True)
        trained, extra = model(*call), plain(*call)
    assert float((trained - base).norm()) > 0
    assert float((trained - extra).norm()) < 0.02 * float((trained - base).norm())
    # resume_from: the file's weights are where the next run starts
    again = dataclasses.replace(cfg, job_name="again", resume_from=str(saved), save_state=False, steps=1)
    go(again)
    log = (job(again) / "train.log").read_text(encoding="utf-8")
    assert "are left out" not in log and "train from zero" not in log
    # another family's file still matches nothing
    other = job(cfg) / "other.safetensors"
    save_file({"diffusion_model.blocks.0.q.lora_A.weight": torch.zeros(2, 4),
               "diffusion_model.blocks.0.q.lora_B.weight": torch.zeros(4, 2)}, str(other))
    assert L.load_lora_weights(injected, other) == 0


@pytest.mark.parametrize("kind", ["lokr", "oft"])
def test_other_adapter_kinds_take_the_same_names(rig, kind):
    cfg, _ = rig
    cfg.steps, cfg.network_type, cfg.save_state = 2, kind, True
    go(cfg)
    keys = set(tensors(job(cfg) / "job.safetensors"))
    assert keys and all("language_model" in k for k in keys)
    go(dataclasses.replace(cfg, job_name="more", steps=4, resume_state=str(job(cfg) / "state_000002")))


# ---------------------------------------------------------------- samples, races


def test_samples_render_with_the_runs_temperatures(rig, monkeypatch):
    from rulztrainer.mgit import sampler as S

    cfg, _ = rig
    cfg.sample_prompts, cfg.sample_every, cfg.sample_steps = ["a cat"], 2, 3
    cfg.sample_width, cfg.sample_height, cfg.steps = 96, 64, 4
    cfg.mgit_temperature, cfg.mgit_temperature_end = 0.9, 0.1
    calls, real = [], S.sample

    def sample(*a, **k):
        out = real(*a, **k)
        calls.append((k["temperature"], k["temperature_end"], k["steps"], out))
        return out

    monkeypatch.setattr(S, "sample", sample)
    go(cfg)
    assert calls and all(c[:3] == (0.9, 0.1, 3) for c in calls)
    for *_, out in calls:
        assert out.dtype == torch.float32 and out.shape == (1, 3, 4, 6) and float(out.min()) >= 0
    assert status(cfg)["samples"] and len(list(job(cfg).rglob("*.png"))) >= len(calls)


def race(cfg, monkeypatch, rows):
    """A 6-step race of these rows with made-up probe scores."""
    from rulztrainer.likeness import LikenessController

    cfg.race, cfg.race_configs = True, rows
    cfg.steps, cfg.probe_every, cfg.probe_face_prompt, cfg.probe_at_start = 6, 2, "a face", False
    cfg.likeness_patience, cfg.face_refs, cfg.copy_check = 0, ["x.png"], "off"
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    monkeypatch.setattr(T.Trainer, "_run_probe", lambda self, model, step, optimizer, scheduler, injected:
                        self._probe_finish(step, 50.0 + step, None, [], None, "0s", optimizer, scheduler, injected))
    monkeypatch.setattr(T.Trainer, "_make_controller", lambda self, its: LikenessController(
        self.cfg, face_ceiling=70.0, body_ceiling=80.0))
    T.Trainer(dataclasses.replace(cfg)).run()
    st = status(cfg)
    assert st["stage"] == "finished" and "side_job_error" not in st


def test_a_race_one_after_another(rig, monkeypatch):
    cfg, seen = rig
    race(cfg, monkeypatch, [{"name": "a", "learning_rate": 2e-3}, {"name": "b", "caption_dropout": 0.5}])
    assert len(seen.inputs) > cfg.steps and all(x is not None for x in seen.extras)  # (both rows trained)
    saved = list(job(cfg).glob("*.safetensors"))
    assert {"a", "b"} <= {p.stem.split("_")[1] for p in saved if "_" in p.stem}
    assert all("diffusion_model.language_model.layers." in k for p in saved for k in tensors(p))


def test_a_race_compares_the_familys_own_settings(rig, monkeypatch):
    """Each configuration's steps use its own feature weight and its own chance of hiding every code; the run's own
    feature weight is 0, so the features are cached and the frozen models loaded for the one row that reads them."""
    cfg, seen = rig
    weight, cfg.mgit_feature_weight = cfg.mgit_feature_weight, 0.0
    cfg.timestep_sampling, cfg.batch_size = "reference", 1
    race(cfg, monkeypatch, [{"name": "on", "mgit_feature_weight": weight, "mgit_first_step_chance": 0.0},
                            {"name": "off", "mgit_feature_weight": 0.0, "mgit_first_step_chance": 1.0}])
    hidden = [bool((x == -1).all()) for x in seen.inputs]
    assert len(hidden) == len(seen.extras) and True in hidden and False in hidden
    # (the row that hides every code is the row without the feature loss)
    assert [x is None for x in seen.extras] == hidden


def test_a_picture_with_a_masked_part_takes_no_part_in_the_feature_loss(rig, monkeypatch):
    """LoRA Isolation's side-by-side pairs: the stranger's background is out of the loss, and the feature loss, which sees
    the whole decoded picture, would train it all the same."""
    cfg, seen = rig
    cfg.steps, cfg.batch_size = 6, 1

    def mask(batch):
        out = torch.ones(len(batch), 1, batch[0].height // 16, batch[0].width // 16)
        for row, it in zip(out, batch):
            if Path(it.image).name == "1.png":
                row[..., : row.shape[-1] // 2] = 0.0
        return out

    monkeypatch.setattr(T, "batch_loss_mask", mask)
    go(cfg)
    logged = status(cfg)["feature_losses"]
    assert len(logged) == len(seen.batches) == 6
    took_part = {"masked": 0, "whole": 0}
    for names, extra, value in zip(seen.batches, seen.extras, logged):
        if float(extra) > 0:  # (a step that hides nearly every code has none anyway)
            took_part["masked" if names == ["1.png"] else "whole"] += 1
            assert (value == 0.0) == (names == ["1.png"])
    assert all(took_part.values())


def test_only_steps_with_the_feature_loss_are_compared_for_a_slowdown(rig, monkeypatch):
    """The others are about 40% shorter: ten of the one kind after ten of the other read as a slowdown."""
    cfg, _ = rig
    cfg.steps, cfg.batch_size = 14, 1
    fed = {}
    monkeypatch.setattr(T.Trainer, "_slow_check", lambda self, step, seconds, elements, counts: fed.update({step: counts}))
    go(cfg)
    logged = status(cfg)["feature_losses"]
    assert len(logged) == len(fed) == 14
    late = [(value > 0, fed[step]) for step, value in enumerate(logged, 1) if step > 5]  # (5 steps warm up)
    assert {took_part for took_part, _ in late} == {True, False} and all(took_part == counts for took_part, counts in late)


def test_a_family_only_its_folder_tells_gets_its_own_timestep_buckets(rig, tmp_path, checkpoint):
    """A folder whose name says nothing: the family is known once the file in it has been read."""
    import shutil

    cfg, seen = rig
    folder = tmp_path / "downloaded"
    folder.mkdir()
    shutil.copy(checkpoint, folder / checkpoint.name)
    cfg.model_arch, cfg.model_source, cfg.model_path, cfg.transformer_file = "auto", "hf", str(folder), ""
    cfg.timestep_buckets, cfg.steps = 4, 2
    assert cfg.arch_name() != "ostris_mgit"
    tr = T.Trainer(dataclasses.replace(cfg))
    tr.run()
    assert status(cfg)["stage"] == "finished" and tr.arch.name == "ostris_mgit" and len(seen.inputs) == 2
    assert tr.ts_strata is not None


def test_the_intruder_tool_finds_the_layers_of_a_saved_lora(rig, checkpoint):
    from rulztrainer import intruders as I

    cfg, _ = rig
    cfg.steps = 1
    go(cfg)
    path = next(p for p in job(cfg).glob("*.safetensors"))
    info = I._scan(path)
    layers = I._read_layers(path, info)
    model = M.load_transformer_file(checkpoint, "cpu", "none", dtype=torch.float32)
    I._resolve_modules(path.name, layers, info["format"], I._linear_modules(model))
    assert layers and all(n == "language_model." + x.module for n, x in layers.items())
    layers["language_model.layers.99.mlp.up_proj"] = next(iter(layers.values())).__class__(
        "language_model.layers.99.mlp.up_proj", torch.ones(1, 2), torch.ones(2, 1), None, 1.0)
    with pytest.raises(I.IntruderError, match="1 of"):
        I._resolve_modules(path.name, layers, info["format"], I._linear_modules(model))


# ---------------------------------------------------------------- the caches


def test_codes_of_another_image_tokenizer_are_made_again_and_the_features_kept(rig, caplog):
    cfg, _ = rig
    cfg.steps = 1
    go(cfg)
    folder = next(iter(items(cfg).values())).latent_path.parent
    stamp = folder / "made_by_di16.txt"
    made_by = M.tokenizer_fingerprint(Path(cfg.transformer_file))
    assert stamp.read_text(encoding="utf-8").strip() == made_by
    codes, feats = sorted(folder.glob("*_di16.safetensors")), sorted(folder.glob("*_feat.safetensors"))
    assert len(codes) == len(feats) == 3
    first = {p: tensors(p)["latent"] for p in codes}
    times = {p: p.stat().st_mtime_ns for p in codes + feats}
    go(cfg)  # the same checkpoint: nothing is made again
    assert {p: p.stat().st_mtime_ns for p in codes + feats} == times

    def spoil():
        for p in codes:
            save_file({"latent": torch.zeros(3, 4, 6)}, str(p))

    stamp.write_text("0123456789ab\n", encoding="utf-8")
    spoil()
    go(cfg)
    log = (job(cfg) / "train.log").read_text(encoding="utf-8")
    assert "encoded by another image tokenizer (0123456789ab" in log
    assert all(torch.equal(tensors(p)["latent"], first[p]) for p in codes)
    assert all(p.stat().st_mtime_ns == times[p] for p in feats)
    assert stamp.read_text(encoding="utf-8").strip() == made_by
    stamp.unlink()  # codes nobody vouches for are made again too
    spoil()
    go(cfg)
    assert all(torch.equal(tensors(p)["latent"], first[p]) for p in codes)


def test_a_missing_feature_file_is_all_that_is_written(rig):
    cfg, _ = rig
    cfg.steps, cfg.flip_augment = 1, True
    weight = cfg.mgit_feature_weight
    cfg.mgit_feature_weight = 0.0
    go(cfg)
    its = items(cfg)
    codes = {p: p.stat().st_mtime_ns for it in its.values() for p in (it.latent_path, it.latent_flip_path)}
    assert not list(next(iter(codes)).parent.glob("*_feat.safetensors"))  # weight 0: not made
    cfg.mgit_feature_weight = weight
    assert len(D.latents_todo(list(its.values()), cfg)) == 3
    with pytest.raises(ValueError, match="features of .* are missing"):
        D.load_batch([its["0.png"]], cfg, random.Random(0))
    go(cfg)
    assert {p: p.stat().st_mtime_ns for p in codes} == codes
    assert all(M.features_path(p).exists() for p in codes) and not D.latents_todo(list(its.values()), cfg)


def test_a_longer_text_setting_reads_the_same_cache():
    long, trained, short = (TrainConfig(model_arch="ostris_mgit", max_token_length=n) for n in (1024, 256, 64))
    assert D.text_cache_path(long, "a cat") == D.text_cache_path(trained, "a cat") != D.text_cache_path(short, "a cat")


# ---------------------------------------------------------------- the hidden share


def draws(n=40000, seed=0, shift=0.0, strata=None, **change):
    cfg = TrainConfig(model_arch="ostris_mgit", timestep_sampling="reference", **change)
    gen = torch.Generator("cpu").manual_seed(seed)
    return torch.cat([T.draw_sigmas(cfg, 4, gen, shift, 4096, MGIT, None, strata)[0] for _ in range(n // 4)])


def test_the_share_of_pictures_that_hide_everything_is_what_was_asked():
    """mgit_first_step_chance comes after every shift, so no shift and no curriculum moves it."""
    cases = {"plain": {}, "timestep_shift 3": dict(timestep_shift=3.0), "logit shift 1.5": dict(shift=1.5),
             "logit shift -1.5, timestep_shift 0.5": dict(shift=-1.5, timestep_shift=0.5),
             "8 strata": dict(strata=T.TimestepStrata(8)),
             "all three": dict(shift=0.8, timestep_shift=2.0, strata=T.TimestepStrata(8))}
    for name, change in cases.items():
        s = draws(**change)
        share = float((s == 1.0).float().mean())
        print(f"{name}: {100 * share:.2f}% hide everything, mean of the rest {float(s[s < 1].mean()):.3f}")
        assert share == pytest.approx(0.1, abs=0.006), name
        assert float(s.min()) >= 0 and float(s.max()) == 1.0
    assert not bool((draws(n=4000, mgit_first_step_chance=0.0) == 1.0).any())
    assert bool((draws(n=400, mgit_first_step_chance=1.0) == 1.0).all())
    s = draws()  # no shift: uniform, not snapped to thousandths
    rest = s[s < 1].sort().values
    assert float((rest - torch.linspace(0, 1, len(rest))).abs().max()) < 0.015
    assert bool(((s * 1000 - (s * 1000).round()).abs() > 1e-3).any())
    shifted = draws(timestep_shift=3.0)
    assert float(shifted[shifted < 1].median()) == pytest.approx(0.75, abs=0.02)  # 3 * 0.5 / (1 + 2 * 0.5)


def test_strata_spread_the_uniform_draw():
    s = draws(n=800, strata=T.TimestepStrata(8), mgit_first_step_chance=0.0)
    for deck in s.view(-1, 8):
        assert sorted((deck * 8).long().tolist()) == list(range(8))


# ---------------------------------------------------------------- finding the family, and what it refuses


def test_the_family_is_found_by_the_files_own_tensors(checkpoint, tmp_path):
    cfg = TrainConfig(model_arch="auto", model_source="files", transformer_file=str(checkpoint))
    assert archs.arch_from_transformer_file(str(checkpoint)) == "ostris_mgit"
    assert archs.get_arch(cfg) is MGIT
    file = tiny.write(tmp_path / "ostris_mgit_preview.safetensors")  # in a folder whose name says nothing
    for path, where in (("some/folder", tmp_path), (str(file), file)):
        auto = TrainConfig(model_arch="auto", model_source="hf", model_path=path)
        assert archs.detect_arch(auto, where) is MGIT
    with pytest.raises(ValueError, match="ostris_mgit"):
        archs.detect_arch(TrainConfig(model_arch="krea2", model_source="hf", model_path="x"), tmp_path)


def test_a_folder_that_turns_out_to_be_mgit_is_held_to_its_refusals(rig, tmp_path):
    """The settings were checked for the family the name suggested; what MGIT cannot train is refused once the files say
    what they are."""
    cfg, _ = rig
    folder = tmp_path / "some_model"
    folder.mkdir()
    tiny.write(folder / "ostris_mgit_preview.safetensors")
    auto = dataclasses.replace(cfg, model_arch="auto", model_source="hf", model_path=str(folder), transformer_file="",
                               steps=2)
    go(auto)
    with pytest.raises(ValueError, match="Ostris MGIT"):
        T.Trainer(dataclasses.replace(auto, job_name="band", loss_type="band")).run()


REFUSING = {
    "dop": lambda tr, cfg: tr._dop_job(dataclasses.replace(cfg, isolation=True, dop_weight=1.0),
                                       [SimpleNamespace(dop_text_path="x")], torch.zeros(1, 8, 2, 2), 0, None, 0.0, 4),
    "watch": lambda tr, cfg: tr._make_region_watch([], 0),
    "sweep": lambda tr, cfg: tr._make_sweep(cfg),
    "maps": lambda tr, cfg: tr._setup_maps(dataclasses.replace(cfg, training_maps=True), 0),
    "reward": lambda tr, cfg: tr._reward_stage(None, {}, 0),
    "identity": lambda tr, cfg: tr._make_id_loss(),
    "alignment": lambda tr, cfg: tr._setup_alignment(dataclasses.replace(cfg, id_align=True), []),
    "eva": lambda tr, cfg: tr._eva_start(dataclasses.replace(cfg, lora_init="eva"), [], {}, None),
    "race_parallel": lambda tr, cfg: tr._rp_step([]),
}


@pytest.mark.parametrize("place", REFUSING)
def test_the_places_with_a_noise_formula_of_their_own_stop_this_family(place):
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(id_loss_weight=0.5, region_watch=True)
    tr.arch, tr.race_rows, tr.region_watch_off, tr.ft, tr.isolation, tr.pair = MGIT, None, False, None, [object()], None
    with pytest.raises(ValueError, match="not available for Ostris MGIT"):
        REFUSING[place](tr, tr.cfg)


# every file of rulztrainer/ (the families' own packages aside) with lines that mix noise into latents or draw latent
# noise, how many, and why Ostris MGIT never runs them with codes
SITES = {
    "archs.py": (3, "the hooks' defaults (draw_noise, noised, corrupt), which MgitArch replaces"),
    "checkrun.py": (3, "edit_control_check refuses (the family has no edit training)"),
    "idloss.py": (2, "predicted_x0: run only with Trainer._make_id_loss's model, which refuses"),
    "race_parallel.py": (4, "_rp_step refuses, as the config does"),
    "regionsweep.py": (3, "read only through Trainer._make_sweep and probeworker._load_analysis, which refuse"),
    "reward.py": (2, "run only by Trainer._reward_stage, which refuses"),
    "sampler.py": (2, "MOSS-Image's own sampler; this family samples with mgit.sampler"),
    "trainer.py": (6, "_eva_batches, _dop_job and _dop_pass are refused, a batch with sound does not exist here; the "
                      "step, its draw and the calibration ask the hooks"),
    "trainmaps.py": (3, "read only through Trainer._setup_maps and probeworker._load_analysis, which refuse"),
}
NOISE = re.compile(r"\(1(?:\.0)? - \w+\) \* lat|noise - \(?lat|torch\.randn\((?!n\b|buf\.)|randn_like\(|"
                   r"noisy - sigma.* \* pred|- sigma\) \* pred")
OTHER = ("lycoris_kinds.py",)  # (random starting weights of an adapter; weightnoise.py's noise is the LoRA's too)


def test_every_place_that_noises_latents_is_accounted_for():
    """A new line of that kind fails here: give it the hooks or a refusal, then count it."""
    root, found = Path(T.__file__).parent, {}
    for p in sorted(root.glob("*.py")):
        n = len([ln for ln in p.read_text(encoding="utf-8").splitlines() if NOISE.search(ln)])
        if n and p.name not in OTHER:
            found[p.name] = n
    assert found == {k: n for k, (n, _) in SITES.items()}
