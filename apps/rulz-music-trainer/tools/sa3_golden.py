"""Golden check of the Stable Audio 3 stage against the official code, on tiny random models (CPU, no weights).

    python tools/sa3_golden.py <path to a stable-audio-3 clone> [--dtype float32] [--seed 0]

For a Small-like and a Medium-like tiny model (the official config structure with small widths) it checks:

1. model parity: the vendored DiT (through StableAudio3Stage.predict) and SAME against the official model, with every
   parameter randomised (the zero-initialised layers too, so time, text, mask and inpainting inputs all matter);
2. adapter parity: the official training wrapper adds its LoRA / DoRA-rows; this app's injection gets the same
   random adapter values; the adapted forwards are compared;
3. loss parity: the official `DiffusionCondTrainingWrapper.training_step` against this stage's example, t, noise and
   masks: the official total loss against `stage.flow_loss`, and the official generated-frames part against the
   loop's `masked_mse(pred, noise - x0, frame_mask)`, for full, causal and segment masks and a dropped condition;
4. timestep statistics over 10,000 draws, and the inpainting-mask generator, against the official functions;
5. the exported `_sa3.safetensors` and a Keep-made one, loaded with the official loader onto a fresh official model,
   against this app's adapted forward.

The official training module imports PyTorch Lightning, wandb and dill; when they are not installed, minimal
stand-ins are put in sys.modules (training_step itself is plain torch). The official T5Gemma conditioner would load
the gated text encoder, so on both sides the prompt conditioner takes ready text-encoder output (with the official
proj_out and learned padding embedding). Only the CPU is used.
"""
from __future__ import annotations

import argparse
import copy
import importlib.machinery
import json
import math
import random
import sys
import tempfile
import types
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

TOL = 1e-5


def install_stubs() -> list[str]:
    """Stand-ins for the training-only imports of the official code (only those that are missing)."""
    made = []
    try:
        import pytorch_lightning  # noqa: F401
    except ImportError:
        pl = types.ModuleType("pytorch_lightning")

        class LightningModule(nn.Module):
            @property
            def device(self):
                return next(self.parameters()).device

            def log(self, *a, **k):
                pass

            def log_dict(self, *a, **k):
                pass

        class Callback:
            pass

        loggers = types.ModuleType("pytorch_lightning.loggers")
        for name in ("WandbLogger", "CometLogger", "CSVLogger"):
            setattr(loggers, name, type(name, (), {}))
        pl.LightningModule, pl.Callback, pl.loggers = LightningModule, Callback, loggers
        pl.__spec__ = importlib.machinery.ModuleSpec("pytorch_lightning", None)
        loggers.__spec__ = importlib.machinery.ModuleSpec("pytorch_lightning.loggers", None)
        sys.modules["pytorch_lightning"], sys.modules["pytorch_lightning.loggers"] = pl, loggers
        made.append("pytorch_lightning")
    for name in ("wandb", "dill"):
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            # a spec, or importlib.util.find_spec(name) raises ValueError (accelerate's package checks call it)
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = stub
            made.append(name)
    return made


def mask_type(mask: torch.Tensor) -> str:
    m = mask.flatten().bool()
    if not m.any():
        return "full"
    first_zero = int((~m).nonzero()[0]) if (~m).any() else len(m)
    if m[:first_zero].all() and not m[first_zero:].any():
        return "causal"
    return "segments"


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, label: str, value: float, tol: float = TOL) -> None:
        ok = value <= tol
        print(f"  {'ok  ' if ok else 'FAIL'} {label}: {value:.3e}")
        if not ok:
            self.failures.append(label)


def randomise(module: nn.Module, gen: torch.Generator, scale: float = 0.1) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * scale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clone", help="path to a clone of github.com/Stability-AI/stable-audio-3")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    clone = Path(args.clone).resolve()
    if not (clone / "stable_audio_3").is_dir():
        parser.error(f"{clone} is not a stable-audio-3 clone")
    sys.path.insert(0, str(clone))
    stubs = install_stubs()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    dtype = getattr(torch, args.dtype)

    import stable_audio_3.factory as off_factory
    import stable_audio_3.models.conditioners as off_cond
    import stable_audio_3.models.inpainting as off_inpaint
    import stable_audio_3.models.lora as off_lora
    import stable_audio_3.training.diffusion as off_train
    from stable_audio_3.inference import sampling as off_sampling
    from stable_audio_3.models.lora.utils import name_is_lora

    from rulzmusic.core.cache import atomic_write_bytes
    from rulzmusic.core.loop import trainable_parameters
    from rulzmusic.core.losses import masked_mse
    from rulzmusic.core.window import pick_window
    from rulzmusic.families.stableaudio3 import keep, stage as st
    from rulzmusic.families.stableaudio3.family import StableAudio3Codec
    from rulzmusic.families.stableaudio3.vendor.factory import create_autoencoder_from_config
    from rulzmusic.families.stableaudio3.vendor.models.inpainting import random_inpaint_mask
    from rulzmusic.train import RunConfig

    class OfficialCachedPrompt(off_cond.Conditioner):
        """The official prompt conditioner after its T5Gemma call (no gated download)."""

        def __init__(self, output_dim, max_length=256, padding_mode="zero", project_out=False, **_ignored):
            super().__init__(st.TEXT_DIM, output_dim, project_out=project_out, padding_mode=padding_mode)
            self.max_length = max_length

        def forward(self, inputs, device):
            hidden = torch.stack([h for h, _ in inputs]).to(device)
            mask = torch.stack([m for _, m in inputs]).to(device).to(torch.bool)
            if not isinstance(self.proj_out, nn.Identity):
                hidden = hidden.to(next(self.proj_out.parameters()).dtype)
            return self.apply_padding(self.proj_out(hidden), mask), mask

    off_factory.T5GemmaConditioner = OfficialCachedPrompt
    print(f"official code: {clone} ; stand-ins: {', '.join(stubs) or 'none'} ; dtype {args.dtype}")
    report = Report()
    tmp_root = Path(tempfile.mkdtemp(prefix="sa3_golden_"))

    cases = [("small-like", False, st.SA3Settings(variant="small-music-base", adapter="lora", include_conditioner=True,
                                                    model_dtype=args.dtype, device="cpu", max_seconds=12.0)),
             ("medium-like", True, st.SA3Settings(variant="medium-base", adapter="dora-rows",
                                                   include_conditioner=False, model_dtype=args.dtype, device="cpu",
                                                   max_seconds=12.0))]
    for label, medium, settings in cases:
        print(f"\n== {label} model, adapter {settings.adapter}, include_conditioner {settings.include_conditioner}")
        cfg = st.tiny_model_config(medium_like=medium)
        gen = torch.Generator().manual_seed(args.seed)
        torch.manual_seed(args.seed)
        official = off_factory.create_diffusion_cond_from_config(copy.deepcopy(cfg)).eval()
        randomise(official, gen)
        official = official.to(dtype)
        base_state = {k: v.clone() for k, v in official.state_dict().items()}
        mine = st.build_model(cfg)
        mine.load_state_dict({k: v for k, v in base_state.items() if not k.startswith("pretransform.")}, strict=True)
        mine = mine.to(dtype).eval()
        stage = st.StableAudio3Stage(settings, model_factory=lambda: mine, model_config=cfg)
        latent_dim = cfg["model"]["io_channels"]
        tokens = cfg["model"]["conditioning"]["configs"][0]["config"]["max_length"]

        def batch_for(x0: torch.Tensor, inpaint: torch.Tensor, seconds: float, drop: bool = False) -> dict:
            hidden = torch.randn(tokens, st.TEXT_DIM, generator=gen)
            mask = torch.arange(tokens) < tokens - 3
            return {"latents": x0, "inpaint_mask": inpaint, "frame_mask": inpaint == 0, "context_mask": inpaint != 0,
                    "prompt_hidden": hidden.unsqueeze(0), "prompt_mask": mask.unsqueeze(0),
                    "seconds_total": torch.tensor([seconds]), "drop_cond": torch.tensor([drop])}

        def official_forward(model, batch, x_t, t, drop_prob=0.0):
            cond = model.conditioner([{"prompt": (batch["prompt_hidden"][0], batch["prompt_mask"][0]),
                                       "seconds_total": float(batch["seconds_total"][0])}], "cpu")
            m = batch["inpaint_mask"].float().unsqueeze(1)
            cond["inpaint_mask"] = [m]
            cond["inpaint_masked_input"] = [batch["latents"].transpose(1, 2) * m]
            return model(x_t.transpose(1, 2), t, cond=cond, cfg_dropout_prob=drop_prob).float().transpose(1, 2)

        # 1. model parity
        length = 37
        x0 = torch.randn(1, length, latent_dim, generator=gen)
        inpaint = (torch.arange(length) < 9).float().unsqueeze(0)
        batch = batch_for(x0, inpaint, 21.0)
        x_t = torch.randn(1, length, latent_dim, generator=gen)
        t = torch.tensor([0.63])
        with torch.no_grad():
            diff = (stage.predict({"dit": mine}, batch, x_t, t) - official_forward(official, batch, x_t, t)).abs().max()
        report.check("DiT forward, vendored vs official (no adapter)", float(diff))
        codec = StableAudio3Codec(autoencoder=create_autoencoder_from_config(cfg["model"], st.SAMPLE_RATE).eval())
        codec.autoencoder.load_state_dict({k[len("pretransform.model."):]: v.float() for k, v in base_state.items()
                                           if k.startswith("pretransform.model.")})
        audio = torch.randn(2, 4096 * 7 + 1234, generator=gen) * 0.2
        ae = official.pretransform.model.float()
        with torch.no_grad():
            # SAME adds mask_noise * randn to its new tokens even in eval mode (SAME-L encoder 0.001, decoders
            # 0.01 / 0.1): both sides are drawn with the same seed
            torch.manual_seed(args.seed + 1)
            ref = ae.encode_audio(ae.preprocess_audio_for_encoder(audio, st.SAMPLE_RATE)).transpose(1, 2)
            torch.manual_seed(args.seed + 1)
            report.check("SAME encode, vendored vs official (same seed)",
                         float((codec.encode(audio) - ref).abs().max()))
            torch.manual_seed(args.seed + 2)
            mine_wave = codec.decode(ref)
            torch.manual_seed(args.seed + 2)
            report.check("SAME decode, vendored vs official (same seed)",
                         float((mine_wave - ae.decode_audio(ref.transpose(1, 2)).clamp(-1, 1)).abs().max()))
            torch.manual_seed(args.seed + 3)
            again = codec.encode(audio)
            print(f"  SAME encode drawn twice without the same seed differs by {float((again - ref).abs().max()):.3e}"
                  " (the encoder's mask_noise)")
        official = official.to(dtype)

        # 2. adapters: the official wrapper adds its own; this app's injection gets the same values
        wrapper = off_train.DiffusionCondTrainingWrapper(
            official, mask_loss_weight=1.0, mask_padding_attention=True, silence_extension_scale_seconds=4.0,
            use_ema=False, log_loss_info=False,
            optimizer_configs={"diffusion": {"optimizer": {"type": "AdamW", "config": {"lr": 1e-4}}}},
            pre_encoded=True, timestep_sampler="trunc_logit_normal", timestep_sampler_options={},
            inpainting_config={"mask_kwargs": {"mask_type_probabilities": list(st.MASK_TYPE_PROBABILITIES)}},
            use_effective_length_for_schedule=True, sample_rate=st.SAMPLE_RATE, sample_size=cfg["sample_size"],
            lora_config=settings.lora_config(), ot_coupling=True)
        wrapper.trainer = types.SimpleNamespace(optimizers=[types.SimpleNamespace(param_groups=[{"lr": 1e-4}])])
        wrapper._staggered_logger = types.SimpleNamespace(log=lambda *a, **k: None)
        nets = stage.load_trainable({})
        mine_params = dict(mine.named_parameters())
        copied = 0
        with torch.no_grad():
            for root, prefix in ((official.model, "model."), (official.conditioner, "conditioner.")):
                for name, p in root.named_parameters():
                    if not name_is_lora(name):
                        continue
                    if name.endswith(".magnitude"):
                        value = p * (1 + 0.2 * torch.randn(p.shape, generator=gen))
                    else:
                        value = torch.randn(p.shape, generator=gen) * 0.1
                    value = value.half().float()  # exactly representable in the float16 files
                    p.copy_(value)
                    target = mine_params.get(prefix + name)
                    if target is None:
                        if prefix == "conditioner." and not settings.include_conditioner:
                            continue
                        raise SystemExit(f"this app has no adapter parameter {prefix + name}")
                    target.copy_(value)
                    copied += 1
        mine_count = len([n for n in mine_params if name_is_lora(n)])
        print(f"  adapter tensors: official {copied} copied, this app {mine_count}")
        if copied != mine_count:
            report.failures.append("adapter parameter sets differ")
        with torch.no_grad():
            diff = (stage.predict(nets, batch, x_t, t) - official_forward(official, batch, x_t, t)).abs().max()
        report.check("adapted DiT forward, this app vs official", float(diff))

        # 3. loss parity on this stage's examples
        captured = {}
        real_masked_loss = off_train.compute_masked_loss

        def capture(*a, **k):
            out = real_masked_loss(*a, **k)
            captured["signal"] = out[0]
            return out

        off_train.compute_masked_loss = capture
        rng = np.random.default_rng(args.seed)
        wanted = {"full": False, "causal": False, "segments": False, "full, longer than a crop": False}
        examples = []
        for attempt in range(400):
            song = int(rng.integers(20, 125)) if attempt % 4 else int(rng.integers(130, 300))  # mostly shorter than a crop
            cached = {"latents": torch.randn(song, latent_dim, generator=gen),
                      "silence_latents": torch.randn(st.SILENCE_FRAMES, latent_dim, generator=gen) * 0.05,
                      "prompt_hidden": torch.randn(tokens, st.TEXT_DIM, generator=gen),
                      "prompt_mask": torch.arange(tokens) < int(rng.integers(1, tokens + 1)),
                      "song_length": song, "song_samples": song * 4096 - int(rng.integers(0, 4096))}
            cached["seconds_total"] = math.ceil(cached["song_samples"] / st.SAMPLE_RATE)
            window = pick_window(rng, song, stage.max_frames, stage.crop_multiple, stage.window_policy())
            example = stage.make_example(cached, window, rng, False)
            kind = mask_type(example["inpaint_mask"])
            if kind == "full" and window.length < song:
                kind = "full, longer than a crop"
            if not wanted.get(kind, True):
                wanted[kind] = True
                examples.append((kind, example, window))
            if all(wanted.values()):
                break
        drop_example = stage.make_example(cached, window, rng, True)
        examples.append(("dropped condition, " + mask_type(drop_example["inpaint_mask"]), drop_example, window))
        for kind, example, window in examples:
            b = stage.collate([example])
            x0 = b["latents"]
            seed = int(rng.integers(0, 2 ** 31))
            noise = torch.randn([1, latent_dim, x0.shape[1]], generator=torch.Generator().manual_seed(seed))
            noise = noise.transpose(1, 2)
            from rulzmusic.families.stableaudio3.vendor.inference.sampling import truncated_logistic_normal_rescaled
            tseed = int(rng.integers(0, 2 ** 31))
            pre = truncated_logistic_normal_rescaled(1, generator=torch.Generator().manual_seed(tseed))
            t = stage.reference_timesteps(1, torch.Generator().manual_seed(tseed), batch=b)
            with torch.no_grad():
                s = t.view(-1, 1, 1)
                x_t = (1 - s) * x0 + s * noise
                pred = stage.predict(nets, b, x_t, t)
                loop_loss = float(masked_mse(pred, noise - x0, b["frame_mask"]))
                stage_loss = float(stage.flow_loss(pred, noise - x0, b))
            real_frames = window.length
            padding = torch.zeros(x0.shape[1])
            padding[:real_frames] = 1
            inpaint = b["inpaint_mask"].float().unsqueeze(1)

            def fake_inpaint(sequence, padding_masks, **kw):
                assert bool(padding_masks.all()), "the official mask must see every frame as valid"
                return sequence * inpaint, inpaint

            off_train.truncated_logistic_normal_rescaled = lambda shape, _pre=pre: _pre.clone()
            off_train.random_inpaint_mask = fake_inpaint
            off_train.create_augmented_padding_mask = lambda pm, **kw: torch.ones_like(pm, dtype=torch.bool)
            wrapper.cfg_dropout_prob = 1.0 if bool(b["drop_cond"][0]) else 0.0
            metadata = [{"prompt": (b["prompt_hidden"][0], b["prompt_mask"][0]),
                         "seconds_total": float(b["seconds_total"][0]), "padding_mask": [padding]}]
            torch.manual_seed(seed)
            with torch.no_grad():
                total = float(wrapper.training_step((x0.transpose(1, 2).contiguous(), metadata), 0))
            signal = float(captured["signal"])
            ext = x0.shape[1] - real_frames
            print(f"  [{kind}] frames {x0.shape[1]} (crop {real_frames} + silence {ext}), seconds_total "
                  f"{float(b['seconds_total'][0]):g}, t {float(t):.4f}")
            print(f"      official loss {total:.7f} | stage.flow_loss {stage_loss:.7f} ; official generated-frames "
                  f"part {signal:.7f} | loop masked_mse {loop_loss:.7f}")
            report.check(f"[{kind}] official training_step loss vs stage.flow_loss (relative)",
                         abs(total - stage_loss) / max(abs(total), 1e-12))
            report.check(f"[{kind}] official generated-frames loss vs loop masked_mse (relative)",
                         abs(signal - loop_loss) / max(abs(signal), 1e-12))
            print(f"      the loop's masked_mse alone vs the official total: relative difference "
                  f"{abs(total - loop_loss) / max(abs(total), 1e-12):.3e} (the context term; the loop must call "
                  f"stage.flow_loss to match)")
        off_train.compute_masked_loss = real_masked_loss

        # 5. exports through the official loader
        lic = tmp_root / f"{label}-LICENSE.md"
        lic.write_text("placeholder licence text for the golden check\n", encoding="utf-8")
        stage.license_path = lic
        out = stage.export_run(tmp_root / label, "golden", {"trainer": "RulZ Music Trainer", "steps": 1})
        model_dir = tmp_root / f"{label}-model"
        (model_dir / st.TEXT_FOLDER).mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in base_state.items()}, str(model_dir / "model.safetensors"))
        (model_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (model_dir / "LICENSE.md").write_bytes(lic.read_bytes())
        run = tmp_root / f"{label}-run"
        ck = run / "checkpoints" / "checkpoint-000001"
        ck.mkdir(parents=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in trainable_parameters(nets).items()},
                  str(ck / "trainable.safetensors"))
        atomic_write_bytes(ck / "state.json", b'{"format": 1, "step": 1}')
        model_cfg = {"variant": settings.variant, "adapter": settings.adapter, "rank": settings.rank,
                     "alpha": settings.alpha, "include_conditioner": settings.include_conditioner,
                     "model_dtype": args.dtype, "max_seconds": settings.max_seconds, "model_dir": str(model_dir)}
        run_cfg = RunConfig.from_dict({"family": "stableaudio3", "dataset": str(tmp_root), "output_dir": str(run),
                                       "name": "golden", "model": model_cfg})
        kept = keep.export_from_checkpoint(run, 1, "kept", run_cfg)
        from safetensors.torch import load_file

        live_sd, kept_sd = load_file(str(out["sa3_lora"])), load_file(kept["sa3_lora"])
        same = set(live_sd) == set(kept_sd) and all(torch.equal(live_sd[k], kept_sd[k]) for k in live_sd)
        print(f"  Keep file equals the live export: {same} ({len(live_sd)} tensors)")
        if not same:
            diffs = [float((live_sd[k].float() - kept_sd[k].float()).abs().max()) for k in live_sd if k in kept_sd]
            report.check("Keep vs live official file (max tensor difference)", max(diffs) if diffs else 1.0)
        for tag, path in (("live export", out["sa3_lora"]), ("Keep export", kept["sa3_lora"])):
            fresh = off_factory.create_diffusion_cond_from_config(copy.deepcopy(cfg)).eval()
            fresh.load_state_dict(base_state)
            fresh = fresh.to(dtype)
            off_lora.load_and_apply_loras(fresh, [str(path)], cfg["model_type"])
            file_keys = {k for k in load_file(str(path)) if not k.endswith(".baked_vnorm_row")}
            loaded = {"model." + k for k in off_lora.get_lora_state_dict(fresh.model)}
            loaded |= {"conditioner." + k for k in off_lora.get_lora_state_dict(fresh.conditioner)}
            matched = {k for k in file_keys if ("model." + k) in loaded or ("conditioner." + k) in loaded}
            print(f"  {tag}: {len(matched)} of {len(file_keys)} file tensors land on an official parameter")
            if matched != file_keys:
                report.failures.append(f"{tag}: keys the official loader does not use")
            with torch.no_grad():
                diff = (official_forward(fresh, batch, x_t, t) - stage.predict(nets, batch, x_t, t)).abs().max()
            report.check(f"{tag} via the official loader vs this app's adapted forward", float(diff))

    # 4. timestep statistics and the inpainting mask generator
    print("\n== timesteps (10,000 draws) and inpainting masks")
    cfg = st.tiny_model_config()
    stage = st.StableAudio3Stage(st.SA3Settings(device="cpu"), model_config=cfg)
    official_shift = off_factory.ConditionedDiffusionModelWrapper._create_dist_shift(
        cfg["model"]["diffusion"]["distribution_shift_options"])
    for seconds in (8, 30, 95, 380):
        n = 10_000
        torch.manual_seed(args.seed + seconds)
        eff = int(math.ceil(int(seconds * st.SAMPLE_RATE) / st.DOWNSAMPLING))
        ref = official_shift.shift(1 - off_sampling.truncated_logistic_normal_rescaled(n), torch.tensor([eff] * n))
        mine = stage.reference_timesteps(n, torch.Generator().manual_seed(args.seed + seconds),
                                         batch={"seconds_total": torch.full((n,), float(seconds))})
        q = torch.tensor([0.05, 0.5, 0.95])
        print(f"  seconds_total {seconds:>3} (length {eff:>4}): official mean {float(ref.mean()):.4f} std "
              f"{float(ref.std()):.4f} q05/50/95 {[round(float(v), 4) for v in ref.float().quantile(q)]} ; this app "
              f"mean {float(mine.mean()):.4f} std {float(mine.std()):.4f}")
        report.check(f"timesteps at {seconds} s, max difference per draw", float((ref.float() - mine).abs().max()))
    seq = torch.zeros(1, 4, 300)
    same = 0
    for k in range(300):
        random.seed(k)
        length = 1 + (k * 7) % 299
        pm = (torch.arange(300) < length).float().unsqueeze(0)
        _, a = off_inpaint.random_inpaint_mask(seq, padding_masks=pm, mask_type_probabilities=[0.1, 0.8, 0.1],
                                               mask_padding=True)
        _, b = random_inpaint_mask(seq, padding_masks=pm, mask_type_probabilities=[0.1, 0.8, 0.1],
                                   mask_padding=True, rng=random.Random(k))
        same += int(torch.equal(a, b))
    print(f"  inpainting masks identical to the official generator: {same} of 300")
    if same != 300:
        report.failures.append("inpainting masks")
    from stable_audio_3.training.utils import create_augmented_padding_mask

    torch.manual_seed(args.seed)
    n, valid = 100_000, 10
    pm = torch.zeros(n, 1000, dtype=torch.bool)  # an extension past 990 frames has probability e^-23
    pm[:, :valid] = True
    official_ext = (create_augmented_padding_mask(pm, 4.0, st.SAMPLE_RATE, st.DOWNSAMPLING).sum(1) - valid).float()
    rng = np.random.default_rng(args.seed)
    scale = st.SILENCE_EXTENSION_SECONDS * st.SAMPLE_RATE / st.DOWNSAMPLING
    mine_ext = torch.tensor([float(int(rng.exponential(scale))) for _ in range(n)])
    print(f"  silence extension frames over {n:,} draws: official mean {float(official_ext.mean()):.2f} median "
          f"{float(official_ext.median()):.0f} p95 {float(official_ext.quantile(0.95)):.0f} ; this app mean "
          f"{float(mine_ext.mean()):.2f} median {float(mine_ext.median()):.0f} p95 {float(mine_ext.quantile(0.95)):.0f}")
    report.check("silence extension mean, relative difference (sampling noise about 3e-3)",
                 abs(float(official_ext.mean()) - float(mine_ext.mean())) / float(official_ext.mean()), 0.015)
    counts = {"full": 0, "causal": 0, "segments": 0}
    cached = {"latents": torch.zeros(120, 16), "silence_latents": torch.zeros(8, 16),
              "prompt_hidden": torch.zeros(8, st.TEXT_DIM), "prompt_mask": torch.ones(8, dtype=torch.bool),
              "seconds_total": 12, "song_length": 120}
    from rulzmusic.core.window import Window

    for _ in range(4000):
        counts[mask_type(stage.make_example(cached, Window(0, 120, 120), rng, False)["inpaint_mask"])] += 1
    print("  mask types over 4,000 examples (expected about 0.1 / 0.8 / 0.1; a causal draw with an empty "
          "prefix looks like a full mask): " + ", ".join(f"{k} {v / 4000:.3f}" for k, v in counts.items()))

    print()
    if report.failures:
        print("FAILED: " + "; ".join(report.failures))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
