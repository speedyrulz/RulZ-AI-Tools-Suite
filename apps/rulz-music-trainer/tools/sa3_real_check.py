"""Real-weights check of the Stable Audio 3 stage against the official code (meant for a CUDA GPU with 32 GB).

    python tools/sa3_real_check.py <variant> --clone <stable-audio-3 clone> --song <audio file> [--device cuda]
                                   [--out <folder>] [--skip-train] [--tiny]

`variant` is small-music-base, small-sfx-base or medium-base. Running it means accepting the Stability AI Community
License for that model (https://stability.ai/license): it calls the app's own `family.resolve` with
license_accepted true, which downloads the base repo (without svd_bases.pt) into the Hugging Face cache.

What it does:

1. resolve and download through `StableAudio3Family.resolve`; prints the files and that the T5Gemma conditioner reads
   the base repo's own `t5gemma-b-b-ul2` folder (the gated tuned repo is never contacted);
2. builds the official model (official factory and `copy_state_dict`, official T5GemmaConditioner on the local
   folder) and the app's model (`stage.load_model`, `StableAudio3Codec`), both float32 on the device, and compares:
   the keys of model.safetensors against both models, the T5Gemma prompt embedding, the DiT forward without an adapter
   on a real prompt, SAME encode/decode on a few seconds of `--song`, and the loss of one example from the song
   against the official `training_step` math with the same noise, t and masks;
3. reports the attention path (flash-attn or the SDPA fallback, SDPA backends) and the forward difference with the
   plain math SDPA forced;
4. times one training step (LoRA rank 16 on a bfloat16 base, AdamW; the official ContinuousTransformer always uses
   activation checkpointing per block) at the variant's full length and at 30 s, with peak memory.

The last line printed is one JSON summary. `--tiny` runs every step on a tiny random model with random text
encodings instead (CPU smoke test, no download, no licence).
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

TOL = {"dit": 1e-3, "same": 1e-3, "text": 1e-4, "loss": 1e-4}  # float32 on a GPU (TF32 off), relative


def golden_module():
    spec = importlib.util.spec_from_file_location("sa3_golden", APP / "tools" / "sa3_golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def free() -> None:
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def attention_report(transformer_module, device: torch.device) -> dict:
    """Which attention kernels the vendored transformer can use here."""
    out = {"torch": torch.__version__, "flash_attn": transformer_module.flash_attn_func is not None,
           "flash_attn_varlen": transformer_module.flash_attn_varlen_func is not None,
           "flex_attention": bool(transformer_module.flex_attention_available)}
    if device.type == "cuda":
        out.update({"sdpa_flash": torch.backends.cuda.flash_sdp_enabled(),
                    "sdpa_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                    "sdpa_math": torch.backends.cuda.math_sdp_enabled(),
                    "gpu": torch.cuda.get_device_name(0)})
    out["dit_path"] = ("flash-attn (varlen when a padding mask is given)" if out["flash_attn"] else
                       "torch scaled_dot_product_attention (PyTorch picks flash / memory-efficient / math); padding by "
                       "zeroing V")
    out["same_l_sliding_window_path"] = ("flash-attn window" if out["flash_attn"] else
                                         "flex_attention (compiled) if it works, else chunked-halo SDPA")
    return out


def tiny_files(folder: Path):
    """A model folder of the official layout with a tiny random model (for --tiny)."""
    from safetensors.torch import save_file

    from rulzmusic.families.stableaudio3 import stage as st
    from rulzmusic.families.stableaudio3.family import files_in
    from rulzmusic.families.stableaudio3.vendor.factory import create_autoencoder_from_config

    cfg = st.tiny_model_config(medium_like=True)
    gen = torch.Generator().manual_seed(0)
    model = st.build_model(cfg)
    ae = create_autoencoder_from_config(cfg["model"], st.SAMPLE_RATE)
    state = {}
    with torch.no_grad():
        for prefix, module in (("", model), ("pretransform.model.", ae)):
            for k, v in module.state_dict().items():
                state[prefix + k] = (torch.randn(v.shape, generator=gen) * 0.05).contiguous() \
                    if v.is_floating_point() else v.contiguous()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / st.TEXT_FOLDER).mkdir(exist_ok=True)
    save_file(state, str(folder / "model.safetensors"))
    (folder / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "LICENSE.md").write_text("tiny test model, no licence\n", encoding="utf-8")
    return files_in(folder, "medium-base")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("variant", choices=["small-music-base", "small-sfx-base", "medium-base"])
    parser.add_argument("--clone", required=True, help="path to a clone of github.com/Stability-AI/stable-audio-3")
    parser.add_argument("--song", help="an audio file (a few seconds are encoded; required unless --tiny)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None, help="scratch folder (default: a new temp folder)")
    parser.add_argument("--prompt", default="Warm lofi hip hop beat with soft piano chords, 82 BPM")
    parser.add_argument("--skip-train", action="store_true", help="leave out the training-step timing")
    parser.add_argument("--tiny", action="store_true", help="CPU smoke test on a tiny random model")
    args = parser.parse_args(argv)
    if not args.tiny and not args.song:
        parser.error("--song is required")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="sa3_real_"))
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"variant": args.variant, "device": str(device), "ok": True, "failures": []}

    def check(name: str, value: float, tol: float) -> None:
        summary[name] = value
        ok = value <= tol
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {value:.3e} (tolerance {tol:g})")
        if not ok:
            summary["ok"] = False
            summary["failures"].append(name)

    golden = golden_module()
    clone = Path(args.clone).resolve()
    sys.path.insert(0, str(clone))
    summary["stand_ins"] = golden.install_stubs()

    from rulzmusic.families.stableaudio3 import stage as st
    from rulzmusic.families.stableaudio3.family import StableAudio3Codec, StableAudio3Family
    from rulzmusic.families.stableaudio3.vendor.models import transformer as vendored_transformer

    # 1. resolve and download through the app
    print("== 1. files")
    t0 = time.time()
    if args.tiny:
        files = tiny_files(out / "tiny-model")
    else:
        settings = st.SA3Settings(variant=args.variant, license_accepted=True)
        try:
            files = StableAudio3Family(settings=settings).resolve({"variant": args.variant,
                                                                   "license_accepted": True})
        except Exception as e:  # a refused gate or a missing token names itself here
            print(f"  resolve failed: {type(e).__name__}: {e}")
            if "gated" in str(e).lower() or "401" in str(e) or "403" in str(e):
                print("  the download was refused: accept the model's terms on huggingface.co with this token's "
                      "account, or check HF_TOKEN")
            summary.update(ok=False, failures=["resolve"], error=f"{type(e).__name__}: {e}")
            print(json.dumps(summary))
            return 1
    summary["resolve_seconds"] = round(time.time() - t0, 1)
    listing = {str(p.relative_to(files.root)): p.stat().st_size for p in sorted(files.root.rglob("*")) if p.is_file()}
    for name, size in listing.items():
        print(f"  {name}: {size / 1e6:.1f} MB")
    prompt_cfg = next(c["config"] for c in files.model_config["model"]["conditioning"]["configs"]
                      if c["type"] == "t5gemma")
    print(f"  T5Gemma conditioner reads: {prompt_cfg.get('model_path')} (repo_id {prompt_cfg.get('repo_id')!r})")
    summary["files"] = listing
    summary["svd_bases_downloaded"] = any("svd_bases" in n for n in listing)
    summary["t5gemma_path"] = prompt_cfg.get("model_path")

    # 2. the official model and the app's model, float32
    print("== 2. official vs app (float32)")
    import stable_audio_3.factory as off_factory
    import stable_audio_3.training.diffusion as off_train
    from safetensors import safe_open

    if args.tiny:  # no T5Gemma folder: both sides take the same random encoder output
        class TinyPrompt(st.CachedPromptConditioner):
            pass

        def tiny_conditioner(output_dim, **kw):
            return TinyPrompt(output_dim, **kw)

        off_factory.T5GemmaConditioner = tiny_conditioner
    with safe_open(str(files.ckpt_path), framework="pt", device="cpu") as f:
        file_keys = set(f.keys())
        file_dtypes = sorted({str(f.get_slice(k).get_dtype()) for k in list(file_keys)[:50]})
    official = off_factory.create_diffusion_cond_from_config(copy.deepcopy(files.model_config))
    official_keys = set(official.state_dict())
    from stable_audio_3.loading_utils import copy_state_dict
    from safetensors.torch import load_file

    copy_state_dict(official, load_file(str(files.ckpt_path)))
    official = official.float().to(device).eval().requires_grad_(False)
    app_model = st.load_model(files.model_config, files.ckpt_path, torch.float32).to(device)
    app_keys = set(app_model.state_dict())
    summary["checkpoint"] = {
        "tensors": len(file_keys), "dtypes": file_dtypes,
        "missing_for_official": sorted(official_keys - file_keys)[:10],
        "unexpected_for_official": sorted(file_keys - official_keys)[:10],
        "missing_for_app": sorted(app_keys - file_keys)[:10],
        "unexpected_for_app_outside_pretransform": sorted(k for k in file_keys - app_keys
                                                          if not k.startswith("pretransform."))[:10]}
    print(f"  model.safetensors: {len(file_keys)} tensors {file_dtypes}; {json.dumps(summary['checkpoint'])}")
    settings = st.SA3Settings(variant=args.variant, model_dtype="float32", device=str(device), license_accepted=True)
    codec = StableAudio3Codec(files.config_path, files.ckpt_path, device=str(device))
    stage = st.StableAudio3Stage(settings, files, codec=codec, model_config=files.model_config)
    off_prompt = official.conditioner.conditioners["prompt"]

    # text encoder
    if args.tiny:
        tokens = files.model_config["model"]["conditioning"]["configs"][0]["config"]["max_length"]
        gen = torch.Generator().manual_seed(1)
        hidden = torch.randn(1, tokens, st.TEXT_DIM, generator=gen).to(device)
        mask = (torch.arange(tokens) < tokens - 2).unsqueeze(0).to(device)
        off_text = off_prompt([(hidden[0], mask[0])], device)[0]
    else:
        hidden, mask = stage.encode_prompts([args.prompt], device)
        off_text = off_prompt([args.prompt], device)[0]
    app_text = app_model.conditioner.conditioners["prompt"](list(zip(hidden.float(), mask)), device)[0]
    check("t5gemma_prompt_embedding_rel", rel(app_text, off_text), TOL["text"])

    # DiT forward without an adapter
    torch.manual_seed(0)
    length = st.crop_frames(30.0)
    x0 = torch.randn(1, length, app_model.io_channels, device=device)
    inpaint = torch.zeros(1, length, device=device)
    inpaint[:, :40] = 1
    batch = {"latents": x0, "inpaint_mask": inpaint, "frame_mask": inpaint == 0, "context_mask": inpaint != 0,
             "prompt_hidden": hidden.float(), "prompt_mask": mask, "seconds_total": torch.tensor([30.0]),
             "drop_cond": torch.tensor([False])}
    x_t, t = torch.randn_like(x0), torch.tensor([0.6], device=device)

    def official_forward(b, xt, tt):
        cond = {"prompt": (off_text, mask),
                "seconds_total": official.conditioner.conditioners["seconds_total"](
                    [float(b["seconds_total"][0])], device)}
        m = b["inpaint_mask"].float().unsqueeze(1)
        cond["inpaint_mask"], cond["inpaint_masked_input"] = [m], [b["latents"].transpose(1, 2) * m]
        return official(xt.transpose(1, 2), tt, cond=cond, cfg_dropout_prob=0.0).float().transpose(1, 2)

    with torch.no_grad():
        ref = official_forward(batch, x_t, t)
        got = stage.predict({"dit": app_model}, batch, x_t, t)
    check("dit_forward_rel", rel(got, ref), TOL["dit"])

    # attention path and the forced plain fallback
    print("== 3. attention")
    summary["attention"] = attention_report(vendored_transformer, device)
    print(f"  {json.dumps(summary['attention'])}")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    saved = {n: getattr(vendored_transformer, n) for n in ("flash_attn_func", "flash_attn_varlen_func")}
    try:
        for n in saved:
            setattr(vendored_transformer, n, None)
        with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
            plain = stage.predict({"dit": app_model}, batch, x_t, t)
    finally:
        for n, v in saved.items():
            setattr(vendored_transformer, n, v)
    summary["dit_forward_plain_math_sdpa_rel"] = rel(plain, got)
    print(f"  DiT forward, default path vs flash-attn off and math SDPA forced: {summary['dit_forward_plain_math_sdpa_rel']:.3e}")

    # SAME
    if args.tiny:
        audio = torch.randn(2, st.SAMPLE_RATE * 2) * 0.1
    else:
        audio = st.load_audio_stereo(args.song, st.SAMPLE_RATE, 6.0)
    ae = official.pretransform.model
    import stable_audio_3.models.transformer as official_transformer
    from contextlib import ExitStack, contextmanager

    @contextmanager
    def attention_path(path: str):
        """Force one attention path in both copies of the transformer module (the SAME-L encoder and decoder use a
        sliding window): "default" (compiled flex_attention when it works), "flex_eager" (uncompiled
        flex_attention), "chunked_sdpa" (no flex: the chunked-halo SDPA fallback), "math_sdpa" (chunked-halo with
        the math SDPA kernel)."""
        modules = (vendored_transformer, official_transformer)
        saved = [(m, m.flex_attention_compiled, m.flex_attention_available) for m in modules]
        with ExitStack() as stack:
            for m in modules:
                if path == "flex_eager":
                    m.flex_attention_compiled = m.flex_attention
                elif path in ("chunked_sdpa", "math_sdpa"):
                    m.flex_attention_compiled, m.flex_attention_available = None, False
            if path == "math_sdpa":
                stack.enter_context(sdpa_kernel([SDPBackend.MATH]))
            try:
                yield
            finally:
                for m, compiled, available in saved:
                    m.flex_attention_compiled, m.flex_attention_available = compiled, available

    def seeded(fn, seed=4321):
        torch.manual_seed(seed)  # SAME's encoder adds mask_noise * randn to its new tokens (0.001 in SAME-L)
        return fn()

    codec.autoencoder  # load SAME first: building it draws random initial weights, which would move the seed
    with torch.no_grad():
        prepared = ae.preprocess_audio_for_encoder(audio.to(device), st.SAMPLE_RATE)
        ref_lat = seeded(lambda: ae.encode_audio(prepared))
        app_lat = seeded(lambda: codec.encode(audio))
        check("same_encode_rel", rel(app_lat, ref_lat.transpose(1, 2)), TOL["same"])
        unseeded = [ae.encode_audio(prepared) for _ in range(2)]
        summary["same_encode_unseeded_two_draws_rel"] = rel(unseeded[0], unseeded[1])
        print(f"  SAME encode, the same official model twice without a seed: "
              f"{summary['same_encode_unseeded_two_draws_rel']:.3e} (encoder mask_noise "
              f"{[b.mask_noise for b in ae.encoder.layers if hasattr(b, 'mask_noise')]})")
        per_path = {}
        for path in ("default", "flex_eager", "chunked_sdpa", "math_sdpa"):
            try:
                with attention_path(path):
                    off_p = seeded(lambda: ae.encode_audio(prepared)).transpose(1, 2)
                    app_p = seeded(lambda: codec.encode(audio))
                per_path[path] = {"official_vs_app": rel(app_p, off_p), "app_vs_app_default": rel(app_p, app_lat),
                                  "official_vs_official_default": rel(off_p, ref_lat.transpose(1, 2))}
            except Exception as e:
                per_path[path] = {"error": f"{type(e).__name__}: {e}"[:200]}
            print(f"  SAME encode with {path}: {json.dumps(per_path[path])}")
        summary["same_encode_per_attention_path"] = per_path
        # SAME's decoder draws noise: decode both with the same seed (unseeded, two decodes differ by a few %)
        torch.manual_seed(1234)
        ref_wave = official.pretransform.decode(ref_lat).float().clamp(-1, 1)
        torch.manual_seed(1234)
        app_wave = codec.decode(ref_lat.transpose(1, 2).cpu())
        check("same_decode_rel", rel(app_wave, ref_wave), TOL["same"])
        with sdpa_kernel([SDPBackend.MATH]):
            plain_lat = seeded(lambda: codec.encode(audio))
        summary["same_encode_plain_math_sdpa_rel"] = rel(plain_lat, app_lat)
    print(f"  SAME encode, default vs math SDPA forced: {summary['same_encode_plain_math_sdpa_rel']:.3e}")

    # loss of one example from the song against the official training_step math
    if args.tiny:
        frames = app_lat.shape[1]
        cached = {"latents": app_lat[0].cpu(), "silence_latents": codec.encode(torch.zeros(2, 64 * 4096))[0],
                  "prompt_hidden": hidden[0].float().cpu(), "prompt_mask": mask[0].cpu(), "song_length": frames,
                  "song_samples": audio.shape[-1], "seconds_total": math.ceil(audio.shape[-1] / st.SAMPLE_RATE)}
    else:
        cached = stage.build_cache({"waveform": audio, "caption": args.prompt})
    from rulzmusic.core.window import Window

    rng = np.random.default_rng(4)
    example = None
    for _ in range(200):  # an example with context frames, so both loss terms count
        example = stage.make_example(cached, Window(0, cached["song_length"], cached["song_length"]), rng, False)
        if example["context_mask"].any() and example["frame_mask"].any():
            break
    b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in stage.collate([example]).items()}
    from rulzmusic.families.stableaudio3.vendor.inference.sampling import truncated_logistic_normal_rescaled

    pre = truncated_logistic_normal_rescaled(1, generator=torch.Generator().manual_seed(9))
    tt = stage.reference_timesteps(1, torch.Generator().manual_seed(9), batch=b).to(device)
    xb = b["latents"]
    noise = torch.randn([1, xb.shape[2], xb.shape[1]], generator=torch.Generator().manual_seed(11))
    noise = noise.transpose(1, 2).to(device)
    with torch.no_grad():
        s = tt.view(-1, 1, 1)
        pred = stage.predict({"dit": app_model}, b, (1 - s) * xb + s * noise, tt)
        app_loss = float(stage.flow_loss(pred, noise - xb, b))
    wrapper = off_train.DiffusionCondTrainingWrapper(
        official, mask_loss_weight=1.0, mask_padding_attention=True, silence_extension_scale_seconds=4.0,
        use_ema=False, log_loss_info=False,
        optimizer_configs={"diffusion": {"optimizer": {"type": "AdamW", "config": {"lr": 1e-4}}}},
        pre_encoded=True, timestep_sampler="trunc_logit_normal", timestep_sampler_options={},
        inpainting_config={"mask_kwargs": {"mask_type_probabilities": list(st.MASK_TYPE_PROBABILITIES)}},
        use_effective_length_for_schedule=True, sample_rate=st.SAMPLE_RATE,
        sample_size=files.model_config.get("sample_size"), ot_coupling=True)
    wrapper.trainer = types.SimpleNamespace(optimizers=[types.SimpleNamespace(param_groups=[{"lr": 1e-4}])])
    wrapper._staggered_logger = types.SimpleNamespace(log=lambda *a, **k: None)
    inp = b["inpaint_mask"].float().unsqueeze(1)
    off_train.truncated_logistic_normal_rescaled = lambda shape: pre.clone()
    off_train.random_inpaint_mask = lambda seq, padding_masks, **kw: (seq * inp, inp)
    off_train.create_augmented_padding_mask = lambda pm, **kw: torch.ones_like(pm, dtype=torch.bool)
    wrapper.cfg_dropout_prob = 0.0
    real = torch.zeros(xb.shape[1], device=device)
    real[:min(cached["song_length"], xb.shape[1])] = 1
    meta = [{"prompt": (b["prompt_hidden"][0], b["prompt_mask"][0]) if args.tiny else args.prompt,
             "seconds_total": float(b["seconds_total"][0]), "padding_mask": [real]}]
    real_randn_like = torch.randn_like
    torch.randn_like = lambda x, *a, **k: noise.transpose(1, 2).to(x.dtype)  # the same noise on the device
    try:
        with torch.no_grad():
            off_loss = float(wrapper.training_step((xb.transpose(1, 2).contiguous(), meta), 0))
    finally:
        torch.randn_like = real_randn_like
    print(f"  example: {xb.shape[1]} frames, {int(b['context_mask'].sum())} context, t {float(tt):.4f}; official "
          f"loss {off_loss:.6f}, app flow_loss {app_loss:.6f}")
    check("loss_rel", abs(off_loss - app_loss) / max(abs(off_loss), 1e-12), TOL["loss"])
    del wrapper, official, ref, got, plain, app_model
    stage.release_encoders()
    free()

    # 5. encoding a full-length song: chunked (the app, as the official pretransform) vs whole (pre_encode_dataset)
    print("== 5. encoding a full-length song (SAME, float32)")
    full_seconds = st.variant_max_seconds(args.variant) if not args.tiny else 30.0
    if args.tiny:
        song = torch.randn(2, int(full_seconds * st.SAMPLE_RATE)) * 0.1
    else:
        song = st.load_audio_stereo(args.song, st.SAMPLE_RATE, full_seconds)
    encodes, latents = {}, {}
    enc_codec = StableAudio3Codec(files.config_path, files.ckpt_path, device=str(device))
    # mask_noise off for this comparison only, so the difference is the chunking alone (memory and time do not
    # depend on it)
    noise_blocks = [b for b in enc_codec.autoencoder.encoder.layers if hasattr(b, "mask_noise")]
    saved_noise = [b.mask_noise for b in noise_blocks]
    for b in noise_blocks:
        b.mask_noise = 0.0
    for label, chunked in (("chunked", True), ("whole", False)):
        try:
            free()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)
            sync(device)
            t_start = time.time()
            with torch.no_grad():
                latents[label] = enc_codec.encode(song, chunked=chunked)
            sync(device)
            encodes[label] = {"seconds": round(time.time() - t_start, 2), "frames": int(latents[label].shape[1])}
            if device.type == "cuda":
                encodes[label]["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
                encodes[label]["peak_above_weights_gb"] = round(
                    (torch.cuda.max_memory_allocated(device) - base) / 2 ** 30, 2)
        except Exception as e:  # running out of memory on the whole song is a result
            encodes[label] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(f"  {label}: {json.dumps(encodes[label])}")
    for b, value in zip(noise_blocks, saved_noise):
        b.mask_noise = value
    if "chunked" in latents and "whole" in latents:
        encodes["chunked_vs_whole_rel"] = rel(latents["chunked"], latents["whole"])
        diff = (latents["chunked"] - latents["whole"]).abs().amax(dim=2)[0]
        encodes["chunked_vs_whole_mean_abs"] = float((latents["chunked"] - latents["whole"]).abs().mean())
        encodes["worst_frames"] = [int(i) for i in diff.topk(min(5, diff.numel())).indices]
        print(f"  chunked vs whole (mask_noise off): relative {encodes['chunked_vs_whole_rel']:.3e}, mean abs "
              f"{encodes['chunked_vs_whole_mean_abs']:.3e}, worst frames {encodes['worst_frames']} (chunks of 128 "
              f"frames overlapping by 32)")
    summary["full_song_encode"] = {"song_seconds": round(song.shape[-1] / st.SAMPLE_RATE, 1), **encodes}
    del enc_codec, latents
    free()

    # 4. one training step at full length and at 30 s
    if not args.skip_train:
        print("== 4. training step (LoRA rank 16, bfloat16 base)")
        timings = {}
        full = st.variant_max_seconds(args.variant) if not args.tiny else 12.0
        for label, seconds in (("full", full), ("30s", 30.0 if not args.tiny else 4.0)):
            nets = opt = tstage = loss = None
            try:
                s_train = st.SA3Settings(variant=args.variant, adapter="lora", rank=16, alpha=16.0,
                                         model_dtype="bfloat16", device=str(device), max_seconds=seconds,
                                         license_accepted=True)
                tstage = st.StableAudio3Stage(s_train, files, codec=codec, model_config=files.model_config)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                nets = tstage.load_trainable({})
                params = [p for p in nets["dit"].parameters() if p.requires_grad]
                opt = tstage.make_optimizer(params, 1e-4)
                frames = tstage.max_frames
                g = torch.Generator().manual_seed(2)
                item = {"latents": torch.randn(frames, nets["dit"].io_channels, generator=g),
                        "silence_latents": cached["silence_latents"], "prompt_hidden": cached["prompt_hidden"],
                        "prompt_mask": cached["prompt_mask"], "song_length": frames,
                        "song_samples": frames * st.DOWNSAMPLING, "seconds_total": math.ceil(seconds)}
                times = []
                for step in range(3):  # the first step warms up
                    ex = tstage.make_example(item, Window(0, frames, frames), np.random.default_rng(step), False)
                    bb = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                          for k, v in tstage.collate([ex]).items()}
                    sync(device)
                    t_start = time.time()
                    tts = tstage.reference_timesteps(1, torch.Generator().manual_seed(step), batch=bb).to(device)
                    nz = torch.randn_like(bb["latents"])
                    sv = tts.view(-1, 1, 1)
                    loss = tstage.flow_loss(tstage.predict(nets, bb, (1 - sv) * bb["latents"] + sv * nz, tts),
                                            nz - bb["latents"], bb)
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sync(device)
                    times.append(time.time() - t_start)
                peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
                timings[label] = {"seconds": round(seconds, 1), "frames": frames,
                                  "step_seconds": round(min(times[1:]), 3),
                                  "peak_gb": None if peak is None else round(peak, 2),
                                  "loss": round(float(loss), 5)}
            except Exception as e:  # an out-of-memory at full length is a result, not a crash
                timings[label] = {"seconds": round(seconds, 1), "error": f"{type(e).__name__}: {e}"[:300]}
                traceback.print_exc()
            finally:
                nets = opt = tstage = loss = None
                free()
            print(f"  {label}: {json.dumps(timings[label])}")
        summary["train_step"] = timings
        summary["activation_checkpointing"] = "always (official ContinuousTransformer, per block)"
    print(json.dumps(summary))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
