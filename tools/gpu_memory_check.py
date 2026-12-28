"""VRAM and speed of audit findings 1, 4, 21, 22, 41, 50 and 51 and of the 0.24.10 memory audit (ar, ce, kv, ace, same,
scores), on the real module classes with random weights.

    python tools/gpu_memory_check.py <app folder> [--cpu] [--only 1,22] [--out result.json]

No model weights are downloaded, except by `scores` (the real scoring models, about 4.5 GB). Run it once per
app folder (old and new) and compare the two JSON outputs. Each check runs in a process of its own, so one that fails
(or kills CUDA) leaves the others alone. `--cpu` uses tiny sizes and no
CUDA: it only proves that the script works. Needs the app's own Python environment, 14 GB of free disk in the temp folder
and 16 GB of RAM.

Sizes (without --cpu): HeartCodec's decoder at its default config (1.66 B weights, 6.2 GB fp32), YuE2's VAE (0.5 GB fp32),
diffusers' default Oobleck (156 M, 0.3 GB bf16), Stable Audio 3's DiT at Small (1024 x 16) and Medium (1536 x 24) width
and depth in bf16 with a rank 16 adapter, Whisper large-v3 in fp16. All fit 24 GB one at a time; nothing is scaled down.
The 0.24.10 checks build YuE2 (`ar`), HeartMuLa (`kv`) and ACE-Step 2B (`ace`) at their real sizes. Not built in the
others: the language models of HeartMuLa and YuE2 and ACE-Step's DiT (stand-ins that return random codes or latents;
the findings are about the codecs beside them), and HeartCodec's encoder (a stand-in passing random features on).
Memory figures are MB. Equality is bit for bit; hashes compare only between runs on the same machine."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import types
import weakref
from pathlib import Path

CPU = False
DEV = "cuda:0"
MB = 1024 ** 2


# ---------------------------------------------------------------- measuring

def tensors_mb(module, device_type):
    """MB of a module's parameters, buffers and plain tensor attributes on a kind of device."""
    import torch

    seen, total = set(), 0
    for m in module.modules():
        for t in [*m._parameters.values(), *m._buffers.values(), *vars(m).values()]:
            if isinstance(t, torch.Tensor) and t.device.type == device_type and id(t) not in seen:
                seen.add(id(t))
                total += t.numel() * t.element_size()
    return round(total / MB, 1)


def sync():
    import torch

    if not CPU:
        torch.cuda.synchronize()


def mem():
    """MB: allocated by tensors, reserved by torch, and used on the card by everything (None without CUDA)."""
    import torch

    gc.collect()
    if CPU:
        return {"allocated": None, "reserved": None, "card_used": None}
    free, total = torch.cuda.mem_get_info(0)
    return {"allocated": round(torch.cuda.memory_allocated(0) / MB, 1),
            "reserved": round(torch.cuda.memory_reserved(0) / MB, 1), "card_used": round((total - free) / MB, 1)}


def reset_peak():
    import torch

    if not CPU:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)


def peak():
    import torch

    return None if CPU else round(torch.cuda.max_memory_allocated(0) / MB, 1)


def sha(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ---------------------------------------------------------------- HeartCodec

TINY_CODEC = dict(dim=16, codebook_size=8192, codebook_dim=8, num_quantizers=8, attention_head_dim=8,
                  in_channels=2 * 256 + 16,  # the latents twice and the condition
                  num_attention_heads=2, num_layers=1, num_layers_2=1, latent_hidden_dim=128, init_channel=4)


def heartcodec_config():
    from rulzmusic.families.heartmula.vendor.heartcodec.configuration_heartcodec import HeartCodecConfig

    kwargs = dict(TINY_CODEC) if CPU else {}
    return HeartCodecConfig(**kwargs), kwargs


def heartcodec_decoder():
    import torch

    from rulzmusic.families.heartmula.vendor.heartcodec.models.decoder import HeartCodecDecoder

    torch.manual_seed(0)
    config, kwargs = heartcodec_config()
    return HeartCodecDecoder(config).eval().requires_grad_(False), kwargs


def check_1(tmp):
    """The codec after a render set: allocated must return to where it was (old: + the whole decoder)."""
    out = {"heartmula": None, "yue2": None}
    for name, fn in (("heartmula", heartmula_render), ("yue2", yue2_render)):
        try:
            out[name] = fn(tmp / name)
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
        gc.collect()
    return out


def render_sets(stage, nets, codec, folder, steps):
    """Two whole sets, then one abandoned after its first song: memory after each, seconds, and equal songs."""
    prompts = [{"name": "a", "caption": "x"}, {"name": "b", "caption": "y"}]
    out = {"before": mem(), "sets": []}
    for i in range(2):
        reset_peak()
        start = time.perf_counter()
        songs = stage.render_all(nets, prompts, 2.0, 7, steps, 1.0, folder / str(i), 0)
        sync()
        out["sets"].append({"seconds": round(time.perf_counter() - start, 2), "after": mem(), "peak": peak(),
                            "sha": [file_sha(s["path"]) for s in songs],
                            "codec_mb_on_gpu": tensors_mb(codec(), "cuda"), "codec_mb_in_ram": tensors_mb(codec(), "cpu")})
    songs = stage.render(nets, prompts, 2.0, 7, steps, 1.0, folder / "x", 0)
    next(songs)
    songs.close()
    out["after_abandoned_set"] = mem()
    # (the first set may differ only through the load; here the codec is already built)
    out["second_set_equal"] = out["sets"][0]["sha"] == out["sets"][1]["sha"]
    if not CPU:
        out["left_on_gpu_mb"] = round(out["sets"][1]["after"]["allocated"] - out["before"]["allocated"], 1)
    return out


def heartmula_render(folder):
    import torch

    from rulzmusic.families.heartmula import stage as hm

    class Ids:
        def encode(self, text):
            return types.SimpleNamespace(ids=[1, 2, 3])

    stage = hm.HeartMuLaStage(hm.HeartMuLaSettings(device=DEV, codec_steps=2 if CPU else 10), tokenizer=Ids())
    stage.files = types.SimpleNamespace()
    codec = stage._codec = hm.HeartMuLaCodec(stage.files, torch.device(DEV))
    codec._decoder, _ = heartcodec_decoder()

    class Model:
        device = torch.device(DEV)

        def generate(self, tokens, mask, muq, frames, generator=None, **kwargs):
            return torch.randint(0, 8192, (8, frames), generator=generator, device=self.device).cpu()

    return render_sets(stage, {"heartmula": Model()}, lambda: codec._decoder, folder, 2)


def yue2_render(folder):
    import torch

    from rulzmusic.families.yue2 import stage as yue
    from rulzmusic.families.yue2.vendor.pipeline import YuE2Pipeline
    from rulzmusic.families.yue2.vendor.vae import YuE2VAE

    torch.manual_seed(0)
    stage = yue.YuE2Stage(yue.YuE2Settings(device=DEV))
    stage.files = types.SimpleNamespace()
    stage._vae = (YuE2VAE(channels=4) if CPU else YuE2VAE()).eval().requires_grad_(False)
    stage._tokenizer = object()
    nar = torch.nn.Linear(1, 1).to(DEV)
    ar = types.SimpleNamespace(dtype=torch.float32, embed=lambda ids: torch.zeros(len(ids), 4, device=ids.device))

    def latents(self, head, codec, seed, steps):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, 50, 64, generator=g).to(DEV)

    with patched(yue, "prompt_ids", lambda *a: [1, 2, 3]), \
            patched(YuE2Pipeline, "generate_codec_tokens", lambda self, head, **k: [0]), \
            patched(YuE2Pipeline, "synthesize", latents):
        return render_sets(stage, {"yue2": types.SimpleNamespace(nar=nar, ar=ar)}, lambda: stage._vae, folder, 2)


# ---------------------------------------------------------------- ACE-Step

def check_4(tmp):
    """One probe set: a render per seed. VAE reads (old: one per seed), and the VRAM during diffusion and after."""
    import torch
    from diffusers import AutoencoderOobleck

    from rulzmusic.families.acestep15 import stage as ace
    from rulzmusic.families.acestep15.family import AceStepCodec

    torch.manual_seed(0)
    sizes = dict(encoder_hidden_size=8, decoder_channels=8) if CPU else {}
    AutoencoderOobleck(**sizes).to(torch.bfloat16).save_pretrained(tmp / "vae")
    loads, load = [], AutoencoderOobleck.from_pretrained

    def counted(*a, **k):
        start = time.perf_counter()
        vae = load(*a, **k)
        loads.append(round(time.perf_counter() - start, 3))
        return vae

    AutoencoderOobleck.from_pretrained = counted
    files = types.SimpleNamespace(text_encoder_dir="none", vae_dir=tmp / "vae")
    codec = AceStepCodec(tmp / "vae", "bfloat16", DEV)
    stage = ace.AceStepAcousticStage(ace.AceStepSettings(variant="base", device=DEV), files, codec=codec,
                                     silence_latent=torch.zeros(1, 750, 64))
    stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
    stage._encode_text = stage._encode_lyrics = lambda *a, **k: (torch.zeros(1, 4, 8), torch.ones(1, 4))
    during = []

    class Model:
        null_condition_emb = torch.zeros(1, 1, 8, device=DEV)
        encoder = torch.nn.Identity()

        def generate_audio(self, src_latents=None, seed=0, **kwargs):
            during.append(mem()["allocated"])
            g = torch.Generator().manual_seed(seed)
            return {"target_latents": torch.randn(src_latents.shape, generator=g).to(DEV)}

    out = {"before": mem(), "sets": []}
    first = None
    for seed in (42, 7, 1234, 42):  # (42 twice: the song after the VAE's trip through RAM must equal the first)
        reset_peak()
        start = time.perf_counter()
        songs = stage.render_all({"dit": Model()}, [{"name": "a", "caption": "x"}], 1.0 if CPU else 30.0, seed, 8, 5.0,
                                 tmp / "songs", 0)
        sync()
        out["sets"].append({"seed": seed, "seconds": round(time.perf_counter() - start, 3), "after": mem(),
                            "peak": peak(), "sha": file_sha(songs[0]["path"])})
        first = first or out["sets"][0]["sha"]
    vae = codec._vae
    out.update(vae_loads=len(loads), load_seconds=loads, allocated_during_diffusion=during,
               last_equals_first=out["sets"][-1]["sha"] == first,
               vae_mb_kept_in_ram=0 if vae is None else tensors_mb(vae, "cpu"),
               vae_mb_left_on_gpu=0 if vae is None else tensors_mb(vae, "cuda"))
    del vae
    stage.release_encoders()
    out["after_release"] = mem()
    return out


# ---------------------------------------------------------------- HeartMuLa's quantizer

def check_21(tmp):
    """Encoding a song: VRAM beside the encoder (old: the whole decoder, 6.2 GB; new: about 16 MB), and equal codes."""
    import torch
    from safetensors.torch import save_file

    from rulzmusic.families.heartmula import stage as hm

    made, kwargs = heartcodec_decoder()
    save_file({k: v.contiguous().clone() for k, v in made.state_dict().items()}, str(tmp / "model.safetensors"))
    (tmp / "config.json").write_text(json.dumps(kwargs), encoding="utf-8")
    del made
    gc.collect()
    files = types.SimpleNamespace(codec=tmp, encoder=tmp)
    features = torch.randn(4, 372, kwargs.get("dim", 512), generator=torch.Generator().manual_seed(1))
    codec = hm.HeartMuLaCodec(files, torch.device(DEV))
    during = []

    def tokenize(wave, rate, quantizer):
        with torch.inference_mode():
            codes = quantizer(features.to(DEV))[1]
        during.append(mem())
        return codes.cpu()

    codec._encoder = types.SimpleNamespace(to=lambda device: None, tokenize=tokenize)
    out = {"file_gb": round((tmp / "model.safetensors").stat().st_size / 1024 ** 3, 2), "before": mem()}
    reset_peak()
    start = time.perf_counter()
    codes = codec.tokenize(torch.zeros(2, 10), 24000)
    out["first_song_seconds"] = round(time.perf_counter() - start, 2)
    codec.tokenize(torch.zeros(2, 10), 24000)
    out.update(while_encoding=during, peak=peak(), decoder_loaded=codec._decoder is not None, codes_sha=sha(codes),
               distinct_codes=len(codes.unique()))
    codec.release()
    gc.collect()
    if not CPU:
        torch.cuda.empty_cache()
    out["after_release"] = mem()
    whole = codec.decoder()
    with torch.inference_mode():
        out["codes_equal_to_the_whole_decoder"] = torch.equal(whole.quantizer(features.to(DEV))[1].cpu(), codes)
    return out


# ---------------------------------------------------------------- Stable Audio 3

def sa3_stage(size, adapter):
    import torch

    from rulzmusic.families.stableaudio3 import stage as sa3

    medium = size == "medium"
    if CPU:
        config = sa3.tiny_model_config(medium_like=medium)
    else:
        config = sa3.tiny_model_config(medium_like=medium, latent_dim=256, text_tokens=256)
        dit = config["model"]["diffusion"]["config"]
        dit.update(embed_dim=1536 if medium else 1024, depth=24 if medium else 16, num_heads=24 if medium else 16,
                   num_memory_tokens=64)
    dtype = torch.float32 if CPU else torch.bfloat16
    torch.manual_seed(0)

    def build():
        model = sa3.build_model(config).to(DEV)
        with torch.no_grad():  # the DiT starts with zeroed output layers: the adapter would change nothing
            for i, p in enumerate(model.model.parameters()):
                p.add_(0.01 * torch.randn(p.shape, device=DEV, generator=torch.Generator(DEV).manual_seed(i)))
        return model.to(dtype)

    taken = []
    codec = types.SimpleNamespace(decode=lambda z: (taken.append(z), torch.zeros(1, 2, 44100 * 60))[1])
    stage = sa3.StableAudio3Stage(
        sa3.SA3Settings(variant="medium-base" if medium else "small-music-base", adapter=adapter, rank=16, device=DEV,
                        model_dtype="float32" if CPU else "bfloat16"),
        model_factory=build, model_config=config, codec=codec)
    tokens = 8 if CPU else 256
    hidden = torch.randn(1, tokens, 768, generator=torch.Generator().manual_seed(5))
    stage.render_prompt = lambda caption, device: (hidden.to(device), torch.ones(1, tokens, dtype=torch.bool, device=device))
    model = stage.load_trainable({})["dit"].eval()
    with torch.no_grad():
        for _, layer in stage.lora_layers:
            layer.lora_B.normal_(0, 1e-3, generator=torch.Generator(DEV).manual_seed(2))
    return sa3, stage, model, taken


def check_22(tmp):
    """Per size and adapter, one 30 s render's sampling: `never` merges at every step (what old does), `always` puts the
    whole render in parametrize.cached(), `as_is` is the app with the card free, `tight` the app with the card filled up
    to the merged copy + 1 GB (new must not cache there), `just_open` with 100 MB more
    than the gate asks for (new caches there and must not run out of memory), `gate_closed` the app told that no VRAM is free."""
    out = {}
    for size in ("small", "medium"):
        for adapter in ("lora", "dora-rows"):
            key = f"{size} {adapter}"
            try:
                out[key] = sa3_case(size, adapter)
            except Exception as e:  # noqa: BLE001
                out[key] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
            gc.collect()
            if not CPU:
                import torch

                torch.cuda.empty_cache()
    return out


def sa3_case(size, adapter):
    import torch
    from torch.nn.utils import parametrize

    from rulzmusic.families.stableaudio3.vendor.models.lora import LoRAParametrization

    sa3, stage, model, taken = sa3_stage(size, adapter)
    steps, seconds = (3, 1.0) if CPU else (20, 30.0)
    merged = sum(m.parametrizations.weight.original.numel() * m.parametrizations.weight.original.element_size()
                 for m in model.model.modules() if parametrize.is_parametrized(m))
    calls, forward = [0], LoRAParametrization.forward

    def counted(self, x):
        calls[0] += 1
        return forward(self, x)

    def sample():
        with torch.no_grad():
            stage.adapted_wave(model, "x", seconds, 3, steps, 4.0, torch.device(DEV))

    def run(context, repeats=3):
        times = []
        try:
            for i in range(repeats):
                taken.clear()
                calls[0] = 0
                reset_peak()
                start = time.perf_counter()
                with context():
                    sample()
                sync()
                times.append(round(time.perf_counter() - start, 3))
        except RuntimeError as e:  # (an out of memory is one)
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}, None
        return {"seconds": sorted(times)[len(times) // 2], "merges": calls[0], "peak": peak(), "after": mem()}, taken[0]

    @contextlib.contextmanager
    def leaving(spare):
        """The card filled up to the merged copy plus `spare` bytes."""
        free, _ = torch.cuda.mem_get_info(0)
        filler = torch.empty(max(1, free - merged - spare), dtype=torch.uint8, device=DEV)
        try:
            yield
        finally:
            del filler
            torch.cuda.empty_cache()

    plain = contextlib.nullcontext
    never = lambda: patched(parametrize, "cached", plain)  # noqa: E731
    out = {"layers": len(stage.lora_layers), "steps": steps, "merged_copy_mb": round(merged / MB, 1), "before": mem()}
    with patched(LoRAParametrization, "forward", counted):
        run(never, 1)  # warm up
        modes = {"never": never, "always": parametrize.cached, "as_is": plain}
        if not CPU:
            modes["tight"] = lambda: leaving(1024 ** 3)
            modes["just_open"] = lambda: leaving(2 * 1024 ** 3 + 100 * MB)
            modes["gate_closed"] = lambda: patched(torch.cuda, "mem_get_info", lambda device=None: (0, 0))
        reference = None
        for name, context in modes.items():
            if not CPU:
                torch.cuda.empty_cache()
            out[name], latents = run(context)
            if name == "never":
                reference = latents
            elif latents is not None and reference is not None:
                out[name]["equal_to_never"] = torch.equal(latents, reference)
                out[name]["finite"] = bool(torch.isfinite(latents).all())
    out["has_gate"] = hasattr(sa3, "merged_weights_cache")
    out["cache_left_over"] = len(parametrize._cache)
    return out


# ---------------------------------------------------------------- Whisper

def check_41(tmp):
    """The lyric scorer parked in RAM and back: host MB (old: doubled by float32), seconds, and the same weights."""
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    from rulzmusic.prep.whisper import WhisperTranscriber
    from rulzmusic.scores.lyrics import LyricScorer

    size = dict(d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
                encoder_ffn_dim=64, decoder_ffn_dim=64) if CPU else dict(
        d_model=1280, encoder_layers=32, decoder_layers=32, encoder_attention_heads=20, decoder_attention_heads=20,
        encoder_ffn_dim=5120, decoder_ffn_dim=5120)
    torch.manual_seed(0)
    with torch.device(DEV):
        model = WhisperForConditionalGeneration(WhisperConfig(num_mel_bins=128, vocab_size=51866, **size))
    model = model.to(torch.float16).eval()
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.device, transcriber.dtype, transcriber.model = torch.device(DEV), torch.float16, model
    transcriber.processor = None
    transcriber.transcribe = lambda wave, **k: {"text": "la la"}  # (random weights: only the conversion is checked)
    scorer = LyricScorer.__new__(LyricScorer)
    scorer.device, scorer.transcriber = DEV, transcriber

    def state():
        return {"dtype": str(next(model.parameters()).dtype), "transcriber_dtype": str(transcriber.dtype),
                "weights_mb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / MB, 1), "gpu": mem()}

    def checksum():
        return [float(p.double().sum()) for p in list(model.parameters())[:40]]

    out, sums = {"on_gpu": state(), "trips": []}, checksum()
    for _ in range(2):
        sync()
        start = time.perf_counter()
        scorer.to("cpu")
        sync()
        park = time.perf_counter() - start
        if not CPU:
            torch.cuda.empty_cache()
        parked = state()
        start = time.perf_counter()
        scorer.to(DEV)
        sync()
        out["trips"].append({"park_seconds": round(park, 2), "parked": parked,
                             "back_seconds": round(time.perf_counter() - start, 2), "back": state()})
    out["same_weights"] = all(abs(a - b) <= 1e-6 * max(1.0, abs(a)) for a, b in zip(sums, checksum()))
    scorer.to("cpu")
    import numpy as np

    scorer.score(np.zeros(16000, dtype=np.float32), 16000, "la la")  # the move back failed: scoring on the CPU
    out["scoring_on_the_cpu"] = {"dtype": str(next(model.parameters()).dtype), "transcriber_dtype": str(transcriber.dtype)}
    return out


# ---------------------------------------------------------------- the render helper

def helper_case(tmp, fail_in_load):
    import torch

    from rulzmusic import renderhelper as rh

    size = 1024 if CPU else 3 * 1024 ** 3  # bytes of the stand-in for the model
    alive, released = {}, []

    class Stage:
        def __init__(self):
            self.weights = torch.zeros(size, dtype=torch.uint8, device=DEV)

        def render(self, *args, **kwargs):
            flight = self.weights[: size // 3].clone()  # a tensor in flight, held by the traceback
            raise RuntimeError(f"CUDA out of memory (made up, {flight.numel()} bytes in flight)")

    def make_stage(prepare, device):
        stage = Stage()
        alive["stage"] = weakref.ref(stage)
        return stage, {"dit": torch.nn.Linear(2, 2)}

    def make_scorer(prepare, device):
        if fail_in_load:
            raise RuntimeError("CUDA out of memory (made up)")
        return None

    def release():
        real_release()
        released.append("model still held" if alive.get("stage") and alive["stage"]() is not None else "model gone")

    class Connection:
        def __init__(self):
            self.written = {}

        def get_json(self, path):
            return {"protocol": 1, "run_token": "t", "render_hash": "h", "family": "acestep15"}

        def write_json(self, path, data):
            self.written[path.rsplit("/", 1)[-1]] = data

        def close(self):
            pass

    local = {"family": "acestep15", "model": {}, "n_sample_prompts": 1,
             "samples": {"seconds": 1.0, "steps": 1, "guidance": 1.0, "seed": 1},
             "probes": {"seeds": [1], "scores": [], "neutral": "",
                        "prompts": [{"name": "a", "id": "a", "caption": "x", "lyrics": ""}]}}
    real_release = rh.release_gpu
    connection = Connection()
    replaced = [("remote", lambda: types.SimpleNamespace(PROTOCOL=1, render_hash=lambda family: "h")),
                ("pc_settings", lambda: None), ("localize_prepare", lambda prep, settings: json.loads(json.dumps(local))),
                ("default_stage_factory", make_stage), ("default_scorer_factory", make_scorer), ("release_gpu", release)]
    if CPU:
        replaced.append(("device_info", lambda device: {"gpu": "none", "vram_gb": 0, "uuid": ""}))
    out = {"before": mem(), "tries": []}
    with contextlib.ExitStack() as stack:
        for name, value in replaced:
            stack.enter_context(patched(rh, name, value))
        helper = rh.Helper(rh.Options(instance="1", device=DEV, status_file=tmp / "status.json", work_dir=tmp / "work"),
                           lambda: connection)
        for _ in range(2):
            released.clear()
            helper._prepare({"job": "job", "run": {"run_token": "t"}})
            now = {} if CPU else {"allocated": round(torch.cuda.memory_allocated(0) / MB, 1),
                                  "reserved": round(torch.cuda.memory_reserved(0) / MB, 1)}  # (no gc first: as it is left)
            out["tries"].append({"release_calls": list(released), "left": now, "after_gc": mem(),
                                 "reason": helper.not_ready_reason[:160],
                                 "retry_in": round(helper.next_prepare - time.time()), "prepared": helper.prepared})
    return out


def check_50(tmp):
    """A model load that fails half way: `left` must be near zero (old: 3 GB reserved)."""
    return helper_case(tmp, True)


def check_51(tmp):
    """A self-check render that fails: the model must be gone when the memory is released (old: still held)."""
    return helper_case(tmp, False)


# ---------------------------------------------------------------- running

# ---------------------------------------------------------------- the memory audit of 0.24.10: equal numbers, lower peaks

def fill(model, seed=0):
    """Small random weights drawn where the model is (a default init on the CPU takes minutes at these sizes)."""
    import torch

    g = torch.Generator(next(model.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.02, generator=g) if p.ndim > 1 else p.fill_(1.0)
    return model


def measured(fn):
    """fn(), with the peak MB above what was allocated before it."""
    before = mem()["allocated"]
    reset_peak()
    start = time.perf_counter()
    result = fn()
    sync()
    return result, {"peak": peak(), "peak_over_start": None if CPU else round(peak() - before, 1),
                    "seconds": round(time.perf_counter() - start, 2)}


def check_ar(tmp):
    """YuE2's AR loss, forward and backward, at 60 s and 240 s (old: 0.74 MB per token kept, and an unread KV cache)."""
    import torch

    from rulzmusic.families.yue2 import stage as yue
    from rulzmusic.families.yue2.vendor import model as vendor

    config = vendor.YuE2Config()
    if CPU:
        config.hidden_size, config.intermediate_size, config.num_hidden_layers = 32, 64, 2
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 8
    with torch.device(DEV):
        model = vendor.YuE2Model(config).to(torch.bfloat16)
    fill(model).requires_grad_(False)
    model.enable_gradient_checkpointing()
    stage = yue.YuE2Stage(yue.YuE2Settings(rank=8, device=DEV), model=model)
    nets = stage.load_trainable()
    params = [p for p in nets["yue2"].parameters() if p.requires_grad]
    fill(torch.nn.ParameterList(params), 1)
    out = {}
    for tokens in ((600,) if CPU else (1500, 6000)):
        g = torch.Generator().manual_seed(tokens)
        song, prompt = torch.randint(0, 32768, (tokens,), generator=g), torch.randint(0, 1000, (300,), generator=g)

        def step():
            loss = stage.ar_loss(nets["yue2"], prompt, song)
            loss.backward()
            return loss.item()

        loss, numbers = measured(step)
        out[tokens] = {"loss": repr(loss), "grads": sha(torch.cat([p.grad.flatten() for p in params if p.grad is not None])),
                       **numbers}
        for p in params:
            p.grad = None
    return out


def check_ce(tmp):
    """The token loss on HeartMuLa's logits for 120 s and 300 s (old: float32 copies of all of them)."""
    import torch

    from rulzmusic.core.losses import masked_ce

    out = {}
    for seconds in ((20,) if CPU else (120, 300)):
        rows = int(seconds * 12.5) * 8 + 1
        g = torch.Generator(DEV).manual_seed(0)
        logits = torch.randn(1, rows, 8197, generator=g, device=DEV, dtype=torch.bfloat16).mul_(3).requires_grad_()
        targets = torch.randint(0, 8197, (1, rows), generator=g, device=DEV)
        mask = torch.rand(1, rows, generator=g, device=DEV) > 0.1

        def step():
            loss = masked_ce(logits, targets, mask)
            loss.backward()
            return loss.item()

        loss, numbers = measured(step)
        out[seconds] = {"loss": repr(loss), "grads": sha(logits.grad), **numbers}
        del logits
    return out


def check_kv(tmp):
    """HeartMuLa writing frames with guidance (old: two copies of the KV cache at every step)."""
    import torch

    from rulzmusic.families.heartmula.vendor.model import HeartMuLa, HeartMuLaConfig, LlamaSpec

    small = dict(text_vocab_size=1000, backbone=LlamaSpec(2, 4, 2, 64, 512, 512), decoder=LlamaSpec(2, 4, 2, 64, 96, 16))
    with torch.device(DEV):
        model = HeartMuLa(HeartMuLaConfig(**(small if CPU else {}))).to(torch.bfloat16)
    fill(model).eval()
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 1000, (1, 300, 9), generator=g).to(DEV)
    mask = torch.zeros(1, 300, 9, dtype=torch.bool, device=DEV)
    mask[..., -1] = True
    with torch.no_grad():
        codes, numbers = measured(lambda: model.generate(tokens, mask, 0, 60 if CPU else 750,
                                                         generator=torch.Generator(DEV).manual_seed(1)))
    return {"frames": codes.shape[1], "codes": sha(codes), **numbers}


def check_ace(tmp):
    """An ACE-Step base render of 30 s (old: condition encoder, tokenizer and detokenizer on the GPU throughout)."""
    import torch
    from diffusers import AutoencoderOobleck

    from rulzmusic.families.acestep15 import stage as ace
    from rulzmusic.families.acestep15.family import AceStepCodec

    cls = ace.model_class("base")
    small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=8, num_lyric_encoder_hidden_layers=1, num_timbre_encoder_hidden_layers=1,
                 num_attention_pooler_hidden_layers=1, num_audio_decoder_hidden_layers=1, text_hidden_dim=16, fsq_dim=32,
                 layer_types=["sliding_attention", "full_attention"])
    config = cls.config_class(**(small if CPU else {}))
    config._attn_implementation = "sdpa"
    with ace.unfilled_weights():
        model = cls(config).to(torch.bfloat16)
    fill(model)
    torch.manual_seed(0)
    vae = AutoencoderOobleck(**(dict(encoder_hidden_size=8, decoder_channels=8) if CPU else {}))
    vae.to(torch.bfloat16).save_pretrained(tmp / "vae")
    codec = AceStepCodec(tmp / "vae", "bfloat16", DEV)
    stage = ace.AceStepAcousticStage(ace.AceStepSettings(variant="base", device=DEV, rank=8), codec=codec,
                                     silence_latent=torch.randn(1, 750, 64), model_factory=lambda: model)
    nets = stage.load_trainable(None)
    nets["dit"].eval()
    g = torch.Generator().manual_seed(1)
    text = torch.randn(1, 64, config.text_hidden_dim, generator=g)
    stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
    stage._encode_text = stage._encode_lyrics = lambda *a, **k: (text.to(torch.bfloat16), torch.ones(1, 64))
    prompts = [{"name": "a", "caption": "x"}, {"name": "b", "caption": "y"}]
    songs, numbers = measured(lambda: stage.render_all(nets, prompts, 1.0 if CPU else 30.0, 7, 4, 5.0, tmp / "songs", 0))
    out = {"sha": [file_sha(s["path"]) for s in songs], "encoder_mb_left_on_gpu": tensors_mb(model.encoder, "cuda"),
           **numbers}
    # not in the app: is a decode in overlapping pieces the same audio on this card?
    z = torch.randn(1, 1000 if not CPU else 160, 64, generator=g)
    whole, out["decode_whole"] = measured(lambda: codec.decode(z))

    def tiled():
        parts, hop = [], whole.shape[-1] // z.shape[1]
        for a in range(0, z.shape[1], 75):
            b, first = min(a + 75, z.shape[1]), max(0, a - 25)
            parts.append(codec.decode(z[:, first: b + 25])[..., (a - first) * hop: (b - first) * hop])
        return torch.cat(parts, -1)

    pieces, out["decode_tiled"] = measured(tiled)
    out["tiled_equal"], out["tiled_max_difference"] = torch.equal(whole, pieces), float((whole - pieces).abs().max())
    return out


def check_same(tmp):
    """Stable Audio 3's autoencoder (tiny sizes): the first decode, one after an encode and one after the offload."""
    import torch

    from rulzmusic.families.stableaudio3 import family, stage as sa3
    from rulzmusic.families.stableaudio3.vendor import loading_utils
    from rulzmusic.families.stableaudio3.vendor.factory import create_autoencoder_from_config

    def load(config, ckpt, device="cpu"):
        torch.manual_seed(0)
        return create_autoencoder_from_config(sa3.tiny_model_config(medium_like=True)["model"], sa3.SAMPLE_RATE).to(device)

    out = {}
    with patched(loading_utils, "load_autoencoder", load):
        codec = family.StableAudio3Codec(tmp / "c.json", tmp / "m.safetensors", device=DEV, chunked=True)
        z = torch.randn(1, 200, 16, generator=torch.Generator().manual_seed(1))
        out["first"] = sha(codec.decode(z))
        out["encoder_mb_on_gpu_for_a_decode"] = tensors_mb(codec._autoencoder.encoder, "cuda")
        out["encoded_shape"] = list(codec.encode(torch.randn(2, 200 * sa3.DOWNSAMPLING)).shape)
        out["after_encode"] = sha(codec.decode(z))
        codec.offload()
        out["left_on_gpu_mb"] = tensors_mb(codec._autoencoder, "cuda")
        out["after_offload"] = sha(codec.decode(z))
    return out


def check_scores(tmp):
    """Scoring four renders with the real CLAP, Whisper and Audiobox (downloads about 4.5 GB; old: all on the GPU)."""
    import numpy as np
    import soundfile as sf

    from rulzmusic import probes

    if CPU:
        return "skipped: needs the real models"
    rng, rate = np.random.default_rng(0), 48000
    t = np.arange(rate * 30) / rate
    paths = []
    for i in range(6):
        notes = sum(np.sin(2 * np.pi * f * t) for f in rng.choice([220, 262, 330, 392, 440, 523], 3, replace=False))
        path = tmp / f"s{i}.wav"
        sf.write(str(path), (0.1 * notes * (1 + np.sin(2 * np.pi * (1 + i) * t)) / 2).astype("float32"), rate)
        paths.append(path)
    scorer = probes.Scorer(tmp, probes.ProbeSettings.from_dict({"seeds": [1], "scores": list(probes.SCORES)}),
                           train_rels=["s0.wav", "s1.wav"], held_out=[], device=DEV)
    out = {"sets": []}
    for step in (0, 10):
        renders = [{"probe": f"p{i}", "seed": 1, "path": str(p), "path_out": p.name, "caption": "slow synth chords",
                    "lyrics": "la la la", "own": None} for i, p in enumerate(paths[2:])]
        records, numbers = measured(lambda: scorer.score_set(step, renders))
        out["sets"].append({"records": records, "after": mem(), **numbers})
    return out


CHECKS = {"1": check_1, "4": check_4, "21": check_21, "22": check_22, "41": check_41, "50": check_50, "51": check_51,
          "ar": check_ar, "ce": check_ce, "kv": check_kv, "ace": check_ace, "same": check_same, "scores": check_scores}


def child(name):
    import torch

    start = time.perf_counter()
    result = {"what": CHECKS[name].__doc__}
    try:
        with tempfile.TemporaryDirectory(prefix="gpucheck_", ignore_cleanup_errors=True) as tmp:
            for sub in ("heartmula", "yue2"):
                (Path(tmp) / sub).mkdir()
            result["result"] = CHECKS[name](Path(tmp))
    except BaseException as e:  # noqa: BLE001 - told in the JSON
        result.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    result["seconds"] = round(time.perf_counter() - start, 1)
    result["torch"] = torch.__version__
    return result


def main():
    global CPU, DEV
    parser = argparse.ArgumentParser()
    parser.add_argument("app", help="the rulz-music-trainer folder")
    parser.add_argument("--cpu", action="store_true", help="tiny sizes without CUDA: only proves that the script works")
    parser.add_argument("--only", default=",".join(CHECKS))
    parser.add_argument("--out", default="")
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per check")
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    app = Path(args.app).resolve()
    if not (app / "rulzmusic").is_dir():
        parser.error(f"{app} has no rulzmusic folder")
    if args.cpu:
        CPU, DEV = True, "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.child:
        sys.path.insert(0, str(app))
        sys.dont_write_bytecode = True
        name, target = args.child
        Path(target).write_text(json.dumps(child(name), default=str), encoding="utf-8")
        return 0
    import torch

    if not CPU and not torch.cuda.is_available():
        parser.error("torch sees no CUDA device (use --cpu to try the script)")
    report = {"app": str(app), "mode": "cpu, tiny sizes" if CPU else "cuda, real sizes", "torch": torch.__version__}
    if not CPU:
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": props.name, "vram_gb": round(props.total_memory / 1024 ** 3, 1)}
    report["findings"] = {}
    for name in [n.strip() for n in args.only.split(",") if n.strip()]:
        if name not in CHECKS:
            parser.error(f"no check {name!r}")
        print(f"finding {name} ...", file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            target = Path(tmp) / "result.json"
            command = [sys.executable, str(Path(__file__).resolve()), str(app), "--child", name, str(target)]
            tail = ""
            try:
                done = subprocess.run(command + (["--cpu"] if CPU else []), capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", timeout=args.timeout)
                tail = f"exit code {done.returncode}: {(done.stderr or done.stdout)[-1500:]}"
            except subprocess.TimeoutExpired:
                tail = f"no result after {args.timeout} s"
            report["findings"][name] = (json.loads(target.read_text(encoding="utf-8")) if target.is_file()
                                        else {"error": tail})
        if args.out:  # after each check, so a machine that goes away leaves what was measured
            Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
