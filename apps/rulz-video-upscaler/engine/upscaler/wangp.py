"""The link to WanGP: start it without its web page, give it jobs, and put back what it holds.

One process holds one WanGP. It is loaded at the first render, on the main thread, and stays until the process ends."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import media
from .errors import CardFull, Stopped, UserError
from .refine import ltx_tiled, recipes, taomate

TESTED = "24.11"
VIDEOS = (".mp4", ".mkv", ".mov", ".webm")
OUT_OF_MEMORY = ("The graphics card ran out of memory. Pick Full HD instead of 2K, use a shorter shot (cut it in two), or close other programs "
                 "that use the card, then start again. Finished parts are kept.")
OUT_OF_MEMORY_HDR = ("The graphics card ran out of memory. HDR takes the whole video at once: pick Full HD instead of 2K, close other programs that "
                     "use the card, or shorten the video in another program, then start again.")
# What the engine replaces or calls inside WanGP. All of it has to be there before anything is replaced.
NEEDED = {
    "shared.api": ("WanGPSession", "_GENERATION_LOCK"),
    "shared.resolutions": ("validate_agent_resolution", "validate_resolution"),
    "shared.utils.utils": ("prepare_video_guide_and_mask",),
    "shared.utils.hdr": ("VIDEO_PROMPT_HDR_OUTPUT_FLAG",),
    "models.ltx2.ltx2": ("LTX2.generate", "convert_sdr_to_hdr"),
    "models.ltx2.ltx_core.types": ("LatentStateRuntimeCache",),
    "models.ltx2.ltx_pipelines.distilled": ("DistilledPipeline.__call__", "denoise_audio_video", "simple_denoising_func", "upsample_video",
                                            "vae_decode_video_to_tensor", "vae_decode_audio", "video_conditionings_by_control_video"),
    "models.ltx2.ltx_pipelines.ti2vid_two_stages": ("video_conditionings_by_control_video",),
    "models.ltx2.ltx_pipelines.utils.helpers": ("video_conditionings_by_control_video", "image_conditionings_by_adding_guiding_latent"),
    "models.ltx2.ltx_pipelines.hdr_ic_lora": (
        "DISTILLED_SIGMA_VALUES", "DecodeKeyframes", "EulerDiffusionStep", "GaussianNoiser", "HDR_TRANSFORM", "KEYFRAME_STRENGTH",
        "MAX_CONDITIONING_FPS", "VideoConditionByKeyframeIndex", "VideoConditionByReferenceLatent", "VideoGeneratedKeyframeSlots",
        "VideoPixelShape", "_CONVERSION_CHUNK_FRAMES", "bind_interrupt_check", "cleanup_memory", "control_video_encoding", "denoise_audio_video",
        "euler_denoising_loop", "guide_to_float", "image_conditionings_by_replacing_latent", "sdr_to_vae_range", "seam_pixel_frames",
        "simple_denoising_func", "update_loras_slists", "vae_decode_video_to_tensor", "vae_encode_video"),
    "wgp": ("server_config", "release_model", "offload_registry", "get_lora_dir", "get_lora_local_path", "validate_task", "generate_media"),
}
# The same for TaoMate. Looked at when a TaoMate render starts: a WanGP without it still does everything else.
NEEDED_TAOMATE = {
    "models.minimax_h3.refvsr": ("restore", "_resize"),
    "models.minimax_h3.refvsr_bridge": tuple(f"TaoMateRefVSR.{name}" for name in ("normalize_config_section", "query_chunking", "load_upsampler", "upscale", "download")),
    "postprocessing.spatial_upsamplers": ("require_upsampler_by_method",),
    "wgp": ("get_model_def", "process_files_def"),
}
# generate_media's own variables that ltx_tiled reads to keep the last frames of a clip.
NEEDED_LOCALS = ("base_model_type", "control_video_trim", "sliding_window", "dont_cat_preguide", "keep_frames_parsed", "current_video_length",
                 "latent_size", "frames_offset", "fps")


def version_of(folder):
    try:
        with open(Path(folder) / "wgp.py", encoding="utf-8", errors="replace") as handle:
            head = handle.read(8000)
    except OSError:
        return None
    found = re.search(r"^WanGP_version\s*=\s*[\"']([^\"']+)", head, re.MULTILINE)
    return found.group(1) if found else None


def card_memory():
    """GB of the card this process uses, asked from nvidia-smi: asking torch would start CUDA before WanGP sets up its memory."""
    try:
        args = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
        card = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if card:
            args += ["-i", card]
        said = subprocess.run(args, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, **media._HIDE)
        return int(said.stdout.split()[0]) / 1024
    except Exception:
        return None


def computer_memory():
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        return None


def memory_profile(ram, vram):
    """WanGP's own choice for this PC (installation/recommendations.py), 4 when the sizes are not known."""
    if not ram or not vram:
        return 4
    if ram > 60:
        return 1 if vram > 22 else 2
    if ram > 30 and vram > 11:
        return 3 if vram > 22 else 4
    return 5


def protect(folders, own=()):
    """WanGP deletes models it calls old and moves LoRAs to their folder, in every models folder it is given. Folders that are
    not the app's own are only read: such a call does nothing there. Stays on, because the LoRAs are moved during a render.
    The app's own folders may lie inside such a folder, or the other way round: the innermost one counts."""
    def real(path):
        return os.path.normcase(os.path.realpath(os.fspath(path))).rstrip(os.sep) + os.sep
    foreign = {**{real(folder): True for folder in folders}, **{real(folder): False for folder in own}}
    if not any(foreign.values()):
        return

    def inside(path):
        try:
            path = real(path)
        except (TypeError, ValueError, OSError):
            return False
        around = [root for root in foreign if path.startswith(root)]
        return bool(around) and foreign[max(around, key=len)]

    def guard(owner, name, paths):
        original = getattr(owner, name)

        def guarded(*args, **kwargs):
            touched = list(args[:paths]) + [kwargs[key] for key in ("path", "src", "dst") if key in kwargs]
            if any(inside(path) for path in touched if isinstance(path, (str, bytes, os.PathLike))):
                print(f"[engine] left alone in a folder that is not the app's: {name} {touched[0]}")
                return touched[0] if name == "move" else None
            return original(*args, **kwargs)
        setattr(owner, name, guarded)
    for owner, name, paths in ((os, "remove", 1), (os, "unlink", 1), (os, "rmdir", 1), (os, "replace", 2), (os, "rename", 2), (shutil, "move", 2),
                               (shutil, "rmtree", 1)):
        guard(owner, name, paths)


def not_there(modules, needed):
    missing = []
    for module_name, names in needed.items():
        for name in names:
            thing = modules.get(module_name)
            for step in name.split("."):
                thing = getattr(thing, step, None)
            if thing is None:
                missing.append(f"{module_name}.{name}")
    return missing


def problems(modules):
    """Names of WanGP that the engine needs and does not find."""
    missing = not_there(modules, NEEDED)
    make = getattr(modules.get("wgp"), "generate_media", None)
    while hasattr(make, "__wrapped__"):
        make = make.__wrapped__
    known = set(getattr(getattr(make, "__code__", None), "co_varnames", ())) | set(getattr(getattr(make, "__code__", None), "co_cellvars", ()))
    if known:
        missing += [f"generate_media: {name}" for name in NEEDED_LOCALS if name not in known]
    return missing


class Wangp:
    def __init__(self, folder=None, config=None, models=None, loras=None, shared=(), output=None, on_change=lambda: None, shared_loras=None, work=None):
        self.folder = Path(folder).resolve() if folder else None
        self.config = Path(config).resolve() if config else None
        self.models, self.loras = models and Path(models).resolve(), loras and Path(loras).resolve()
        self.shared = [Path(item).resolve() for item in shared]
        self.shared_loras = Path(shared_loras).resolve() if shared_loras else None
        self.output = Path(output).resolve() if output else None
        self.work = Path(work).resolve() if work else self.output  # the folder of the kept parts, with the output inside
        self.on_change = on_change
        self.session = self.wgp = self.version = None
        self._broken = None

    # ---- starting it ----

    @property
    def loaded(self):
        return self.session is not None

    @property
    def held(self):
        return self._ltx_held or self._taomate_held

    @property
    def _ltx_held(self):
        return bool(self.wgp is not None and getattr(self.wgp, "wan_model", None) is not None)

    @property
    def _taomate_held(self):
        """WanGP keeps TaoMate's model apart from its main one, in a list of its extensions."""
        return bool(self.wgp is not None and self.wgp.offload_registry.registered_names())

    def _write_config(self):
        file = self.config / "wgp_config.json"
        try:
            kept = json.loads(file.read_text(encoding="utf-8"))
            kept = kept if isinstance(kept, dict) else {}
        except (OSError, ValueError):
            kept = {}
        profile = memory_profile(computer_memory(), card_memory())
        kept.update({
            "checkpoints_paths": list(dict.fromkeys(map(str, [self.models, *self.shared]))), "loras_root": str(self.loras),
            "save_path": str(self.output), "image_save_path": str(self.output), "audio_save_path": str(self.output), "mesh_save_path": str(self.output),
            "video_profile": profile, "image_profile": profile, "audio_profile": 3, "attention_mode": "auto", "compile": "disabled",
            "transformer_quantization": "int8", "text_encoder_quantization": "int8", "vae_config": 0, "fit_canvas": 0,
            "keep_intermediate_sliding_windows": 0,  # with 1 the first file of a long clip holds only its first 481 frames
            "video_output_codec": "libx264_8", "video_container": "mp4", "hdr_video_crf": 8, "deepy_enabled": 0, "enabled_plugins": [],
            "notification_sound_enabled": 0, "keep_models_loaded": False,
        })
        for folder in (self.config, self.models, self.loras, self.output):
            folder.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        part.write_text(json.dumps(kept, indent=2), encoding="utf-8")
        os.replace(part, file)
        return file, profile

    def load(self):
        """-> version. Slow the first time."""
        if self.loaded:
            return self.version
        if self._broken:  # its modules are half loaded: only a new process can try again
            raise UserError(self._broken)
        if not (self.folder and self.config and self.models and self.loras):
            raise UserError("The engine is not set up yet. Set it up on the Engine page.")
        self.version = version_of(self.folder)
        if self.version is None:
            raise UserError(f"There is no WanGP in {self.folder}. Set the engine up again on the Engine page.")
        started = time.monotonic()
        try:
            self._load()
        except UserError as error:
            self._broken = str(error)
            raise
        except BaseException as error:
            traceback.print_exc()
            self._broken = self._why_not_loaded(error)
            raise UserError(self._broken) from None
        print(f"[engine] WanGP {self.version} loaded in {time.monotonic() - started:.0f} s")
        self.on_change()
        return self.version

    def _why_not_loaded(self, error):
        text = str(error)
        if "CUDA" in text or "NVIDIA" in text.upper():
            return "No NVIDIA card that WanGP can use was found. Update the NVIDIA driver, restart the PC and try again."
        if isinstance(error, ImportError):
            return f"A part of WanGP is missing or does not start ({text.splitlines()[0][:160] if text else 'unknown'}). Set the engine up again on the Engine page."
        return f"WanGP did not start: {(text.splitlines() or [type(error).__name__])[0][:200]}. The log has the details."

    def _load(self):
        file, profile = self._write_config()
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
        os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        protect(self.shared + [folder for folder in (self.shared_loras,) if folder], own=(self.config, self.models, self.loras, self.work))
        os.chdir(self.folder)
        sys.path.insert(0, str(self.folder))
        print(f"[engine] loading WanGP {self.version} from {self.folder}, memory profile {profile}")
        from shared.api import WanGPSession
        session = WanGPSession(root=self.folder, config_path=file, output_dir=self.output, console_output=False, console_isatty=False)
        session.ensure_ready()
        import wgp
        wgp.loras_cache_file = str(self.config / "loras_url_cache_v2.json")  # it writes that file, and the folder may be the person's own WanGP
        missing = problems(self._modules(NEEDED))
        if missing:
            print(f"[engine] not found in this WanGP: {', '.join(missing)}")
            raise UserError(f"This WanGP ({self.version}) does not fit RulZ Video Upscaler, which was made for {TESTED}. "
                            "Let the app install its own on the Engine page.")
        ltx_tiled.apply_patches()
        self.session, self.wgp = session, wgp

    @staticmethod
    def _modules(names):
        import importlib
        modules = {}
        for name in names:
            try:
                modules[name] = importlib.import_module(name)
            except ImportError as error:
                print(f"[engine] {name}: {error}")
        return modules

    def _taomate(self):
        """WanGP's TaoMate, ready for the app's jobs. Throws a sentence when this WanGP has none that fits."""
        missing = not_there(self._modules(NEEDED_TAOMATE), NEEDED_TAOMATE)
        if not missing and not (self.wgp.get_model_def(taomate.MODEL) or {}).get(taomate.LORA_KEY):
            missing = [f"{taomate.MODEL}: {taomate.LORA_KEY}"]
        if missing:
            print(f"[engine] not found in this WanGP: {', '.join(missing)}")
            raise UserError(f"This WanGP ({self.version}) has no TaoMate that fits RulZ Video Upscaler, which was made for {TESTED}. "
                            "Let the app install its own on the Engine page, or choose Upscale.")
        taomate.apply_patches()
        from postprocessing.spatial_upsamplers import require_upsampler_by_method
        return require_upsampler_by_method(taomate.METHOD)

    # ---- models ----

    def _lora_file(self, url, model=recipes.MODEL):
        """Where a LoRA belongs in the app's own folder. One that the person has already is lent to it from there: WanGP writes
        next to the LoRAs it uses, so it is never given a folder that is not the app's."""
        own = Path(self.wgp.get_lora_local_path(self.wgp.get_lora_dir(model), url)).resolve()
        if own.is_file() or not self.shared_loras or not own.is_relative_to(self.loras):
            return own
        theirs = self.shared_loras / own.relative_to(self.loras)
        try:
            if theirs.is_file():
                own.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(theirs, own)
                except OSError:  # another drive
                    part = own.with_name(own.name + ".part")
                    shutil.copyfile(theirs, part)
                    os.replace(part, own)
        except OSError as error:  # then it is downloaded
            print(f"[engine] could not use {theirs}: {error}")
        return own

    def missing_models(self):
        """-> three lists of (name, bytes or None): what every render with LTX would download, what only HDR needs, and what TaoMate
        needs, which is None when this WanGP has no TaoMate that fits."""
        self.load()
        from shared.utils import download_space
        wanted = {"model_type": recipes.MODEL, "config": recipes.DECODER, "overrides": ""}
        with download_space.scope() as plan:
            plan.collecting = []
            download_space.plan_model(self.wgp, wanted, {})
            files = {os.path.normcase(os.path.abspath(file.path)): file for file in plan.collecting}
        only_hdr = {}
        for url, where in ((recipes.REFINE_LORA, files), (recipes.HDR_LORA, only_hdr)):
            lora = str(self._lora_file(url))
            where[os.path.normcase(lora)] = download_space.File.source(url, lora)
        for_taomate = self._taomate_files(download_space)
        files, only_hdr, for_taomate = ([file for file in some.values() if not os.path.isfile(file.path)] if some is not None else None
                                        for some in (files, only_hdr, for_taomate))
        try:
            wanted = files + only_hdr + (for_taomate or [])
            sizes = download_space._metadata(wanted, None) if wanted else {}
        except Exception as error:  # no internet: the names are enough
            print(f"[engine] sizes of the model files: {error}")
            sizes = {}

        def said(file):
            size = sizes.get((file.repo, file.remote) if file.repo else file.url)
            return os.path.basename(file.path), size[0] if size else None
        return [said(file) for file in files], [said(file) for file in only_hdr], None if for_taomate is None else [said(file) for file in for_taomate]

    def _taomate_files(self, download_space):
        """What WanGP would fetch for TaoMate, by its own way of fetching it: while a plan is collecting, nothing is downloaded."""
        try:
            handler = self._taomate()
        except UserError:
            return None
        self._lora_file(self.wgp.get_model_def(taomate.MODEL)[taomate.LORA_KEY], taomate.MODEL)
        with download_space.scope() as plan:
            plan.collecting = []
            handler.download(self.wgp.process_files_def, spatial_upsampling=f"{taomate.METHOD}*2")
            return {os.path.normcase(os.path.abspath(file.path)): file for file in plan.collecting}

    def _room_for_taomate(self):
        """WanGP looks at the space for these files one by one, so the disk could be full after most of them were downloaded."""
        from shared.utils import download_space
        from shared.utils.download import DownloadError
        try:
            download_space.check((self._taomate_files(download_space) or {}).values())
        except DownloadError as error:
            raise UserError(plain_error(str(error))) from None

    def _make_way(self, for_taomate):
        """Both models at once are too much for most PCs, so the one that is not needed goes first."""
        if self._ltx_held if for_taomate else self._taomate_held:
            self.release()

    def release(self):
        """Give the graphics memory back."""
        if self.loaded:
            from shared.api import _GENERATION_LOCK
            with _GENERATION_LOCK:
                self.wgp.release_model()
                self.wgp.offload_registry.release_all()
            self.on_change()
        return self.held

    # ---- one render ----

    def render(self, settings, how, on_status, on_download, stopping):
        """Run one recipe -> the finished video file. how: what ltx_tiled has to know (`own_job`). stopping() -> True ends it."""
        self.load()
        with_taomate, hdr = how["kind"] == "taomate", "&" in settings.get("video_prompt_type", "")
        if with_taomate:
            self._taomate()
            self._lora_file(self.wgp.get_model_def(taomate.MODEL)[taomate.LORA_KEY], taomate.MODEL)
            self._room_for_taomate()
        for lora in (*settings.get("activated_loras", ()), *((recipes.HDR_LORA,) if hdr else ())):
            self._lora_file(lora)
        self._make_way(with_taomate)

        def careful(function):
            def call(*args):
                try:
                    function(*args)
                except Exception:  # an error in here would end the render
                    traceback.print_exc()
            return call

        class Callbacks:
            on_progress = staticmethod(careful(lambda update: on_status(str(getattr(update, "status", "") or ""), update)))
            on_status = staticmethod(careful(lambda text: on_status(str(text or ""), None)))
            on_stream = staticmethod(careful(lambda message: print((getattr(message, "text", "") or "").rstrip(), file=sys.__stderr__)))

        gen = self.session._state["gen"]
        gen["download_progress_callback"] = careful(on_download)
        ltx_tiled.own_job.clear()
        ltx_tiled.own_job.update(how)
        ltx_tiled.own_renders["count"] += 1
        self.on_change()
        try:
            job = self.session.submit_task(settings, callbacks=Callbacks())
            while True:
                try:
                    result = job.result(timeout=0.25)
                    break
                except TimeoutError:
                    if stopping():
                        job.cancel()
        finally:
            problem = ltx_tiled.own_job.get("problem")
            ltx_tiled.own_renders["count"] -= 1
            ltx_tiled.own_job.clear()
            gen.pop("download_progress_callback", None)
            self.on_change()
        if stopping() or result.cancelled:
            raise Stopped()
        files = [str(file) for file in result.generated_files or [] if str(file).lower().endswith(VIDEOS)]
        if result.success and files and os.path.isfile(files[-1]):
            return files[-1]
        errors = list(result.errors or [])
        said = plain_error(problem or (str(getattr(errors[0], "message", errors[0])) if errors else "WanGP returned no video."), hdr)
        raise CardFull(said) if said in (OUT_OF_MEMORY, OUT_OF_MEMORY_HDR) else UserError(said)


def plain_error(text, hdr=False):
    """WanGP's message as a sentence that says what to do."""
    print(f"[engine] WanGP: {text}")
    low = text.lower()
    if "vram" in low or "out of memory" in low or "outofmemory" in low:
        return OUT_OF_MEMORY_HDR if hdr else OUT_OF_MEMORY
    if "perc_reserved_mem_max" in low or "ram" in low.split() or any(words in low for words in ("not enough memory", "unable to allocate", "memoryerror", "winerror 1455", "os error 1455")):
        return f"The PC ran out of memory (RAM). Close other programs or use a shorter {'video' if hdr else 'shot'}, then start again. Finished parts are kept."
    if "insufficient space" in low:
        return f"There is not enough space for the models. {text.split('. ', 1)[-1]}"
    if "unable to download" in low and "is full (" in low:
        return "The disk for the models is full. Free some space on it, then start again: finished files are not downloaded twice."
    if any(words in low for words in ("too many requests", "rate limit")):
        return "Hugging Face, where the models come from, is limiting downloads right now. Wait a few minutes, then start again: finished files are not downloaded twice."
    if "unable to download" in low or "could not be downloaded" in low or "connection" in low:
        return "A model file could not be downloaded. Check the internet connection, then start again: finished files are not downloaded twice."
    inside = re.search(r"encountered an error \(.*?\): '(.*)'\. The full traceback", text, re.DOTALL)
    reason = (inside.group(1) if inside else text).strip().strip('"')
    return f"WanGP stopped with an error: {reason.splitlines()[0][:300] if reason else 'no reason given'}. The log on the Engine page has the details."
