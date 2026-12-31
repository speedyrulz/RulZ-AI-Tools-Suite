# From refine/taomate.py of crisalida-studio, MIT License, Copyright (c) 2026 Crisálida Pictures. Changed for RulZ Video Upscaler,
# see SOURCE.md. TaoMate-RefVSR and MiniMax H3 are models with licenses of their own and are not part of this app.
"""TaoMate-RefVSR: a whole shot made bigger, with real detail copied from the person's photos.

WanGP has TaoMate as an "upsampler" (models/minimax_h3/refvsr_bridge.py) and gets a normal postprocessing job. While one of the
app's own runs (`own_job["kind"]` is "taomate"), four of its functions are wrapped, and are WanGP's own at any other time:

- `normalize_config_section`: how many frames are drawn at once. A shot is one piece as long as WanGP takes it.
- `query_chunking`: WanGP also ends a piece when its frames, made bigger, pass 2 GB. A 1080p clip would be cut after 86 frames.
- `load_upsampler`: the first error ends it. WanGP would load everything five times and then say something else.
- `upscale`: a dark clip is brightened first, because TaoMate draws little in the dark, and darkened back after. The light and the
  colours of the original come back, frame by frame. It also gets a mirrored border, cut off again after (see `border`). A piece after the first goes on from the finished frames of the one before.

What `own_job` holds beside "kind": "part" (WanGP's window settings), "inside" and "size" (what the clip is laid at, and the
finished size), "scale", "lift" (how much to brighten), "tiling", "words", "pictures" (files, upright), "repaint",
`tell(phase, done, total, piece)` and `frames(start, count)`: the clip as the app itself reads it, RGB. The wrapper adds "tail", "pieces", "drawn_from" and, when it fails, "problem"."""
import contextlib
import copy
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .ltx_tiled import own_job

METHOD = "taomaterefvsr"
MODEL = "minimax_h3_ref2va_pruned"   # the MiniMax H3 model WanGP itself runs TaoMate on
LORA_KEY = "minimax_h3_refvsr_lora"  # where that model's definition names TaoMate's own add-on
MAX_PHOTOS = 6
LONGEST, MEET = 362, 22  # frames: WanGP takes no more at once, so a longer shot is made in pieces that share this many
STEPS, SEED = 2, 0
RECIPE = 2               # goes up when the same settings would give another picture
REPAINT = (0.2, 0.9)     # how much it draws anew, the lowest and the highest
SIZES = {"fullhd": (1920, 1080), "2k": (2048, 1152)}
SMALL_CARD = 14.5        # GB: a smaller card draws the picture in four overlapping parts (WanGP's 2x2)

DETAIL = ("Crisp, finely detailed photographic footage. Where people are seen: real skin with clearly visible pores, fine lines, small moles and "
          "uneven natural colour, separate hairs, no makeup look, no smoothing, no plastic or waxy skin. Everywhere else: the real grain, weave, "
          "stitching, print and edges of every material. Restore the fine detail of everything the pictures show. "
          "Preserve the subject, motion, framing, lighting, colours and timing of the original video.")
BRIGHT = " The scene is bright and softly lit."


# ---- what is asked for ----

def sizes(width, height, size):
    """TaoMate enlarges 2, 3 or 4 times. The clip is laid at the size that ends exactly on the chosen one, so nothing is enlarged
    a second time. -> (scale, size the clip is laid at, finished size)"""
    long_side, short_side = SIZES[size]
    grow = math.sqrt(long_side * short_side / max(width * height, 1))
    scale = min(4, max(2, math.ceil(grow - 0.15)))
    inside = tuple(max(int(round(side * grow / scale / 2)) * 2, 64) for side in (width, height))
    return scale, inside, (inside[0] * scale, inside[1] * scale)


def part_for(frames):
    """How many frames are drawn at once: the whole shot, so nothing can change in the middle of it. Only a shot that is too long
    gets pieces, as few as possible. TaoMate wants 5 + 17 x n frames."""
    parts = 1
    while True:
        need = max(math.ceil((frames + (parts - 1) * MEET) / parts), MEET)
        size = 5 + 17 * math.ceil((need - 5) / 17)
        if size <= LONGEST:
            return {"window_size": size, "window_overlap": min(MEET, size // 2)}
        parts += 1


def pieces(frames):
    part = part_for(frames)
    size, meet = part["window_size"], part["window_overlap"]
    return 1 if frames <= size else math.ceil((frames - meet) / (size - meet))


def photos_for(photos, start, starts):
    """The photos of the shot that begins at frame `start`. One tied to a shot that is not there any more counts for every shot."""
    return [photo for photo in photos if photo["shot"] is None or photo["shot"] == start or photo["shot"] not in starts]


def words(photos, own=""):
    """What TaoMate is told. photos: the person's words for each, in order. own: about the video itself."""
    def plain(text):
        return " ".join(str(text or "").split()).rstrip(". ")
    shown = "; ".join(f"{plain(text) or 'the subject'}, exactly as in <Picture {number}>" for number, text in enumerate(photos, 1))
    return " ".join([*([f"The video shows {shown}."] if shown else []), *([f"{plain(own)}."] if plain(own) else []), DETAIL])


def settings(clip, scale, text, repaint, pictures, tiling):
    """The job for WanGP: what `build_media_postprocessing_settings` of its shared/api.py makes."""
    return {
        "mode": "edit_postprocessing", "prompt": "Media postprocessing", "image_mode": 0, "video_source": str(clip), "temporal_upsampling": "",
        "spatial_upsampling": f"{METHOD}*{scale}", "temporal_postprocessing_parameters": {},
        "spatial_postprocessing_parameters": {"prompt": text, "refvsr_strength": repaint, "refvsr_steps": STEPS, "refvsr_tiling": tiling},
        "postprocessing_reference_images": [str(picture) for picture in pictures], "film_grain_intensity": 0, "film_grain_saturation": 0.5,
        "postprocess_audio": "", "repeat_generation": 1, "batch_size": 1, "seed": SEED,
    }


# ---- light and colour ----

def _light(shares):
    return np.where(shares <= 0.04045, shares / 12.92, ((shares + 0.055) / 1.055) ** 2.4)


def curves(lift):
    """Two tables for the 256 levels: brighter by `lift` (1 leaves everything as it is), and the way back."""
    light = _light(np.arange(256) / 255.0)

    def table(light):
        shares = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 0) ** (1 / 2.4) - 0.055)
        return np.clip(np.rint(shares * 255), 0, 255).astype(np.uint8)
    return table(lift * light / (1 + (lift - 1) * light)), table(light / (lift - (lift - 1) * light))


def lift_for(pixels):
    """How much to brighten: 1 for a normally lit clip, up to 3 for a dark one (the middle of its light goes to a fifth of white)."""
    light = _light(np.asarray(pixels, np.float32) / 255.0)
    middle = float(np.clip(np.median(light.reshape(-1, 3).mean(axis=1)), 1e-4, 0.999))
    return float(np.clip(0.2 * (1 - middle) / (middle * 0.8), 1.0, 3.0))


def original_colours(made, original):
    """The made picture with the light and the colours of the original: only what is finer than the blur is new. uint8, one size."""
    height, width = made.shape[:2]
    made, original = made.astype(np.float32), original.astype(np.float32)
    out = made + cv2.GaussianBlur(original - made, (0, 0), 30 * math.sqrt(width * height / (1088 * 1920)))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def border(width, height):
    """TaoMate works on multiples of 128. WanGP fills a clip up to that by repeating its outermost pixels, and TaoMate draws those
    streaks on into the picture, about 7 pixels deep on every side. The app fills it up itself, with the picture mirrored.
    -> (left, top, right, bottom), what to add on each side"""
    across, down = -width % 128, -height % 128
    return across // 2, down // 2, across - across // 2, down - down // 2


def _fit(frame, size):
    if (frame.shape[1], frame.shape[0]) == tuple(size):
        return frame
    return cv2.resize(frame, tuple(size), interpolation=cv2.INTER_AREA if frame.shape[1] > size[0] else cv2.INTER_CUBIC)


# ---- inside WanGP ----

def _bytes(tensor):
    """WanGP's (channels, frames, height, width), as bytes or from -1 to 1 -> bytes in the PC's memory. Frame by frame: a long shot
    takes gigabytes."""
    import torch
    if tensor.dtype == torch.uint8:
        return tensor.cpu()
    out = torch.empty(tensor.shape, dtype=torch.uint8)
    for index in range(tensor.shape[1]):
        out[:, index] = tensor[:, index].float().add(1).mul(127.5).round().clamp(0, 255).byte().cpu()
    return out


@contextlib.contextmanager
def _going_on_from(before):
    """Drawn on its own, each piece of a long shot gives an eye or a hand another look, and that shows where two pieces meet. So the
    shared frames of the next piece do not start from the small video but from the finished frames of the piece before, and the
    rest follows them. before: uint8 (5 or 22 frames, h, w, 3), or None for a first piece."""
    if before is None:
        yield
        return
    import models.minimax_h3.refvsr as refvsr
    import torch
    restore, resize = refvsr.restore, refvsr._resize
    seen = {}

    def with_size(*args, **options):
        seen.update(visible=options["visible"], seed=options["seed"])
        return restore(*args, **options)

    def from_finished(pipe, model, latent, target):
        video = resize(pipe, model, latent, target)
        (height, width), (shown_h, shown_w) = target, seen["visible"]
        frames = torch.from_numpy(before).permute(3, 0, 1, 2).float().div(127.5).sub(1)
        top, left = (height - shown_h) // 2, (width - shown_w) // 2
        frames = torch.nn.functional.pad(frames, (left, width - left - shown_w, top, height - top - shown_h), mode="replicate")
        done = pipe.vae.encode_condition(frames.unsqueeze(0), pipe.device, seed=seen["seed"]).to(video)
        video[:, :, :done.shape[2]] = done
        return video
    refvsr.restore, refvsr._resize = with_size, from_finished
    try:
        yield
    finally:
        refvsr.restore, refvsr._resize = restore, resize


def _draw(upscale, handler, sample, job, asked):
    """One piece of the clip -> the finished frames, or None when it was stopped."""
    import torch
    asked.pop("progress_callback", None)
    start = int(asked.get("frame_offset") or 0)
    clip = _bytes(sample).permute(1, 2, 3, 0).contiguous().numpy()
    exact = job["frames"](start, len(clip)) if job.get("frames") else []
    if len(exact) == len(clip):  # WanGP reads a video about one level too dark
        clip = exact
    job["pieces"] = piece = job.get("pieces", 0) + 1
    brighter, back = curves(job["lift"])
    tail = job.get("tail") or {}
    shared = next((count for count in (22, 5) if count <= len(clip) and all(start + index in tail for index in range(count))), 0)
    before = np.stack([tail[start + index] for index in range(shared)]) if shared else None

    def each(function):
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            return list(pool.map(function, range(len(clip))))
    left, top, right, bottom = border(*job["inside"])
    small = np.stack(each(lambda index: cv2.copyMakeBorder(brighter[_fit(clip[index], job["inside"])], top, bottom, left, right, cv2.BORDER_REFLECT_101)))
    with _going_on_from(before):
        made, _ = upscale(handler, torch.from_numpy(small).permute(3, 0, 1, 2).contiguous(), f"{METHOD}*{job['scale']}", **{
            **asked, "prompt": job["words"] + (BRIGHT if job["lift"] > 1.4 else ""), "strength": job["repaint"], "steps": STEPS, "opening": "Off",
            "tiling": job["tiling"], "progress_callback": lambda phase, done=None, total=None, *rest, **more: job["tell"](phase, done, total, piece)})
    if made is None:
        return None
    made = _bytes(made)
    seen = made.permute(1, 2, 3, 0).numpy()  # the same memory, the channels last
    # The frames the next piece shares, as they were drawn and with their border: it goes on from them before they are darkened back.
    job["tail"] = {start + index: np.ascontiguousarray(seen[index]).copy() for index in range(max(len(seen) - MEET, 0), len(seen))}
    (width, height), left, top = job["size"], left * job["scale"], top * job["scale"]
    made = made[:, :, top:top + height, left:left + width]
    seen = made.permute(1, 2, 3, 0).numpy()

    def coloured(index):  # written where it was: a second copy of a long shot would not fit in every PC
        seen[index] = original_colours(back[np.ascontiguousarray(seen[index])], _fit(clip[index], job["size"]))
    each(coloured)
    return made


def apply_patches():
    """Wrap TaoMate, once. Everything falls through to WanGP's own code when the job is not the app's."""
    from models.minimax_h3.refvsr_bridge import TaoMateRefVSR as Handler
    if getattr(Handler, "_rulz", False):
        return
    normalize, query, upscale = Handler.__dict__["normalize_config_section"].__func__, Handler.query_chunking, Handler.upscale
    load = Handler.load_upsampler

    def config(cls, given):
        return dict(own_job["part"]) if own_job.get("kind") == "taomate" else normalize(cls, given)

    def rules(value):
        own = query(value)
        if own_job.get("kind") == "taomate":
            own = copy.copy(own)
            object.__setattr__(own, "get_chunk_frames", lambda frames: own_job["part"]["window_size"])  # it is a frozen dataclass
        return own

    @contextlib.contextmanager
    def once():
        """WanGP loads and draws while it saves the video, and tries that five times. The first error is kept and ends the rest at
        once, because WanGP goes on without a video and then says something else."""
        if "problem" in own_job:
            raise RuntimeError(own_job["problem"])
        try:
            yield
        except Exception as error:
            own_job["problem"] = "out of memory" if type(error).__name__ == "OutOfMemoryError" else str(error) or type(error).__name__
            raise

    def loaded(self, *given, **asked):
        if own_job.get("kind") != "taomate":
            return load(self, *given, **asked)
        with once():
            return load(self, *given, **asked)

    def drawn(self, sample, spatial_upsampling, **asked):
        if own_job.get("kind") != "taomate":
            return upscale(self, sample, spatial_upsampling, **asked)
        with once():
            start = int(asked.get("frame_offset") or 0)
            if start <= own_job.get("drawn_from", -1):  # this piece again: what was drawn could not be written
                raise RuntimeError("the finished pictures could not be saved, perhaps because the disk is full")
            made = _draw(upscale, self, sample, own_job, asked)
            own_job["drawn_from"] = start
            return made, None
    Handler.normalize_config_section, Handler.query_chunking = classmethod(config), staticmethod(rules)
    Handler.load_upsampler, Handler.upscale = loaded, drawn
    Handler._rulz = True
