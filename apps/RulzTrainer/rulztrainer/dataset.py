"""Image/caption dataset with aspect-ratio buckets and on-disk latent + text-embedding cache."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import random
import re
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from string import Formatter

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors import SafetensorError
from safetensors.torch import load_file

from . import ignoremask
from .archs import get_arch
from .atomic import save_safetensors, writing
from .config import AUDIO_EXTS, COMFY_TEXT_ENCODER_FILES, COMFY_TEXT_ENCODER_QUANTS, VIDEO_EXTS, TrainConfig
from .caption_text import read_caption_text
from .pictures import (IMAGE_EXTS, ORIGINAL_EXTS, SKIP_DIRS, UNREAD_EXTS, colour_tag, file_colour_tag,  # noqa: F401
                       file_has_alpha, has_alpha, left_out_note, originals, originals_note, shared_caption_note,
                       skipped, to_rgb)
from .triggers import picture_trigger

log = logging.getLogger("rulztrainer")


@dataclass
class Item:
    image: Path
    caption: str
    width: int  # bucket size (pixels)
    height: int
    latent_path: Path
    latent_flip_path: Path | None
    text_path: Path
    src_box: tuple | None = None  # crop of the source image (x0, y0, x1, y1) for augmentation items
    category: str = "image"  # image | face_crop | bust_crop
    region_path: Path | None = None  # latent-cell loss weight map (region-weighted loss)
    side: int = 0  # training resolution this item was bucketed for (square-equivalent side, area = side^2)
    repeats: int = 1  # times the item comes up per epoch (its dataset's repeats)
    dataset: str = ""  # the dataset folder it came from
    loss_scale: float = 1.0  # its loss weight (its dataset's weight; LoRA Isolation's side-by-side pairs train at
    #                          isolation_pair_weight)
    dop_caption: str | None = None  # LoRA Isolation: the trigger-free caption of its DOP pass (None: no DOP)
    dop_text_path: Path | None = None  # its cached text features
    pair_side: str = ""  # LoRA Isolation's side-by-side pairs: the subject's panel ("left" / "right"; never mirrored)
    loss_mask: Path | None = None  # a pair's loss mask picture (white: trains; the stranger's background is black)
    frames: int = 1  # above 1: a video clip of that many frames (category "clip", `image` is the video file)
    latent_frames: int = 1  # its latent frames (the VAE packs several frames into one)
    reg: bool = False  # a picture of the regularisation dataset (scan_reg): trains whole and plain at reg_weight
    repeat_mult: int = 1  # the part of `repeats` that comes from its "<N>_<name>" folder (folder_repeats)
    # caption_lines: the picture's other caption lines (`caption` / `text_path` are the first); each time it trains one
    # of all of them is picked at random
    alt_captions: list = field(default_factory=list)
    alt_text_paths: list = field(default_factory=list)
    ref: Path | None = None
    ref_latent_path: Path | None = None
    # a family that trains sound (LTX-2.3: Arch.trains_audio): the clip has a sound stream and is read in real time
    # (train_video_mode fps), so its latent file also holds its audio latents ("audio" [t, 128]) for the time window
    # audio_window = (start s, duration s). Stills, silent clips and clips spread over the whole video have none
    has_audio: bool = False
    audio_window: tuple | None = None
    # where the sound's latents are when not in latent_path (MiniMax H3 keeps its clips' video latent files as they were
    # and writes the sound beside them, its name holding the window); None: in latent_path (LTX), or no sound
    audio_path: Path | None = None
    # a sound recording (a family with Arch.trains_recordings: MiniMax H3), category "audio": `image` is the sound file,
    # latent_path holds its audio latents alone ("audio" [2 * A, 32]), its video side is zeros (load_batch) and only
    # the sound's loss trains. frames / latent_frames are the clip length it was fitted to (h3/audio.recording_frames)
    audio_only: bool = False
    audio_seconds: float = 0.0  # a recording: the seconds of the file that train
    # smaller latents on high-noise steps (high_noise.attach, only with high_noise_downscale): the same picture scaled
    # down to small_width x small_height and cached beside its latent (and its flipped one); None: the item has none
    small_latent_path: Path | None = None
    small_latent_flip_path: Path | None = None
    small_width: int = 0
    small_height: int = 0
    # the areas of this photo the user painted out (ignoremask.py): they add nothing to the loss, and follow the photo's
    # crop, bucket and mirroring. Not loss_mask, which is a pair's: high_noise and the pair rules tell the two apart
    ignore_mask: ignoremask.Mask | None = None
    # its trigger word when that is not its dataset's nor the run's (triggers.picture_trigger): LoRA Isolation's
    # joined word, a self-training picture's; None: theirs
    trigger: str | None = None

    def all_text_paths(self) -> set[str]:
        """Every cached text this picture can train on (caption dropout's aside)."""
        return {str(self.text_path), *(str(p) for p in self.alt_text_paths)}

    @property
    def tokens(self) -> int:
        """Latent cells of the item (16 px each, every latent frame): what its memory and time grow with."""
        return (self.width // 16) * (self.height // 16) * max(1, self.latent_frames)

    @property
    def model_tokens(self) -> int:
        return self.tokens * (2 if self.ref is not None else 1)

    @property
    def key(self) -> str:
        """Stable identity for weights/verdicts: the image path, plus a suffix for augmentation crops."""
        if self.category == "image":
            return str(self.image)
        return f"{self.image}#{self.category}"


@dataclass
class RegionBatch:
    weight: torch.Tensor  # [B, 1, h, w]
    prior: torch.Tensor  # [B, 1, h, w] bool
    meta: list  # per-sample RegionMap (face cells, kps, has_person)
    text_paths: list = field(default_factory=list)  # per sample: the cached text it trained on (caption dropout too)
    batch_index: int = -1  # Element boost: batches trained before this one (-1: not set)
    # background_kept (thinning.py): this step's kept image-token indices, set by the training loop on the batch it
    # drew (a fresh RegionBatch per load_batch call); None: every token runs. keep: the latent cells the loss reads, in
    # the model's output order; token_keep: the tokens the model runs. The same tensor where a token is one cell
    # (patch factor 1); MiniMax-H3-Image / P-H3-Image: 4 cells per token (thinning.token_cells)
    keep: torch.Tensor | None = None
    token_keep: torch.Tensor | None = None
    # ignored areas (Item.ignore_mask): [B, 1, h, w] float, 1 where a cell trains, 0 where it is painted out, mirrored as
    # the maps are; None when no picture of the batch has any. `prior` stays the person's own (thinning.py picks its
    # tokens with it), so what reads the background for a loss multiplies by this (trains)
    trains: torch.Tensor | None = None

    def watched_parts(self) -> list:
        """Each picture's parts map for the region watch and its prior: ignored cells belong to no region."""
        parts = [rm.parts for rm in self.meta]
        if self.trains is None:
            return parts
        return [trained_parts(p, t) for p, t in zip(parts, self.trains)]


def trained_parts(parts, trains):
    """A parts map without a photo's ignored cells, which belong to no region; the very same map when none is ignored.
    trains: [1, h, w], 1 where a cell trains (ignore_cells, mirrored as the map is), or None."""
    if parts is None or trains is None or bool((trains >= 1).all()) or parts.shape[-2:] != trains.shape[-2:]:
        return parts
    return (parts.float() * trains.to(parts.device)).round().to(parts.dtype)


def bucket_size(w: int, h: int, cfg: TrainConfig, side: int | None = None) -> tuple[int, int]:
    """Pick a (W,H) multiple of 16 (the family's size_multiple: 32 for Qwen-Image 2.1) with area ~= side^2 preserving
    aspect ratio (side defaults to cfg.resolution).

    min/max_bucket_side are applied as a uniform rescale first (so the aspect ratio survives the limit) and only
    as a hard per-side clamp when an extreme aspect ratio cannot satisfy both limits. A bucket longer than the model
    has positions for (Arch.max_side) is rescaled to that length the same way: left as it was, the run would stop at
    its first step, after everything had been cached."""
    arch = get_arch(cfg)
    m, longest = arch.size_multiple, arch.max_side or math.inf
    side = int(side or cfg.resolution)
    if not cfg.enable_buckets:
        side = min(side, longest)
        return side // m * m, side // m * m
    aspect = w / h
    bw = math.sqrt(side * side * aspect)
    bh = bw / aspect
    # the limits are relative to the side: the minimum never exceeds half of it and the maximum never drops below
    # twice it, so every resolution keeps its pixel count (512 -> ~512x512 of area, 2048 -> ~2048x2048) instead of
    # being inflated or shrunk until a fixed limit is met
    lo, hi = min(cfg.min_bucket_side, side // 2 // m * m), max(cfg.max_bucket_side, side * 2)
    lo, hi = -(-lo // m) * m, hi // m * m
    size = _within(bw, bh, lo, hi, m)
    if max(size) > longest:
        top = longest // m * m
        size = _within(bw, bh, min(lo, top), top, m)
    return size


def _within(bw: float, bh: float, lo: int, hi: int, m: int) -> tuple[int, int]:
    """bucket_size's limits: bw x bh with both sides in lo..hi and multiples of m."""
    scale = 1.0
    if max(bw, bh) > hi:
        scale = hi / max(bw, bh)
    if min(bw, bh) * scale < lo:
        scale = lo / min(bw, bh)
    bw, bh = bw * scale, bh * scale
    bw = int(round(bw / m) * m)
    bh = int(round(bh / m) * m)
    bw = max(lo, min(hi, bw))
    bh = max(lo, min(hi, bh))
    return bw, bh


def items_for_side(items: list["Item"], side: int) -> list["Item"]:
    """The items of one training resolution (resolution_step_up's stages); video clips have their own size
    (video_resolution) and train at every stage."""
    return [it for it in items if it.side == side or it.frames > 1]


def describe_sides(cfg: TrainConfig) -> str:
    from .config import side_to_mp

    return ", ".join(f"{side_to_mp(s):g} MP" for s in cfg.training_sides())


# the text chunks that can carry an Orientation: ImageMagick's raw EXIF profile and XMP's tiff:Orientation
PNG_ORIENTATION_TEXT = (b"Raw profile type exif", b"Raw profile type APP1", b"XML:com.adobe.xmp")


def png_has_exif_chunk(path) -> bool:
    """True when a PNG file has an eXIf chunk ahead of its first IDAT (only the chunk headers are read, the pixel data
    is skipped). Pillow's open() reads eXIf only up to the first IDAT (a later one only after load()), so this is
    exactly when Pillow would find the Orientation without decoding. A text chunk that can carry one (ImageMagick's
    "Raw profile type exif", XMP) counts as well. An eXIf chunk after the pixel data (rare) is not looked for: such a
    picture is read as upright. Unreadable or odd files: True (Pillow decides)."""
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return True
            while True:
                head = f.read(8)
                if len(head) < 8:
                    return False
                n, kind = int.from_bytes(head[:4], "big"), head[4:]
                if kind == b"eXIf":
                    return True
                if kind in (b"IDAT", b"IEND"):
                    return False
                if kind in (b"tEXt", b"zTXt", b"iTXt"):
                    keyword = f.read(min(n, 80)).split(b"\0", 1)[0]
                    if keyword in PNG_ORIENTATION_TEXT:
                        return True
                    f.seek(n - min(n, 80) + 4, 1)
                    continue
                f.seek(n + 4, 1)  # data + crc
    except OSError:
        return True


def png_late_orientation(path) -> bool:
    """True when a PNG file has an eXIf chunk, or a text chunk that can carry an Orientation, after its pixel data:
    Pillow finds it only by decoding the picture. Reads the chunk headers up to the end of the file. Odd or cut-off
    files: True (Pillow decides)."""
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return True
            pixels = False
            while True:
                head = f.read(8)
                if len(head) < 8:
                    return True
                n, kind = int.from_bytes(head[:4], "big"), head[4:]
                if kind == b"IEND":
                    return False
                pixels = pixels or kind == b"IDAT"
                if pixels and kind == b"eXIf":
                    return True
                read = 0
                if pixels and kind in (b"tEXt", b"zTXt", b"iTXt"):
                    read = min(n, 80)
                    if f.read(read).split(b"\0", 1)[0] in PNG_ORIENTATION_TEXT:
                        return True
                f.seek(n - read + 4, 1)  # data + crc
    except OSError:
        return True


def exif_orientation(im, path=None) -> int:
    """The EXIF Orientation of an opened picture (1 when there is none). For a PNG without an eXIf chunk before its
    pixel data Pillow's getexif() would decode the whole picture (~30x slower), so the answer is 1 without asking it;
    every other file goes to getexif() as before."""
    try:
        if getattr(im, "format", None) == "PNG" and path is not None and not png_has_exif_chunk(path):
            return 1
        return im.getexif().get(0x0112, 1)
    except Exception:  # noqa: BLE001
        return 1


def _upright(im: Image.Image, path: Path) -> tuple[int, int, bool]:
    w, h = im.size
    if exif_orientation(im, path) in (5, 6, 7, 8):  # Orientation: the rotations by 90 degrees
        w, h = h, w
    return w, h, has_alpha(im)


def upright_header(path: Path) -> tuple[int, int, bool]:
    """(width, height, transparent?) as ImageOps.exif_transpose turns the picture, from the header alone: transposing
    decodes the whole image, which a scan of every training photo at every start does not need."""
    with Image.open(path) as im:
        return _upright(im, path)


def scan_header(path: Path) -> tuple[int, int, bool, str | None]:
    """upright_header() and file_colour_tag() from one open of the file. The colour tag is None when only that could
    not be read: file_colour_tag() then says why."""
    with Image.open(path) as im:
        try:
            colour = colour_tag(im)  # first: a PNG's Orientation may take a decode, which can add to what is read here
        except Exception:  # noqa: BLE001
            colour = None
        return *_upright(im, path), colour


def upright_size(path: Path) -> tuple[int, int]:
    """(width, height) as ImageOps.exif_transpose turns the picture (upright_header without the transparency)."""
    return upright_header(path)[:2]


def latent_key(path: Path, transparent: bool | None = None, colour: str | None = None) -> str:
    """What a picture's cached latents are named after: the file (path, date, size), for a picture with transparency
    the white it is laid on, and for one that is converted to sRGB (another colour profile) or scaled down from 16-bit
    grey that conversion (colour_tag), so latents cached before that are encoded again once. Every other picture keeps
    its old name, and its latents."""
    from .regions import _file_key

    if transparent is None:
        transparent = file_has_alpha(path)
    if colour is None:
        colour = file_colour_tag(path)
    return _file_key(path) + ("|on-white" if transparent else "") + colour


def upright_picture(path: Path) -> Image.Image:
    img = Image.open(path)
    return to_rgb(ImageOps.exif_transpose(img))


class UprightPictures:
    """upright_picture() for a list of files read in about this order, each decoded once for its neighbouring uses (a
    picture at several training resolutions, its face and bust crops): one decode of a phone photo takes longer than
    the fitting. A picture is kept only while a later use of it is left, and at most KEEP of them; get() may be called
    from several threads. The pictures are shared: read them, do not change them."""

    KEEP = 3

    def __init__(self, paths):
        import threading
        from collections import Counter, OrderedDict

        self.left = Counter(str(p) for p in paths)
        self.held: OrderedDict = OrderedDict()  # path -> Future
        self.lock = threading.Lock()

    def get(self, path: Path) -> Image.Image:
        from concurrent.futures import Future

        key = str(path)
        with self.lock:
            self.left[key] -= 1
            fut = self.held.pop(key, None)
            mine = fut is None
            if mine:
                fut = Future()
            if self.left[key] > 0:
                self.held[key] = fut  # the latest used last
                while len(self.held) > self.KEEP:
                    self.held.popitem(last=False)
        if mine:
            try:
                fut.set_result(upright_picture(path))
            except BaseException as e:  # noqa: BLE001  (each use raises it, as each decode would)
                fut.set_exception(e)
        return fut.result()


def load_image_fit(path: Path, w: int, h: int, src_box=None, pictures: UprightPictures | None = None) -> Image.Image:
    img = upright_picture(path) if pictures is None else pictures.get(path)
    if src_box is not None:
        img = img.crop(tuple(int(round(v)) for v in src_box))
    return ImageOps.fit(img, (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def load_named_fit(path: Path, w: int, h: int, src_box=None, pictures: UprightPictures | None = None) -> Image.Image:
    """load_image_fit() for the caching, whose worker threads would else raise Pillow's own error, which does not say
    which file it was."""
    try:
        return load_image_fit(path, w, h, src_box, pictures)
    except MemoryError:  # (says nothing about the file)
        raise
    except Exception as e:  # noqa: BLE001  (Pillow raises OSError, SyntaxError, ValueError, ... by format and damage)
        raise OSError(f"The picture {path} cannot be read ({str(e) or type(e).__name__}): remove or replace it, then "
                      "start again") from e


UNREADABLE_NAMED = 10  # files an error about unreadable pictures lists before "and N more" (the log has them all)
CHECK_THREADS = 8  # pictures decoded at once by the check before a run (never more than the CPU has cores)
# skip_unreadable_images: what this process has found out about a file (path, date, size): why it cannot be read, or None
# when it can. The likeness references are mostly pictures of the dataset, and more than one score asks for them
_judged: dict[str, str | None] = {}


def _why_unreadable(path: Path) -> str | None:
    """Why Pillow cannot read the picture as training does (upright_picture); None when it can: decoded to its end at
    full size (no JPEG draft mode) and turned by its EXIF, which can be damaged on its own. Nothing is kept. Running out
    of memory says nothing about the file: the caching judges it."""
    try:
        with Image.open(path) as im:
            ImageOps.exif_transpose(im, in_place=True)  # (loads the pixels first; in place: no copy of them)
    except MemoryError:
        return None
    except Exception as e:  # noqa: BLE001  (Pillow raises OSError, SyntaxError, ValueError, ... by format and damage)
        return str(e) or type(e).__name__
    return None


def _undecodable(paths: list[Path], progress=None) -> dict[Path, str]:
    """{file: why} for those of `paths` that cannot be read (_why_unreadable), several decoded at once."""
    from concurrent.futures import ThreadPoolExecutor

    bad: dict[Path, str] = {}
    if not paths:
        return bad
    every = max(1, len(paths) // 100)
    with ThreadPoolExecutor(min(CHECK_THREADS, os.cpu_count() or 1), thread_name_prefix="picture-check") as pool:
        for i, (path, why) in enumerate(zip(paths, pool.map(_why_unreadable, paths)), 1):
            if why is not None:
                bad[path] = why
            if progress and (i % every == 0 or i == len(paths)):
                progress(i, len(paths))
    return bad


def _judged_as(path: Path) -> str:
    """The name _judged keeps a file under; a file that is gone by now has only its path (its decode says so)."""
    from .regions import _file_key

    try:
        return _file_key(path)
    except OSError:
        return str(path)


def unreadable_pictures(items: list["Item"], cfg: TrainConfig, progress=None) -> dict[Path, str]:
    """{file: why} for the pictures of `items`, their control pictures too, that cannot be decoded to their end. A file
    cut off halfway (an interrupted copy or upload) has a whole header, so the scan takes it.

    Only a picture without any cached latents is read: the others were decoded to make those, and a file that changed
    since has another cache name. That costs a first start one more decode per picture, spread over the CPU's cores
    (measured: a 12 MP JPEG 94 ms, against the 270 ms its decode and resize take in the caching, which also encodes
    it); a later start only looks which files are there."""
    wanted, cached = {}, set()  # (a dict: in the scan's order)
    for it in items:
        if it.frames > 1 or it.audio_only:  # a clip or a sound recording: no picture
            continue
        for path, latent in ((it.image, it.latent_path), (it.ref, it.ref_latent_path)):
            if path is None:
                continue
            wanted[path] = True
            if latent is not None and not cfg.recache and latent.exists():
                cached.add(path)
    bad = _undecodable([p for p in wanted if p not in cached], progress)
    if cfg.skip_unreadable_images:  # (readable_refs asks about the same files, the cached ones too)
        _judged.update((_judged_as(p), bad.get(p)) for p in wanted)
    return bad


def drop_unreadable(items: list["Item"], cfg: TrainConfig, broken: dict[Path, str] | None = None,
                    progress=None) -> list["Item"]:
    """`items` (the regularisation pictures among them) when all of their pictures can be read. Else every file that
    cannot is named at once, not one per start, and the run stops; with skip_unreadable_images it goes on without them
    (a pair goes when either of its pictures is unreadable). broken: what the scan found already (scan_dataset).

    Called right after the scan: all that is made from the items (the face analysis, the crops, the held-out photos, the
    buckets, the epoch's length, the loss watch, the caches) then only knows the pictures that are left."""
    broken = {**(broken or {}), **unreadable_pictures(items, cfg, progress)}
    if not broken:
        return items
    for path, why in broken.items():
        log.warning("Unreadable picture %s: %s", path, why)
    many = len(broken) > 1
    count = f"{len(broken)} picture{'s' if many else ''}"
    if not cfg.skip_unreadable_images:
        named = ", ".join(f"{p} ({why})" for p, why in list(broken.items())[:UNREADABLE_NAMED])
        if len(broken) > UNREADABLE_NAMED:
            named += f" and {len(broken) - UNREADABLE_NAMED} more (the log names them all)"
        raise OSError(f"{count} cannot be read, often after an interrupted copy or upload: {named}. Please remove or "
                      f"replace {'them' if many else 'it'}, then start again, or set skip_unreadable_images to train "
                      f"without {'them' if many else 'it'}")
    kept = [it for it in items if it.image not in broken and it.ref not in broken]
    left = {it.dataset for it in kept}
    reg = str(cfg.reg_dir or "").strip()
    for root in [spec.path for spec in cfg.dataset_specs()] + ([reg] if reg else []):
        if str(Path(root)) not in left:  # (an empty dataset is refused, as the scan refuses one)
            raise ValueError(f"No picture in {root} can be read, so there is nothing to train on: replace them, then "
                             "start again")
    log.warning("skip_unreadable_images: %s cannot be read and %s left out of this run (named above). The scan's own "
                "counts above still include %s", count, "are" if many else "is", "them" if many else "it")
    return kept


def readable_refs(paths: list, cfg: TrainConfig) -> list:
    """The likeness references (files or folders) a run scores with: `paths` as they are, but with
    skip_unreadable_images without the photos that cannot be read. They are often the dataset's own, and one such photo
    turns the whole score off. A picture the dataset check has judged is not read again, nor is any other a second
    time in this process (the face score, the body score and a run's people each ask)."""
    if not paths or not getattr(cfg, "skip_unreadable_images", False):
        return paths
    from .facesim import expand_refs

    files = {p: _judged_as(p) for p in expand_refs(paths)}
    new = [p for p, key in files.items() if key not in _judged]
    bad = _undecodable(new)
    _judged.update((files[p], bad.get(p)) for p in new)
    broken = {p: _judged[key] for p, key in files.items() if _judged[key] is not None}
    for p, why in broken.items():
        log.warning("Likeness reference %s left out: it cannot be read (%s)", p, why)
    return [str(p) for p in files if p not in broken] if broken else paths


def read_caption(image: Path, cfg: TrainConfig, trigger: str | None = None, edit: bool = False) -> str:
    """The image's caption: the architecture picks the file (FIBO 2.0 prefers a structured <name>.json caption), cleans
    a JSON caption the way the model was trained, and puts the trigger word (its dataset's, else the run's) where it
    belongs. edit (a picture of an edit dataset): a JSON caption with a text edit_instruction is kept as written (the
    edit encoder parses it as ComfyUI does) and the trigger word goes before the instruction."""
    arch = get_arch(cfg)
    cap = arch.caption_file(image, cfg)
    text = read_caption_text(cap).strip() if cap.is_file() else ""
    if cap.suffix.lower() == ".json" and text:
        try:
            obj = json.loads(text) if edit else None
        except ValueError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("edit_instruction"), str):
            trig = cfg.trigger_word if trigger is None else trigger
            if trig:
                obj["edit_instruction"] = f"{trig}, {obj['edit_instruction']}"
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        text = arch.clean_prompt(text)
    return arch.add_trigger(text, cfg.trigger_word if trigger is None else trigger)


def read_captions(image: Path, cfg: TrainConfig, trigger: str | None = None, edit: bool = False) -> list[str]:
    """The picture's captions, each with the trigger word: one (read_caption) unless caption_lines is on and the
    caption is a plain-text file, then one per non-empty line (the same line twice counts once). A file with no
    line in it is the one empty caption, as without the setting."""
    first = read_caption(image, cfg, trigger, edit=edit)
    if not cfg.caption_lines:
        return [first]
    arch = get_arch(cfg)
    cap = arch.caption_file(image, cfg)
    if not cap.is_file() or cap.suffix.lower() == ".json":
        return [first]
    trig = cfg.trigger_word if trigger is None else trigger
    out: list[str] = []
    for line in read_caption_text(cap).splitlines():
        line = line.strip()
        if line:
            c = arch.add_trigger(line, trig)
            if c not in out:
                out.append(c)
    return out or [first]


FOLDER_REPEATS_RE = re.compile(r"^(\d+)_.+")


def folder_repeat_of(path: Path, root: Path) -> tuple[int, str]:
    """(N, the folder's path below `root`) for the nearest folder named "<N>_<name>" (N a whole number from 1) between
    `root` and the file: kohya's repeats. `root` itself never counts. (1, "") when there is none."""
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        return 1, ""
    for i in range(len(parts) - 1, -1, -1):
        m = FOLDER_REPEATS_RE.match(parts[i])
        if m and int(m.group(1)) >= 1:
            return int(m.group(1)), "/".join(parts[:i + 1])
    return 1, ""


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def scan_dataset(cfg: TrainConfig, broken: dict[Path, str] | None = None) -> list[Item]:
    """Items of every dataset of the run (cfg.dataset_specs()): one per image and training resolution of its dataset,
    carrying the dataset's repeats; latents and region maps in the dataset's own cache (cfg.dataset_cache_dir), named
    after the file's path, time and size: a picture replaced in place is encoded again.

    broken: filled with the control pictures whose header cannot be read ({file: why}), whose pairs are then left out:
    drop_unreadable names them together with the files that are cut off. Without it the first such file raises."""
    specs = cfg.dataset_specs()
    for spec in specs:  # before any cache folder is made: making one would create a missing dataset folder
        if not Path(spec.path).is_dir():
            raise FileNotFoundError(f"Dataset dir not found: {spec.path}")
    (cfg.resolved_cache_dir() / "text").mkdir(parents=True, exist_ok=True)
    arch = get_arch(cfg)
    if any(s.control_dir for s in specs) and not arch.supports_edit:
        raise ValueError("edit training is only supported for FIBO 2.0")
    tag = arch.latent_tag  # latents of another VAE get their own files
    clip_frames = arch.snap_frames(cfg.train_frames) if cfg.train_frames > 1 and arch.supports_video else 1
    if clip_frames > 1:
        log.info("Video clips: %d frames at %g fps (%d asked for, %s), %d latent frames each, around %d px "
                 "(video_resolution)", clip_frames, arch.video_fps, cfg.train_frames,
                 "real time from the start" if cfg.train_video_mode == "fps" else "spread over the whole video",
                 arch.latent_frames(clip_frames), cfg.video_resolution or cfg.resolution)
    # sound recordings (MiniMax H3): trained when the family takes them and the sound's loss is on
    rec_family = bool(getattr(arch, "trains_recordings", False))
    rec_on = rec_family and float(getattr(cfg, "audio_loss_weight", 1.0)) > 0.0
    items = []
    summary = []
    for spec in specs:
        root = Path(spec.path)
        control = (root / spec.control_dir).resolve() if spec.control_dir else None
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset dir not found: {root}")
        if control is not None and (control == root.resolve() or not control.is_relative_to(root.resolve())):
            # inside the dataset, so copying the dataset and sending it to vast.ai carry the control pictures along
            raise ValueError(f"The control folder must be a subfolder of the dataset folder {root}: "
                             f"{spec.control_dir!r} is not")
        cache = cfg.dataset_cache_dir(root)
        (cache / "latents").mkdir(parents=True, exist_ok=True)
        sides = cfg.dataset_sides(spec)
        n_images = 0
        n_skipped_videos = 0
        rec_files: list[tuple[Path, int, str]] = []  # (sound file, folder repeats, folder): decided after the walk
        n_sound_left = 0
        unread: list[Path] = []  # pictures of a type that is not read (.heic, .tif ...)
        folders: dict[str, list[int]] = {}  # folder_repeats: folder -> [its N, pictures]
        first_item = len(items)
        controls = {}
        unread_controls: list[Path] = []
        doubles: list[Path] = []  # the .jfif and .jpe originals of its pictures and control pictures
        if control and control.is_dir():
            refs = sorted(control.rglob("*"))
            aside = originals(refs)
            for ref in refs:
                if ref.is_file() and ref.suffix.lower() in IMAGE_EXTS and not skipped(ref, control):
                    if ref in aside:
                        doubles.append(ref)
                        continue
                    rel = ref.relative_to(control)
                    controls.setdefault((rel.parent, rel.stem), []).append(ref)
                elif ref.suffix.lower() in UNREAD_EXTS and ref.is_file() and not skipped(ref, control):
                    unread_controls.append(ref)
        used = set()
        missing = []
        aspect_mismatch = 0
        masks = _MaskLog(root)
        files = sorted(root.rglob("*"))
        aside = originals(files)
        for p in files:
            if control and p.resolve().is_relative_to(control):
                continue
            mult, folder = folder_repeat_of(p, root) if cfg.folder_repeats else (1, "")
            if p.suffix.lower() in VIDEO_EXTS and not skipped(p, root):
                if control:
                    raise ValueError("edit datasets are pictures only")
                if clip_frames > 1:
                    clip = _clip_item(p, cfg, spec, root, cache, tag, clip_frames, arch)
                    if clip is not None:
                        masks.unused(p, "video clips")
                        clip.repeats, clip.repeat_mult = spec.repeats * mult, mult
                        clip.loss_scale = float(spec.weight)
                        if folder:
                            folders.setdefault(folder, [mult, 0])[1] += 1
                        items.append(clip)
                        n_images += 1
                else:
                    n_skipped_videos += 1
                    masks.unused(p, "video clips")
                continue
            if p.suffix.lower() in AUDIO_EXTS and not skipped(p, root) and p.is_file():  # a sound recording
                if rec_on:
                    rec_files.append((p, mult, folder))
                else:
                    n_sound_left += 1
                continue
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS or skipped(p, root):
                if p.suffix.lower() in UNREAD_EXTS and p.is_file() and not skipped(p, root):
                    unread.append(p)
                continue
            if p in aside:
                doubles.append(p)
                continue
            ref = None
            if control:
                rel = p.relative_to(root)
                matches = controls.get((rel.parent, rel.stem), [])
                if len(matches) > 1:
                    raise ValueError(f"Multiple control pictures for {p}: " + ", ".join(map(str, matches)))
                if not matches:
                    missing.append(p)
                    continue
                ref = matches[0]
                used.add(ref)
            try:
                w, h, transparent, colour = scan_header(p)
            except Exception as e:  # noqa: BLE001
                log.warning("Skipping unreadable image %s: %s", p, e)
                continue
            if ref:
                ignore = None
                masks.unused(p, "edit pictures")
            else:
                ignore = masks.load(p, (w, h))
            n_images += 1
            if ref:
                try:
                    rw, rh = upright_size(ref)
                except Exception as e:  # noqa: BLE001
                    if broken is None:
                        raise
                    broken[ref] = str(e) or type(e).__name__
                    continue
                aspect_mismatch += abs((rw / rh) / (w / h) - 1) > 0.02
            if colour is None:
                colour = file_colour_tag(p)
            captions = read_captions(p, cfg, spec.trigger or cfg.trigger_word, edit=ref is not None)
            caption, alts = captions[0], captions[1:]
            if folder:
                folders.setdefault(folder, [mult, 0])[1] += 1
            seen: set[tuple[int, int]] = set()
            for side in sides:
                bw, bh = bucket_size(w, h, cfg, side)
                if (bw, bh) in seen:  # two resolutions clamped to the same bucket: keep one copy
                    continue
                seen.add((bw, bh))
                if ignore is not None and not bool(ignore_cells(ignore, bw, bh).any()):
                    masks.nothing_left(p)  # (it could only add zeros, which the loss watch would read as learned)
                    continue
                stem = _hash(latent_key(p, transparent, colour)) + f"_{bw}x{bh}"
                items.append(Item(
                    image=p, caption=caption, width=bw, height=bh,
                    latent_path=cache / "latents" / f"{stem}{tag}.safetensors",
                    latent_flip_path=((cache / "latents" / f"{stem}_flip{tag}.safetensors") if cfg.flip_augment and not ref
                                      else None),
                    text_path=edit_text_cache_path(cfg, caption, ref, bw, bh) if ref else text_cache_path(cfg, caption),
                    region_path=cache / "regions" / f"{stem}_regions.safetensors",
                    side=side, repeats=spec.repeats * mult, dataset=str(root), repeat_mult=mult,
                    alt_captions=alts, alt_text_paths=[edit_text_cache_path(cfg, c, ref, bw, bh) if ref else text_cache_path(cfg, c) for c in alts],
                    ref=ref, ref_latent_path=(cache / "latents" / f"{_hash(latent_key(ref))}_{bw}x{bh}{tag}.safetensors") if ref else None,
                    loss_scale=float(spec.weight), ignore_mask=ignore,
                ))
        masks.report(cfg, arch)
        if rec_files:
            n_images += _add_recordings(items, rec_files, first_item, cfg, spec, root, cache, tag, arch, folders)
        left = left_out_note([*unread, *(it.image for it in items[first_item:])]) if unread else ""
        if left:
            log.warning("Dataset %s: %s", root, left)
        if doubles:
            log.info("Dataset %s: %s", root, originals_note(doubles))
        shared = shared_caption_note((it.image for it in items[first_item:]), lambda p: arch.caption_file(p, cfg))
        if shared:
            log.warning("Dataset %s: %s", root, shared)
        if missing:
            of_control = left_out_note(unread_controls)
            raise ValueError(f"{len(missing)} target picture(s) missing control pictures (a control picture has the "
                             "same subfolder and file name as its picture, letter case included, any image type): "
                             + ", ".join(map(str, missing[:10]))
                             + (f". In the control folder {of_control}" if of_control else ""))
        if control:
            log.info("Dataset %s: %d orphan control picture(s) ignored", root, sum(len(v) for v in controls.values()) - len(used))
            if aspect_mismatch:
                log.warning("Dataset %s: %d control picture(s) differ in aspect ratio by more than 2%%", root, aspect_mismatch)
        for folder, (n, count) in sorted(folders.items()):
            log.info("Dataset %s: folder %s: %d picture%s, %d repeat%s per epoch (from its name%s)", root, folder,
                     count, "" if count == 1 else "s", n * spec.repeats, "" if n * spec.repeats == 1 else "s",
                     f" x the dataset's {spec.repeats}" if spec.repeats != 1 else "")
        if spec.weight != 1.0:
            log.info("Dataset %s: loss weight %g (every picture of it trains at that multiple of the loss)", root,
                     spec.weight)
        if spec.samples > 0:
            per_epoch = sum(max(1, int(it.repeats or 1)) for it in items[first_item:])
            log.info("Dataset %s: at most %d of its %d pictures (repeats counted) per epoch, a fresh draw each epoch",
                     root, spec.samples, per_epoch)
        if n_skipped_videos:
            log.info("Dataset %s: %d video file(s) left out: %s", root, n_skipped_videos,
                     "set train_frames above 1 to train them as clips" if getattr(arch, "supports_video", False)
                     else f"{arch.label} trains on pictures (video clips need PAN 2, MiniMax H3, Wan 2.2 TI2V-5B, LTX-2.3 or LTX-2.5)")
        if n_sound_left:
            if rec_family:
                log.warning("Dataset %s: %d sound file(s) left out: audio_loss_weight is 0, so a recording would "
                            "train nothing (set it above 0 to train a voice from recordings)", root, n_sound_left)
            else:
                log.info("Dataset %s: %d sound file(s) left out: %s does not train on sound recordings (MiniMax H3 "
                         "does)", root, n_sound_left, arch.label)
        if not n_images:
            if n_sound_left and rec_family:
                raise ValueError(f"No images found in {root}: its {n_sound_left} sound recording(s) are left out "
                                 "because audio_loss_weight is 0 (set it above 0 to train a voice from them)")
            raise ValueError(f"No images found in {root}" + (f": {left}" if left else ""))
        if masks.gone and len(items) == first_item:
            raise ValueError(f"Every picture in {root} is painted over completely (Ignore areas), so there is nothing to "
                             "train: clear the ignored areas of the pictures you want to train")
        summary.append((root, n_images, sides, spec.repeats))
    if len(specs) > 1:
        from .config import side_to_mp

        for root, n, sides, reps in summary:
            log.info("Dataset %s: %d images at %s, %d repeat%s per epoch", root, n,
                     ", ".join(f"{side_to_mp(s):g} MP" for s in sides), reps, "" if reps == 1 else "s")
    elif len(summary[0][2]) > 1:
        log.info("Training resolutions: %s (%d items = %d images x %d resolutions)", describe_sides(cfg), len(items),
                 summary[0][1], len(summary[0][2]))
    n_clips = sum(1 for it in items if it.frames > 1 and not it.audio_only)
    if getattr(arch, "trains_audio", False) and n_clips:
        n_sound = sum(1 for it in items if it.has_audio and not it.audio_only)
        log.info("Clips with sound: %d of %d (they train the sound too; %s)", n_sound, n_clips,
                 "audio_loss_weight is 0" if not n_sound and float(cfg.audio_loss_weight) <= 0
                 else "the others have no sound stream" if cfg.train_video_mode == "fps"
                 else "train_video_mode spread picks frames over the whole video, which no sound can follow")
    return items


LTX_SILENT_WARNING = (
    "No training item has sound (stills or clips without a sound stream). LTX-2.3 and LTX-2.5 cross-attend to audio, so "
    "training on silent data still changes the audio side, and the LoRA may garble the sound when you generate with "
    "sound (several users saw it). Skipping the audio layers in silent runs would be the cleaner fix and is not built "
    "yet: the audio layers are trained as usual. Use clips with sound (train_frames above 1, train_video_mode fps), or "
    "check the sound of the first samples.")


LTX_SILENT_MAX_FILES, LTX_SILENT_MAX_PROBES, LTX_SILENT_MAX_SECONDS = 20000, 40, 8.0  # the start check's bound


def ltx_silent_warning(cfg: TrainConfig, family: str | None = None) -> str | None:
    """A warning for an LTX-2.3 / LTX-2.5 run whose items carry no sound, else None. AI Toolkit's author (2026-06-03):
    training LTX on stills or silent clips still changes the audio side, because the model cross-attends to audio, so
    the LoRA can garble audio at use; several users saw it. A clip trains with sound only by the scan's own rule
    (_clip_item): clips on (train_frames above 1), the file's header readable, and clip_audio_window not None (real-time
    mode fps, a sound stream, a clip long enough for the window), and not skipped; stills never do. Nothing is cached.
    The files are walked lazily and the walk stops at the first clip with sound. It is bounded (the start check must
    stay quick): at most LTX_SILENT_MAX_FILES files walked, LTX_SILENT_MAX_PROBES videos opened and
    LTX_SILENT_MAX_SECONDS seconds; when a bound is hit before an answer, the answer is unknown and None is returned,
    never a definite warning. None too: a dataset with no usable item at all (dataset validation says so), PyAV
    missing, or a family that is not LTX. `family`: the arch name when the caller has it (else cfg's)."""
    import time

    try:
        family = family or cfg.arch_name()
    except (ValueError, NotImplementedError):
        return None
    if family not in ("ltx2", "ltx25"):
        return None
    clips_on = cfg.train_frames > 1
    arch = None
    if clips_on:
        try:
            import av  # noqa: F401

            arch = get_arch(cfg)
        except (ImportError, ValueError, NotImplementedError):
            return None
        clip_frames = arch.snap_frames(cfg.train_frames) if getattr(arch, "supports_video", False) else 1
        clips_on = clip_frames > 1
    from . import clips

    started, walked, probed, usable = time.monotonic(), 0, 0, False
    for sp in cfg.dataset_specs():
        root = Path(sp.path) if sp.path else None
        if root is None or not root.is_dir():
            continue
        for p in root.rglob("*"):
            walked += 1
            if walked > LTX_SILENT_MAX_FILES or time.monotonic() - started > LTX_SILENT_MAX_SECONDS:
                return None
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                if not skipped(p, root) and p.is_file():
                    usable = True
                    if not clips_on:
                        return LTX_SILENT_WARNING  # stills only: a picture is enough to know
            elif clips_on and ext in VIDEO_EXTS and not skipped(p, root) and p.is_file():
                probed += 1
                if probed > LTX_SILENT_MAX_PROBES:
                    return None
                try:
                    _, _, n_frames, fps = clips.video_info(p)
                except Exception:  # noqa: BLE001  (an unreadable video is skipped by the scan too)
                    continue
                usable = True
                if clip_audio_window(p, n_frames, fps, clip_frames, cfg, arch) is not None:
                    return None
    return LTX_SILENT_WARNING if usable else None


ID4_SHORT_WORDS = 20  # Ideogram 4: plain captions with a median under this many words get the warning


def ideogram4_caption_warning(items: list[Item], cfg: TrainConfig) -> str | None:
    """A warning for an Ideogram 4 run whose captions are mostly short plain text, else None. Community reports
    (OneTrainer Discord): with short plain captions Ideogram 4 starts by predicting its built-in refusal image and the
    starting loss is very high for a few hundred steps; JSON captions or richer ones lower it, and it still learns.
    RulZ wraps a plain caption into the smallest JSON caption (ideogram4/prompts.py), which is still short: whether
    the wrapping avoids the effect is untested. A picture counts as plain unless its caption is a <name>.json file;
    its words are those of the wrapped caption's high_level_description (the trigger word's element not counted)."""
    if cfg.arch_name() != "ideogram4":
        return None
    from .ideogram4.prompts import parse_caption

    arch = get_arch(cfg)
    seen: set[Path] = set()
    structured = 0
    plain: list[int] = []
    for it in items:
        if it.reg or it.category != "image" or it.image in seen:
            continue
        seen.add(it.image)
        if arch.caption_file(it.image, cfg).suffix.lower() == ".json":
            structured += 1
            continue
        cap = parse_caption(it.caption) or {}
        plain.append(len(str(cap.get("high_level_description") or "").split()))
    total = structured + len(plain)
    if not total or len(plain) * 2 <= total:  # mostly structured: nothing to say
        return None
    plain.sort()
    median = (plain[(len(plain) - 1) // 2] + plain[len(plain) // 2]) / 2
    if median >= ID4_SHORT_WORDS:
        return None
    return (f"Ideogram 4: {len(plain)} of {total} captions are short plain text (median {median:g} words). Reports "
            "from other trainers say Ideogram 4 then starts by predicting its built-in refusal image: a very high "
            "starting loss for a few hundred steps, and it still learns. RulZ wraps plain captions into the smallest "
            "JSON caption, which is still short (whether that avoids the effect is untested). Richer captions, or "
            "structured .json captions next to the pictures, lower it.")


REG_NAMED = 5  # file names a message about the regularisation folder lists before "and N more"


def _named(paths: list[Path]) -> str:
    return ", ".join(p.name for p in paths[:REG_NAMED]) + (f" and {len(paths) - REG_NAMED} more"
                                                           if len(paths) > REG_NAMED else "")


def reg_triggers(cfg: TrainConfig) -> list[str]:
    """Every trigger word of the run (the run's and each dataset's), longest first."""
    words = {str(cfg.trigger_word or "").strip()} | {spec.trigger for spec in cfg.dataset_specs()}
    return sorted((w for w in words if w), key=len, reverse=True)


class _MaskLog:
    """One dataset's ignored areas while it is scanned: finds each picture's mask and says what became of them all. A
    dataset without the ignore_masks folder reads and logs nothing."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.names = {str(p.relative_to(root / ignoremask.FOLDER)).lower() for p in ignoremask.files(root)}
        self.used: set[str] = set()
        self.shares: dict[Path, float] = {}
        self.others: dict[str, int] = {}  # what this version does not mask -> how many of them have a mask
        self.broken: list[str] = []
        self.gone: list[Path] = []

    def _claim(self, p: Path) -> bool:
        if not self.names:
            return False
        key = (str(p.relative_to(self.root)) + ignoremask.EXT).lower()
        if key not in self.names or not ignoremask.mask_path(self.root, p.relative_to(self.root)).is_file():
            return False
        self.used.add(key)
        return True

    def unused(self, p: Path, kind: str) -> None:
        if self._claim(p):
            self.others[kind] = self.others.get(kind, 0) + 1

    def load(self, p: Path, size: tuple[int, int]) -> ignoremask.Mask | None:
        if not self._claim(p):
            return None
        try:
            mask = ignoremask.load(self.root, p, size)
        except (ignoremask.MaskError, OSError) as e:
            self.broken.append(f"{p.name} ({e})")
            return None
        if mask is not None:
            self.shares[p] = mask.ignored
        return mask

    def nothing_left(self, p: Path) -> None:
        if p not in self.gone:
            self.gone.append(p)

    def report(self, cfg: TrainConfig, arch) -> None:
        root = self.root
        if self.shares:
            log.info("Dataset %s: %d picture%s ha%s ignored areas (%d%% of them on average): what is painted over adds "
                     "nothing to the loss", root, len(self.shares), *(("", "s") if len(self.shares) == 1 else ("s", "ve")),
                     round(100 * sum(self.shares.values()) / len(self.shares)))
            off = [name for on, name in (
                (cfg.id_loss_weight > 0, "the identity loss"),
                (cfg.id_align or cfg.body_align, "identity alignment"),
                (cfg.attn_localize, "attention localization"),
                (cfg.element_boost, "Element boost"),
                (cfg.isolation, "LoRA Isolation's side-by-side pairs"),
                (wants_features(arch, cfg), "the feature loss")) if on]
            if off:
                log.info("Dataset %s: the pictures with ignored areas are left out of %s", root,
                         ", ".join(off[:-1]) + (" and " if len(off) > 1 else "") + off[-1])
            heavy = [p for p, share in self.shares.items() if share > ignoremask.HEAVY and p not in self.gone]
            if heavy:
                log.warning("Dataset %s: %d picture(s) are more than %d%% ignored, and the little that is left of each "
                            "trains with the weight of a whole picture: %s", root, len(heavy),
                            round(100 * ignoremask.HEAVY), _named(heavy))
        if self.gone:
            log.warning("Dataset %s: %d picture(s) are left out, as their ignored areas cover all that would train: %s",
                        root, len(self.gone), _named(self.gone))
        if self.broken:
            log.warning("Dataset %s: the ignored areas of %d picture(s) are not used, so these train whole: %s%s", root,
                        len(self.broken), ", ".join(self.broken[:5]), " ..." if len(self.broken) > 5 else "")
        for kind, n in self.others.items():
            log.warning("Dataset %s: %d of its %s have ignored areas, which this version does not use: they train whole",
                        root, n, kind)
        aside = tuple(d.lower() for d in SKIP_DIRS)  # (a picture set aside keeps its mask with it)
        lost = [k for k in self.names - self.used if Path(k).parts[0] not in aside]
        if lost:
            log.info("Dataset %s: %d file(s) in %s belong to no picture that trains here", root, len(lost),
                     ignoremask.FOLDER)


def _reg_caption(p: Path, cfg: TrainConfig, arch) -> str:
    """The text of a regularisation picture's own caption file, "" when it has none or it describes nothing."""
    cap_file = arch.caption_file(p, cfg)  # the file itself: a family with JSON captions wraps an empty one
    raw = read_caption_text(cap_file).strip() if cap_file.is_file() else ""
    if raw and cap_file.suffix.lower() == ".json":
        try:
            raw = raw if json.loads(raw) else ""  # {} or [] describes nothing
        except ValueError:
            pass  # not JSON after all: read as the plain caption it is
    return raw


def reg_new_types_warning(cfg: TrainConfig, files) -> str:
    """The start warning about the .jfif and .jpe pictures without a caption among the regularisation folder's `files`,
    "" for none. scan_reg stops the run for any picture without one, and before 5.29.0 it did not read these two types:
    a folder that trained before would stop a run, a queued one in the middle of the night, with nothing said first."""
    if str(cfg.reg_caption or "").strip():
        return ""
    arch = get_arch(cfg)
    bare = [p for p in files if p.suffix.lower() in ORIGINAL_EXTS and not _reg_caption(p, cfg, arch)]
    if not bare:
        return ""
    one = len(bare) == 1
    return (f"{len(bare)} .jfif or .jpe picture{' has' if one else 's have'} no caption, and the run stops at a "
            f"regularisation picture without one: {_named(bare)}. Versions before 5.29.0 did not read these types. "
            f"Caption {'it' if one else 'them'}, move {'it' if one else 'them'} out of the folder, or set reg_caption "
            "to one caption for all.")


def scan_reg(cfg: TrainConfig) -> list[Item]:
    """The regularisation dataset's items (cfg.reg_dir; [] when it is off): one per picture and training resolution of
    the run, marked `reg`, at the loss weight reg_weight, with its own caption and no trigger word, in the folder's own
    latent cache. They are kept apart from the datasets' items: nothing that reads the subject (face analysis, crops,
    region maps, held-out photos, the look filter, likeness references, the loss watch, training maps, the copy
    check) sees them; only the caches and the image queue (BucketBatcher) do.

    Every picture needs a caption that describes it: one without is refused (it would train on the empty prompt, and
    hold nothing in place under the words the subject is prompted with). A caption that uses a trigger word is warned
    about: that picture teaches the trigger someone else's look. Video files are left out."""
    root = str(cfg.reg_dir or "").strip()
    if not root:
        return []
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Regularisation folder not found: {root}")
    arch = get_arch(cfg)
    tag = arch.latent_tag
    cache = cfg.dataset_cache_dir(root)
    (cache / "latents").mkdir(parents=True, exist_ok=True)
    sides = cfg.training_sides()
    triggers = [t.lower() for t in reg_triggers(cfg)]
    items: list[Item] = []
    uncaptioned: list[Path] = []
    triggered: list[Path] = []
    unread: list[Path] = []  # pictures of a type that is not read (.heic, .tif ...)
    doubles: list[Path] = []  # the .jfif and .jpe originals of its pictures
    n_images = n_videos = n_fallback = 0
    fallback = str(cfg.reg_caption or "").strip()  # for a picture with no caption of its own
    control_dirs = [(root / s.control_dir).resolve() for s in cfg.dataset_specs()
                    if s.control_dir and Path(s.path).resolve() == root.resolve()
                    and (root / s.control_dir).resolve() != root.resolve()
                    and (root / s.control_dir).resolve().is_relative_to(root.resolve())]
    files = sorted(root.rglob("*"))
    aside = originals(files)
    for p in files:
        if skipped(p, root) or any(p.resolve().is_relative_to(d) for d in control_dirs):
            continue
        if p.suffix.lower() in VIDEO_EXTS:
            n_videos += 1
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            if p.suffix.lower() in UNREAD_EXTS and p.is_file():
                unread.append(p)
            continue
        if p in aside:
            doubles.append(p)
            continue
        try:
            w, h, transparent, colour = scan_header(p)
        except Exception as e:  # noqa: BLE001
            log.warning("Skipping unreadable regularisation image %s: %s", p, e)
            continue
        if not _reg_caption(p, cfg, arch):
            if not fallback:
                uncaptioned.append(p)
                continue
            caption = arch.add_trigger(fallback, "")  # as a plain caption read from a .txt file is wrapped
            n_fallback += 1
        else:
            caption = read_caption(p, cfg, "")
            if any(t in caption.lower() for t in triggers):
                triggered.append(p)
        if colour is None:
            colour = file_colour_tag(p)
        n_images += 1
        seen: set[tuple[int, int]] = set()
        for side in sides:
            bw, bh = bucket_size(w, h, cfg, side)
            if (bw, bh) in seen:
                continue
            seen.add((bw, bh))
            stem = _hash(latent_key(p, transparent, colour)) + f"_{bw}x{bh}"
            items.append(Item(
                image=p, caption=caption, width=bw, height=bh,
                latent_path=cache / "latents" / f"{stem}{tag}.safetensors",
                latent_flip_path=(cache / "latents" / f"{stem}_flip{tag}.safetensors") if cfg.flip_augment else None,
                text_path=text_cache_path(cfg, caption), region_path=None, side=side, repeats=1, dataset=str(root),
                loss_scale=float(cfg.reg_weight), reg=True))
    if uncaptioned:
        raise ValueError(f"{len(uncaptioned)} regularisation picture(s) in {root} have no caption: {_named(uncaptioned)}. "
                         "Every regularisation picture needs a caption that describes it (and does not use the "
                         "trigger word); caption them, move them out of the folder, or set reg_caption to one caption "
                         "for all of them, e.g. \"a woman\"")
    left = left_out_note([*unread, *(it.image for it in items)]) if unread else ""
    if not n_images:
        raise ValueError(f"No images found in the regularisation folder {root}" + (f": {left}" if left else ""))
    if left:
        log.warning("Regularisation folder %s: %s", root, left)
    if doubles:
        log.info("Regularisation folder %s: %s", root, originals_note(doubles))
    shared = shared_caption_note((it.image for it in items), lambda p: arch.caption_file(p, cfg))
    if shared:
        log.warning("Regularisation folder %s: %s", root, shared)
    if triggered:
        log.warning("Regularisation: %d caption(s) use a trigger word of this run (%s): those pictures teach the "
                    "trigger what they show. Take the word out of their captions", len(triggered), _named(triggered))
    if n_fallback and any(t in fallback.lower() for t in triggers):
        log.warning("Regularisation: reg_caption (%r) uses a trigger word of this run, and %d picture(s) take it: they "
                    "teach the trigger what they show. Take the word out of reg_caption", fallback, n_fallback)
    if n_fallback:
        log.info("Regularisation: %d of %d picture(s) have no caption of their own and use reg_caption: %s",
                 n_fallback, n_images, fallback)
    if n_videos:
        log.info("Regularisation folder %s: %d video file(s) left out (its pictures only)", root, n_videos)
    if ignoremask.any_masks(root):
        log.warning("Regularisation folder %s: some of its pictures have ignored areas, which are not used for "
                    "regularisation pictures: they train whole", root)
    return items


def quota_parts(sizes: dict, subject: int, per_epoch: int) -> tuple[dict, dict, int]:
    """(whole, fractions, extra): the whole part of each bucket's share of the epoch's count, the fractional part of
    each share, and how many leftover places (the fractions add up to it) the epoch still has to give out.
    sizes: {bucket: its pictures}; subject: the subject pictures an epoch trains (repeats counted); per_epoch: -1 =
    as many as `subject`, 0 = all of them, N = that many; never more than there are."""
    total = sum(sizes.values())
    want = total if per_epoch == 0 else min(total, max(0, subject if per_epoch < 0 else per_epoch))
    if want >= total:
        return dict(sizes), {k: 0.0 for k in sizes}, 0
    raw = {k: want * n / total for k, n in sizes.items()}
    whole = {k: int(v) for k, v in raw.items()}
    return whole, {k: raw[k] - whole[k] for k in sizes}, want - sum(whole.values())


def draw_quota(whole: dict, fractions: dict, extra: int, rng: random.Random) -> dict:
    """One epoch's quotas: every bucket keeps its whole part and the `extra` leftover places go to buckets by a
    systematic draw over the fractional parts (each fraction is below 1, so a bucket gets at most one), so over many
    epochs each bucket gets its fair share and the epoch's total stays the same."""
    quota = dict(whole)
    total = sum(fractions.values())
    if extra <= 0 or total <= 0:
        return quota
    step = total / extra
    pos, cum, given = rng.random() * step, 0.0, 0
    for k, f in fractions.items():
        cum += f
        if pos < cum and given < extra and f > 0:
            quota[k] += 1
            given += 1
            pos += step
    for k in sorted(fractions, key=lambda k: fractions[k], reverse=True):  # floating-point shortfall at the end
        if given >= extra:
            break
        if quota[k] == whole[k] and fractions[k] > 0:
            quota[k] += 1
            given += 1
    return quota


def reg_quotas(sizes: dict, subject: int, per_epoch: int) -> dict:
    """How many regularisation pictures each size bucket gives an epoch, as one fixed split: each bucket its whole
    part, the leftover places to the largest remainders (so the shares add up to the count). The batcher itself
    draws those leftover places anew each epoch (draw_quota), so a bucket worth under one picture still trains."""
    whole, fractions, extra = quota_parts(sizes, subject, per_epoch)
    for k in sorted(sizes, key=lambda k: fractions[k], reverse=True)[:extra]:
        whole[k] += 1
    return whole


def _clip_item(p: Path, cfg: TrainConfig, spec, root: Path, cache: Path, tag: str, frames: int, arch) -> Item | None:
    """One video file as a training clip of `frames` frames (None when it cannot be read). The caption sits beside it
    as for a picture; a family whose captions carry the clip's length (PAN 2) has it wrapped here, ahead of the text
    cache."""
    from . import clips
    from .regions import _file_key

    try:
        w, h, n_frames, fps = clips.video_info(p)
    except Exception as e:  # noqa: BLE001
        log.warning("Skipping unreadable video %s: %s", p, e)
        return None
    side = int(cfg.video_resolution or 0) or cfg.dataset_sides(spec)[0]
    bw, bh = bucket_size(w, h, cfg, side)
    caption = arch.render_prompt(read_caption(p, cfg, spec.trigger or cfg.trigger_word), frames)
    key = _file_key(p) + f"|clip{frames}:{cfg.train_video_mode}:{arch.video_fps:g}"
    side_file = getattr(arch, "audio_in_latent_file", True) is False
    # (MiniMax H3 at audio_loss_weight 0: a silent clip, as before its sound training; LTX still caches the sound)
    hears = getattr(arch, "trains_audio", False) and not (side_file and float(cfg.audio_loss_weight) <= 0)
    window = clip_audio_window(p, n_frames, fps, frames, cfg, arch) if hears else None
    if window is not None and not side_file:  # LTX: another cache file (the plain one holds no audio latents)
        key += f"|audio{window[0]:g}+{window[1]:g}"
    stem = _hash(key) + f"_{bw}x{bh}"
    audio_path = None
    if window is not None and side_file:  # MiniMax H3: the video latents stay where they were; the sound beside them
        audio_path = cache / "latents" / f"{stem}_snd{window[0]:g}+{window[1]:g}{tag}.safetensors"
    return Item(
        image=p, caption=caption, width=bw, height=bh,
        latent_path=cache / "latents" / f"{stem}{tag}.safetensors",
        latent_flip_path=(cache / "latents" / f"{stem}_flip{tag}.safetensors") if cfg.flip_augment else None,
        text_path=text_cache_path(cfg, caption), region_path=None, category="clip", side=side,
        repeats=spec.repeats, dataset=str(root), frames=frames, latent_frames=arch.latent_frames(frames),
        has_audio=window is not None, audio_window=window, audio_path=audio_path)


def _add_recordings(items: list, rec_files: list, first_item: int, cfg: TrainConfig, spec, root: Path, cache: Path,
                    tag: str, arch, folders: dict) -> int:
    """The dataset's sound recordings as items (appended to `items`); returns how many. A recording that cannot be read,
    has no sound stream or is under h3.audio.MIN_SECONDS is left out with a warning; one that shares its folder and
    stem with a video clip the dataset trains is left out too (the clip brings its own sound); one longer than the
    longest clip length trains its first 15.083 s, with a warning naming the file and its length."""
    from .h3 import audio as HA
    from .regions import _file_key

    clip_stems = {(it.image.parent, it.image.stem) for it in items[first_item:] if it.frames > 1 and not it.audio_only}
    side = int(cfg.video_resolution or 0) or cfg.dataset_sides(spec)[0]
    made: list[Item] = []
    padded: list[str] = []
    same_stem = 0
    for p, mult, folder in rec_files:
        if (p.parent, p.stem) in clip_stems:
            same_stem += 1
            log.info("Sound recording %s left out: the video clip %s beside it brings its own sound", p.name,
                     next(it.image.name for it in items[first_item:] if it.image.parent == p.parent
                          and it.image.stem == p.stem and it.frames > 1 and not it.audio_only))
            continue
        try:
            seconds = HA.recording_length(p)
        except Exception as e:  # noqa: BLE001
            log.warning("Skipping unreadable sound file %s: %s", p, e)
            continue
        if seconds is None:
            log.warning("Skipping %s: the file holds no sound stream", p)
            continue
        rec = HA.plan_recording(seconds)
        if rec is None:
            log.warning("Skipping %s: %.2f s long, under the %g s a recording needs", p, seconds, HA.MIN_SECONDS)
            continue
        if rec.capped:
            log.warning("Sound recording %s is %.1f s long: only its first %.3f s train (the longest clip is %d "
                        "frames)", p, seconds, rec.frames / 24.0, rec.frames)
        if rec.pad >= 0.0005:
            padded.append(f"{p.name} +{rec.pad:.2f}s")
        caption = arch.render_prompt(read_caption(p, cfg, spec.trigger or cfg.trigger_word), rec.frames)
        stem = _hash(_file_key(p) + f"|rec{rec.frames}") + f"_{HA.RECORDING_SIDE}x{HA.RECORDING_SIDE}"
        path = cache / "latents" / f"{stem}_snd{tag}.safetensors"
        it = Item(
            image=p, caption=caption, width=HA.RECORDING_SIDE, height=HA.RECORDING_SIDE, latent_path=path,
            latent_flip_path=None, text_path=text_cache_path(cfg, caption), region_path=None, category="audio",
            side=side, repeats=spec.repeats * mult, dataset=str(root), repeat_mult=mult, loss_scale=float(spec.weight),
            frames=rec.frames, latent_frames=arch.latent_frames(rec.frames), has_audio=True,
            audio_window=(0.0, float(rec.trained)), audio_path=path, audio_only=True)
        it.audio_seconds = float(rec.trained)
        made.append(it)
        if folder:
            folders.setdefault(folder, [mult, 0])[1] += 1
    items.extend(made)
    if made:
        total = sum(it.audio_seconds for it in made)
        log.info("Sound recordings: %d file%s, %.1f s in all, each a clip of 17n + 5 frames (audio loss only, no "
                 "picture)%s", len(made), "" if len(made) == 1 else "s", total,
                 "; padded with silence: " + ", ".join(padded[:12]) + (f" and {len(padded) - 12} more"
                                                                      if len(padded) > 12 else "") if padded else "")
    return len(made)


def has_audio_stream(path: Path) -> bool:
    """Does the video file hold a sound stream (PyAV)? A file PyAV cannot open trains without sound, with a warning
    (silently dropping the sound of a clip that has one would train the wrong thing); a missing PyAV raises, as
    reading the clip's frames needs it too."""
    import av

    try:
        with av.open(str(path)) as c:
            return bool(c.streams.audio)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not read the sound track of %s (%s): this clip trains without sound", path.name, e)
        return False


def clip_audio_window(path: Path, n_frames: int, fps: float, frames: int, cfg: TrainConfig, arch) -> tuple | None:
    """(start s, duration s) of the sound a clip trains with (ltx2.audio.clip_window: the clip's own real-time
    window), or None: no sound stream, or frames picked over the whole video (train_video_mode spread, or a video too
    short for real time), which no sound can follow."""
    from .ltx2.audio import clip_window

    window = clip_window(n_frames, fps, frames, cfg.train_video_mode, target_fps=float(arch.video_fps))
    if window is None or not has_audio_stream(path):
        return None
    return float(window[0]), float(window[1])


def unit_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """8-bit pixels -> float32 in [-1, 1], in place on the one float copy (a clip's is hundreds of MB)."""
    return pixels.float().div_(127.5).sub_(1.0)


def load_clip_fit(path: Path, frames: int, w: int, h: int, cfg: TrainConfig, fps: float,
                  sound: bool = False, raw: bool = False) -> torch.Tensor:
    """A clip's frames resized and centre-cropped to its bucket: [3, F, H, W] in [-1, 1]. sound: the clip trains with
    its sound (has_audio), so its frames must be the real-time ones its audio window was cut for: a video holding
    fewer frames than its header said raises (clips.read_frames exact) instead of being stretched. raw: the 8-bit
    frames as they are, for unit_pixels later (a quarter of the memory while they wait)."""
    from . import clips

    # each frame is fitted as it is decoded: holding every picked frame at source size first cost GBs on 4K clips
    arr = np.stack(clips.read_frames(path, frames, fps, cfg.train_video_mode, transform=lambda im: np.asarray(
        ImageOps.fit(to_rgb(im), (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))),
        exact=sound))  # [F, H, W, 3]
    clip = torch.from_numpy(arr).permute(3, 0, 1, 2)
    return clip if raw else unit_pixels(clip)


def crop_caption(template: str, caption: str, cfg: TrainConfig, trigger: str | None = None) -> str:
    """The caption of a face or bust crop from its template. trigger: the picture's word (None: the run's)."""
    trigger = cfg.trigger_word if trigger is None else trigger
    raw = caption
    if trigger and raw.startswith(trigger):
        raw = raw[len(trigger):].lstrip(", ").strip()
    return template.format(caption=caption, raw=raw, trigger=trigger).strip()


def item_crop_caption(template: str, caption: str, cfg: TrainConfig, trigger: str | None = None) -> str:
    """A crop's caption: the template around its picture's caption. A structured (JSON) caption takes it in the field
    that describes the picture (Arch.rewrite_caption), so it stays the JSON the model was trained on. A template that
    names neither {caption} nor {raw} replaces the caption, whatever its form."""
    if not any(name in ("caption", "raw") for _, name, _, _ in Formatter().parse(template or "")):
        return crop_caption(template, caption, cfg, trigger)
    return get_arch(cfg).rewrite_caption(caption, lambda text: crop_caption(template, text, cfg, trigger))


def augment_items(items: list[Item], cfg: TrainConfig, analysis: dict[str, dict]) -> list[Item]:
    """Add face / bust crop items for images with a detected face (crop_augment = face | face+bust).

    Boxes are squares in source pixels around the face box, clamped into the image; items reuse the normal
    latent/text/region caches with their own stems and captions from the templates."""
    from .regions import face_fraction

    mode = (cfg.crop_augment or "none").lower()
    if mode == "none":
        return items
    out = list(items)
    added = {"face_crop": 0, "bust_crop": 0}
    covered = 0  # crops with too little left beside the ignored areas
    for it in items:
        if it.category != "image" or it.ref is not None:
            continue
        rec = analysis.get(str(it.image.resolve()))
        if not rec or not rec.get("bbox") or rec.get("det", 0.0) < 0.5:
            continue
        W, H = rec["W"], rec["H"]
        x0, y0, x1, y1 = rec["bbox"]
        fw, fh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side0 = max(fw, fh)
        frac = face_fraction(rec)
        plans = []
        if frac <= cfg.crop_skip_face_frac:
            plans.append(("face_crop", cfg.crop_face_scale, cy, cfg.crop_face_caption))
        if mode == "face+bust":
            plans.append(("bust_crop", cfg.crop_bust_scale, cy + 0.75 * side0, cfg.crop_bust_caption))
        for category, scale, center_y, template in plans:
            side = scale * side0
            side = min(side, W, H)
            min_px = cfg.crop_augment_min_px or it.side or cfg.resolution  # upscaled crops teach blurry faces: skip
            if side < min_px:
                continue
            bx0, by0 = cx - side / 2, center_y - side / 2
            bx0 = min(max(0.0, bx0), W - side)
            by0 = min(max(0.0, by0), H - side)
            box = (int(round(bx0)), int(round(by0)), int(round(bx0 + side)), int(round(by0 + side)))
            if (box[2] - box[0]) * (box[3] - box[1]) > cfg.crop_skip_cover * W * H:
                continue
            bw, bh = bucket_size(box[2] - box[0], box[3] - box[1], cfg, it.side or None)
            ignore = getattr(it, "ignore_mask", None)
            if ignore is not None:
                share = ignore.ignored_in(box)
                if share > 1 - ignoremask.CROP_LEAST or not bool(ignore_cells(ignore, bw, bh, box).any()):
                    covered += 1
                    continue
                if share <= 0:  # (nothing is painted inside it: a crop like any other)
                    ignore = None
            word = picture_trigger(cfg, it)
            caption = item_crop_caption(template, it.caption, cfg, word)
            alts = []  # caption_lines: the picture's other lines, each in the crop's template
            for c in getattr(it, "alt_captions", None) or []:
                c = item_crop_caption(template, c, cfg, word)
                if c != caption and c not in alts:
                    alts.append(c)
            stem = _hash(f"{latent_key(it.image)}|crop{box[0]},{box[1]},{box[2]},{box[3]}") + f"_{bw}x{bh}"
            tag = get_arch(cfg).latent_tag
            cache = it.latent_path.parent.parent  # the source image's dataset cache
            out.append(Item(
                image=it.image, caption=caption, width=bw, height=bh,
                latent_path=cache / "latents" / f"{stem}{tag}.safetensors",
                latent_flip_path=(cache / "latents" / f"{stem}_flip{tag}.safetensors") if cfg.flip_augment else None,
                text_path=text_cache_path(cfg, caption),
                src_box=box, category=category,
                region_path=cache / "regions" / f"{stem}_regions.safetensors",
                side=it.side, repeats=it.repeats, dataset=it.dataset, repeat_mult=it.repeat_mult,
                loss_scale=it.loss_scale, alt_captions=alts, alt_text_paths=[text_cache_path(cfg, c) for c in alts],
                ignore_mask=ignore, trigger=it.trigger,
            ))
            added[category] += 1
    log.info("Crop augmentation: +%d face crops, +%d bust crops (%d items total)", added["face_crop"],
             added["bust_crop"], len(out))
    if covered:
        log.info("Crop augmentation: %d crops left out, as more than half of each is ignored", covered)
    return out


def empty_text_path(cfg: TrainConfig) -> Path:
    """The cached embedding of the empty prompt (FIBO 2.0's null caption)."""
    return text_cache_path(cfg, get_arch(cfg).empty_prompt)


def dropout_prompt(cfg: TrainConfig, trigger: str | None = None) -> str:
    """What caption dropout trains on: the trigger word alone (caption_dropout_keep_trigger, so the trigger by itself
    summons the subject, the way the LoRA is prompted), else the empty prompt. trigger: the picture's word (None: the
    run's)."""
    arch = get_arch(cfg)
    trigger = cfg.trigger_word if trigger is None else trigger
    if cfg.caption_dropout_keep_trigger and trigger:
        return arch.add_trigger(arch.empty_prompt, trigger)  # FIBO: into the null caption's short_description
    return arch.empty_prompt


def dropout_text_path(cfg: TrainConfig, trigger: str | None = None) -> Path:
    return text_cache_path(cfg, dropout_prompt(cfg, trigger))


def keeps_caption(it: Item, cfg: TrainConfig) -> bool:
    """A picture whose caption is never dropped, because the trigger word alone would teach the word something else: a
    regularisation picture, and LoRA Isolation's side-by-side picture (half of it is a stranger)."""
    return it.reg or (it.category == "pair" and cfg.caption_dropout_keep_trigger and bool(picture_trigger(cfg, it)))


def dropout_texts(items: list[Item], cfg: TrainConfig) -> dict[Path, str]:
    """{cache path: text} of what these pictures' dropped captions train on, beside the run's own (dropout_prompt(cfg)):
    each dataset's trigger, LoRA Isolation's joined words. Empty when every picture has the run's word."""
    if not cfg.caption_dropout_keep_trigger:
        return {}
    words = {picture_trigger(cfg, it) for it in items if not keeps_caption(it, cfg)} - {cfg.trigger_word}
    return {text_cache_path(cfg, text): text for text in (dropout_prompt(cfg, w) for w in sorted(words))}


# ---------------------------------------------------------------- caching


def save_cache(tensors: dict, path: Path, source, metadata: dict | None = None) -> None:
    """save_safetensors() for a cache file, refused when a tensor holds a NaN or an infinity (after musubi-tuner). Every
    step that trained on such a file would be left out, for the whole run and every later one, while the log spoke of
    the learning rate. source: what the file is made from, for the error (a picture's path, or a function saying it)."""
    for name, t in tensors.items():
        if not bool(torch.isfinite(t).all()):
            made_from = source() if callable(source) else source
            raise ValueError(f"The {name} cache of {made_from} was not saved: it holds NaN or infinite values, which "
                             "would spoil every step that trains on it. Start again; if it comes back for this file "
                             "alone, take it out or replace it, and if it comes back for others too, the VAE or text "
                             "encoder file (or its precision) is the cause")
    save_safetensors(tensors, path, metadata=metadata)


def condition_path(latent_path: Path) -> Path:
    """Where an image-to-video family (Wan 2.2 I2V-A14B, Arch.i2v) caches a latent's first-frame condition: a file of
    its own beside it, <latent stem>_i2vcond.safetensors (key "condition": [20, T, h, w], a picture [20, h, w]). The
    flipped latent has its own. Never a slice of the clip's latent: the condition encodes the first frame alone."""
    p = Path(latent_path)
    return p.with_name(p.name[: -len(".safetensors")] + "_i2vcond.safetensors")


def wants_condition(arch) -> bool:
    return bool(getattr(arch, "i2v", False))


def conditions_missing(it: Item, cfg: TrainConfig, arch=None) -> bool:
    """An I2V family's item whose cached condition (or its flipped one) is not there yet."""
    if not wants_condition(arch if arch is not None else get_arch(cfg)):
        return False
    paths = [it.latent_path] + ([it.latent_flip_path] if it.latent_flip_path else [])
    return any(not condition_path(p).exists() for p in paths)


def wants_features(arch, cfg: TrainConfig) -> bool:
    """The run's loss reads features of the real pictures (Ostris MGIT's decoded-picture loss), cached beside their
    latents."""
    wants = getattr(arch, "wants_features", None)  # (a stand-in arch has none)
    return bool(wants(cfg)) if wants is not None else False


def features_missing(it: Item, cfg: TrainConfig, arch=None) -> bool:
    """An item whose cached picture features (or its flipped picture's) are not there yet, in a run that reads them."""
    arch = arch if arch is not None else get_arch(cfg)
    if not wants_features(arch, cfg):
        return False
    paths = [it.latent_path] + ([it.latent_flip_path] if it.latent_flip_path else [])
    return any(not arch.feature_path(p).exists() for p in paths)


LATENT_STAMP = "made_by{tag}.txt"  # in a latents folder: Arch.latent_fingerprint of what made its <tag> latents


def drop_other_latents(items: list[Item], tag: str, fingerprint: str) -> int:
    """Every latents folder these items use holds latents of one encoder only, for a family whose encoder ships inside
    its checkpoint (Ostris MGIT's image tokenizer: the same picture is other codes to another one, and training on those
    would run without an error and teach nonsense). A folder whose stamp names another encoder, or holds such latents
    and no stamp, loses them (the cache alone: <stem><tag>.safetensors), and the caching makes them again. The whole
    folder is cleared, not these items' files: another resolution's old latents must not pass for new ones later. The
    stamp is written last, so an interrupted run finds the rest still to clear. Returns the files removed."""
    removed = 0
    for folder in sorted({it.latent_path.parent for it in items}):
        stamp = folder / LATENT_STAMP.format(tag=tag)
        try:
            made_by = stamp.read_text(encoding="utf-8").strip()
        except OSError:
            made_by = ""
        if made_by == fingerprint:
            continue
        old = sorted(folder.glob(f"*{tag}.safetensors")) if folder.is_dir() else []
        if old:
            log.warning("Dataset cache %s: its %d cached pictures were encoded by another image tokenizer (%s, this "
                        "model's is %s): they are encoded again", folder, len(old), made_by or "not recorded",
                        fingerprint)
        for p in old:
            p.unlink(missing_ok=True)
        removed += len(old)
        folder.mkdir(parents=True, exist_ok=True)
        with writing(stamp) as tmp:
            Path(tmp).write_text(fingerprint + "\n", encoding="utf-8")
    return removed


def small_missing(it: Item) -> bool:
    """An item whose small latent (or its flipped one; high_noise_downscale) is not cached yet."""
    from .high_noise import small_missing as missing

    return missing(it)


def audio_missing(it: Item) -> bool:
    """A clip whose sound sits in a side file of its own (MiniMax H3) and that file is not there yet."""
    return it.audio_path is not None and it.audio_path != it.latent_path and not it.audio_path.exists()


def video_missing(it: Item, cfg: TrainConfig, arch=None) -> bool:
    """Does the item's picture side need encoding (a sound recording has none)?"""
    if it.audio_only:
        return False
    return bool(cfg.recache or not it.latent_path.exists()
                or (it.latent_flip_path and not it.latent_flip_path.exists())
                or (it.ref_latent_path and not it.ref_latent_path.exists())
                or small_missing(it)
                or conditions_missing(it, cfg, arch if arch is not None else get_arch(cfg))
                or features_missing(it, cfg, arch))


def latents_todo(items: list[Item], cfg: TrainConfig) -> list[Item]:
    arch = get_arch(cfg)
    return [it for it in items if cfg.recache or not it.latent_path.exists()
            or (it.latent_flip_path and not it.latent_flip_path.exists())
            or (it.ref_latent_path and not it.ref_latent_path.exists()) or small_missing(it)
            or conditions_missing(it, cfg, arch) or audio_missing(it) or features_missing(it, cfg, arch)]


def cache_latents(items: list[Item], cfg: TrainConfig, vae, progress=None, vaes: list | None = None) -> None:
    """Encode and save the latents still missing. `vaes` (one VAE per GPU) splits the images across GPUs."""
    from .multigpu import run_queue

    arch = get_arch(cfg)
    encode_images = arch.encode_images
    todo = latents_todo(items, cfg)
    workers = [(v, v.device) for v in (vaes or [vae])]
    log.info("Caching latents: %d of %d images need encoding%s", len(todo), len(items),
             f" (split across {', '.join(str(d) for _, d in workers)})" if len(workers) > 1 else "")

    pictures = UprightPictures(it.image for it in todo if it.frames <= 1 and not it.audio_only)

    def prepare(it):
        if it.audio_only or not video_missing(it, cfg, arch):  # a recording has no picture; a clip may need its sound only
            return None
        if it.frames > 1:  # a video clip: [3, F, H, W], 8 bit while it waits in the queue
            return load_clip_fit(it.image, it.frames, it.width, it.height, cfg, arch.video_fps,
                                 sound=bool(getattr(it, "has_audio", False)), raw=True)
        img = load_named_fit(it.image, it.width, it.height, it.src_box, pictures)
        return unit_pixels(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1))

    def enc(v, t):
        """[3, H, W] or a clip [3, F, H, W] -> its latents on the CPU."""
        return (arch.encode_video if t.ndim == 4 else encode_images)(v, t.unsqueeze(0))[0].cpu()

    # the next pictures are decoded and resized on CPU threads while the VAE encodes this one
    prefetch = LatentPrefetch(todo, prepare, ahead=PREFETCH_AHEAD + len(workers))

    i2v = wants_condition(arch)

    def condition(v, t, path, source):
        """An I2V family: the first-frame condition of [3, H, W] or a clip's [3, F, H, W] (its first frame; a picture is
        its own start picture), saved beside the latent (condition_path)."""
        first = t[:, 0] if t.ndim == 4 else t
        frames = t.shape[1] if t.ndim == 4 else 1
        cond = arch.condition_latent(v, first.unsqueeze(0), frames, t.shape[-2], t.shape[-1])[0].float().cpu()
        if t.ndim == 3:
            cond = cond.squeeze(1)  # a picture: [20, h, w], as its latent is [16, h, w]
        save_cache({"condition": cond.contiguous()}, condition_path(path), source)

    # a family whose loss reads the real picture's features: one extractor per GPU, only for the length of the caching
    feats = wants_features(arch, cfg)
    extractors = {}
    if feats and any(cfg.recache or features_missing(it, cfg, arch) for it in todo):
        extractors = {str(d): arch.feature_extractor(cfg, d) for _, d in workers}

    def features(worker, t, path, source):
        """The picture's features beside its latent (Arch.feature_path), for the loss to compare the decoded guess
        with."""
        got = extractors[str(worker[1])](t.unsqueeze(0))[0]
        save_cache({"features": got.cpu().contiguous()}, arch.feature_path(path), source)

    @torch.no_grad()
    def encode(worker, i):
        v = worker[0]
        it = todo[i]
        t = prefetch.get(i)
        if t is not None and t.dtype is torch.uint8:
            t = unit_pixels(t)
        if it.audio_only:  # a sound recording: its audio rows alone (no picture, no flip)
            save_cache({"audio": encode_recording_audio(it, v, arch).contiguous()}, it.latent_path, it.image)
            return
        if t is not None:  # (None: only the clip's sound is missing: the video latents stay as they are)
            wrote = cfg.recache or not it.latent_path.exists()
            if wrote:  # (picked for its missing flip latent alone: keep the plain one)
                lat = enc(v, t)
                tensors = {"latent": lat.contiguous()}
                if getattr(it, "has_audio", False) and it.audio_path is None:  # LTX: its sound, beside the video
                    tensors["audio"] = encode_clip_audio(it, v, arch).contiguous()  # latents (load_batch reads it here)
                save_cache(tensors, it.latent_path, it.image)
            # an I2V condition is encoded with its latent every time that one is (a new source must not keep an old
            # start picture), and alone when only it is missing (a T2V cache of the same latents has none)
            if i2v and (wrote or not condition_path(it.latent_path).exists()):
                condition(v, t, it.latent_path, it.image)
            # (a picture's features do not depend on what made its latent: only a missing file is written)
            if feats and (cfg.recache or not arch.feature_path(it.latent_path).exists()):
                features(worker, t, it.latent_path, it.image)
            if it.latent_flip_path:
                wrote_flip = cfg.recache or not it.latent_flip_path.exists() or not (i2v or feats)
                if wrote_flip:  # (re-encoded as before for the others)
                    lat_f = enc(v, t.flip(-1))
                    save_cache({"latent": lat_f.contiguous()}, it.latent_flip_path, it.image)
                if i2v and (wrote_flip or not condition_path(it.latent_flip_path).exists()):
                    condition(v, t.flip(-1), it.latent_flip_path, it.image)
                if feats and (cfg.recache or not arch.feature_path(it.latent_flip_path).exists()):
                    features(worker, t.flip(-1), it.latent_flip_path, it.image)
            if it.small_latent_path is not None:  # high_noise_downscale: the picture scaled down in pixel space, encoded
                from .high_noise import downscale_pixels  # (a missing flipped one alone is made too)

                for path, flip in ((it.small_latent_path, False), (it.small_latent_flip_path, True)):
                    if path is not None and (cfg.recache or not path.exists()):
                        small = downscale_pixels(t.flip(-1) if flip else t, it.small_width, it.small_height)
                        save_cache({"latent": enc(v, small).contiguous()}, path, it.image)
            if it.ref_latent_path and (cfg.recache or not it.ref_latent_path.exists()):
                img = load_named_fit(it.ref, it.width, it.height)
                ref_tensor = unit_pixels(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1))
                save_cache({"latent": enc(v, ref_tensor).contiguous()}, it.ref_latent_path, it.ref)
        if it.audio_path is not None and (cfg.recache or not it.audio_path.exists()):
            # MiniMax H3: the clip's sound beside its video latents (written last: the video side is whole when it is there)
            save_cache({"audio": encode_clip_audio(it, v, arch).contiguous()}, it.audio_path, it.image)

    count = [0]

    def done(i, it, _):
        count[0] += 1
        if progress:
            progress(count[0], len(todo))

    try:
        run_queue(workers, list(range(len(todo))), encode, on_done=done)
    finally:
        prefetch.close()


def encode_clip_audio(it: Item, vae, arch) -> torch.Tensor:
    """A clip's sound over its audio_window, encoded: [t, 128] audio latents, t = the window's audio latent frames.
    Raises when the file's sound stream is gone (has_audio was read from it when the dataset was scanned)."""
    from .ltx2.audio import read_clip_audio

    start, duration = it.audio_window
    rate = int(getattr(arch, "audio_read_rate", 16000))
    wave = read_clip_audio(it.image, start, duration) if rate == 16000 else read_clip_audio(
        it.image, start, duration, sample_rate=rate)
    if wave is None:
        raise ValueError(f"{it.image} has no sound stream any more (it had one when the dataset was scanned): "
                         "start the run again")
    return arch.encode_audio(vae, wave, arch.audio_latents(getattr(it, "frames", 0), duration)).float().cpu()


def encode_recording_audio(it: Item, vae, arch) -> torch.Tensor:
    """A sound recording's audio rows [2 * A, 32]: the file read at the audio VAE's rate, the part that trains (its
    audio_window), cut or zero-padded to the item's length and encoded. Digital silence is refused by name."""
    from .h3 import audio as HA

    wave = HA.read_recording(it.image)
    wave = wave[:, :int(round(float(it.audio_window[1]) * HA.RATE))]
    HA.check_not_silent(wave, it.image.name)
    return arch.encode_audio(vae, wave, arch.audio_latents(it.frames)).float().cpu()


PREFETCH_AHEAD = 2  # pictures prepared ahead of the encoders, plus one per encoder


class LatentPrefetch:
    """`fn(items[i])` run a few items ahead on a small thread pool: get(i) returns item i's result (waiting for it
    if needed) and queues the next ones up to `ahead` past i. The encoders take items roughly in order (several GPUs
    pull from one queue), so a window past the latest request covers them all."""

    def __init__(self, items: list, fn, ahead: int = 3, threads: int = 2):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self.items, self.fn, self.ahead = items, fn, max(1, int(ahead))
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="latent-prep")
        self.futures: dict = {}
        self.next = 0  # the first item not queued yet
        self.lock = threading.Lock()

    def get(self, i: int):
        with self.lock:
            while self.next < min(len(self.items), i + 1 + self.ahead):
                self.futures[self.next] = self.pool.submit(self.fn, self.items[self.next])
                self.next += 1
            fut = self.futures.pop(i, None)
        if fut is None:  # asked twice or out of the window: prepared here
            return self.fn(self.items[i])
        return fut.result()

    def close(self) -> None:
        with self.lock:
            for fut in self.futures.values():
                fut.cancel()
            self.futures.clear()
        self.pool.shutdown(wait=True)


def text_jobs(items: list[Item], cfg: TrainConfig, extra_prompts: list[str] | None = None) -> tuple[dict, int]:
    """(cache path -> text for every prompt still missing, total prompt count)."""
    jobs: dict[Path, tuple] = {}
    for it in items:
        ref_job = (it.ref, it.width, it.height) if it.ref else None
        jobs.setdefault(it.text_path, (it.caption, ref_job))
        for c, tp in zip(it.alt_captions, it.alt_text_paths):  # caption_lines: its other lines
            jobs.setdefault(tp, (c, ref_job))
        if it.dop_text_path is not None and it.dop_caption is not None:  # LoRA Isolation's trigger-free captions
            jobs.setdefault(it.dop_text_path, (it.dop_caption, None))
    jobs.setdefault(dropout_text_path(cfg), (dropout_prompt(cfg), None))
    for tp, text in dropout_texts(items, cfg).items():
        jobs.setdefault(tp, (text, None))
    for p in extra_prompts or []:
        jobs.setdefault(text_cache_path(cfg, p), (p, None))
    return {k: v for k, v in jobs.items() if cfg.recache or not k.exists()}, len(jobs)


TEXT_BATCH = 16  # prompts per text-encoder forward when caching: one at a time leaves a big encoder launch-bound
TEXT_BATCH_CHARS = 16000  # at most this many padded caption characters per forward (~4k tokens): long captions batch less


def text_batches(jobs: list[tuple[Path, str]], size: int = TEXT_BATCH,
                 max_chars: int = TEXT_BATCH_CHARS) -> list[list[tuple[Path, str]]]:
    """(path, text) jobs grouped for batched encoding: sorted by length, so a batch (right-padded to its longest
    prompt) pads little, and cut at `size` prompts or `max_chars` padded characters, whichever comes first."""
    out: list[list[tuple[Path, str]]] = []
    cur: list[tuple[Path, str]] = []
    for job in sorted(jobs, key=lambda j: len(j[1])):
        if cur and (len(cur) >= size or (len(cur) + 1) * (len(job[1]) + 1) > max_chars):
            out.append(cur)
            cur = []
        cur.append(job)
    if cur:
        out.append(cur)
    return out


def cache_text(items: list[Item], cfg: TrainConfig, text_encoder, tokenizer,
               extra_prompts: list[str] | None = None, progress=None, encoders: list | None = None,
               max_prompts: int | None = None, encode_fn=None, encode_batch_fn=None,
               batch_size: int = TEXT_BATCH) -> None:
    """Encode and save the missing prompt embeddings. `encoders` is a list of (text_encoder, tokenizer, device),
    one per GPU, to split the prompts across GPUs (each needs its own tokenizer: fast tokenizers are not
    thread-safe). `max_prompts` encodes only the first N missing prompts (a timing probe). `encode_batch_fn` is the
    architecture's encode_prompts(text_encoder, tokenizer, texts, max_length), which encodes up to `batch_size`
    prompts per forward; `encode_fn`, a one-prompt encode_prompt, is used one prompt at a time instead. A batch that
    runs out of GPU memory is halved and retried; progress counts prompts."""
    from .multigpu import run_queue

    if encode_batch_fn is None:
        if encode_fn is not None:
            def encode_batch_fn(te, tok, texts, n, images=None):
                if images is None:
                    return [encode_fn(te, tok, t, n) for t in texts]
                return [encode_fn(te, tok, t, n, image=image) for t, image in zip(texts, images)]
        else:
            encode_batch_fn = get_arch(cfg).encode_prompts

    todo, total = text_jobs(items, cfg, extra_prompts)
    workers = encoders or [(text_encoder, tokenizer, "cpu")]
    if max_prompts is not None:
        log.info("Caching text embeddings: timing the first %d of %d missing prompts", min(max_prompts, len(todo)),
                 len(todo))
        todo = dict(list(todo.items())[:max_prompts])
    else:
        log.info("Caching text embeddings: %d of %d prompts need encoding%s", len(todo), total,
                 f" (split across {', '.join(str(w[2]) for w in workers)})" if len(workers) > 1 else "")

    def source(path, text) -> str:
        """What a text's cache belongs to, for an error: its pictures, else the prompt (a sample's, a probe's)."""
        names = [it.image for it in items if str(path) in it.all_text_paths() or path == it.dop_text_path]
        return f"the caption of {names[0]}" if names else f"the prompt {text[:200]!r}"

    @torch.no_grad()
    def encode(worker, batch):
        try:
            texts = [job[0] for _, job in batch]
            refs = [job[1] for _, job in batch]
            if refs[0] is not None:
                images = [load_named_fit(*ref) for ref in refs]
                embs = encode_batch_fn(worker[0], worker[1], texts, cfg.max_token_length, images=images)
            else:
                embs = encode_batch_fn(worker[0], worker[1], texts, cfg.max_token_length)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            embs = None
        if embs is None:  # outside the except block: inside it the error's traceback still held the failed forward's
            gc.collect()  # hidden states on the GPU, so the halves had less room than the whole batch
            torch.cuda.empty_cache()
            half = len(batch) // 2
            log.info("Text caching: a batch of %d prompts ran out of GPU memory; encoding it in halves", len(batch))
            encode(worker, batch[:half])
            encode(worker, batch[half:])
            return
        for (path, (text, _)), emb in zip(batch, embs):
            save_cache({"embeds": emb.contiguous()}, path, partial(source, path, text),
                       metadata={"prompt": text[:2000]})

    count = [0]

    def done(i, batch, _):
        count[0] += len(batch)
        if progress:
            progress(count[0], len(todo))

    batches = []
    for has_ref in (False, True):
        group = [(p, job) for p, job in todo.items() if (job[1] is not None) == has_ref]
        by_path = dict(group)
        batches.extend([[(p, by_path[p]) for p, _ in batch] for batch in
                        text_batches([(p, job[0]) for p, job in group], size=max(1, int(batch_size)))])
    run_queue([(w, w[2]) for w in workers], batches, lambda w, batch: encode(w[0], batch), on_done=done)


def text_cache_path(cfg: TrainConfig, prompt: str) -> Path:
    """Cached text features of a prompt. Each architecture has its own text encoder, so each has its own suffix.
    MOSS-Image's is "_q35": its single-file mode once read prompts with Krea 2's tokenizer when a Krea 2 folder was in
    models/, and the features cached then (no suffix) must not be reused."""
    arch = cfg.arch_name()
    tag = "_q35" if arch == "moss_image" else f"_{arch}"
    if arch not in ("minimax_h3", "minimax_h3_image"):
        # since 3.18.0 a quantized text encoder runs weight-only, as ComfyUI does (int8 / FP4 activations before, which
        # moved the features a few percent): features cached before are not mixed with new ones. H3's ran so already
        tag += "_wo"
    length = cfg.max_token_length
    if arch == "pan2":  # PAN 2 encodes 1536 tokens at the default 1024 since 3.18.0: its caches cut at 1024 are not
        from .pan2.loading import text_length  # reused (the key names the length encoded)

        length = text_length(length)
    if arch == "wan22_5b":
        length = 512
    if arch == "anima":  # the DiT's 512 text rows, always; the cache holds the LLM adapter's output, so it is tagged by
        length = 512  # the adapter's weights (Anima Turbo's adapter is not Base's: anima.loading.text_cache_tag)
    if arch in ("ltx2", "ltx25"):  # always 1024 Gemma tokens (the connectors' registers need them all)
        length = 1024
    if arch == "ostris_mgit":  # a prompt is cut at 256 of its own tokens, the length the model was trained at: a higher
        length = min(int(length), 256)  # max_token_length changes nothing (mgit.loading.MAX_TOKENS), a lower one cuts
    if arch == "sdxl":
        tag += _sdxl_text_tag(cfg)
    if arch == "anima":
        from .anima.loading import text_cache_tag

        tag += text_cache_tag(cfg)
    if arch == "ostris_mgit":  # the cache holds rows of the checkpoint's own word table, and its releases will differ
        from .mgit.loading import text_cache_tag

        tag += text_cache_tag(cfg)
    if arch not in ("sdxl", "ostris_mgit"):  # (theirs is inside the checkpoint, tagged above)
        tag += _text_encoder_tag(cfg, arch)
    return cfg.resolved_cache_dir() / "text" / f"{_hash(prompt)}_{length}{tag}.safetensors"


def edit_text_cache_path(cfg: TrainConfig, prompt: str, ref: Path, w: int, h: int) -> Path:
    plain = text_cache_path(cfg, prompt)
    return plain.with_name(f"{_hash('edit|' + prompt + '|' + latent_key(ref) + f'|{w}x{h}')}_{plain.name.split('_', 1)[1]}")


def _text_encoder_tag(cfg: TrainConfig, arch: str) -> str:
    """A text encoder file of the user's own (fine-tuned, abliterated) writes other features than the family's: a short
    tag from its path and size, so neither reads the other's cache. "" for the family's encoder, by its download's file
    name: the caches made before this tag stay in use, and a config has one name before and after its downloads."""
    path = cfg.text_encoder_file if cfg.model_source == "files" else ""
    if not path:
        return ""
    files = COMFY_TEXT_ENCODER_FILES.get(arch, {})
    names = files.values() if isinstance(files, dict) else [files.format(quant=q)
                                                            for q in COMFY_TEXT_ENCODER_QUANTS[arch]]
    if re.split(r"[\\/]", path)[-1].lower() in {n.rsplit("/", 1)[-1].lower() for n in names}:
        return ""
    return _file_tag(path)


def _sdxl_text_tag(cfg: TrainConfig) -> str:
    """SDXL's CLIP-L / CLIP-G come from the checkpoint file in files mode, and fine-tunes (Pony, Illustrious) ship their
    own: a short tag from the file's path and size, so a cache made with one checkpoint is not reused with another
    (fine-tunes of one architecture can match in size, so the size alone does not tell them apart). "" for a Hugging
    Face folder (named by model_path, one text encoder per repo as before)."""
    from .sdxl.loading import _checkpoint

    path = _checkpoint(cfg, "text_encoder_file")
    return _file_tag(path) if path else ""


def _file_tag(path: str) -> str:
    try:
        size = Path(path).stat().st_size
    except OSError:
        size = 0
    return "_" + _hash(f"{os.path.normcase(os.path.abspath(path))}|{size}")[:6]


# ---------------------------------------------------------------- batching


class BucketBatcher:
    """Yields batches of Items with identical bucket size (clips batch with clips of their length), shuffled each epoch. An item with repeats N comes up N
    times per epoch (its dataset's repeats).

    Regularisation pictures (Item.reg) are queued apart: an epoch takes reg_per_epoch of them (reg_quotas: each size
    bucket its share), the next ones of a shuffled pass through the bucket, so every picture of the folder comes up
    before any comes up again, and never twice in one epoch. A bucket's share has a whole part and a fraction; the
    leftover places of the fractions are drawn anew each epoch (draw_quota, from a generator seeded by the run's
    seed), so a bucket worth under one picture still comes up, in proportion, over the epochs. They batch with the subject's pictures of their size,
    and the sampling weights (the curriculum, the loss watch's exclusions) never touch them.

    dataset_samples ({dataset folder: N}, N above 0): a dataset's items (repeats counted) come up at most N times per
    epoch, a fresh draw each epoch from the batcher's seeded generator. Each size bucket gives its share of the N (the whole part
    fixed, the leftover places drawn per epoch like the regularisation shares): the epoch's total is always the same."""

    def __init__(self, items: list[Item], batch_size: int, seed: int, reg_per_epoch: int = -1,
                 dataset_samples: dict[str, int] | None = None):
        # `items` is the subject's alone: what reads the queue's pictures (training maps, region sweeps, the
        # curriculum, the crops' weights) never meets a regularisation picture. Those are in reg_items
        self.reg_items = [it for it in items if getattr(it, "reg", False)]
        self.items = [it for it in items if not getattr(it, "reg", False)] if self.reg_items else items
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.buckets: dict[tuple[int, int], list[Item]] = {}
        self.reg_buckets: dict[tuple[int, int], list[Item]] = {}
        for it in items:
            if getattr(it, "reg", False):
                self.reg_buckets.setdefault(bucket_key(it, ref=False), []).append(it)
                continue
            self.buckets.setdefault(bucket_key(it), []).extend([it] * max(1, int(it.repeats or 1)))
        # dataset_samples: per dataset and size bucket, how many of its entries an epoch keeps
        self.cap_quota: dict[tuple, int] = {}
        self._cap_parts: dict[str, tuple[dict, dict, int]] = {}
        self.capped: set[str] = set()
        for ds, n in (dataset_samples or {}).items():
            if int(n or 0) <= 0:
                continue
            sizes = {k: sum(1 for it in v if it.dataset == ds) for k, v in self.buckets.items()}
            sizes = {k: c for k, c in sizes.items() if c}
            if sum(sizes.values()) <= int(n):
                continue  # every item fits: nothing to draw
            self.capped.add(ds)
            self._cap_parts[ds] = quota_parts(sizes, 0, int(n))
            for k, q in reg_quotas(sizes, 0, int(n)).items():
                self.cap_quota[(k, ds)] = q
        self.bucket_sizes = {k: len(v) - sum(sum(1 for it in v if it.dataset == ds) - self.cap_quota[(k, ds)]
                                             for ds in self.capped if (k, ds) in self.cap_quota)
                             for k, v in self.buckets.items()}
        log.info("Buckets: %s", {f"{k[0]}x{k[1]}" + (f"x{k[2]}f" if k[2] > 1 else "") + (" (recordings)" if len(k) > 5 else ""): len(v)
                                 for k, v in self.buckets.items()})
        if self.capped:
            log.info("Per-epoch caps: %s", {ds: f"{sum(q for (k, d), q in self.cap_quota.items() if d == ds)} per epoch"
                                            for ds in sorted(self.capped)})
        self.reg_quota = reg_quotas({k: len(v) for k, v in self.reg_buckets.items()},
                                    sum(self.bucket_sizes.values()), int(reg_per_epoch))
        self._reg_parts = quota_parts({k: len(v) for k, v in self.reg_buckets.items()},
                                      sum(self.bucket_sizes.values()), int(reg_per_epoch))
        # a generator of its own for the leftover places, so the shuffles' stream stays the one it always was
        self._quota_rng = random.Random(f"{seed}:quota")
        self._reg_decks: dict[tuple[int, int], list[Item]] = {}  # the rest of each bucket's current pass
        if self.reg_buckets:
            log.info("Regularisation buckets: %s", {f"{k[0]}x{k[1]}": f"{self.reg_quota[k]} of {len(v)} per epoch"
                                                    for k, v in self.reg_buckets.items()})
        self.weights: dict[str, float] | None = None

    def set_weights(self, weights: dict[str, float] | None) -> None:
        """Per-image sampling weights keyed by item.key; None restores uniform shuffling."""
        self.weights = weights

    def reg_images(self) -> int:
        """Regularisation pictures an epoch trains on."""
        return sum(self.reg_quota.values())

    def carry_reg_pass(self, old: "BucketBatcher | None") -> None:
        """Go on with the pass through the regularisation pictures where the queue this one replaces had got to
        (self-training rebuilds the queue every round): a bucket's pass is taken over when it holds the same
        pictures here. Another resolution stage has other buckets and starts its own; so does a resumed run."""
        for key, deck in (getattr(old, "_reg_decks", None) or {}).items():
            mine = self.reg_buckets.get(key)
            if mine is not None and {id(it) for it in mine} == {id(it) for it in old.reg_buckets.get(key, [])}:
                self._reg_decks[key] = list(deck)

    def batches_per_epoch(self) -> int:
        """Batches one epoch emits (a size bucket's last batch may be partial, so not pictures / batch size): each
        bucket's pictures (repeats and caps counted, with its regularisation share) in batches of batch_size."""
        keys = set(self.bucket_sizes) | {k for k, q in self.reg_quota.items() if q}
        return max(1, sum(-(-(self.bucket_sizes.get(k, 0) + self.reg_quota.get(k, 0)) // self.batch_size)
                          for k in keys))

    def epoch_images(self) -> int:
        """Pictures in one epoch: the subject's (repeats counted) and the epoch's share of regularisation pictures."""
        return sum(self.bucket_sizes.values()) + self.reg_images()

    def samples_per_epoch(self) -> dict[str, float]:
        """{picture (Item.key): how often an epoch brings it}, for the loss watch: once per resolution and repeat, a
        capped dataset's pictures as often as its cap allows on average. The subject's pictures alone; sound
        recordings are left out (the watch never hears of them)."""
        share = {ds: sum(q for (_, d), q in self.cap_quota.items() if d == ds)
                 / sum(1 for v in self.buckets.values() for it in v if it.dataset == ds) for ds in self.capped}
        out: dict[str, float] = {}
        for it in (it for entries in self.buckets.values() for it in entries if not getattr(it, "audio_only", False)):
            out[it.key] = out.get(it.key, 0.0) + share.get(it.dataset, 1.0)
        return out

    def _cap_todo(self, key) -> dict[str, int]:
        """{dataset: entries it gives this bucket per epoch} for the capped datasets with entries in the bucket."""
        return {ds: q for ds in sorted(self.capped) if (q := self.cap_quota.get((key, ds))) is not None}

    def _pick(self, entries: list[Item], n: int) -> list[Item]:
        """n entries of a capped dataset for this epoch: with sampling weights, n systematic draws in proportion to
        them (_resample), else a fresh random subset without repeats. Always exactly n (an all-zero weight set: none)."""
        if self.weights:
            return self._resample(entries, [max(0.0, float(self.weights.get(it.key, 1.0))) for it in entries], n)
        return self.rng.sample(entries, n)

    def _reg_draw(self, key) -> list[Item]:
        """A bucket's regularisation pictures for this epoch: the next ones of its shuffled pass. When the pass runs
        out mid-epoch a new one starts, with the pictures already drawn this epoch at its end (a quota is never more
        than the bucket holds, so none comes up twice in one epoch)."""
        want = self.reg_quota.get(key, 0)
        out: list[Item] = []
        if want <= 0:
            return out
        deck = self._reg_decks.setdefault(key, [])
        while len(out) < want:
            if not deck:
                fresh = self.reg_buckets[key][:]
                self.rng.shuffle(fresh)
                drawn = {id(it) for it in out}
                deck.extend([it for it in fresh if id(it) not in drawn] + [it for it in fresh if id(it) in drawn])
            out.append(deck.pop(0))
        return out

    def _resample(self, group: list[Item], ws: list[float], n: int | None = None) -> list[Item]:
        """n draws (default len(group)) in proportion to the weights, systematically: each item comes up the floor or the ceiling
        of its expected count (independent draws with replacement skip some images every epoch and repeat others,
        even where every weight is equal). Zero weights: never; all zero: an empty bucket."""
        total = sum(ws)
        if total <= 0:
            return []
        n = len(group) if n is None else n
        if n <= 0:  # (a capped dataset's bucket can draw no place this epoch)
            return []
        step = total / n
        pos = self.rng.random() * step
        out, cum = [], 0.0
        for it, w in zip(group, ws):
            cum += w
            while pos < cum and len(out) < n:
                out.append(it)
                pos += step
        last = next(it for it, w in zip(reversed(group), reversed(ws)) if w > 0)
        out += [last] * (n - len(out))  # floating-point shortfall at the very end
        return out

    def _draw_quotas(self) -> None:
        """This epoch's quotas: the whole parts, plus the leftover places drawn by the quota generator."""
        for ds in sorted(self._cap_parts):
            if self._cap_parts[ds][2]:
                for k, q in draw_quota(*self._cap_parts[ds], self._quota_rng).items():
                    self.cap_quota[(k, ds)] = q
        if self.reg_buckets and self._reg_parts[2]:
            self.reg_quota = draw_quota(*self._reg_parts, self._quota_rng)

    def epoch(self):
        batches = []
        self._draw_quotas()
        # the subject's buckets in their own order, then the sizes only regularisation pictures have (none: the
        # shuffles below draw exactly as they did before there was a regularisation dataset)
        for key in list(self.buckets) + [k for k in self.reg_buckets if k not in self.buckets]:
            group = self.buckets.get(key, [])
            todo = self._cap_todo(key)
            capped: list[Item] = []
            if todo:  # each capped dataset's share is drawn (sampling weights inside it), so the cap holds
                capped = [it for ds, q in todo.items() for it in self._pick([x for x in group if x.dataset == ds], q)]
                group = [it for it in group if it.dataset not in todo]
            if self.weights and group:
                group = self._resample(group, [max(0.0, float(self.weights.get(it.key, 1.0))) for it in group])
            else:
                group = group[:]
            group += capped
            if self.reg_buckets:
                group += self._reg_draw(key)
            self.rng.shuffle(group)
            for i in range(0, len(group), self.batch_size):
                batches.append(group[i:i + self.batch_size])
        self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        while True:
            for b in self.epoch():
                yield b


def bucket_key(it: Item, ref: bool | None = None) -> tuple:
    """A batch bucket: the size, the frame count and whether the items carry a reference picture; a clip with its sound
    (has_audio) adds True, so a batch is all with sound or all without (the families without sound keep their keys); a
    sound recording (audio_only) adds a second True: its batches are recordings only, so no batch mixes a picture whose
    video loss trains with one whose does not."""
    key = (it.width, it.height, it.frames, it.ref is not None if ref is None else ref)
    if getattr(it, "audio_only", False):  # a recording batches with recordings of its length alone
        return key + (True, True)
    return key + (True,) if getattr(it, "has_audio", False) else key


_LOSS_MASKS: dict = {}


def pooled_loss_mask(path: Path, bw: int, bh: int) -> torch.Tensor:
    """A loss mask picture fitted to the bucket exactly as the picture is (ImageOps.fit, centred) and averaged into
    16 px cells (regions.CELL): [1, bh // 16, bw // 16] float, 0..1."""
    from .regions import CELL

    key = (str(path), path.stat().st_mtime_ns, bw, bh)
    got = _LOSS_MASKS.get(key)
    if got is None:
        with Image.open(path) as im:
            m = ImageOps.fit(im.convert("L"), (bw, bh), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
        t = torch.from_numpy(np.asarray(m, dtype=np.float32).copy()) / 255.0
        got = torch.nn.functional.avg_pool2d(t[None, None], CELL)[0]
        if len(_LOSS_MASKS) > 512:
            _LOSS_MASKS.clear()
        _LOSS_MASKS[key] = got
    return got


def ignore_cells(mask: ignoremask.Mask, bw: int, bh: int, src_box=None) -> torch.Tensor:
    """ignoremask.pooled, kept: [1, bh // 16, bw // 16], 1 where the photo (or its crop src_box) trains, unmirrored."""
    key = (mask.digest, tuple(src_box) if src_box is not None else None, bw, bh)
    got = _IGNORE_CELLS.get(key)
    if got is None:
        got = ignoremask.pooled(mask, bw, bh, src_box)
        if len(_IGNORE_CELLS) > 4096:  # (a few KB each)
            _IGNORE_CELLS.clear()
        _IGNORE_CELLS[key] = got
    return got


_IGNORE_CELLS: dict = {}


class TrainBatch(list):
    """A batch with ignored areas on its way through the training step: the items, and the loss mask load_batch made for
    the latents it picked. Only load_batch knows which pictures are mirrored this time, and the step (its retries and the
    other GPUs' too) gets the batch alone."""

    def __init__(self, items, loss_mask: torch.Tensor):
        super().__init__(items)
        self.loss_mask = loss_mask


def train_batch(batch: list[Item], loaded) -> list[Item]:
    """The batch to train on: a TrainBatch when a photo of it has ignored areas, else the very same list."""
    if not any(getattr(it, "ignore_mask", None) is not None for it in batch):
        return batch
    return TrainBatch(batch, loaded.loss_mask)


def batch_loss_mask(batch: list[Item], flips: list[bool] | None = None) -> torch.Tensor | None:
    """[B, 1, h, w] loss mask of a batch (ones for an item without one), None when no item has a mask: LoRA Isolation's
    side-by-side pairs (they have no flipped latent, so theirs is never mirrored) and photos with ignored areas. flips:
    per item whether its mirrored latent was picked (load_batch); a TrainBatch carries the finished mask."""
    got = getattr(batch, "loss_mask", None)
    if got is not None:
        return got
    photo = [getattr(it, "ignore_mask", None) for it in batch]
    if not any(getattr(it, "loss_mask", None) for it in batch) and not any(m is not None for m in photo):
        return None
    rows = []
    for i, it in enumerate(batch):
        if photo[i] is not None:
            row = ignore_cells(photo[i], it.width, it.height, it.src_box)
            if flips is None and it.latent_flip_path:  # never guessed: the wrong half of the photo would train
                raise RuntimeError(f"The ignored areas of {it.image} need to know whether the picture is mirrored")
            rows.append(row.flip(-1) if flips is not None and flips[i] else row)
        elif getattr(it, "loss_mask", None):
            rows.append(pooled_loss_mask(it.loss_mask, it.width, it.height))
        else:
            rows.append(torch.ones(1, it.height // 16, it.width // 16))
    return torch.stack(rows)


class LoadedBatch(tuple):
    """(latents, embeds, mask, regions), with the edit batch's reference latents (ref_latents), a batch with sound's
    audio latents [B, t, 128] (LTX) or rows [B, 2 * A, 32] (MiniMax H3) (audio; None for a batch without sound) and an
    image-to-video family's first-frame conditions [B, 20, T, h, w] (pictures [B, 20, h, w]; condition, None for the
    others; Ostris MGIT's picture features [B, patches, dim] ride there too) as attributes. audio_only: the batch is
    sound recordings (its latents are zeros, only the sound's loss trains). small_latents: with load_batch(small=True),
    the batch's small latents [B, C, h', w'] (high_noise_downscale; the same flip as the latents), None when any
    picture of the batch has none."""

    def __new__(cls, values, ref_latents=None, audio=None, condition=None, audio_only=False):
        result = super().__new__(cls, values)
        result.ref_latents = ref_latents
        result.audio = audio
        result.condition = condition
        result.audio_only = audio_only
        result.small_latents = None
        # [B, 1, h, w] (load_batch: LoRA Isolation's pairs, photos with ignored areas), None for a batch without one
        result.loss_mask = None
        return result


def _without_face(rm, it: Item, flipped: bool):
    """The region map of a photo with ignored areas: without its landmarks, which the identity loss alone reads (it
    decodes and scores the whole face, painted parts included), and without its face box when more than half of that is
    ignored, so Keel's face gain does not measure a face that hardly trains."""
    face = rm.face_cells
    if face is not None:
        cells = ignore_cells(it.ignore_mask, it.width, it.height, it.src_box)
        cells = cells.flip(-1) if flipped else cells
        part = cells[0, face[1]:face[3], face[0]:face[2]]
        face = None if part.numel() and float(part.mean()) < 0.5 else face
    return replace(rm, face_cells=face, kps=None)


def _load_cached(path) -> dict:
    """A cache file's tensors; one that is cut short or damaged is named, with what to do about it."""
    try:
        return load_file(str(path))
    except SafetensorError as exc:
        raise ValueError(f"The cache file {path} is damaged ({exc}): delete it and start the run again, or turn on "
                         "recache") from exc


def load_batch(batch: list[Item], cfg: TrainConfig, rng: random.Random, small: bool = False):
    """Returns latents [B,128,h,w], embeds [B,S,4096], mask [B,S], regions (RegionBatch | None). A batch of video clips
    gives latents [B, C, T, h, w] and no regions (the face and region features read pictures).

    Only this function knows whether the flipped latent was picked, so it flips the region map (and mirrors
    its landmarks) to match. small (the training loop, with high_noise_downscale on): also loads each picture's small
    latent, of the same flip, into .small_latents (None when any picture has none: a clip, an edit pair ...)."""
    if batch and any(it.ref is not None for it in batch) and not all(it.ref is not None for it in batch):
        raise ValueError("A batch cannot mix items with and without reference images")
    sound = [bool(getattr(it, "has_audio", False)) for it in batch]
    if any(sound) and not all(sound):
        raise ValueError("A batch cannot mix clips with and without sound")
    only = [bool(getattr(it, "audio_only", False)) for it in batch]
    if any(only) and not all(only):  # (the bucket key keeps them apart: the video loss must never reach a recording)
        raise ValueError("A batch cannot mix sound recordings with pictures or clips")
    from .regions import flip_region_map, load_region_map, uniform_region_map

    arch = get_arch(cfg)
    pad_embeds = arch.pad_embeds

    latents, rows, maps, paths, audio, conds = [], [], [], [], [], []
    flips: list[bool] = []  # per item: its mirrored latent was picked
    smalls: list = []  # high_noise_downscale: the small latents (cleared below when a picture has none)
    want_small = small and float(getattr(cfg, "high_noise_downscale", 0.0) or 0.0) > 0
    i2v = wants_condition(arch)
    feats = wants_features(arch, cfg)
    # (a family whose latent cell is not the region maps' 16 px gets none: LTX-2.3, whose features on them are refused)
    want_regions = (cfg.wants_regions() and not any(it.frames > 1 for it in batch)
                    and getattr(arch, "region_maps", True))
    for it in batch:
        path = it.latent_path
        flipped = False
        if it.latent_flip_path and rng.random() < 0.5:
            path, flipped = it.latent_flip_path, True
        flips.append(flipped)
        cached = _load_cached(path)
        if getattr(it, "audio_only", False):  # a recording: its video side is zeros (the model sizes its rows by it)
            latents.append(torch.zeros(int(getattr(arch, "video_latent_channels", 24)), it.latent_frames,
                                       it.height // 16, it.width // 16))
        else:
            latents.append(cached["latent"])
        if want_small:  # the small twin of the latent picked (the flipped picture has its own)
            spath = (it.small_latent_flip_path if flipped else it.small_latent_path) if it.small_latent_path else None
            if spath is None:
                want_small = False
            elif not spath.exists():
                raise ValueError(f"The small latent of {it.image} is not cached ({spath.name}): start the run again "
                                 "to cache it (high_noise_downscale)")
            else:
                smalls.append(_load_cached(spath)["latent"])
        if i2v:  # the start picture of the latent picked (a flipped latent has its flipped condition)
            cpath = condition_path(path)
            if not cpath.exists():
                raise ValueError(f"The first-frame condition of {it.image} is not cached ({cpath.name}): start the run "
                                 "again to cache it")
            conds.append(_load_cached(cpath)["condition"])
        if feats:  # the real picture's features for the loss, of the latent picked (the flipped picture has its own)
            fpath = arch.feature_path(path)
            if not fpath.exists():
                raise ValueError(f"The cached picture features of {it.image} are missing ({fpath.name}): start the run "
                                 "again to cache them")
            conds.append(_load_cached(fpath)["features"])
        if getattr(it, "audio_only", False):
            if "audio" not in cached:
                raise ValueError(f"The cached sound of {it.image} holds no audio: recache (recache: true)")
            audio.append(cached["audio"])
        elif getattr(it, "has_audio", False) and getattr(it, "audio_path", None) is not None:
            # MiniMax H3: the sound sits beside the video latents, as the clip is unflipped; a mirrored clip swaps its
            # left and right rows (the model pins the two channels to the ends of the picture's width)
            if not it.audio_path.exists():
                raise ValueError(f"The cached sound of {it.image} is missing ({it.audio_path.name}): start the run "
                                 "again to cache it")
            rows_a = _load_cached(it.audio_path)["audio"]
            audio.append(arch.flip_audio(rows_a) if flipped else rows_a)
        elif getattr(it, "has_audio", False):  # the sound is the same either way: kept in the plain file
            stored = cached if not flipped else _load_cached(it.latent_path)
            if "audio" not in stored:
                raise ValueError(f"The cached latents of {it.image} hold no audio: recache (recache: true)")
            audio.append(stored["audio"])
        # (the draw comes before keeps_caption, a pair's too: which pictures drop stays as it was)
        drop = cfg.caption_dropout > 0 and not it.reg and rng.random() < cfg.caption_dropout \
            and not keeps_caption(it, cfg)
        tp = dropout_text_path(cfg, picture_trigger(cfg, it)) if drop else it.text_path
        alts = getattr(it, "alt_text_paths", None)
        if alts and not drop:  # caption_lines: one of the picture's lines, drawn from the run's generator
            tp = rng.choice([it.text_path, *alts])
        rows.append(_load_cached(tp)["embeds"])
        paths.append(tp)
        if want_regions:
            rm = load_region_map(it.region_path) if it.region_path is not None else None
            if rm is None:
                rm = uniform_region_map(it.width, it.height)
            if flipped:
                rm = flip_region_map(rm, it.width)
            if getattr(it, "ignore_mask", None) is not None:
                rm = _without_face(rm, it, flipped)
            maps.append(rm)
    embeds, mask = pad_embeds(rows)
    regions = None
    if want_regions:
        regions = RegionBatch(torch.stack([m.weight for m in maps]), torch.stack([m.prior for m in maps]), maps,
                              [str(p) for p in paths])
    refs = torch.stack([_load_cached(it.ref_latent_path)["latent"] for it in batch]) if batch[0].ref else None
    out = LoadedBatch((torch.stack(latents), embeds, mask, regions), refs, torch.stack(audio) if audio else None,
                      torch.stack(conds) if conds else None, audio_only=bool(batch) and all(only))
    out.loss_mask = batch_loss_mask(batch, flips)
    if regions is not None and any(getattr(it, "ignore_mask", None) is not None for it in batch):
        # (a pair in the batch keeps the prior it always had: its loss_mask is no ignored area)
        regions.trains = torch.stack([m if getattr(it, "ignore_mask", None) is not None else torch.ones_like(m)
                                      for it, m in zip(batch, out.loss_mask)])
    if want_small and len(smalls) == len(batch):
        out.small_latents = torch.stack(smalls)
    return out
