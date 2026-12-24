"""Ignored areas: the parts of a training photo the user painted over, which add nothing to the training loss.

The photo itself is never changed. Its mask is <dataset>/ignore_masks/<the photo's path in the dataset, with its
ending>.mask: a 1-bit PNG of the photo's upright size (ImageOps.exif_transpose), white where the photo trains and black
where it is ignored. The ending keeps masks out of every picture list, those of older versions too, and the folder has no
dot in front because sends skip hidden files. A photo set aside in excluded_by_look has its mask at
ignore_masks/excluded_by_look/<name>.mask by the same rule.

The PNG's text holds the photo's file size and its upright width and height as they were when the areas were painted: a
photo replaced since then would be masked in the wrong places, so its mask is left alone and not used (Outdated).

Used by dataset.py (Item.ignore_mask, the pooled loss mask), lookfilter.py (masks move with their photos) and the
dataset pages. Nothing here is read by a dataset without the folder. The Fleet reads it too (scripts/vast), so what is
imported here is the standard library alone."""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path

FOLDER = "ignore_masks"
EXT = ".mask"
MAX_BYTES = 8 * 1024 * 1024  # of a mask file, and of the PNG a page sends
HEAVY = 0.75  # above this share the rest of the photo trains several times harder per cell: said in the log
CROP_LEAST = 0.5  # a face or bust crop with less than this share of its area left is not made
KEYS = ("rulz-picture-bytes", "rulz-picture-width", "rulz-picture-height")  # the PNG text keys


class MaskError(ValueError):
    """A mask file that cannot be used; the text says why."""


class Outdated(MaskError):
    """The photo was replaced after its areas were painted."""


@dataclass(frozen=True)
class Mask:
    """A mask as it was read at the start: the run keeps the bytes, so painting on while it trains changes nothing."""
    path: Path
    data: bytes
    digest: str
    width: int
    height: int
    ignored: float  # share of the photo that is black, above 0

    def image(self):
        return _open(self.data)

    def ignored_in(self, box) -> float:
        """The ignored share inside a crop (x0, y0, x1, y1) of the upright photo."""
        return ignored_share(self.image().crop(tuple(int(round(v)) for v in box)))


def mask_path(root: Path, rel) -> Path:
    """The mask file of a photo, `rel` its path inside the dataset folder."""
    return Path(root) / FOLDER / (Path(rel).as_posix() + EXT)


def picture_facts(picture: Path) -> tuple[int, int, int]:
    """(file size, upright width, upright height) of a photo."""
    from .dataset import upright_size

    return (Path(picture).stat().st_size, *upright_size(Path(picture)))


def _open(data: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        im.load()
        return im.convert("L")


def ignored_share(im) -> float:
    """Share of a mask picture (L: white trains) that is black."""
    w, h = im.size
    return sum(im.histogram()[:128]) / max(1, w * h)


def check_png(data: bytes, size: tuple[int, int]):
    """The mask painted in a page as an L picture of pure black and white, `size` the photo's upright size. Any kind of
    PNG is taken (a browser canvas can only make a colour one): a pixel is black when it is darker than half grey, a
    see-through one is white. The size is compared before any pixel is unpacked. Raises MaskError."""
    from PIL import Image

    if len(data) > MAX_BYTES:
        raise MaskError(f"The mask is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
            if tuple(im.size) != tuple(size):
                raise MaskError(f"The mask is {im.size[0]} x {im.size[1]} pixels and the picture is {size[0]} x "
                                f"{size[1]}: open the picture again.")
            im.load()
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                im = im.convert("RGBA")
                white = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(white, im)
            grey = im.convert("L")
    except MaskError:
        raise
    except Exception as e:  # noqa: BLE001  (a broken file fails in many ways inside Pillow)
        raise MaskError("The mask is not a PNG picture that can be read.") from e
    return grey.point(lambda v: 255 if v >= 128 else 0)


def encode(im, facts: tuple[int, int, int]) -> bytes:
    """The mask file's bytes: `im` (L, black and white) as a 1-bit PNG with the photo's facts in its text."""
    from PIL import Image, PngImagePlugin

    info = PngImagePlugin.PngInfo()
    for key, value in zip(KEYS, facts):
        info.add_text(key, str(int(value)))
    buf = io.BytesIO()
    im.convert("1", dither=Image.Dither.NONE).save(buf, "PNG", pnginfo=info, optimize=True)
    data = buf.getvalue()
    if len(data) > MAX_BYTES:
        raise MaskError(f"The mask is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    return data


def decode(data: bytes, facts: tuple[int, int, int]):
    """(L picture, ignored share) of a mask file's bytes for a photo with these facts. Raises MaskError, Outdated when
    the file belongs to another version of the photo."""
    from PIL import Image

    if len(data) > MAX_BYTES:
        raise MaskError("the file is too large to be a mask")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
            size, text = im.size, {k: im.info.get(k) for k in KEYS}
            told = tuple(int(text[k]) for k in KEYS) if all(text.values()) else None
            if tuple(size) != tuple(facts[1:]) or (told is not None and told != tuple(facts)):
                raise Outdated("the picture was changed after its areas were painted")
            im.load()
            grey = im.convert("L")
    except MaskError:
        raise
    except Exception as e:  # noqa: BLE001
        raise MaskError("the file cannot be read as a mask") from e
    return grey, ignored_share(grey)


def read_bytes(path: Path) -> bytes | None:
    """A mask file's bytes, None when there is none; one byte over the limit is enough to know it is too large."""
    try:
        with open(path, "rb") as f:
            return f.read(MAX_BYTES + 1)
    except (FileNotFoundError, NotADirectoryError):
        return None


def load(root: Path, picture: Path, size: tuple[int, int] | None = None) -> Mask | None:
    """The mask a run trains `picture` (inside `root`) with, None when it has none or nothing is painted. size: the
    photo's upright size when the caller has read it. Raises MaskError when there is one that cannot be used."""
    path = mask_path(root, Path(picture).relative_to(root))
    if not path.is_file():
        return None
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise MaskError("the mask is a link that leads out of the dataset")
    facts = (Path(picture).stat().st_size, *size) if size is not None else picture_facts(picture)
    try:
        data = read_bytes(path)
    except OSError as e:
        raise MaskError(f"the file cannot be read ({e})") from e
    if data is None:
        return None
    _, share = decode(data, facts)
    if share <= 0:
        return None
    return Mask(path, data, hashlib.sha256(data).hexdigest()[:16], facts[1], facts[2], share)


def files(root: Path) -> list[Path]:
    """Every mask file of a dataset, sorted; [] without the folder. Links to folders are not followed."""
    base = Path(root) / FOLDER
    if not base.is_dir():
        return []
    out = []
    for folder, _, names in os.walk(base):
        out += [Path(folder) / n for n in names if n.lower().endswith(EXT) and not n.startswith(".")]
    return sorted(out)


def picture_of(root: Path, mask: Path) -> str:
    """The photo a mask file belongs to, as its path in the dataset with forward slashes."""
    return mask.relative_to(Path(root) / FOLDER).as_posix()[:-len(EXT)]


def any_masks(root) -> bool:
    """True when a dataset folder holds a mask (for the send summary). Never raises."""
    try:
        base = Path(root) / FOLDER
        return base.is_dir() and any(n.lower().endswith(EXT) and not n.startswith(".")
                                     for _, _, names in os.walk(base) for n in names)
    except (OSError, ValueError):
        return False


def painted_datasets(datasets, reg_dir=None) -> list[str]:
    """The names of a send plan's datasets that hold ignored areas (reads the disk). reg_dir: the run's regularisation
    folder, whose masks no version uses."""
    reg = os.path.normcase(os.path.abspath(reg_dir)) if isinstance(reg_dir, str) and reg_dir else None
    return [str(d.get("name") or "") for d in datasets or [] if isinstance(d, dict) and d.get("path")
            and os.path.normcase(os.path.abspath(d["path"])) != reg and any_masks(d["path"])]


TOO_OLD = "too old to know them"  # in every refusal (scripts/vast/rulz_agent.py says it too): the Fleet looks for it


def _have(names: list[str]) -> str:
    which = names[0] if len(names) == 1 else f"{len(names)} of the datasets"
    return f"{which} {'has' if len(names) == 1 else 'have'} pictures with ignored areas"


def refusal(names: list[str]) -> str:
    """Why a run with these datasets (painted_datasets) does not go to an instance whose Trainer is older than them."""
    return (f"{_have(names)}, and the RulZ AI Trainer on this instance is {TOO_OLD}: it would train the painted parts "
            "too. Update it first (GPUs, Update).")


def send_warning(names: list[str], row) -> str:
    """What a send says when datasets it takes along (painted_datasets) have ignored areas and the instance's Trainer
    (`row`: the send list's, rulz_send.instances) is older than them: the send is refused (rulz_send.py) unless it updates
    the Trainer first, as that one would train the painted parts without a word. "" otherwise."""
    if not names or not isinstance(row, dict) or row.get("ignore_masks") is True:
        return ""
    have = _have(names)
    if row.get("ignore_masks") is False:
        return (f"{have}, and the RulZ AI Trainer on this instance is {TOO_OLD}: it would train the painted parts too. "
                "The send is refused unless you choose to update RulZ AI Trainer on the instance first.")
    return (f"{have}. The RulZ AI Trainer on this instance has not been looked at yet: if it is {TOO_OLD}, the send "
            "stops before it uploads anything, and you update it first.")


def drop_empty(root: Path, path: Path) -> None:
    """Remove the folders a mask file left empty, up to and with ignore_masks itself."""
    base = Path(root) / FOLDER
    folder = Path(path).parent
    while folder == base or folder.is_relative_to(base):
        try:
            folder.rmdir()
        except OSError:
            return
        folder = folder.parent


# ---------------------------------------------------------------- the loss mask


def pooled(mask: Mask, bw: int, bh: int, src_box=None):
    """The mask fitted to a bucket exactly as the photo is (dataset.load_image_fit: the crop, then ImageOps.fit) and
    averaged into 16 px cells: [1, bh // 16, bw // 16] float, 1 trains, 0 is ignored, a cell on the edge of a painted
    area in between. The resize blurs that edge a little, so a cell within 2% of either end is that end: a painted cell
    beside an unpainted one adds nothing at all."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    from .regions import CELL

    im = mask.image()
    if src_box is not None:
        im = im.crop(tuple(int(round(v)) for v in src_box))
    im = ImageOps.fit(im, (bw, bh), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
    t = torch.from_numpy(np.asarray(im, dtype=np.float32).copy()) / 255.0
    out = torch.nn.functional.avg_pool2d(t[None, None], CELL)[0]
    out[out < 0.02] = 0.0
    out[out > 0.98] = 1.0
    return out
