"""Reading images for the app: one loader that always returns an upright RGB uint8 array."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif",
)
_HEIF_EXTENSIONS = (".heic", ".heif")


class ImageReadError(Exception):
    """A file could not be read as an image."""


def _is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


# EXIF orientation -> how to turn the stored pixels upright.
_UPRIGHT = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _upright(img: Image.Image) -> Image.Image:
    """The image turned as its EXIF orientation says. Only that one tag is read: Pillow's
    exif_transpose also writes the whole EXIF block again, and fails on a good photo when any
    other tag in it is malformed."""
    try:
        method = _UPRIGHT.get(img.getexif().get(0x0112))
    except Exception:  # noqa: BLE001 - EXIF that cannot be parsed: the image as it is stored
        method = None
    return img if method is None else img.transpose(method)


def _open(path: Path) -> Image.Image:
    """Image.open; a file Pillow does not know is tried again with the HEIF opener, because
    phone photos are often HEIC data under a .jpg name."""
    try:
        return Image.open(path)
    except UnidentifiedImageError:
        try:
            import pillow_heif  # type: ignore[import-not-found]

            pillow_heif.register_heif_opener()
        except Exception:  # noqa: BLE001 - not installed or broken: the first error stands
            pillow_heif = None
        if pillow_heif is None:
            raise
        return Image.open(path)


def pixel_count(path: str | Path) -> int:
    """Width times height from the file's header, without decoding the pixels. Any error is
    Pillow's own."""
    p = Path(path)
    with _open(p) as img:
        return img.width * img.height


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3) with the EXIF orientation applied.

    Alpha is composited onto white; palette and grey images become RGB. Any failure raises
    ImageReadError.
    """
    p = Path(path)
    try:
        if p.suffix.lower() in _HEIF_EXTENSIONS:
            try:
                import pillow_heif  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImageReadError(
                    f"{p.name}: HEIC/HEIF needs the pillow-heif package, which is not installed"
                ) from exc
            pillow_heif.register_heif_opener()
        with _open(p) as img:
            img.load()
            transparent = "transparency" in img.info
            img = _upright(img)
            if img.mode.startswith("I;16"):
                # Pillow clips 16-bit grey to 8 bits (nearly everything turns white): scale it.
                img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
                transparent = False  # its transparent value is a 16-bit number
            if img.mode in ("RGBA", "LA", "PA") or transparent:
                rgba = img.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(white, rgba)
            rgb = img if img.mode == "RGB" else img.convert("RGB")  # convert always copies
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except ImageReadError:
        raise
    except Exception as exc:  # Pillow raises many different types
        raise ImageReadError(f"{p.name}: cannot read image ({type(exc).__name__}: {exc})") from exc


def scan_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Supported image files under `folder`, as sorted absolute paths."""
    root = Path(folder).absolute()
    it = root.rglob("*") if recursive else root.glob("*")
    found = [p for p in it if p.is_file() and _is_supported(p)]
    return sorted(found, key=lambda p: p.as_posix())
