"""Reading images for the app: one loader that always returns an upright RGB uint8 array."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif",
)
_HEIF_EXTENSIONS = (".heic", ".heif")
# What Image.open may find in a file, whatever its name says. Without this list Pillow hands
# PostScript data under a .jpg name to Ghostscript. "JPEG" also opens MPO files.
_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "AVIF")


class ImageReadError(Exception):
    """A file could not be read as an image. `temporary` is True when the cause is not the file's
    content (it is locked, the network failed, memory ran out), so a later try may work."""

    def __init__(self, *args: object, temporary: bool = False) -> None:
        super().__init__(*args)
        self.temporary = temporary


def _is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


# EXIF orientation -> how a strip of stored rows is turned upright, and whether the strips then
# follow each other backwards. From 5 on, the stored rows are the upright picture's columns.
_UPRIGHT = {
    2: (Image.Transpose.FLIP_LEFT_RIGHT, False),
    3: (Image.Transpose.ROTATE_180, True),
    4: (Image.Transpose.FLIP_TOP_BOTTOM, True),
    5: (Image.Transpose.TRANSPOSE, False),
    6: (Image.Transpose.ROTATE_270, True),
    7: (Image.Transpose.TRANSVERSE, True),
    8: (Image.Transpose.ROTATE_90, False),
}
_STRIP_ROWS = 128  # rows converted at a time


def _orientation(img: Image.Image) -> int:
    """The EXIF orientation, 1 when there is none. Only that one tag is read: Pillow's
    exif_transpose also writes the whole EXIF block again, and fails on a good photo when any
    other tag in it is malformed."""
    try:
        value = img.getexif().get(0x0112)
        return value if value in _UPRIGHT else 1
    except Exception:  # noqa: BLE001 - EXIF that cannot be parsed: the image as it is stored
        return 1


def _rgb_strip(img: Image.Image, transparent: bool) -> np.ndarray:
    """A few rows as RGB: alpha composited onto white, palette and grey turned into RGB."""
    if img.mode.startswith("I;16"):
        # Pillow clips 16-bit grey to 8 bits (nearly everything turns white): scale it.
        img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
        transparent = False  # its transparent value is a 16-bit number
    if img.mode in ("RGBA", "LA", "PA") or transparent:
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)


def _open(path: Path) -> Image.Image:
    """Image.open; a file Pillow does not know is tried again with the HEIF opener, because
    phone photos are often HEIC data under a .jpg name."""
    Image.init()  # registers every format; one this Pillow build lacks would raise KeyError
    try:
        return Image.open(path, formats=[f for f in _FORMATS if f in Image.OPEN])
    except UnidentifiedImageError:
        try:
            import pillow_heif  # type: ignore[import-not-found]

            pillow_heif.register_heif_opener()
        except Exception:  # noqa: BLE001 - not installed or broken: the first error stands
            pillow_heif = None
        if pillow_heif is None:
            raise
        return Image.open(path, formats=["HEIF"])


def pixel_count(path: str | Path) -> int:
    """Width times height from the file's header, without decoding the pixels. Any error is
    Pillow's own."""
    p = Path(path)
    with _open(p) as img:
        return img.width * img.height


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3) with the EXIF orientation applied.

    Alpha is composited onto white; palette and grey images become RGB. The array is contiguous,
    writable and the caller's own. Any failure raises ImageReadError.

    The pixels go into the array a strip at a time, so at most one whole copy exists beside
    Pillow's own: turning, compositing and np.asarray on the whole picture each make another.
    """
    p = Path(path)
    try:
        if p.suffix.lower() in _HEIF_EXTENSIONS:
            try:
                import pillow_heif  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImageReadError(
                    f"{p.name}: HEIC/HEIF needs the pillow-heif package, which is not installed",
                    temporary=True,
                ) from exc
            pillow_heif.register_heif_opener()
        with _open(p) as img:
            img.load()
            transparent = "transparency" in img.info
            turn = _orientation(img)
            width, height = img.size
            rgb = np.empty((width, height, 3) if turn >= 5 else (height, width, 3), dtype=np.uint8)
            for top in range(0, height, _STRIP_ROWS):
                bottom = min(top + _STRIP_ROWS, height)
                strip = img.crop((0, top, width, bottom))
                place = slice(top, bottom)
                if turn != 1:
                    method, backwards = _UPRIGHT[turn]
                    strip = strip.transpose(method)
                    if backwards:
                        place = slice(height - bottom, height - top)
                pixels = _rgb_strip(strip, transparent)
                if turn >= 5:
                    rgb[:, place] = pixels
                else:
                    rgb[place] = pixels
            return rgb
    except ImageReadError:
        raise
    except Exception as exc:  # Pillow raises many different types
        # Pillow's own errors about damaged or unknown content are OSErrors without an errno.
        temporary = isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno is not None)
        if isinstance(exc, MemoryError):
            problem = "there was not enough memory to open it"
        elif temporary:
            problem = f"the file could not be opened ({exc.strerror or 'the system gave no reason'})"
        else:
            problem = "this is not an image the app can read, or it is damaged"
        raise ImageReadError(f"{p.name}: {problem}", temporary=temporary) from exc


def scan_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Supported image files under `folder`, as sorted absolute paths."""
    root = Path(folder).absolute()
    it = root.rglob("*") if recursive else root.glob("*")
    found = [p for p in it if p.is_file() and _is_supported(p)]
    return sorted(found, key=lambda p: p.as_posix())
