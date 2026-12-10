"""Reading images for the app: one loader that always returns an upright RGB uint8 array."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif",
)
_HEIF_EXTENSIONS = (".heic", ".heif")


class ImageReadError(Exception):
    """A file could not be read as an image."""


def _is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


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
        with Image.open(p) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(white, rgba)
            rgb = img.convert("RGB")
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
