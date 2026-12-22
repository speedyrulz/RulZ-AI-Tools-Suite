"""Inspect image and video datasets without loading training dependencies."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import codecs
import os
import string
from PIL import Image, ImageOps, UnidentifiedImageError

# What the trainer trains on (dataset.IMAGE_EXTS and config.VIDEO_EXTS); AVIF only where Pillow can read it.
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'} | ({'.avif'} & set(Image.registered_extensions()))
VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}
STOPWORDS = {'a', 'an', 'the', 'photo', 'this', 'portrait', 'image', 'of', 'picture', 'photograph'}


@dataclass
class ImageInfo:
    path: Path
    width: int
    height: int
    mp: float
    caption: str | None


@dataclass
class DatasetScan:
    folders: list[Path]
    images: list[ImageInfo]
    videos: list[Path]
    captioned: int
    median_mp: float
    min_side: int
    aspect_buckets: dict[str, int]
    duplicates: list[tuple[Path, Path]]
    small: list[Path]
    trigger_found: str | None
    warnings: list[str]
    json_only: int = 0  # images with a .json caption and no text caption
    videos_captioned: int = 0
    videos_json_only: int = 0

    def captions_ok(self, json: bool = False, videos: bool = False) -> bool:
        """Whether at least 80% of the files have a caption: the images, and with videos=True (or when there are no
        images) the clips too. json: a .json caption counts (Ideogram 4 and FIBO 2 read one)."""
        videos = videos or not self.images
        total = len(self.images) + (len(self.videos) if videos else 0)
        have = self.captioned + (self.videos_captioned if videos else 0)
        if json:
            have += self.json_only + (self.videos_json_only if videos else 0)
        return total > 0 and have / total >= 0.8

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def has_captions(self) -> bool:
        return self.captions_ok()


# RuntimeError: Pillow's AVIF decoder on a damaged file.
_IMAGE_ERRORS = (OSError, ValueError, SyntaxError, RuntimeError, Image.DecompressionBombError, UnidentifiedImageError)


_BOMS = ((codecs.BOM_UTF32_LE, 'utf-32'), (codecs.BOM_UTF32_BE, 'utf-32'), (codecs.BOM_UTF8, 'utf-8-sig'),
         (codecs.BOM_UTF16_LE, 'utf-16'), (codecs.BOM_UTF16_BE, 'utf-16'))  # longest first


def _decode_caption(raw: bytes) -> str:
    """A caption file's text as the trainer reads it (decode_caption in its caption_text.py): a byte order mark, else
    strict UTF-8, else Windows-1252."""
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            try:
                return raw.decode(codec)
            except UnicodeDecodeError:
                break
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('cp1252', errors='replace')


def _read_caption(path: Path) -> str | None:
    return (_decode_caption(path.read_bytes()).strip() or None) if path.is_file() else None


def _video_caption(path: Path, caption_ext: str) -> str | None:
    try:
        return _read_caption(path.with_suffix(caption_ext))
    except OSError:
        return None


def trigger_warning(found: str | None, trigger: str | None) -> str | None:
    """A warning when the word most captions start with is not the trigger's first word. A trigger that starts with a
    word the scan skips (a, the, photo...) cannot be compared."""
    words = (trigger or '').split(',')[0].split()  # as the scan cuts a caption
    first = words[0].lower().rstrip(string.punctuation) if words else ''
    if not found or not first or first in STOPWORDS or found.lower() == first:
        return None
    return f'Caption trigger appears to be {found}, not {trigger}.'


def _read_image(path: Path, caption_ext: str):
    """Decode, average-hash and read the caption of one image. Returns (data, None) or (None, the error): one
    broken file must not stop the scan, and the warning is written by the caller so the order stays the path order."""
    try:
        with Image.open(path) as im:
            try:
                if im.getexif().get(0x0112, 1) != 1:
                    im = ImageOps.exif_transpose(im)  # as the trainer: a phone photo stored sideways is upright
            except Exception:  # noqa: BLE001  damaged EXIF data must not lose the picture
                pass
            width, height = im.size
            thumb = im.convert('L').resize((8, 8))
            pixels = list(thumb.tobytes())
            avg = sum(pixels) / len(pixels)
            ahash = sum((pixel >= avg) << i for i, pixel in enumerate(pixels))
        caption = _read_caption(path.with_suffix(caption_ext))
        return (width, height, caption, pixels, ahash), None
    except _IMAGE_ERRORS as exc:
        return None, exc


def scan(folders: list[Path], trigger: str | None = None, caption_ext: str = '.txt') -> DatasetScan:
    """trigger is not used: whether it fits the captions is checked where it is shown (trigger_warning), because it can
    be changed after the scan."""
    images, videos, duplicates, small, warnings, hashes = [], [], [], [], [], {}
    seen = set()
    # Decoding dominates the time, so the images of a folder are read by a few threads; the results are used here in
    # path order, so the duplicate pairs and the warnings come out exactly as a one-by-one scan gives them.
    workers = max(1, min(4, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for folder in map(Path, folders):
            paths = []

            def walk_failed(exc: OSError, folder=folder) -> None:  # os.walk skips what it cannot read, silently
                warnings.append(f'{exc.filename or folder}: {exc.strerror or exc}')

            for root, dirs, files in os.walk(folder, onerror=walk_failed):
                dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'excluded_by_look']
                paths.extend(Path(root) / name for name in files if not name.startswith('.'))
            to_read = []
            for path in sorted(paths):
                if path in seen:
                    continue
                seen.add(path)
                ext = path.suffix.lower()
                if ext in VIDEO_EXTS:
                    videos.append(path)
                elif ext in IMAGE_EXTS:
                    to_read.append(path)
            for path, (data, exc) in zip(to_read, pool.map(lambda p: _read_image(p, caption_ext), to_read)):
                if exc is not None:
                    warnings.append(f'{path}: {exc}')
                    continue
                width, height, caption, pixels, ahash = data
                images.append(ImageInfo(path, width, height, width * height / 1_000_000, caption))
                # Average hashes within four bits are near duplicates.
                # Five disjoint chunks guarantee a shared chunk within four bit errors.
                if max(pixels) - min(pixels) > 2:
                    candidates = set()
                    for chunk in range(5):
                        part = (ahash >> (chunk * 13)) & ((1 << (12 if chunk == 4 else 13)) - 1)
                        candidates.update(hashes.get((chunk, part), []))
                    for other, value in candidates:
                        if (ahash ^ value).bit_count() <= 4:
                            duplicates.append((other, path))
                    for chunk in range(5):
                        part = (ahash >> (chunk * 13)) & ((1 << (12 if chunk == 4 else 13)) - 1)
                        hashes.setdefault((chunk, part), []).append((path, ahash))
                # The trainer's small-image warning starts below 512 pixels.
                if min(width, height) < 512:
                    small.append(path)
    captions = [i.caption for i in images if i.caption is not None]
    tokens = Counter()
    for caption in captions:
        words = caption.split(',')[0].split()
        if words:
            token = words[0].lower().rstrip(string.punctuation)
            if token and token not in STOPWORDS:
                tokens[token] += 1
    found = None
    if tokens:
        token, count = tokens.most_common(1)[0]
        # A trigger is considered common at 60% of caption files.
        if count / len(captions) >= 0.6:
            found = token
    buckets = Counter('square' if 0.9 <= i.width / i.height <= 1.1 else
                      'landscape' if i.width > i.height else 'portrait' for i in images)
    if not images and not videos:
        warnings.append('No images or videos found.')
    if small:
        warnings.append(f'{len(small)} images have a side below 512 pixels.')
    if duplicates:
        warnings.append(f'{len(duplicates)} possible duplicate pairs found.')
    video_captions = [_video_caption(v, caption_ext) for v in videos]
    return DatasetScan(list(map(Path, folders)), images, videos, len(captions),
                       median([i.mp for i in images]) if images else 0.0,
                       min((min(i.width, i.height) for i in images), default=0), dict(buckets),
                       duplicates, small, found, warnings,
                       json_only=sum(i.caption is None and i.path.with_suffix('.json').is_file() for i in images),
                       videos_captioned=sum(c is not None for c in video_captions),
                       videos_json_only=sum(c is None and v.with_suffix('.json').is_file()
                                            for v, c in zip(videos, video_captions)))
