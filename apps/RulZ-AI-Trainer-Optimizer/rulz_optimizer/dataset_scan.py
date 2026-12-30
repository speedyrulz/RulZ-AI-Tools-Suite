"""Inspect image and video datasets without loading training dependencies."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import codecs
import os
import string
import threading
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


class _PixelGate:
    """Lets threads decode pictures at the same time as long as their pixels together stay within `limit`; a picture
    above it is decoded alone. A 16 MP picture takes 64 MB of memory while it is open, a 100 MP one 400 MB."""

    def __init__(self, limit: int) -> None:
        self.limit, self._open, self._free = limit, 0, threading.Condition()

    @contextmanager
    def room_for(self, pixels: int):
        with self._free:
            self._free.wait_for(lambda: not self._open or self._open + pixels <= self.limit)
            self._open += pixels
        try:
            yield
        finally:
            with self._free:
                self._open -= pixels
                self._free.notify_all()


_decoding = _PixelGate(100_000_000)  # four 24 MP photos, the most the four threads of a scan usually meet
HASH_SIDE = 256  # a JPEG is decoded at 1/2, 1/4 or 1/8 of its size, but no side below this, for its 8x8 hash
KEEP_MEASURED = 20_000  # images whose measurements are remembered, the oldest go first
_measured: dict[tuple[str, int, int], tuple[int, int, bool, int]] = {}  # (path, mtime_ns, bytes) -> _measure()
_measured_lock = threading.Lock()


def _measure(path: Path) -> tuple[int, int, bool, int]:
    """(width, height, has contrast, average hash) of an image, upright."""
    with Image.open(path) as im:
        full = im.size
        im.draft('L', (HASH_SIDE, HASH_SIDE))  # JPEG only: several times faster, a photo's hash moves by a bit or so
        small = im.size != full
        with _decoding.room_for(im.width * im.height):
            turned = 1
            try:
                turned = im.getexif().get(0x0112, 1)
                if turned != 1:
                    im.load()
            except Exception:  # noqa: BLE001  damaged EXIF data must not lose the picture
                turned = 1
            grey = im if im.mode == 'L' else im.convert('L')  # convert() copies a grey image too
            if turned != 1:  # as the trainer: a phone photo stored sideways is upright
                try:  # the grey copy is turned, a quarter of the memory; it has the EXIF data unless that is a TIFF's
                    has_exif = grey.getexif().get(0x0112, 1) == turned
                    grey = ImageOps.exif_transpose(grey) if has_exif else ImageOps.exif_transpose(im).convert('L')
                except Exception:  # noqa: BLE001
                    turned = 1
            width, height = grey.size
            if small:  # the size before draft(), upright
                width, height = full[::-1] if turned in (5, 6, 7, 8) else full
            pixels = grey.resize((8, 8)).tobytes()
    avg = sum(pixels) / len(pixels)
    return width, height, max(pixels) - min(pixels) > 2, sum((pixel >= avg) << i for i, pixel in enumerate(pixels))


def _read_image(path: Path, caption_ext: str):
    """Measure (_measure) and read the caption of one image. Returns (data, None) or (None, the error): one broken file
    must not stop the scan, and the warning is written by the caller so the order stays the path order. The
    measurements of a file that did not change are remembered, so scanning again after an edit of the captions does not
    decode the images again; captions are always read."""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        measured = _measured.get(key)
        if measured is None:
            measured = _measure(path)
            now = path.stat()
            if (now.st_mtime_ns, now.st_size) == key[1:]:  # not replaced while it was read
                with _measured_lock:
                    _measured[key] = measured
                    while len(_measured) > KEEP_MEASURED:
                        del _measured[next(iter(_measured))]
        width, height, contrast, ahash = measured
        return (width, height, _read_caption(path.with_suffix(caption_ext)), contrast, ahash), None
    except _IMAGE_ERRORS as exc:
        return None, exc


def small_line(n: int) -> str:
    return f"{n} image{'' if n == 1 else 's'} {'has' if n == 1 else 'have'} a side below 512 pixels."


def duplicates_line(n: int) -> str:
    return f"{n} possible duplicate pair{'' if n == 1 else 's'} found."


def scan(folders: list[Path], *, caption_ext: str = '.txt') -> DatasetScan:
    """Read the images, videos and captions of the folders. Whether a trigger word fits the captions is checked where it
    is shown (trigger_warning), because it can be changed after the scan."""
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
                    # a file name that is not UTF-8 (Linux) would lose the page's whole update
                    warnings.append(f'{path}: {exc}'.encode('utf-8', 'replace').decode('utf-8'))
                    continue
                width, height, caption, contrast, ahash = data
                images.append(ImageInfo(path, width, height, width * height / 1_000_000, caption))
                # Average hashes within four bits are near duplicates.
                # Five disjoint chunks guarantee a shared chunk within four bit errors.
                if contrast:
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
        warnings.append(small_line(len(small)))
    if duplicates:
        warnings.append(duplicates_line(len(duplicates)))
    video_captions = [_video_caption(v, caption_ext) for v in videos]
    return DatasetScan(list(map(Path, folders)), images, videos, len(captions),
                       median([i.mp for i in images]) if images else 0.0,
                       min((min(i.width, i.height) for i in images), default=0), dict(buckets),
                       duplicates, small, found, warnings,
                       json_only=sum(i.caption is None and i.path.with_suffix('.json').is_file() for i in images),
                       videos_captioned=sum(c is not None for c in video_captions),
                       videos_json_only=sum(c is None and v.with_suffix('.json').is_file()
                                            for v, c in zip(videos, video_captions)))
