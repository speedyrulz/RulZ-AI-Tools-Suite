"""One shared limit on the memory that pictures take while they are being decoded.

Thumbnails and captioning decode on many threads at once (4 for thumbnails, one per slot of every server for
captioning), and PNG, WebP and the like are decoded at full size before they are scaled down: an 8192x8192 upscale
takes 256 MB for a moment, so eight of them together took 2 GB."""
import threading
from collections import deque
from contextlib import contextmanager

from PySide6.QtGui import QImage


class DecodeGate:
    """Lets decodes run side by side while they fit in `limit` bytes together, in the order they came. One that is
    larger than the limit runs alone, so nothing is ever refused."""

    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self._cond = threading.Condition()
        self._line = deque()  # waiting decodes, first come first served: a large one is never passed over for ever

    @contextmanager
    def hold(self, size):
        me = object()
        with self._cond:
            self._line.append(me)
            try:
                self._cond.wait_for(lambda: self._line[0] is me and (not self.used or self.used + size <= self.limit))
                self.used += size
            finally:
                self._line.remove(me)
                self._cond.notify_all()  # the next in line may fit as well
        try:
            yield
        finally:
            with self._cond:
                self.used -= size
                self._cond.notify_all()


def decode_size(reader, stored, scaled=None):
    """About how many bytes `reader` (a QImageReader) takes to decode a picture of `stored` size that is then scaled
    to `scaled` (None = not scaled). 0 when the size is not known before decoding."""
    if not stored.isValid():
        return 0
    pixels = stored.width() * stored.height()
    if scaled is not None and bytes(reader.format()) in (b"jpeg", b"jpg"):
        # scaled while decoding, in steps of a half: at most twice the wanted width and height
        pixels = min(pixels, 4 * scaled.width() * scaled.height())
    fmt = reader.imageFormat()
    bits = 32 if fmt == QImage.Format_Invalid else QImage.toPixelFormat(fmt).bitsPerPixel()
    return pixels * max(bits, 8) // 8


# As much as one picture may take by itself (backend.IMAGE_MEMORY_LIMIT_MB)
GATE = DecodeGate(1024 * 1024 * 1024)


def read(reader, stored, scaled=None):
    """reader.read(), once there is room for it."""
    with GATE.hold(decode_size(reader, stored, scaled)):
        return reader.read()
