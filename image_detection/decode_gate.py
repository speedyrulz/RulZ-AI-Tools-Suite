"""A limit on the decoded pixels in memory at once. The crawler's byte budget counts compressed bytes only, and a
small file can decode to hundreds of MB, so several decodes side by side set the app's peak memory."""

from __future__ import annotations

import asyncio
import io
from collections import deque
from typing import Any, Callable, TypeVar

from PIL import Image

MAX_DECODE_PIXELS = 100_000_000

T = TypeVar("T")


def decode_pixels(data: bytes) -> int:
    """About how many pixels decoding `data` holds, from its header alone. 0 when the header can't be read (the
    real decode reports why). Never raises. A size warning of Pillow's is the one the real decode gives, which
    Python shows once."""
    if data[:4] == b"\0\0\1\0":  # an .ico: Pillow decodes the whole picture just to open it
        return MAX_DECODE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            # A JPEG is decoded at a reduced scale (draft). Not a progressive one: libjpeg holds all of it.
            if im.format == "JPEG" and not (im.info.get("progressive") or im.info.get("progression")):
                return w * h // 16
            return w * h
    except Exception:  # noqa: BLE001 - a decompression bomb, or a warning turned into an error, among them
        return 0


class DecodeGate:
    """A pool of pixels that each decode draws from. Waiters are served in order. A picture bigger than the whole
    pool is charged the whole pool, so it still runs, alone. A holder is a worker thread that waits for nothing,
    so waiting here can't deadlock."""

    def __init__(self, total: int = MAX_DECODE_PIXELS):
        self.total = max(1, total)
        self.free = self.total
        self._waiters: deque[tuple[int, asyncio.Future]] = deque()

    async def run(self, pixels: int, fn: Callable[..., T], *args: Any) -> T:
        """fn(*args) in a worker thread, once `pixels` are free. They are given back when the thread ends: a caller
        that is cancelled stops waiting, but the thread can't be stopped and still holds the picture."""
        n = min(max(pixels, 0), self.total)
        await self._acquire(n)
        task = asyncio.create_task(asyncio.to_thread(fn, *args))

        def ended(t: asyncio.Task) -> None:
            self.free += n
            self._wake()
            if not t.cancelled():
                t.exception()  # looked at: with the caller cancelled, asyncio would warn that nobody did

        task.add_done_callback(ended)
        return await asyncio.shield(task)

    async def _acquire(self, n: int) -> None:
        if not self._waiters and self.free >= n:
            self.free -= n
            return
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append((n, fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.free += n  # granted in the same moment the wait was cancelled: give it back
            self._wake()
            raise

    def _wake(self) -> None:
        while self._waiters:
            n, fut = self._waiters[0]
            if fut.done():  # its waiter was cancelled
                self._waiters.popleft()
                continue
            if n > self.free:
                break
            self._waiters.popleft()
            self.free -= n
            fut.set_result(None)
