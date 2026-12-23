"""Lower peak memory while decoding, with the same results: 16-bit scaling in strips, and the decoded-pixel gate."""

from __future__ import annotations

import asyncio
import io
import random
import threading

import pytest
from PIL import Image

from image_detection import preprocess, service
from image_detection.config import Settings
from image_detection.decode_gate import MAX_DECODE_PIXELS, DecodeGate, decode_pixels
from image_detection.service import DetectionService, ImageInput


def _wait(event: threading.Event) -> None:
    assert event.wait(10)


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B", "I;16N"])
@pytest.mark.parametrize("size", [(1, 1), (7, 255), (13, 256), (5, 257), (31, 700)])
def test_to_8bit_strips_give_the_whole_picture_formula(mode, size):
    w, h = size
    img = Image.frombytes(mode, size, random.Random(w * h).randbytes(w * h * 2))
    img.info = {"dpi": (72, 72), "transparency": 5}
    high = preprocess._HIGH_BYTE[mode]
    out = preprocess._to_8bit(img)
    assert (out.mode, out.size) == ("L", size)
    assert out.tobytes() == img.tobytes()[high::2]
    assert out.info == {"dpi": (72, 72)}
    assert img.info["transparency"] == 5


def _encoded(size, fmt, **kw) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, fmt, **kw)
    return buf.getvalue()


def test_decode_pixels():
    assert decode_pixels(_encoded((400, 300), "PNG")) == 120_000
    assert decode_pixels(_encoded((400, 300), "JPEG")) == 7_500
    assert decode_pixels(_encoded((400, 300), "JPEG", progressive=True)) == 120_000
    assert decode_pixels(b"not a picture") == 0
    assert decode_pixels(b"") == 0


def test_decode_pixels_of_a_bomb_is_zero(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    assert decode_pixels(_encoded((40, 30), "PNG")) == 0


async def _until(check) -> None:
    async with asyncio.timeout(10):
        while not check():
            await asyncio.sleep(0.001)


def _held(gate: DecodeGate, n: int, log: list, name: str):
    """A gate.run whose thread lasts until its event is set."""
    go = threading.Event()

    def work():
        log.append(name)
        _wait(go)
        return name

    return asyncio.create_task(gate.run(n, work)), go


def test_gate_is_fifo_and_never_over_its_total():
    async def main():
        gate, log = DecodeGate(100), []
        a, go_a = _held(gate, 60, log, "a")
        b, go_b = _held(gate, 60, log, "b")  # does not fit beside a
        c, go_c = _held(gate, 10, log, "c")  # would fit, but b came first
        await _until(lambda: log == ["a"])
        await asyncio.sleep(0.02)
        assert log == ["a"] and gate.free == 40
        go_a.set()
        await _until(lambda: len(log) == 3)
        assert gate.free == 30
        go_b.set()
        go_c.set()
        assert await asyncio.gather(a, b, c) == ["a", "b", "c"]
        await _until(lambda: gate.free == 100)

    asyncio.run(main())


def test_gate_runs_an_oversized_one_alone():
    async def main():
        gate, log = DecodeGate(100), []
        a, go_a = _held(gate, 1, log, "a")
        big, go_big = _held(gate, 10_000, log, "big")
        c, go_c = _held(gate, 1, log, "c")
        await _until(lambda: log == ["a"])
        await asyncio.sleep(0.02)
        assert log == ["a"]
        go_a.set()
        await _until(lambda: log == ["a", "big"])
        await asyncio.sleep(0.02)
        assert log == ["a", "big"] and gate.free == 0
        go_big.set()
        go_c.set()
        await asyncio.gather(a, big, c)
        await _until(lambda: gate.free == 100)

    asyncio.run(main())


@pytest.mark.parametrize("granted", [False, True])
def test_gate_cancel_while_waiting_leaks_nothing(granted):
    async def main():
        gate, log = DecodeGate(100), []
        await gate._acquire(100)
        waiting, go = _held(gate, 80, log, "waiting")
        behind, go_behind = _held(gate, 80, log, "behind")
        await asyncio.sleep(0)
        assert len(gate._waiters) == 2
        if granted:  # the share arrives in the same moment as the cancel
            gate.free += 100
            gate._wake()
        waiting.cancel()
        if not granted:
            gate.free += 100
            gate._wake()
        go_behind.set()
        assert await behind == "behind"
        with pytest.raises(asyncio.CancelledError):
            await waiting
        await _until(lambda: gate.free == 100)
        assert log == ["behind"] and not gate._waiters

    asyncio.run(main())


def test_gate_cancel_while_running_keeps_the_share_until_the_thread_ends():
    async def main():
        gate, log = DecodeGate(100), []
        a, go_a = _held(gate, 100, log, "a")
        b, go_b = _held(gate, 100, log, "b")
        await _until(lambda: log == ["a"])
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
        await asyncio.sleep(0.02)
        assert gate.free == 0 and log == ["a"]
        go_a.set()
        go_b.set()
        assert await b == "b"
        await _until(lambda: gate.free == 100)

    asyncio.run(main())


def test_gate_passes_errors_on_and_releases():
    seen = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: seen.append(ctx))
        gate = DecodeGate(100)
        go = threading.Event()

        def fail():
            _wait(go)
            raise KeyError("boom")

        go.set()
        with pytest.raises(KeyError):
            await gate.run(100, fail)
        assert gate.free == 100
        go.clear()
        task = asyncio.create_task(gate.run(100, fail))  # fails after its caller was cancelled: nobody to tell
        await _until(lambda: gate.free == 0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        go.set()
        await _until(lambda: gate.free == 100)

    asyncio.run(main())
    import gc

    gc.collect()
    assert not [c for c in seen if "never retrieved" in c.get("message", "")]


def test_gate_serves_one_event_loop_after_another():
    gate = DecodeGate(10)

    async def main():
        return await asyncio.gather(*(gate.run(10, int, "7") for _ in range(3)))

    assert asyncio.run(main()) == [7, 7, 7]
    assert asyncio.run(main()) == [7, 7, 7]
    assert gate.free == 10


def test_prepare_goes_through_the_gate_once_per_shared_picture(tmp_path, monkeypatch):
    calls, real = [], preprocess.prepare_image

    def counted(*args):
        calls.append(svc.decode_gate.free)
        return real(*args)

    monkeypatch.setattr(service, "prepare_image", counted)
    raw = _encoded((400, 300), "PNG")
    svc = DetectionService(Settings(cache_path=tmp_path / "cache.sqlite"))
    total = svc.decode_gate.total

    async def main():
        shared = {}
        img = ImageInput("a", data=raw, shared=shared)
        out = await asyncio.gather(*(svc._prepare(img, raw, 1) for _ in range(4)))
        own = await svc._prepare(ImageInput("b", data=raw), raw, 1)
        await _until(lambda: svc.decode_gate.free == total)
        await svc.aclose()
        return out, own

    out, own = asyncio.run(main())
    assert calls == [total - 120_000] * 2
    assert all(p is out[0] for p in out)
    assert own == out[0] == real(raw, svc.s.max_edge, 1, svc.s.jpeg_quality)


def test_an_ico_is_not_opened_to_learn_its_size(monkeypatch):
    monkeypatch.setattr("image_detection.decode_gate.Image.open", lambda *a: pytest.fail("decoded on the event loop"))
    assert decode_pixels(b"\0\0\1\0" + bytes(20)) == MAX_DECODE_PIXELS
