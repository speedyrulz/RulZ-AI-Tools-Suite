"""Helpers shared by the 1.12.0 tests (review and teach, only new images, the queue): a fake model that
answers by a picture's colour, solid-colour test pictures, and small app/run helpers."""

from __future__ import annotations

import asyncio
import hashlib
import io
import time
from pathlib import Path

from conftest import _dominant
from fastapi.testclient import TestClient
from image_detection import ModelError, ModelServerDown
from PIL import Image

from crawler_app.config import AppSettings
from crawler_app.runs import Run, RunOptions
from crawler_app.server import create_app

LOCAL = "http://127.0.0.1:8000"
TAG = {"id": "red_shape", "rubric": "SUBJECT: a shape. REQUIRE: red. EXCLUDE: pink. FALSE IF: hidden.", "prompt": "red shapes"}
NEW_RUBRIC = "SUBJECT: a red shape. REQUIRE: pure red. EXCLUDE: pink; orange; yellow. FALSE IF: not visible."

# colour -> (match, confidence, evidence)
RED = (255, 0, 0)  # yes 0.95: a match at the default 0.7
GREEN = (0, 200, 0)  # no 0.8: P(yes) = 0.2, a near-miss
TEAL = (0, 128, 128)  # no 0.81: P(yes) = 0.19, not a near-miss
YELLOW = (255, 255, 0)  # yes 0.5: under the 0.7 threshold, a near-miss
BLUE = (0, 0, 255)  # no 0.9: not a near-miss
PURPLE = (200, 0, 200)  # yes 0.6: under the 0.7 threshold, a near-miss
BROKEN = (1, 2, 3)  # the model errors on it
ANSWERS = {
    RED: (True, 0.95, "red thing"),
    GREEN: (False, 0.8, "greenish"),
    TEAL: (False, 0.81, "teal"),
    YELLOW: (True, 0.5, "yellow maybe"),
    BLUE: (False, 0.9, "blue"),
    PURPLE: (True, 0.6, "purple maybe"),
}


class PicFake:
    """Stands in for the DetectionService; answers from the picture's colour (ANSWERS), whatever the description."""

    def __init__(self) -> None:
        self.down = False
        self.gate: asyncio.Event | None = None
        self.seen: list[str] = []  # sha256 of every picture classified, one per call
        self.tags_seen: list[list[str]] = []
        self.refine_calls: list[tuple[str, list[tuple[str, str]], str]] = []
        self.refine_error: Exception | None = None
        self.refine_result = NEW_RUBRIC
        self.health_calls = 0
        self.health_delay = 0.0  # seconds a health check takes (to make a start slow)

    async def health(self):
        self.health_calls += 1
        if self.health_delay:
            await asyncio.sleep(self.health_delay)
        return {"model": "fake", "server": "down" if self.down else "up", "slots_free": 2, "stats": {}}

    async def expand_tag(self, text):
        return {"id": "red_shape", "rubric": TAG["rubric"]}

    async def refine_rubric(self, rubric, wrong, tag_text=""):
        if self.down:
            raise ModelServerDown("fake down")
        if self.refine_error is not None:
            raise self.refine_error
        self.refine_calls.append((rubric, list(wrong), tag_text))
        return self.refine_result

    async def classify(self, images, tags, threshold=None):
        if self.down:
            raise ModelServerDown("fake down")
        if self.gate is not None:
            await self.gate.wait()
        out = {}
        for img in images:
            self.seen.append(img.id)
            self.tags_seen.append([t.id for t in tags])
            (r, g, b), _ = _dominant(img.data)
            if (r, g, b) == BROKEN:
                out[img.id] = {"status": "error", "cached": False, "message": "model said nonsense"}
                continue
            match, conf, ev = ANSWERS.get((r, g, b), (False, 0.9, "other"))
            out[img.id] = {"status": "ok", "cached": False,
                           "tags": {t.id: {"match": match, "confidence": conf, "evidence": ev} for t in tags}}
        return out


def png(color, size=(200, 150)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def write_pic(folder: Path, name: str, color, size=(200, 150)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    path.write_bytes(png(color, size))
    return path


def sha_of(color, size=(200, 150)) -> str:
    return hashlib.sha256(png(color, size)).hexdigest()


def photos(tmp_path: Path, **colors) -> Path:
    """tmp_path/photos with one solid-colour PNG per keyword (name=colour)."""
    src = tmp_path / "photos"
    for name, color in colors.items():
        write_pic(src, name, color)
    return src


def settings(tmp_path: Path, **kw) -> AppSettings:
    return AppSettings(
        output_dir=tmp_path / "out", queue_path=tmp_path / "queue.json", checklists_path=tmp_path / "checklists.json",
        queue_tick_s=0.05, **kw,
    )


def run_folder(tmp_path: Path, svc, src: Path, tags=None, **kw) -> Run:
    """A folder scan, run to its end (no browser, no GPU)."""
    opts = RunOptions(url="", folder=str(src), tags=tags or [dict(TAG, threshold=0.7)], **kw)
    run = Run("t1", opts, settings(tmp_path), svc, browser=None)

    async def go():
        run.start()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "done", run.message
    return run


def make_client(tmp_path: Path, svc, **kw) -> TestClient:
    """A TestClient (use it as a context manager) on tmp_path/out, with no browser."""
    return TestClient(create_app(settings(tmp_path, **kw), service=svc, browser=object()), base_url=LOCAL)


def wait_final(c: TestClient, run_id: str, timeout: float = 30.0) -> dict:
    end = time.monotonic() + timeout
    while True:
        run = c.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "cancelled", "failed"):
            return run
        assert time.monotonic() < end, f"run {run_id} did not finish: {run['status']}"
        time.sleep(0.05)


def wait_until(pred, timeout: float = 20.0, what: str = "condition"):
    end = time.monotonic() + timeout
    while True:
        value = pred()
        if value:
            return value
        assert time.monotonic() < end, f"{what} not reached in time"
        time.sleep(0.05)


def tree_bytes(folder: Path) -> dict[str, bytes]:
    """Every file under a folder, by relative path: to show nothing in it changed."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


__all__ = ["ModelError", "ModelServerDown"]  # re-exported for the tests that make the fake fail
