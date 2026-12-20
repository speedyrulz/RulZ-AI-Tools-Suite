"""App settings. Every knob is an environment variable; engine knobs stay in image_detection.config."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


log = logging.getLogger("crawler_app.config")


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    """An integer setting. Text that is not a number falls back to the default (with a warning) instead
    of stopping the app from starting; a value under `minimum` is raised to it."""
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not a whole number; using %s", name, raw, default)
        return default
    if minimum is not None and value < minimum:
        log.warning("%s=%s is below %s; using %s", name, value, minimum, minimum)
        return minimum
    return value


def _env_float(name: str, default: float) -> float:
    """A timeout setting: must be a number above zero, otherwise the default is used (with a warning)."""
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        log.warning("%s=%r is not a number above zero; using %s", name, raw, default)
        return default
    return value


@dataclass
class AppSettings:
    # Where each run's matched images go: <output_dir>/<run folder>/
    output_dir: Path = field(default_factory=lambda: Path(os.environ.get("CRAWLER_OUTPUT", REPO_ROOT / "output")))
    # The saved checklists (a description and its checklist under a name), one JSON file.
    checklists_path: Path = field(
        default_factory=lambda: Path(os.environ.get("CRAWLER_CHECKLISTS", REPO_ROOT / "checklists.json"))
    )
    # The search queue (several searches added now, run one after another), one JSON file.
    queue_path: Path = field(default_factory=lambda: Path(os.environ.get("CRAWLER_QUEUE", REPO_ROOT / "queue.json")))
    # How often the queue looks whether it can start its next search (seconds).
    queue_tick_s: float = field(default_factory=lambda: _env_float("CRAWLER_QUEUE_TICK_S", 1.0))
    # Images being prepared or judged by the model at once. 0 = three per model slot (2 slots per
    # llama-server), which keeps every slot busy with the next image already decoded.
    classify_in_flight: int = field(default_factory=lambda: _env_int("CLASSIFY_IN_FLIGHT", 0, 0))
    fetch_concurrency: int = field(default_factory=lambda: _env_int("CRAWLER_FETCH_CONCURRENCY", 6, 1))
    fetch_timeout_s: float = field(default_factory=lambda: _env_float("CRAWLER_FETCH_TIMEOUT_S", 20.0))
    max_image_bytes: int = field(default_factory=lambda: _env_int("CRAWLER_MAX_IMAGE_BYTES", 40 * 1024 * 1024, 1))
    # Megabytes of image data held at once between fetching and judging (queued or being classified);
    # fetching waits when it is full. An image bigger than this takes the whole budget and runs alone.
    max_inflight_mb: int = field(default_factory=lambda: _env_int("CRAWLER_MAX_INFLIGHT_MB", 512, 16))
    page_timeout_s: float = field(default_factory=lambda: _env_float("PAGE_TIMEOUT_S", 30.0))
    # Scroll steps per page to trigger lazy loading.
    max_scroll_steps: int = field(default_factory=lambda: _env_int("MAX_SCROLL_STEPS", 30, 0))
    min_short_edge: int = field(default_factory=lambda: _env_int("MIN_SHORT_EDGE", 96, 0))
    headless: bool = field(default_factory=lambda: os.environ.get("CRAWLER_HEADLESS", "1") != "0")
    # 1.13.0. Saved site sign-ins (see signin.py): never inside output_dir, never served, zipped or logged.
    sessions_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("CRAWLER_SESSIONS", REPO_ROOT / "sessions"))
    )
    # 1.13.0. The training export's saved options and caption prompt (see dataset_export.py).
    export_settings_path: Path = field(
        default_factory=lambda: Path(os.environ.get("CRAWLER_EXPORT_SETTINGS", REPO_ROOT / "export_settings.json"))
    )
