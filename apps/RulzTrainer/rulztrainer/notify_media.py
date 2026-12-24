"""The picture and the link that can go with the end of a run (notify.py sends them): the best probe render, else the
newest sample, as a small copy with nothing in it but the pixels, and the address of the run's Pictures page over
Tailscale. Standard library only at import (scripts/vast/ use it too); Pillow is loaded when a picture is made, and
without it the message simply has none. A message must go out with or without them: a picture that cannot be
made is None, and the callers guard the rest."""
from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Callable
from urllib.parse import quote

from rulztrainer import notify, storage

# the messages that can carry them: a run finished, failed or stopped, on this PC and on vast.ai
MEDIA_EVENTS = ("run_finished", "run_failed", "run_stopped", "fleet_run_done", "fleet_run_failed")
# .rulz_settings.json: [{"url", "pid", "created"}], one row per WebUI that serves over Tailscale
URL_KEY = "tailscale_url"
# how much older than its run's start a file may be: file times are coarse; the Fleet's start is an estimate made
# from the elapsed time, and the files carry the instance's clock
SLACK, FLEET_SLACK = 5.0, 120.0
MAX_BYTES = 1_000_000
_SIZES = ((1024, 85), (1024, 70), (768, 70), (512, 60))  # (longest side, JPEG quality): the first that fits
_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")  # stills only: a clip is never sent
_SAMPLE = re.compile(r"step(\d{6})_(\d+)$")
_EDIT = re.compile(r"(^|_)edit_.*_$")  # an edit sample's name before "step": [<racer>_]edit_<training file>_


def _new_enough(path: Path, newer_than: float | None) -> bool:
    try:
        return newer_than is None or path.stat().st_mtime >= newer_than
    except OSError:
        return False


def _files(folder: Path, newer_than: float | None = None) -> list[Path]:
    """The still pictures of a folder, none older than newer_than: a job folder used again still holds the run before's.
    A link is not followed: only the run's own files are ever sent."""
    try:
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in _SUFFIXES and p.is_file()
                      and not p.is_symlink() and _new_enough(p, newer_than))
    except OSError:
        return []


def _number(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _best_probe(job_dir: Path, status: dict, step: int, newer_than: float | None) -> Path | None:
    """The probe render of `step`: the face one of the first seed, else the body one. A race renders every
    configuration at the same steps, so only the winner's (or the one whose best this is) counts."""
    from rulztrainer.runreport import PROBE_RE

    found: dict[str, list] = {}
    for p in _files(job_dir / "probes", newer_than):
        m = PROBE_RE.match(p.name)
        if m and int(m["step"]) == step and m["kind"] in ("face", "body"):
            key = (m["kind"] != "face", m["person"] or "", int(m["seed"]))
            found.setdefault(m["racer"] or "", []).append((key, p))
    race = status.get("race") if isinstance(status.get("race"), dict) else {}
    racer = ""
    if "" not in found:
        racer = str(race.get("winner") or "")
        if racer not in found:
            steps = race.get("best_step") if isinstance(race.get("best_step"), dict) else {}
            bests = race.get("best") if isinstance(race.get("best"), dict) else {}
            best = (status.get("likeness") or {}).get("best")
            mine = [n for n in found if steps.get(n) == step and best is not None and bests.get(n) == best]
            racer = mine[0] if len(mine) == 1 else next(iter(found)) if len(found) == 1 else None
    rows = found.get(racer) if racer is not None else None
    return min(rows)[1] if rows else None


def _newest_sample(job_dir: Path, status: dict, newer_than: float | None) -> Path | None:
    """The first prompt's picture of the step last rendered into samples/ (a race's winner's, when it has any). An edit
    run's edit samples only when it has no other: each is an edit of one of the person's own training photos."""
    rows = []
    for p in _files(job_dir / "samples", newer_than):
        m = _SAMPLE.search(p.stem)
        if m:
            try:
                rows.append((p.stat().st_mtime, int(m[1]), int(m[2]), p.stem[:m.start()], p))
            except OSError:
                pass
    race = status.get("race") if isinstance(status.get("race"), dict) else {}
    winner = race.get("winner")
    if winner:
        rows = [r for r in rows if r[3] == f"{winner}_" or r[3].startswith(f"{winner}_edit_")] or rows
    rows = [r for r in rows if not _EDIT.search(r[3])] or rows  # (edit samples are written after the prompts')
    if not rows:
        return None
    _, step, _, prefix, _ = max(rows, key=lambda r: (r[0], r[1]))
    same = [r for r in rows if r[1] == step and r[3] == prefix]
    # the first prompt; its png rather than a webp beside it (that one can be the animation)
    return min(same, key=lambda r: (r[2], r[4].suffix.lower() != ".png", r[4].name))[4]


def _status(job_dir: Path) -> dict:
    try:
        data = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _candidates(job_dir: Path, status: dict | None, best_step, newer_than: float | None = None,
                probes_newer_than: float | None = None):
    """The pictures that could go, best first. best_step: tried before status.json's own (the Fleet's record can be
    newer than the status downloaded so far). newer_than, probes_newer_than: the oldest sample and probe that are the
    run's own (None: any)."""
    status = status if isinstance(status, dict) else _status(job_dir)
    likeness = status.get("likeness") if isinstance(status.get("likeness"), dict) else {}
    for step in dict.fromkeys((_number(best_step), _number(likeness.get("best_step")))):
        if step:  # (step 0 is the model without the LoRA)
            probe = _best_probe(job_dir, status, step, probes_newer_than)
            if probe is not None:
                yield probe
                break
    sample = _newest_sample(job_dir, status, newer_than)
    if sample is not None:
        yield sample


def pick_picture(job_dir, status: dict | None = None, best_step=None, newer_than: float | None = None,
                 probes_newer_than: float | None = None) -> Path | None:
    """The best probe render, else the newest sample picture; None when the run has no still picture."""
    return next(_candidates(Path(job_dir), status, best_step, newer_than, probes_newer_than), None)


def prepare(path) -> tuple[str, bytes, str] | None:
    """A small JPEG copy of a picture, (file name, bytes, mime type): turned upright, at most 1024 pixels on its
    longest side and 1 MB, with no EXIF, colour profile or text (only the pixels are copied). None when it cannot be
    made; the original is never sent."""
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as opened:
            im = ImageOps.exif_transpose(opened)
            im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else "RGB")
        for side, quality in _SIZES:
            small = im.copy()
            small.thumbnail((side, side), Image.LANCZOS)
            clean = Image.new("RGB", small.size, (255, 255, 255))  # (a new image: nothing of the file's comes along)
            clean.paste(small, mask=small if small.mode == "RGBA" else None)
            out = io.BytesIO()
            clean.save(out, "JPEG", quality=quality)
            if out.tell() <= MAX_BYTES:
                return "picture.jpg", out.getvalue(), "image/jpeg"
    except Exception:  # noqa: BLE001  (no Pillow, a half-written or broken file)
        return None
    return None


def picture_for(job_dir, status: dict | None = None, best_step=None, newer_than: float | None = None,
                probes_newer_than: float | None = None) -> tuple[str, bytes, str] | None:
    """The prepared picture of a run's folder, else None."""
    for path in _candidates(Path(job_dir), status, best_step, newer_than, probes_newer_than):
        made = prepare(path)
        if made is not None:
            return made
    return None


def _running(row: dict) -> bool:
    """That WebUI's process still runs: a killed one, or a power cut, never takes its address back. The start time alone
    does not tell on Windows: it can still be read of a process that ended while its parent holds a handle to it."""
    try:
        import psutil

        return storage.pid_alive(row["pid"]) and abs(psutil.Process(row["pid"]).create_time() - row["created"]) <= 1.0
    except Exception:  # noqa: BLE001  (gone, a broken row, no psutil: no link rather than a dead one)
        return False


def _serving(settings_file) -> list[dict]:
    rows = notify.read_key(settings_file, URL_KEY)
    return [r for r in rows if isinstance(r, dict) and _running(r)] if isinstance(rows, list) else []


def set_address(settings_file, url: str) -> None:
    """url: where this process serves over Tailscale now; "" takes its own back, another WebUI's stays. Raises OSError
    when the file cannot be written."""
    rows = [r for r in _serving(settings_file) if r["pid"] != os.getpid()]
    if url:
        import psutil

        rows.append({"url": url, "pid": os.getpid(), "created": psutil.Process().create_time()})
    notify.write_key(settings_file, URL_KEY, rows)


def run_link(settings_file, run_id: str) -> str:
    """The run's Pictures page at the Tailscale address of the WebUI that serves there now; "" when none does."""
    rows = _serving(settings_file)
    base = rows[-1].get("url") if rows else None
    if not isinstance(base, str) or not base.startswith("https://") or not run_id:
        return ""
    return f"{base.rstrip('/')}/app/runs/{quote(run_id, safe='')}/pictures"


def _wanted(settings: dict, settings_file, event: dict, load: Callable, run_id: Callable) -> dict:
    """What Notifier.post gets besides the event: only what a channel of this event has ticked."""
    key = notify.event_key(event)
    if key not in MEDIA_EVENTS:
        return {}
    channels = [c for c in settings.get("channels", []) if c.get("enabled") and key in c.get("events", [])]
    out: dict = {}
    if any(c.get("send_pictures") for c in channels):
        out["picture"] = load
    if any(c.get("link") for c in channels):
        link = run_link(settings_file, run_id())
        if link:
            out["link"] = link
    return out


def local_media(settings: dict, settings_file, event: dict, job_dir, status: dict | None,
                started: float | None = None) -> dict:
    """For a run of this PC that ended: its job folder, the status.json read at its end and when its process started
    (None: not known)."""
    def run_id() -> str:
        from rulztrainer.app import runs  # (the WebUI only)

        return runs.local_id(job_dir)

    def load():
        since = None if started is None else started - SLACK
        # a run that died before writing its own status.json left the run before's: nothing is read from that one. Its
        # probes are not held to the start: a run carried on can have its best from before the restart
        mine = _new_enough(Path(job_dir) / "status.json", since)
        return picture_for(job_dir, status if mine else {}, newer_than=since)

    return _wanted(settings, settings_file, event, load, run_id)


def fleet_media(settings: dict, settings_file, event: dict, get_fleet: Callable) -> dict:
    """For a vast.ai run that ended (an event of the Fleet's events.jsonl): the files downloaded from it so far."""
    key = str(event.get("run") or "")
    if not key:
        return {}

    def load():
        fleet = get_fleet()
        rec = fleet.load_run(key)
        if not rec:
            return None
        folder = Path(fleet.pull_folder(rec))
        # the folder can still hold an earlier run of this job name: its status.json is not read, its files not sent
        status = _status(folder)
        if rec.get("run_id") and status.get("run_id") != rec["run_id"]:
            status = {}
        started = rec.get("started")
        since = started - FLEET_SLACK if isinstance(started, (int, float)) else None
        return picture_for(folder, status, rec.get("best_step"), newer_than=since, probes_newer_than=since)

    return _wanted(settings, settings_file, event, load, lambda: f"fleet:{key}")
