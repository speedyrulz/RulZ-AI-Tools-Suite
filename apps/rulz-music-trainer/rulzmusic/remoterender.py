# Copied from rulztrainer 4.18.0 apps/RulzTrainer/rulztrainer/remoterender.py
# Adapted for RulZ Music Trainer: songs and their score rows instead of pictures; no deadlines and no shadow round
"""Remote render: a run on a vast.ai instance hands its sample and probe sets to a helper on the user's PC (which
renders them with the family's own stage and scores them with rulzmusic.probes) through round folders, keeps training,
and takes the songs and score rows back when they arrive, in any order. Contract: _research/m7c-contract.md (its
section 8 amendments override sections 1-7).

MT: the probe scores drive no training decision, so nothing waits on a round. A round is taken back and rendered on
the instance from the same saved adapter state only when the helper's heartbeat is stale, when a new set is due while
two rounds are out (the oldest), when it fails, or when its songs do not pass the checks; and at the end of the run
(the drain) when it does not come in time. Nothing here touches the model or the GPU, except `swapped_adapter`, which
the trainer calls for that fallback render.

This module holds both sides' shared pieces (PROTOCOL, the hashes, the folder layout, atomic_rename, the adapter
state format of `lora.pt`, the checks of what comes back) and the instance side: RemoteRenderer."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("rulzmusic")

PROTOCOL = 1
PACKAGE = Path(__file__).resolve().parent
FRESH_SECONDS = 30.0  # a heartbeat (helper.json, the instance's own clock) this recent counts as a helper that is there
MIN_WAIT = 120.0  # MT: the longest the end-of-run drain waits for one round is at least this ...
WAIT_FACTOR = 3.0  # ... or this times the slower of the instance's and the PC's seconds for a set of that kind
MISS_LIMIT = 2  # rounds in a row that did not come back (or came back broken) that end delegation for the run
MAX_OUTSTANDING = 2  # MT (amendment 1): a set due with this many out takes the oldest back
POLL_SECONDS = 0.5  # while the drain waits for a round
SERVICE_SECONDS = 1.0  # MT: during training the round folders are looked at no more than once a second
SUBDIRS = ("rounds", "claimed", "done", "failed", "abandoned")
KINDS = ("probe", "sample")
LORA_NAME = "lora.pt"  # MT: torch.save bytes of adapter_state (RT called its file lora.safetensors)
MAX_PROMPTS = 64  # prompts per round the PC accepts (amendment 5)
MAX_STEPS = 200  # sampler steps the PC accepts
LENGTH_TOLERANCE = 0.10  # a returned song may be this much shorter or longer than the round's seconds
MAX_SCORES_BYTES = 4 * 1024 * 1024
MAX_LABEL = 100  # characters of a rendered_on label
MAX_TRANSCRIPT = 400  # as probes.Scorer keeps it
FAMILY_RATES = {"acestep15": 48000, "stableaudio3": 44100, "yue2": 48000, "heartmula": 48000}  # the rate each family's stage writes
# config keys of the model section that name this machine's files or devices: never part of the recipe, never sent
FILE_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "hf_cache_dir", "device")
# package-relative sources whose bytes decide what a render sounds like and how it is scored; the family's folder
# (every .py beside its stage and everything in its vendor folder) and rulzmusic/scores/ are added by render_sources
RENDER_SOURCES = ["common/lora.py", "common/quant.py", "probes.py"]
_FAMILY_RE = re.compile(r"[a-z0-9_]{1,40}")
_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,120}")
ROW_NUMBERS = ("style_train", "style_held_out", "prompt_match", "from_start", "melody", "lyrics", "wer")
ROW_TRACKS = ("melody_track", "lyrics_track")


class RemoteRenderError(RuntimeError):
    """A finished round could not be taken (a missing, unsafe or wrong file, or a bad score row)."""


class AdapterRestoreError(BaseException):
    """MT (review fix): the live adapter could not be put back after a fallback render. A BaseException on purpose:
    no `except Exception` (remote render's own guard included) may swallow it; the run must end."""


def supported_host() -> bool:
    """The instance side runs on the Linux instance only: a run on the user's own Windows PC has no helper to find."""
    return sys.platform != "win32"


# ------------------------------------------------------------ shared by both sides
def _skip(p: Path) -> bool:
    return "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo") or not p.is_file()


def render_sources(family: str) -> list[Path]:
    """The files render_hash covers, sorted by their package-relative POSIX path: RENDER_SOURCES, every file under
    rulzmusic/scores/, every .py in rulzmusic/families/<family>/ and every file under its vendor/ folder (compiled
    files and __pycache__ left out)."""
    if not isinstance(family, str) or not _FAMILY_RE.fullmatch(family):
        raise ValueError(f"unknown family {family!r}")
    files = [PACKAGE / name for name in RENDER_SOURCES if (PACKAGE / name).is_file()]
    scores = PACKAGE / "scores"
    if scores.is_dir():
        files += [p for p in scores.rglob("*") if not _skip(p)]
    folder = PACKAGE / "families" / family
    if folder.is_dir():
        files += [p for p in folder.glob("*.py") if not _skip(p)]
        vendor = folder / "vendor"
        if vendor.is_dir():
            files += [p for p in vendor.rglob("*") if not _skip(p)]
    return sorted(set(files), key=lambda p: p.relative_to(PACKAGE).as_posix())


def render_hash(family: str) -> str:
    """sha256 over render_sources(family): each file's package-relative name and bytes with CRLF turned into LF (a
    Windows checkout is CRLF, the instance's LF), the first 16 hex digits."""
    h = hashlib.sha256()
    for p in render_sources(family):
        h.update(p.relative_to(PACKAGE).as_posix().encode() + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def recipe_model(model: dict | None) -> dict:
    """The run's model section as it goes into prepare.json and the recipe: FILE_KEYS left out (they name the
    instance's own folders and devices; the PC resolves the model from family + variant with its own table)."""
    return {str(k): v for k, v in sorted((model or {}).items()) if k not in FILE_KEYS}


def recipe_hash(model: dict | None, samples: dict | None, probes: dict | None) -> str:
    """sha256 (first 16 hex digits) over what decides a set's songs and scores: the model section (recipe_model),
    samples {seconds, steps, guidance, seed} and probes {seeds, scores, neutral, held_out} (None without probes). A
    pure function of prepare.json's `model`, `samples` and `probes`, so the PC can work it out again."""
    s = samples or {}
    blob = {"model": recipe_model(model),
            "samples": {k: s.get(k) for k in ("seconds", "steps", "guidance", "seed")},
            "probes": None if probes is None else {k: probes.get(k) for k in ("seeds", "scores", "neutral", "held_out")}}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stage_names(names: list[str]) -> list[str]:
    """The file stems a stage's render writes for one call's prompt names (both families' rule: anything outside
    [A-Za-z0-9._-] becomes "_", leading/trailing dots and underscores go, a repeat gets _2, _3, ...)."""
    used: set[str] = set()
    out = []
    for raw in names:
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._") or "prompt"
        name, n = base, 2
        while name in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name)
        out.append(name)
    return out


def safe_name(name: str) -> bool:
    """A prompt name that may become a file name on both machines: [A-Za-z0-9._-], at most 120 characters, and a
    plain Windows name (no device name such as CON, with or without .wav)."""
    from .webui.jobs import windows_safe_part

    return (isinstance(name, str) and bool(_NAME_RE.fullmatch(name)) and windows_safe_part(name)
            and windows_safe_part(f"{name}.wav"))


def adapter_state(nets: dict) -> dict:
    """The adapter tensors a render uses, as the round's lora.pt holds them: every trainable parameter (what the
    optimizer holds: LoRA A/B, LoKr factors, DoRA magnitude, whatever the family injected), keyed "<net>.<name>"
    (core.loop.trainable_parameters), detached copies on the CPU."""
    from .core.loop import trainable_parameters

    return {k: p.detach().to("cpu", copy=True) for k, p in trainable_parameters(nets).items()}


def load_adapter_state(nets: dict, state: dict) -> None:
    """Copy `state` (adapter_state of a net of the same shape) into the nets' adapter parameters in place, so the
    optimizer, which holds those same tensors, is not disturbed. ValueError when the names or shapes differ."""
    import torch

    from .core.loop import trainable_parameters

    params = trainable_parameters(nets)
    if not isinstance(state, dict) or set(state) != set(params):
        missing = sorted(set(params) - set(state or {}))[:3]
        extra = sorted(set(state or {}) - set(params))[:3]
        raise ValueError(f"the adapter state does not fit this adapter (missing {missing}, unknown {extra})")
    for k, p in params.items():
        t = state[k]
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"the adapter state does not fit this adapter ({k})")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state[k].to(device=p.device, dtype=p.dtype))


@contextlib.contextmanager
def swapped_adapter(nets: dict, state: dict):
    """Within the block the nets' adapter holds `state` (copied in place); the live tensors come back bit for bit in
    `finally`. The optimizer state is never touched (amendment 8)."""
    import torch

    from .core.loop import trainable_parameters

    params = trainable_parameters(nets)
    with torch.no_grad():  # MT: the backup sits on the CPU, so a full GPU cannot fail the swap (review fix)
        live = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
    try:
        load_adapter_state(nets, state)
        yield
    finally:
        try:
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(live[k])
        except Exception as e:  # MT (review fix): half-restored weights must never train on
            raise AdapterRestoreError(f"the live adapter weights could not be restored after a fallback render: {e}") \
                from e


def state_to_bytes(state: dict) -> bytes:
    """adapter_state as the bytes of a round's lora.pt (torch.save; read it back with state_from_bytes)."""
    import torch

    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def state_from_bytes(data: bytes) -> dict:
    """A round's lora.pt: torch.load with weights_only=True (never pickle), checked to be {str: tensor}."""
    import torch

    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                              for k, v in state.items()):
        raise ValueError("lora.pt is not an adapter state")
    return state


def remote_dir(job_dir) -> Path:
    return Path(job_dir) / "remote_render"


def round_name(seq: int, kind: str, step: int) -> str:
    return f"{seq:06d}_{kind}_{step}"


def parse_round_name(name: str) -> tuple[int, str, int] | None:
    """(seq, kind, step) of a round folder's name, or None when it is not one."""
    m = re.fullmatch(r"(\d{6})_(probe|sample)_(\d{1,9})", str(name))
    return (int(m.group(1)), m.group(2), int(m.group(3))) if m else None


def round_path(root, state: str, name: str) -> Path:
    """root/<state>/<round name>; state is one of SUBDIRS."""
    if state not in SUBDIRS:
        raise ValueError(f"unknown round state {state!r}")
    return Path(root) / state / name


def write_json(path, data) -> None:
    """Atomic write (a reader sees the old file or the whole new one)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None, limit: int | None = None):
    try:
        p = Path(path)
        if limit is not None and p.stat().st_size > limit:
            return default
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def atomic_rename(src, dst) -> bool:
    """Move src to dst (a folder moves whole); False when src is gone or dst exists. Of two renames of one source
    only one succeeds: that is how the trainer and the helper settle who has a round."""
    src, dst = Path(src), Path(dst)
    if not src.exists() or dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
    except OSError:
        return False
    return True


def _number(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:  # MT: a JSON integer too large for a float (review fix)
        return None
    return f if math.isfinite(f) else None


def check_wav(path, rate: int | None, seconds: float) -> float:
    """A returned song before the instance uses it (amendment 9): a regular file (no link), a size that fits
    `seconds` of stereo float audio, a WAV at `rate` (when known) whose length is within 10% of `seconds`. Returns
    its length in seconds; RemoteRenderError otherwise."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except OSError:
        raise RemoteRenderError(f"{path.name} is missing") from None
    if not stat.S_ISREG(st.st_mode):
        raise RemoteRenderError(f"{path.name} is not a plain file")
    limit = 1024 * 1024 + int(float(seconds) * (1 + LENGTH_TOLERANCE) * (rate or 48000) * 2 * 4)
    if st.st_size > limit:
        raise RemoteRenderError(f"{path.name} is too large ({st.st_size} bytes)")
    try:
        import soundfile as sf

        info = sf.info(str(path))
    except Exception as e:
        raise RemoteRenderError(f"{path.name} is not a readable WAV ({type(e).__name__})") from None
    if (info.format or "").upper() != "WAV":
        raise RemoteRenderError(f"{path.name} is not a WAV")
    if rate and int(info.samplerate) != int(rate):
        raise RemoteRenderError(f"{path.name} is {info.samplerate} Hz, not {rate} Hz")
    if info.channels not in (1, 2):
        raise RemoteRenderError(f"{path.name} has {info.channels} channels")
    length = info.frames / float(info.samplerate or 1)
    if abs(length - float(seconds)) > LENGTH_TOLERANCE * float(seconds):
        raise RemoteRenderError(f"{path.name} is {length:.1f}s long, not about {float(seconds):.1f}s")
    return round(length, 2)


def check_rows(raw, prompts: list[dict], step: int, paths: dict[str, str], tracks, label: str) -> list[dict]:
    """The score rows a helper sent for a probe round, checked and rebuilt from the round's own data: exactly one row
    per prompt (probe and seed of the round), numbers finite or null, tracks one of the run's training songs, short
    texts; step, probe_id and path always come from the round (`paths`: prompt name -> the run's relative path), never
    from the PC. Rows come back in the round's prompt order. RemoteRenderError on anything else."""
    if not isinstance(raw, list) or len(raw) != len(prompts):
        raise RemoteRenderError("the score rows do not match the round's songs")
    index = {(p["probe"], int(p["seed"])): i for i, p in enumerate(prompts)}
    tracks = set(tracks or ())
    rows: list[dict | None] = [None] * len(prompts)
    for r in raw:
        if not isinstance(r, dict) or not isinstance(r.get("probe"), str) or isinstance(r.get("seed"), bool) \
                or not isinstance(r.get("seed"), int):
            raise RemoteRenderError("a score row is malformed")
        i = index.get((r["probe"], r["seed"]))
        if i is None:
            raise RemoteRenderError(f"a score row names a song that is not in the round ({r['probe'][:40]!r})")
        if rows[i] is not None:
            raise RemoteRenderError("two score rows for one song")
        p = prompts[i]
        out: dict[str, Any] = {"step": int(step), "probe": p["probe"], "probe_id": p.get("id") or p["probe"],
                               "seed": int(p["seed"]), "path": paths[p["name"]]}
        for k in ROW_NUMBERS:
            v = r.get(k)
            if v is not None and _number(v) is None:
                raise RemoteRenderError(f"score row {p['name']}: {k} is not a finite number")
            out[k] = None if v is None else float(v)
        for k in ROW_TRACKS:
            v = r.get(k)
            if v is not None and (not isinstance(v, str) or v not in tracks):
                raise RemoteRenderError(f"score row {p['name']}: {k} is not one of the run's songs")
            out[k] = v
        if not isinstance(r.get("flagged", False), bool):
            raise RemoteRenderError(f"score row {p['name']}: flagged is not true or false")
        out["flagged"] = bool(r.get("flagged", False))
        aes = r.get("aesthetics")
        if aes is not None:
            if not isinstance(aes, dict) or len(aes) > 8 or not all(
                    isinstance(k, str) and re.fullmatch(r"[A-Za-z_]{1,16}", k) and _number(v) is not None
                    for k, v in aes.items()):
                raise RemoteRenderError(f"score row {p['name']}: aesthetics is malformed")
            aes = {k: float(v) for k, v in aes.items()}
        out["aesthetics"] = aes
        if "transcript" in r:
            if not isinstance(r["transcript"], str):
                raise RemoteRenderError(f"score row {p['name']}: transcript is not text")
            out["transcript"] = r["transcript"][:MAX_TRANSCRIPT]
        on = r.get("rendered_on")
        out["rendered_on"] = (on if isinstance(on, str) and 0 < len(on) <= MAX_LABEL and on.isprintable()
                              else label)
        rows[i] = out
    return [r for r in rows if r is not None]


# ------------------------------------------------------------ the instance side
@dataclasses.dataclass
class Round:
    """One set handed to the helper, with the adapter state its songs are of (kept for the instance's own render when
    the round comes back late, failed or broken: at most MAX_OUTSTANDING of these are held)."""
    seq: int
    kind: str  # probe | sample
    step: int
    name: str
    prompts: list  # [{name, caption, lyrics, probe, id, seed, own}]; name is the file stem
    state: dict
    seconds: float
    submitted: float
    why: str = ""  # why the round is being taken back


@dataclasses.dataclass
class Taken:
    """A finished round's songs, moved into the run's samples/step-NNNNNN/, and its checked score rows."""
    samples: list  # [{"step", "name", "path" (absolute), "seconds"}] in prompt order
    rows: list | None  # probe rounds the PC scored: the checked rows; None: the instance scores the songs itself
    seconds: float
    host: str = ""
    gpu: str = ""

    @property
    def label(self) -> str:
        return f"{self.host} {self.gpu}".strip() or "helper"


class RemoteRenderer:
    """The trainer's side: publishes the run, watches the helper's heartbeat and ready file, writes rounds, and takes
    their songs and score rows back (or takes back a round the helper did not bring; the trainer then renders it
    itself from the round's saved state)."""

    def __init__(self, job_dir, family: str, *, sample_rate: int | None = None, clock=time.time, sleep=time.sleep):
        self.job_dir = Path(job_dir)
        self.root = remote_dir(job_dir)
        self.family = family
        self.sample_rate = sample_rate if sample_rate is not None else FAMILY_RATES.get(family)
        self.clock, self.sleep = clock, sleep
        self.run_token = self.recipe = self.render = ""
        self.prepared = False  # prepare/ is written: delegation may start (amendment 4)
        self.tracks: list[str] = []  # the run's training songs a score row may name as a track
        self.wanted_scores: list[str] = []  # the scores the run's probes ask for
        self.helper: dict | None = None  # the last helper.json
        self.ready: dict | None = None  # ready.json once it matches this run
        self._mtimes: dict[str, tuple] = {}
        self._announced = False  # the log last said a helper is there
        self._slow_said: dict[str, bool] = {}  # the log said the PC is too slow for a kind
        self.own_seconds: dict[str, float] = {}  # the instance's own seconds for a whole set, per kind
        self.set_times: dict[str, list[float]] = {}  # wall clock at the last two sets due, per kind
        self.seq = 0
        self.rounds: list[Round] = []  # rounds handed over and not yet settled, oldest first
        self.misses = 0  # rounds in a row that did not come back (or came back broken)
        self.off_reason = ""  # why delegation ended for the run
        self.first_round = True
        self._last_service = float("-inf")
        self.stats = {"rounds": 0, "taken_back": 0, "waited": 0.0}

    # -------------------------------------------------------- the run
    def start_run(self, job: str, model: dict | None, samples: dict | None, probes: dict | None) -> str:
        """Clear remote_render/ (a resume or a crashed run leaves nothing a helper could render into a dead run) and
        publish the run with run.json, which is what a helper finds a run by. prepare/ follows after the first set
        this process renders (write_prepare). Returns the run token."""
        shutil.rmtree(self.root, ignore_errors=True)
        for sub in ("prepare", *SUBDIRS):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.run_token = uuid.uuid4().hex
        self.render = render_hash(self.family)
        self.recipe = recipe_hash(model, samples, probes)
        write_json(self.root / "run.json",
                   {"protocol": PROTOCOL, "run_token": self.run_token, "job": job, "family": self.family,
                    "render_hash": self.render, "recipe_hash": self.recipe, "created": self.clock()})
        return self.run_token

    def write_prepare(self, fields: dict, scorer=None) -> None:
        """prepare/: the scorer's references first (refs.npz + refs.json, Scorer.export_references), then
        prepare.json (`fields` plus protocol, run token, hashes, family and the refs' names), which a helper waits
        for. From here on rounds may be delegated."""
        folder = self.root / "prepare"
        folder.mkdir(parents=True, exist_ok=True)
        data = dict(fields)
        data.update({"protocol": PROTOCOL, "run_token": self.run_token, "render_hash": self.render,
                     "recipe_hash": self.recipe, "family": self.family, "sample_rate": self.sample_rate,
                     "refs": None, "refs_meta": None})
        if scorer is not None:
            scorer.export_references(folder)
            data.update({"refs": "refs.npz", "refs_meta": "refs.json"})
            self.tracks = sorted(getattr(scorer, "tracks", {}) or {})
            self.wanted_scores = list(getattr(getattr(scorer, "settings", None), "scores", []) or [])
        write_json(folder / "prepare.json", data)
        self.prepared = True

    def close(self) -> None:
        """The run is over: remote_render/ goes (its lora.pt copies are large; amendment 6)."""
        self.rounds.clear()
        shutil.rmtree(self.root, ignore_errors=True)

    # -------------------------------------------------------- the helper
    def _changed(self, path: Path) -> bool:
        """The file is new or rewritten since the last look (False too when it is not there)."""
        try:
            st = path.stat()
        except OSError:
            self._mtimes.pop(str(path), None)
            return False
        key = (st.st_mtime_ns, st.st_size)
        if self._mtimes.get(str(path)) == key:
            return False
        self._mtimes[str(path)] = key
        return True

    def helper_fresh(self) -> bool:
        h = self.helper
        if not (isinstance(h, dict) and h.get("run_token") == self.run_token):
            return False
        t = _number(h.get("time"))
        return t is not None and abs(self.clock() - t) <= FRESH_SECONDS

    @property
    def label(self) -> str:
        r = self.ready or {}
        return f"{r.get('host', '')} {r.get('gpu', '')}".strip()[:MAX_LABEL] or "helper"

    def poll(self) -> None:
        """One small look: helper.json and the ready / not-ready files, each read only when it changed (a heartbeat
        that looks stale is read again even then: coarse file times can hide a rewrite at the same size)."""
        hp = self.root / "helper.json"
        if self._changed(hp) or (self.helper is not None and not self.helper_fresh()):
            self.helper = read_json(hp, limit=65536)
        elif not hp.exists():
            self.helper = None
        ready_path = self.root / "prepare" / "ready.json"
        if self._changed(ready_path):
            self._read_ready(read_json(ready_path, limit=65536))
        elif not ready_path.exists():
            self.ready = None
        nr = self.root / "prepare" / "not_ready.json"
        if self._changed(nr):
            d = read_json(nr, limit=65536) or {}
            if isinstance(d, dict) and d.get("run_token") == self.run_token:
                log.warning("Remote render: the helper cannot render this run: %s",
                            str(d.get("reason") or "no reason given")[:300])
        usable = self.ready is not None and self.helper_fresh() and not self.off_reason
        if usable and not self._announced:
            log.info("Remote render: helper %s is ready; sample and probe sets go there now (%s)", self.label,
                     "it scores them too" if self.pc_scores() else "this instance scores what comes back")
        elif self._announced and not usable and self.ready is not None and not self.off_reason:
            log.warning("Remote render: the helper %s has gone quiet (no heartbeat for %.0fs); sets render here until "
                        "it is back", self.label, self.clock() - (_number((self.helper or {}).get("time")) or 0.0))
        self._announced = usable

    def _read_ready(self, d) -> None:
        d = d if isinstance(d, dict) else {}
        want = (self.run_token, self.recipe, self.render)
        got = (d.get("run_token"), d.get("recipe_hash"), d.get("render_hash"))
        if got == want:
            if self.ready is None or self.ready.get("time") != d.get("time"):
                self.first_round = True  # (a restarted helper loaded its model again: its first round warms up)
            self.ready = d
            return
        self.ready = None
        if d:
            what = ("another run" if got[0] != want[0] else "different model or set settings"
                    if got[1] != want[1] else "another version of the render code")
            log.warning("Remote render: the helper's ready file is for %s; nothing is sent to it", what)

    def pc_scores(self) -> bool:
        """The helper scores probe rounds itself: its ready.json `scores` hold every score the run asks for. An empty
        list, a missing one or one that lacks a score: the instance scores the songs that come back."""
        have = (self.ready or {}).get("scores")
        return isinstance(have, list) and bool(have) and set(self.wanted_scores) <= set(have)

    def pc_seconds(self, kind: str) -> float | None:
        """The PC's seconds for a whole set of `kind`: helper.json's set_seconds (from real rounds), else
        ready.json's (from its self-check); None when it gave none."""
        for d in (self.helper, self.ready):
            v = _number(((d or {}).get("set_seconds") or {}).get(kind)) if isinstance((d or {}).get("set_seconds"),
                                                                                       dict) else None
            if v is not None and v > 0:
                return v
        return None

    def note_set(self, kind: str) -> None:
        """A set of `kind` is due now: the wall clock of the last two is what the PC's speed is compared with."""
        self.set_times[kind] = (self.set_times.get(kind, []) + [self.clock()])[-2:]

    def interval(self, kind: str) -> float | None:
        t = self.set_times.get(kind) or []
        return t[1] - t[0] if len(t) == 2 else None

    def note_own(self, kind: str, seconds: float) -> None:
        """The instance rendered (and scored) a whole set of `kind` in `seconds`."""
        if seconds > 0:
            self.own_seconds[kind] = float(seconds)

    def can_delegate(self, kind: str) -> bool:
        """A set of `kind` may go to the helper: prepare/ is written, ready.json matches this run, the heartbeat is
        fresh, the helper renders that kind, delegation has not ended, the instance has timed a set of that kind,
        and the PC's seconds for such a set (when it said) fit in the wall time between two sets of it."""
        if not self.prepared or self.off_reason:
            return False
        self.poll()
        if self.ready is None or not self.helper_fresh() or kind not in self.own_seconds:
            return False
        kinds = self.ready.get("kinds")
        if isinstance(kinds, list) and kind not in kinds:
            return False
        pc, gap = self.pc_seconds(kind), self.interval(kind)
        slow = pc is not None and gap is not None and pc > gap
        if slow != self._slow_said.get(kind, False):
            if slow:
                log.info("Remote render: the PC needs about %.0fs for a %s set and one is due every %.0fs here, so "
                         "%s sets render on the instance", pc, kind, gap, kind)
            else:
                log.info("Remote render: the PC keeps up with the %s sets again; they go there", kind)
            self._slow_said[kind] = slow
        return not slow

    def wait_cap(self, kind: str) -> float:
        """The longest the end-of-run drain waits for one round: max(120 s, 3 x the slower of the instance's and the
        PC's seconds for a set of that kind)."""
        return max(MIN_WAIT, WAIT_FACTOR * max(self.own_seconds.get(kind, 0.0), self.pc_seconds(kind) or 0.0))

    # -------------------------------------------------------- rounds
    def submit(self, kind: str, step: int, prompts: list[dict], state: dict, *, seconds: float, steps: int,
               guidance: float, seed: int) -> Round:
        """Hand the helper a set: round.json and lora.pt written under rounds/.tmp-<seq>, then renamed to
        rounds/<seq>_<kind>_<step> (a helper never sees half a round). Each prompt's `name` is the file stem its
        song must come back as (out/<name>.wav)."""
        if kind not in KINDS:
            raise ValueError(f"unknown round kind {kind!r}")
        if not prompts or len(prompts) > MAX_PROMPTS or not all(safe_name(p.get("name")) for p in prompts):
            raise RemoteRenderError("the set's prompt names cannot be sent")
        self.seq += 1
        name = round_name(self.seq, kind, step)
        deadline_s = self.wait_cap(kind) * (2 if self.first_round else 1)  # for the helper's own stall caps
        tmp = self.root / "rounds" / f".tmp-{self.seq}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            (tmp / LORA_NAME).write_bytes(state_to_bytes(state))
            write_json(tmp / "round.json", {"protocol": PROTOCOL, "run_token": self.run_token, "seq": self.seq,
                                            "kind": kind, "step": int(step), "prompts": prompts,
                                            "seconds": float(seconds), "steps": int(steps),
                                            "guidance": float(guidance), "seed": int(seed), "deadline_s": deadline_s})
        except BaseException:  # MT: a full disk leaves no half-written round behind (review fix)
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        if not atomic_rename(tmp, round_path(self.root, "rounds", name)):
            shutil.rmtree(tmp, ignore_errors=True)
            raise RemoteRenderError(f"could not publish round {name}")
        self.first_round = False
        r = Round(self.seq, kind, int(step), name, [dict(p) for p in prompts], state, float(seconds), self.clock())
        self.rounds.append(r)
        return r

    def check(self, r: Round) -> str:
        """open (the helper has it), done, failed, or late (the helper's heartbeat is stale: take it back)."""
        if round_path(self.root, "done", r.name).is_dir():
            return "done"
        if round_path(self.root, "failed", r.name).is_dir():
            return "failed"
        if not self.helper_fresh():
            r.why = "the helper stopped answering"
            return "late"
        return "open"

    def reclaim(self, r: Round) -> str:
        """Take a round back: rounds/ or claimed/ -> abandoned/. Whichever rename succeeds wins, so when the helper's
        done/ (or failed/) rename won, that is the answer: "done", "failed"; else "abandoned"."""
        for _ in range(3):
            for state in ("rounds", "claimed"):
                if atomic_rename(round_path(self.root, state, r.name), round_path(self.root, "abandoned", r.name)):
                    return "abandoned"
            if round_path(self.root, "done", r.name).is_dir():
                return "done"
            if round_path(self.root, "failed", r.name).is_dir():
                return "failed"
        return "abandoned"

    def due(self, force: bool = False) -> list[tuple[Round, str]]:
        """The rounds to settle now, oldest first: (round, "done" | "failed" | "abandoned"). A round whose helper
        went stale is taken back here. Looks at most once a SERVICE_SECONDS unless `force` (a stat or two per
        round)."""
        now = self.clock()
        if not self.rounds or (not force and now - self._last_service < SERVICE_SECONDS):
            return []
        self._last_service = now
        self.poll()
        out = []
        for r in list(self.rounds):
            state = self.check(r)
            if state == "late":
                state = self.reclaim(r)
            if state != "open":
                out.append((r, state))
        return out

    def take_back_oldest(self) -> tuple[Round, str]:
        """A set is due with MAX_OUTSTANDING rounds out (amendment 1): the oldest is taken back."""
        r = self.rounds[0]
        r.why = f"a new set was due with {len(self.rounds)} rounds still out"
        state = self.check(r)
        if state in ("open", "late"):
            state = self.reclaim(r)
        return r, state

    def wait_for(self, r: Round, should_stop: Callable[[], bool] = lambda: False) -> str:
        """The end-of-run drain: wait (polling) while the helper is fresh, up to wait_cap(kind), then take the round
        back. Returns "done", "failed", "abandoned", or "stopped" when should_stop() said so first (the round is then
        left for abandon_all)."""
        t0 = self.clock()
        cap = self.wait_cap(r.kind)
        w0 = time.monotonic()
        try:
            while True:
                self.poll()
                state = self.check(r)
                if state != "open":
                    break
                if should_stop():
                    return "stopped"
                if self.clock() - t0 >= cap:
                    r.why = f"no songs within {cap:.0f}s of waiting for them at the end of the run"
                    state = "late"
                    break
                self.sleep(POLL_SECONDS)
        finally:
            self.stats["waited"] += time.monotonic() - w0
        return self.reclaim(r) if state == "late" else state

    def settle(self, r: Round, state: str) -> Taken | None:
        """Finish a round that left the helper: "done" -> its songs (and rows) checked and moved (Taken); anything
        else, or a done round that does not pass the checks -> None, a counted miss: the caller renders it on the
        instance from r.state. The round's folders are removed either way."""
        if r in self.rounds:
            self.rounds.remove(r)
        why = r.why
        got = None
        if state == "done":
            try:
                got = self.take(r)
            except (RemoteRenderError, OSError, ValueError) as e:
                why = f"its songs could not be used: {e}"
        elif state == "failed":
            err = read_json(round_path(self.root, "failed", r.name) / "error.json", limit=65536) or {}
            text = str(err.get("error") or "no reason given").strip() if isinstance(err, dict) else "no reason given"
            why = f"the helper failed it: {(text.splitlines() or ['no reason given'])[-1][:300]}"
        for sub in ("abandoned", "failed", "done"):
            shutil.rmtree(round_path(self.root, sub, r.name), ignore_errors=True)
        if got is not None:
            self.misses = 0
            self.stats["rounds"] += 1
            return got
        self._miss(r, why or "no reason given")
        return None

    def take(self, r: Round) -> Taken:
        """Check a done round (every song a WAV of the run's rate and about the round's seconds; for a probe round
        the PC scored, exactly one checked score row per song) and move its songs to the run's
        samples/step-NNNNNN/<name>.wav, the names inline renders use. Nothing is moved unless all of it passes;
        no path the PC wrote is used. RemoteRenderError otherwise."""
        from .status import rel_path

        self.poll()  # (whether the helper scores comes from its ready file)
        d = round_path(self.root, "done", r.name)
        out = d / "out"
        if out.is_symlink() or not out.is_dir():
            raise RemoteRenderError("the round has no out/ folder")
        info = read_json(d / "done.json", limit=65536)
        info = info if isinstance(info, dict) else {}
        lengths = {p["name"]: check_wav(out / f"{p['name']}.wav", self.sample_rate, r.seconds) for p in r.prompts}
        folder = self.job_dir / "samples" / f"step-{r.step:06d}"
        dest = {p["name"]: folder / f"{p['name']}.wav" for p in r.prompts}
        host = str(info.get("host") or (self.ready or {}).get("host") or "")[:MAX_LABEL]
        gpu = str(info.get("gpu") or (self.ready or {}).get("gpu") or "")[:MAX_LABEL]
        label = f"{host} {gpu}".strip() or self.label
        rows = None
        if r.kind == "probe" and self.pc_scores():
            sp = out / "scores.json"
            if sp.is_symlink() or not sp.is_file() or sp.stat().st_size > MAX_SCORES_BYTES:
                raise RemoteRenderError("scores.json is missing or too large")
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise RemoteRenderError(f"scores.json is unreadable ({type(e).__name__})") from None
            rows = check_rows(raw, r.prompts, r.step, {n: rel_path(self.job_dir, p) for n, p in dest.items()},
                              self.tracks, label)
        folder.mkdir(parents=True, exist_ok=True)
        for p in r.prompts:
            os.replace(out / f"{p['name']}.wav", dest[p["name"]])
        samples = [{"step": r.step, "name": p["name"], "path": str(dest[p["name"]]), "seconds": lengths[p["name"]]}
                   for p in r.prompts]
        return Taken(samples, rows, float(_number(info.get("seconds")) or 0.0), host, gpu)

    def abandon_all(self) -> list[tuple[Round, Taken]]:
        """A stopped run (STOP): every round still out is taken back and NOT rendered (amendment: they were never
        promised). A round whose done/ rename already won is taken as it is (no render needed). Returns those."""
        got = []
        for r in list(self.rounds):
            state = self.check(r)
            if state in ("open", "late"):
                state = self.reclaim(r)
            self.rounds.remove(r)
            if state == "done":
                try:
                    got.append((r, self.take(r)))
                except (RemoteRenderError, OSError, ValueError) as e:
                    log.info("Remote render: round %s came back but cannot be used (%s); dropped (the run stopped)",
                             r.name, e)
            for sub in ("abandoned", "failed", "done", "rounds", "claimed"):
                shutil.rmtree(round_path(self.root, sub, r.name), ignore_errors=True)
        return got

    def _miss(self, r: Round, why: str) -> None:
        self.misses += 1
        self.stats["taken_back"] += 1
        log.warning("Remote render: round %s (step %d) did not come back usable (%s); it renders here from the same "
                    "weights", r.name, r.step, why)
        if self.misses >= MISS_LIMIT and not self.off_reason:
            self.off_reason = f"{self.misses} rounds in a row did not come back usable ({why})"
            log.warning("Remote render: %s; every set renders on the instance for the rest of the run", self.off_reason)

    def summary(self) -> str:
        s = self.stats
        return (f"{s['rounds']} set(s) rendered on the helper, {s['taken_back']} taken back and rendered here; the "
                f"end of the run waited {s['waited']:.0f}s for the helper")
