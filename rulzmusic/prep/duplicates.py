"""CLAP embeddings and a dataset's reviewable duplicate report.

How a pair is scored (measured with tools/eval_duplicates.py, see DUPLICATE_THRESHOLD):

- Each song is brought to LOUDNESS_LUFS first. Raw CLAP embeddings move with the level: a copy 6 dB quieter scored
  as low as 0.93 against its original.
- The song is cut into WINDOW_SECONDS windows every HOP_SECONDS. Each window's embedding is kept, so a crop or a copy
  with a cut start can still be matched window by window.
- Before comparing, a fixed reference vector (the mean window embedding of a set of songs, clap_reference.json) is
  subtracted. Raw CLAP puts all music in one narrow cone: different pop songs scored up to 0.998 against each other.
- The score is the larger of two cosines: whole song (mean of the centred windows) and window by window (each window
  of the shorter song against its best match in the other, averaged).
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from rulzmusic.prep.store import STORE_DIR, atomic_write, dataset_lock

CLAP_REPO = "laion/larger_clap_music"
CLAP_DOWNLOAD_MB = 780
# the repository has only pytorch_model.bin (no safetensors): the download must include it
CLAP_DOWNLOAD_PATTERNS = ["*.json", "*.txt", "*.bin"]
CLAP_RATE = 48000
WINDOW_SECONDS = 10
HOP_SECONDS = 5
MAX_WINDOWS = 72  # six minutes at a 5 s hop; longer songs get this many windows, evenly spread
LOUDNESS_LUFS = -14.0
METHOD = "clap-windows-v1"  # cached embeddings of another method are made again
# Measured 2026-11-29 on JamendoLyrics' 20 English songs with tools/eval_duplicates.py (CPU), the reference taken from
# one half and tested on the other, both ways round: at 0.85 no pair of different songs was flagged (0 of 90) and 79 of
# 80 altered copies were (an MP3 at 96 kbps, the first 3 s cut, 6 dB quieter, a 30 s crop); the one missed was a cut
# copy at 0.78. Different songs reached 0.83.
DUPLICATE_THRESHOLD = 0.85
REPORT_NAME = "duplicates.json"
REFERENCE_FILE = Path(__file__).with_name("clap_reference.json")


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm == 0):
        raise ValueError("embedding has no finite magnitude")
    return x / norm


def _windows(x: np.ndarray) -> np.ndarray:
    """A song's embedding as a [windows, dim] matrix of unit rows (a single vector counts as one window)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or not x.shape[0]:
        raise ValueError("expected a [windows, dim] embedding")
    return _unit(x)


def window_starts(length: int, rate: int = CLAP_RATE) -> list[int]:
    """Start samples of the windows of a song `length` samples long."""
    size, hop = WINDOW_SECONDS * rate, HOP_SECONDS * rate
    starts = list(range(0, max(1, length - size + 1), hop))
    if len(starts) > MAX_WINDOWS:
        starts = [int(s) for s in np.linspace(0, starts[-1], MAX_WINDOWS)]
    return starts


@lru_cache(maxsize=1)
def reference() -> np.ndarray:
    """The shipped reference vector that is subtracted before comparing (clap_reference.json)."""
    data = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    return _unit(np.asarray(data["vector"], dtype=np.float32))


def _centred(windows: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return _unit(_windows(windows) - ref)


def score(a: np.ndarray, b: np.ndarray, ref: np.ndarray | None = None) -> float:
    """How alike two songs are: the larger of the whole-song and the window-by-window cosine of the centred windows."""
    ref = reference() if ref is None else _unit(ref)
    ca, cb = _centred(a, ref), _centred(b, ref)
    whole = float(_unit(ca.mean(axis=0)) @ _unit(cb.mean(axis=0)))
    short, long = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    windows = float((short @ long.T).max(axis=1).mean())
    return max(whole, windows)


class ClapEmbedder:
    def __init__(self, model_path: str, device: str):
        import torch
        from transformers import AutoProcessor, ClapModel

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = ClapModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float32).to(device)
        self.model.eval()

    def embed(self, wave: np.ndarray, sr: int, batch: int = 8) -> np.ndarray:
        """The song's window embeddings, [windows, dim] unit rows, after loudness matching."""
        import librosa
        import torch

        from rulzmusic.prep.loudness import match_loudness

        audio = np.asarray(wave, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=0)
        if audio.ndim != 1 or not audio.size or sr <= 0:
            raise ValueError("expected nonempty mono or channel-first audio and a positive sample rate")
        if sr != CLAP_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=CLAP_RATE)
        audio, _ = match_loudness(audio, CLAP_RATE, LOUDNESS_LUFS)
        size = WINDOW_SECONDS * CLAP_RATE
        starts = window_starts(len(audio))
        rows = []
        for i in range(0, len(starts), batch):
            pieces = [audio[s:s + size] for s in starts[i:i + batch]]
            inputs = self.processor(audio=pieces, sampling_rate=CLAP_RATE, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                features = self.model.get_audio_features(**inputs)
            if hasattr(features, "pooler_output"):
                features = features.pooler_output
            rows.append(features.detach().float().cpu().numpy())
        return _windows(np.concatenate(rows))

    def close(self) -> None:
        self.model = None
        self.processor = None


def _relative(dataset, audio) -> str:
    return Path(audio).resolve().relative_to(Path(dataset).resolve()).as_posix()


def _cache_path(dataset, rel: str) -> Path:
    return Path(dataset) / STORE_DIR / "embeddings" / (hashlib.sha256(rel.encode("utf-8")).hexdigest() + ".npz")


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


def _meta(rel: str, size: int, mtime_ns: int, model: str) -> str:
    return json.dumps({"path": rel, "size": size, "mtime_ns": mtime_ns, "model": model, "method": METHOD},
                      sort_keys=True)


def cached_embedding(dataset, audio) -> np.ndarray | None:
    """The song's cached window embeddings, or None when there are none for its current file, model and method."""
    try:
        rel = _relative(dataset, audio)
        stat = Path(audio).stat()
        with np.load(_cache_path(dataset, rel), allow_pickle=False) as data:
            if str(data["meta"]) != _meta(rel, stat.st_size, stat.st_mtime_ns, CLAP_REPO):
                return None
            return _windows(data["windows"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_embedding(dataset, audio, windows: np.ndarray, model: str = CLAP_REPO,
                   source_stat: tuple[int, int] | None = None) -> None:
    """Cache a song's window embeddings. `source_stat` is (size, mtime_ns) taken before the song was read: when the
    file changed since, nothing is written and ValueError is raised."""
    rel = _relative(dataset, audio)
    matrix = _windows(windows)
    with dataset_lock(dataset):
        stat = Path(audio).stat()
        if source_stat is not None and tuple(source_stat) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("the song changed while it was being compared")
        buf = io.BytesIO()
        np.savez(buf, windows=matrix, meta=np.array(_meta(rel, stat.st_size, stat.st_mtime_ns, model)))
        path = _cache_path(dataset, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, buf.getvalue())


def find_pairs(embeddings: dict[str, np.ndarray], threshold: float, ref: np.ndarray | None = None) -> list[dict]:
    """[{"a", "b", "score"}] for every pair scoring at least `threshold`, a < b, highest score first."""
    ref = reference() if ref is None else ref
    names = sorted(embeddings)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            value = score(embeddings[a], embeddings[b], ref)
            if value >= threshold:
                pairs.append({"a": a, "b": b, "score": round(value, 4)})
    return sorted(pairs, key=lambda p: (-p["score"], p["a"], p["b"]))


def load_report(dataset) -> dict:
    report = _read(Path(dataset) / STORE_DIR / REPORT_NAME, {})
    if not isinstance(report, dict):
        report = {}
    report = {"model": report.get("model", CLAP_REPO), "threshold": report.get("threshold", DUPLICATE_THRESHOLD),
              "pairs": report.get("pairs", []), "dismissed": report.get("dismissed", []),
              "updated": report.get("updated"), "_dataset": str(Path(dataset).resolve())}
    return report


def _save_report(dataset, report: dict) -> dict:
    report["updated"] = datetime.now(timezone.utc).isoformat()
    _write(Path(dataset) / STORE_DIR / REPORT_NAME, {k: v for k, v in report.items() if k != "_dataset"})
    return report


def save_report(dataset, pairs, threshold, model=CLAP_REPO) -> dict:
    with dataset_lock(dataset):
        report = load_report(dataset)
        report.update(model=model, threshold=threshold, pairs=pairs)
        return _save_report(dataset, report)


def dismiss_pair(dataset, a: str, b: str) -> dict:
    with dataset_lock(dataset):
        report = load_report(dataset)
        pair = sorted((a, b))
        if pair not in report["dismissed"]:
            report["dismissed"].append(pair)
        return _save_report(dataset, report)


def visible_pairs(report: dict) -> list[dict]:
    """The report's pairs that were not dismissed and whose songs both still exist inside the dataset."""
    root = Path(report["_dataset"]).resolve()
    dismissed = {tuple(sorted(pair)) for pair in report.get("dismissed", [])}

    def exists(name):
        path = (root / name).resolve()
        return path.is_relative_to(root) and path.is_file()

    return [p for p in report.get("pairs", []) if tuple(sorted((p["a"], p["b"]))) not in dismissed
            and exists(p["a"]) and exists(p["b"])]
