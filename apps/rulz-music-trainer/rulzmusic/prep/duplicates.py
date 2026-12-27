"""CLAP embeddings and a dataset's reviewable duplicate report.

How a pair is scored (measured with tools/eval_duplicates.py, see DUPLICATE_THRESHOLD):

- Each song is brought to LOUDNESS_LUFS first. Raw CLAP embeddings move with the level: a copy 6 dB quieter scored
  as low as 0.93 against its original.
- The song is cut into WINDOW_SECONDS windows every HOP_SECONDS. Each window's embedding is kept, so a crop or a copy
  with a cut start can still be matched window by window.
- Before comparing, a fixed reference vector (the mean window embedding of a set of songs, clap_reference.json) is
  subtracted. Raw CLAP puts all music in one narrow cone: different pop songs scored up to 0.998 against each other.
- The score is the aligned window cosine: the shorter song slides along the longer one a window at a time, and the
  best mean cosine of windows side by side counts. A copy lines up in order; a short song matching scattered windows
  of an unrelated one does not (free best-match per window flagged 4 of 180 such 30 s excerpts). For songs of
  similar length (SIMILAR_LENGTH) the whole-song cosine (mean of the centred windows) counts too, when higher.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from rulzmusic.prep.store import STORE_DIR, atomic_write, dataset_lock, json_bytes, song_in_dataset

# larger_clap_music (0.3.0) loads with its text and audio towers out of line (every text scored about 0 against
# every song, in transformers 4.57 and 5.19 alike); this checkpoint lines them up and has less seed noise.
CLAP_REPO = "laion/larger_clap_music_and_speech"
CLAP_DOWNLOAD_MB = 780
# the repository has only pytorch_model.bin (no safetensors): the download must include it
CLAP_DOWNLOAD_PATTERNS = ["*.json", "*.txt", "*.bin"]
CLAP_RATE = 48000
WINDOW_SECONDS = 10
HOP_SECONDS = 5
MAX_WINDOWS = 72  # six minutes at a 5 s hop; longer songs get this many windows, evenly spread
LOUDNESS_LUFS = -14.0
METHOD = "clap-windows-v2"  # cached embeddings of another method are made again
SIMILAR_LENGTH = 0.8  # window counts at least this close: the whole-song cosine also counts
# Measured 2026-11-29 on JamendoLyrics' 20 English songs with tools/eval_duplicates.py (RTX 5090), the reference
# taken from one half and tested on the other, both ways round, with larger_clap_music_and_speech: at 0.86 all 80
# altered copies were found (an MP3 at 96 kbps, the first 3 s cut, 6 dB quieter, a 30 s excerpt; the lowest, an MP3,
# scored 0.869) and 1 of 270 comparisons of different songs was flagged (0.881); at 0.89 none was flagged but 3 copies
# were missed. The list only suggests pairs (Not the same song hides one), so a missed copy costs more than a false pair.
DUPLICATE_THRESHOLD = 0.86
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


def _aligned_best(short: np.ndarray, long: np.ndarray) -> float:
    """The best mean cosine of `short`'s windows side by side with `long`'s, over every start offset (centred unit
    rows in, len(short) <= len(long))."""
    sim = short @ long.T  # [n, m], n <= m
    n, m = sim.shape
    rows = np.arange(n)[:, None]
    cols = rows + np.arange(m - n + 1)[None, :]
    # column k is the diagonal at offset k: the sum of sim[i, i + k], as np.trace(sim, offset=k) adds it up
    return float((sim[rows, cols].sum(axis=0) / n).max())


def _score_centred(ca: np.ndarray, cb: np.ndarray, ma: np.ndarray | None = None,
                   mb: np.ndarray | None = None) -> float:
    """score() of two songs that are already centred (see _centred); ma and mb are their unit mean rows when known."""
    short, long = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    value = _aligned_best(short, long)
    if len(short) >= SIMILAR_LENGTH * len(long):
        ma = _unit(ca.mean(axis=0)) if ma is None else ma
        mb = _unit(cb.mean(axis=0)) if mb is None else mb
        value = max(value, float(ma @ mb))
    return value


def score(a: np.ndarray, b: np.ndarray, ref: np.ndarray | None = None) -> float:
    """How alike two songs are (the same either way round): the best aligned window cosine of the centred windows,
    and for songs of similar length also the whole-song cosine."""
    ref = reference() if ref is None else _unit(ref)
    return _score_centred(_centred(a, ref), _centred(b, ref))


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
    root, song = song_in_dataset(dataset, audio)
    return song.relative_to(root).as_posix()


def _cache_path(dataset, rel: str) -> Path:
    return Path(dataset) / STORE_DIR / "embeddings" / (hashlib.sha256(rel.encode("utf-8", "surrogatepass")).hexdigest() + ".npz")


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json_bytes(data, indent=2, allow_nan=False))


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
    except Exception:  # noqa: BLE001 - also EOFError and BadZipFile of a damaged file: it is made again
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


def _one_blas_thread():
    """A context in which numpy multiplies matrices on one thread. The matrices of a pair are tiny, and numpy starts a
    thread per CPU the machine shows (cap_cpu_threads reaches only PyTorch's): with fewer CPUs to use, every pair waits
    for threads that do not get one (20 songs took 12 s instead of 0.06 s)."""
    try:
        from threadpoolctl import threadpool_limits  # comes with librosa (scikit-learn needs it)
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(1, "blas")


def find_pairs(embeddings: dict[str, np.ndarray], threshold: float, ref: np.ndarray | None = None) -> list[dict]:
    """[{"a", "b", "score"}] for every pair scoring at least `threshold`, a < b, highest score first."""
    ref = reference() if ref is None else _unit(ref)
    names = sorted(embeddings)
    centred: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def prepared(name: str) -> tuple[np.ndarray, np.ndarray]:
        # each song is centred and normalised once, when a pair first needs it
        if name not in centred:
            c = _centred(embeddings[name], ref)
            centred[name] = (c, _unit(c.mean(axis=0)))
        return centred[name]

    pairs = []
    with _one_blas_thread():
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                (ca, ma), (cb, mb) = prepared(a), prepared(b)
                value = _score_centred(ca, cb, ma, mb)
                if value >= threshold:
                    pairs.append({"a": a, "b": b, "score": round(value, 4)})
    return sorted(pairs, key=lambda p: (-p["score"], p["a"], p["b"]))


def file_identity(dataset, rel: str) -> list[int] | None:
    """[size, mtime_ns] of a song of the dataset, None when it is gone or outside the dataset."""
    root, path = song_in_dataset(dataset, Path(dataset).resolve() / rel)
    try:
        if not path.is_relative_to(root):
            return None
        st = path.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def load_report(dataset) -> dict:
    report = _read(Path(dataset) / STORE_DIR / REPORT_NAME, {})
    if not isinstance(report, dict):
        report = {}
    return {"model": report.get("model", CLAP_REPO), "method": report.get("method"),
            "threshold": report.get("threshold", DUPLICATE_THRESHOLD), "pairs": report.get("pairs", []),
            "songs": report.get("songs", {}), "unchecked": report.get("unchecked", []),
            "dismissed": report.get("dismissed", []), "updated": report.get("updated"),
            "_dataset": str(Path(dataset).resolve())}


def _save_report(dataset, report: dict) -> dict:
    report["updated"] = datetime.now(timezone.utc).isoformat()
    _write(Path(dataset) / STORE_DIR / REPORT_NAME, {k: v for k, v in report.items() if k != "_dataset"})
    return report


def save_report(dataset, pairs, threshold, model=CLAP_REPO, songs: dict[str, list[int]] | None = None,
                unchecked: list[str] | None = None) -> dict:
    """Write the report. `songs` maps each compared song to its [size, mtime_ns] (report_current checks it);
    `unchecked` lists the songs that could not be compared, so the page can say the report is incomplete."""
    with dataset_lock(dataset):
        report = load_report(dataset)
        report.update(model=model, method=METHOD, threshold=threshold, pairs=pairs, songs=dict(songs or {}),
                      unchecked=sorted(unchecked or []))
        return _save_report(dataset, report)


def report_current(dataset, rels: list[str]) -> bool:
    """True when the report was made by this model and method over exactly these songs, as their files are now."""
    report = load_report(dataset)
    if not report.get("updated") or report.get("model") != CLAP_REPO or report.get("method") != METHOD:
        return False
    songs = report.get("songs", {})
    if set(songs) | set(report.get("unchecked", [])) != set(rels) or report.get("unchecked"):
        return False  # songs added or removed, or some could not be compared: run it again
    return all(list(songs[r]) == file_identity(dataset, r) for r in rels)


def _dismissal(entry) -> tuple[tuple[str, str], dict | None]:
    """A dismissal as (pair, identities): identities are the songs' [size, mtime_ns] when dismissed (None: a report
    from before they were kept)."""
    if isinstance(entry, dict):
        return tuple(sorted((entry["a"], entry["b"]))), entry.get("files")
    return tuple(sorted(entry)), None


def dismiss_pair(dataset, a: str, b: str) -> dict:
    """Hide a pair until either song's file changes."""
    with dataset_lock(dataset):
        report = load_report(dataset)
        pair = tuple(sorted((a, b)))
        kept = [e for e in report["dismissed"] if _dismissal(e)[0] != pair]
        kept.append({"a": pair[0], "b": pair[1],
                     "files": {pair[0]: file_identity(dataset, pair[0]), pair[1]: file_identity(dataset, pair[1])}})
        report["dismissed"] = kept
        return _save_report(dataset, report)


def visible_pairs(report: dict) -> list[dict]:
    """The report's pairs whose songs both still exist inside the dataset and that were not dismissed (a dismissal
    stops counting once either song's file changed)."""
    root = report["_dataset"]
    hidden = set()
    for entry in report.get("dismissed", []):
        try:
            pair, files = _dismissal(entry)
        except (KeyError, TypeError, ValueError):
            continue
        if files is None or all(files.get(n) is not None and list(files[n]) == file_identity(root, n) for n in pair):
            hidden.add(pair)
    return [p for p in report.get("pairs", []) if tuple(sorted((p["a"], p["b"]))) not in hidden
            and file_identity(root, p["a"]) is not None and file_identity(root, p["b"]) is not None]
