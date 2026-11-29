"""Measure duplicate scores on distinct songs: python tools/eval_duplicates.py <folder> --model-path DIR."""
from __future__ import annotations

import argparse
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rulzmusic.prep.duplicates import CLAP_REPO, ClapEmbedder, score
from rulzmusic.prepare import load_audio

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")


def mp3_copy(wave: np.ndarray, sr: int) -> tuple[np.ndarray, int, bool]:
    """Encode and decode 96 kbps MP3; approximate when the encoder is unavailable."""
    try:
        import av
        import librosa

        audio = librosa.resample(wave, orig_sr=sr, target_sr=48000) if sr != 48000 else wave
        buffer = io.BytesIO()
        with av.open(buffer, mode="w", format="mp3") as output:
            stream = output.add_stream("libmp3lame", rate=48000)
            stream.bit_rate = 96000
            stream.layout = "mono"
            frame = av.AudioFrame.from_ndarray(np.asarray(audio, dtype=np.float32).reshape(1, -1),
                                               format="fltp", layout="mono")
            frame.sample_rate = 48000
            for packet in stream.encode(frame):
                output.mux(packet)
            for packet in stream.encode(None):
                output.mux(packet)
        buffer.seek(0)
        with av.open(buffer, mode="r") as source:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=48000)
            parts = [f.to_ndarray().reshape(-1) for frame in source.decode(audio=0)
                     for f in resampler.resample(frame)]
        if not parts:
            raise ValueError("empty MP3")
        return np.concatenate(parts), 48000, False
    except Exception:
        import librosa

        low_sr = min(sr, 24000)
        filtered = librosa.resample(wave, orig_sr=sr, target_sr=low_sr) if sr != low_sr else wave
        return (np.round(filtered * 256) / 256).astype(np.float32), low_sr, True


def _songs(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in AUDIO_EXTS
            and not any(part.startswith(".") for part in p.relative_to(folder).parts)]


def embed_all(folder: str | Path, embedder) -> tuple[dict, bool]:
    """Window embeddings of each song and of its four altered copies: {(song, variant): [windows, dim]}."""
    root = Path(folder)
    songs = _songs(root)
    if len(songs) < 2:
        raise ValueError("at least two distinct songs are needed")
    out, approximate = {}, False
    for path in songs:
        wave, sr = load_audio(path)
        if len(wave) <= 3 * sr:
            raise ValueError(f"song is too short for the 3 second cut: {path}")
        mp3, mp3_sr, fallback = mp3_copy(wave, sr)
        approximate |= fallback
        name = path.relative_to(root).as_posix()
        variants = {"orig": (wave, sr), "mp3_96k": (mp3, mp3_sr), "cut_3s": (wave[3 * sr:], sr),
                    "quieter_6db": (wave * 10 ** (-6 / 20), sr), "crop_30s": (wave[:30 * sr], sr)}
        for variant, (audio, rate) in variants.items():
            out[(name, variant)] = embedder.embed(audio, rate)
        print(f"embedded: {name}", flush=True)
    return out, approximate


def reference_of(windows: list[np.ndarray]) -> np.ndarray:
    """A reference vector: the mean of the songs' window embeddings, normalised."""
    mean = np.concatenate(windows).mean(axis=0)
    return mean / np.linalg.norm(mean)


def evaluate(embeddings: dict, ref: np.ndarray | None, songs: list[str] | None = None) -> dict:
    """Scores of each altered copy against its song (positives) and of every pair of distinct songs (negatives)."""
    songs = sorted({s for s, _ in embeddings}) if songs is None else songs
    variants = sorted({v for _, v in embeddings} - {"orig"})
    positives = {v: [score(embeddings[(s, "orig")], embeddings[(s, v)], ref) for s in songs] for v in variants}
    negatives = [score(embeddings[(a, "orig")], embeddings[(b, "orig")], ref)
                 for a, b in itertools.combinations(songs, 2)]
    # a short excerpt of one song against a different whole song: the case where a short file could match by chance
    crop_negatives = ([score(embeddings[(a, "crop_30s")], embeddings[(b, "orig")], ref)
                       for a, b in itertools.permutations(songs, 2)] if "crop_30s" in variants else [])
    return {"positives": positives, "negatives": negatives, "crop_negatives": crop_negatives}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--model-path", required=True, help="downloaded CLAP model folder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--write-reference", help="write the mean window embedding of the songs here (JSON)")
    args = parser.parse_args(argv)
    embedder = ClapEmbedder(args.model_path, args.device)
    try:
        embeddings, approximate = embed_all(args.folder, embedder)
    finally:
        embedder.close()
    songs = sorted({s for s, _ in embeddings})
    # held out: the reference comes from one half of the songs and is tested on the other half, both ways round
    halves = (songs[::2], songs[1::2])
    for fold, (ref_songs, test_songs) in enumerate((halves, halves[::-1])):
        ref = reference_of([embeddings[(s, "orig")] for s in ref_songs])
        result = evaluate(embeddings, ref, test_songs)
        print(f"fold {fold}: highest negatives {sorted(result['negatives'])[-3:]}")
        print(f"fold {fold}: highest excerpt-vs-other-song {sorted(result['crop_negatives'])[-3:]}")
        for name, scores in result["positives"].items():
            print(f"fold {fold}: {name} lowest {min(scores):.4f}")
    # every fold's scores together: false pairs (negatives) and missed copies (positives) at a range of thresholds
    negatives, positives = [], []
    for ref_songs, test_songs in (halves, halves[::-1]):
        result = evaluate(embeddings, reference_of([embeddings[(s, "orig")] for s in ref_songs]), test_songs)
        negatives += result["negatives"] + result["crop_negatives"]
        positives += [x for scores in result["positives"].values() for x in scores]
    for threshold in (0.80, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.92):
        print(f"threshold {threshold:.2f}: false pairs {sum(x >= threshold for x in negatives)}/{len(negatives)}, "
              f"missed copies {sum(x < threshold for x in positives)}/{len(positives)}")
    if args.write_reference:
        ref = reference_of([embeddings[(s, "orig")] for s in songs])
        Path(args.write_reference).write_text(json.dumps({"model": CLAP_REPO, "songs": len(songs),
                                                          "vector": [round(float(x), 6) for x in ref]}),
                                              encoding="utf-8")
    if approximate:
        print("MP3 encoder unavailable: lowpass and quantisation approximation used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
