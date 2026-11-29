"""Measure melody copy scores: python tools/eval_memorization.py <folder>."""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import librosa
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from eval_duplicates import _songs, mp3_copy
from rulzmusic.prepare import load_audio
from rulzmusic.scores.memorization import chroma, melody_copy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    root = Path(parser.parse_args(argv).folder)
    songs = _songs(root)
    if len(songs) < 2:
        raise ValueError("at least two distinct songs are needed")
    whole, excerpts, positives = {}, {}, {name: [] for name in ("excerpt", "mp3_96k", "pitch_2", "faster_6pct")}
    for path in songs:
        wave, sr = load_audio(path)
        if len(wave) < 30 * sr:
            raise ValueError(f"song is shorter than 30 seconds: {path}")
        excerpt = wave[:30 * sr]
        mp3, mp3_sr, approximate = mp3_copy(excerpt, sr)
        if approximate:
            raise RuntimeError("96 kbps MP3 encoder unavailable; cannot measure MP3 copies")
        name = path.relative_to(root).as_posix()
        whole[name] = chroma(wave, sr)
        variants = {"excerpt": (excerpt, sr), "mp3_96k": (mp3, mp3_sr),
                    "pitch_2": (librosa.effects.pitch_shift(excerpt, sr=sr, n_steps=2), sr),
                    "faster_6pct": (librosa.effects.time_stretch(excerpt, rate=1.06), sr)}
        for variant, (audio, rate) in variants.items():
            value = chroma(audio, rate)
            if variant == "excerpt":
                excerpts[name] = value
            positives[variant].append(melody_copy(value, whole[name]))
        print(f"processed: {name}", flush=True)
    negatives = [melody_copy(excerpts[a], whole[b]) for a, b in itertools.permutations(whole, 2)]
    for name, values in positives.items():
        print(f"positive {name}: {sorted(values)}")
    print(f"negatives: {sorted(negatives)}")
    threshold = float(np.nextafter(max(negatives), np.inf))
    all_positives = [value for values in positives.values() for value in values]
    print(f"threshold {threshold:.17g}: false positives 0/{len(negatives)}, "
          f"positives caught {sum(value >= threshold for value in all_positives)}/{len(all_positives)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
