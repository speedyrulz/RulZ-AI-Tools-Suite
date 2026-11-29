"""Word and character error rate of a lyrics transcriber against reference lyrics.

    python tools/eval_lyrics.py <folder> --transcriber acestep|whisper [--out result.json] [--device cuda]
        [--precision bf16|nf4] [--hf-cache-dir DIR]

`<folder>` holds audio files and, next to each, `<name>.ref.txt` with the reference lyrics (a song without one is
skipped). The transcriber is the one `python -m rulzmusic.prepare` uses; the answer is compared as lyrics only.

Normalisation (both sides): Unicode NFKC, lower case, section tags such as `[Chorus]` removed, apostrophes dropped
("don't" -> "dont"), every other punctuation or symbol character turned into a space, whitespace collapsed. Words are
whitespace-separated tokens, except that every Chinese, Japanese kana or Korean character is a token of its own (those
scripts have no spaces, so word errors would otherwise be line errors). CER is measured on the normalised text with the
spaces kept.

WER = word edits (Levenshtein: substitutions, insertions, deletions) / reference words. The overall figure is the sum of
all songs' edits over the sum of all reference words (not the mean of the per-song rates), so long songs weigh more. A
song whose reference has no words (an instrumental) scores 0.0 when the transcript has none either and 1.0 otherwise;
it adds its edits to the overall total but no reference words.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")
REF_SUFFIX = ".ref.txt"
_TAG = re.compile(r"\[[^\]]*\]")
_APOSTROPHES = "'’‘`´"
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def normalize(text: str) -> str:
    """Lower case, no section tags, no punctuation, single spaces (see the module text)."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = _TAG.sub(" ", text)
    text = "".join(c for c in text if c not in _APOSTROPHES)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def words(text: str) -> list[str]:
    """The tokens WER counts: the normalised text's words, with each CJK character on its own."""
    spaced = _CJK.sub(lambda m: f" {m.group(0)} ", normalize(text))
    return spaced.split()


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two sequences (insert, delete, substitute, each 1)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def rate(edits: int, length: int) -> float:
    """edits / length; with an empty reference 0.0 for no edits and 1.0 otherwise."""
    if length == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / length


def score(reference: str, hypothesis: str) -> dict[str, Any]:
    """Counts and rates of one song: `word_edits`, `ref_words`, `wer`, `char_edits`, `ref_chars`, `cer`."""
    ref_words, hyp_words = words(reference), words(hypothesis)
    ref_chars, hyp_chars = list(normalize(reference)), list(normalize(hypothesis))
    word_edits = edit_distance(ref_words, hyp_words)
    char_edits = edit_distance(ref_chars, hyp_chars)
    return {"word_edits": word_edits, "ref_words": len(ref_words), "wer": rate(word_edits, len(ref_words)),
            "char_edits": char_edits, "ref_chars": len(ref_chars), "cer": rate(char_edits, len(ref_chars))}


def overall(songs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled figures: total edits over total reference length."""
    word_edits = sum(s["word_edits"] for s in songs)
    char_edits = sum(s["char_edits"] for s in songs)
    ref_words = sum(s["ref_words"] for s in songs)
    ref_chars = sum(s["ref_chars"] for s in songs)
    return {"songs": len(songs), "ref_words": ref_words, "word_edits": word_edits, "wer": rate(word_edits, ref_words),
            "ref_chars": ref_chars, "char_edits": char_edits, "cer": rate(char_edits, ref_chars)}


def find_pairs(folder: str | Path) -> list[tuple[Path, Path]]:
    """`(audio, reference)` for every audio file in the folder (recursively) that has `<name>.ref.txt` beside it."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    pairs = []
    for audio in sorted(root.rglob("*")):
        if audio.is_file() and audio.suffix.lower() in AUDIO_EXTS:
            ref = audio.with_name(audio.with_suffix("").name + REF_SUFFIX)
            if ref.is_file():
                pairs.append((audio, ref))
    return pairs


def read_reference(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def evaluate(folder: str | Path, transcribe: Callable[[Path], str]) -> dict[str, Any]:
    """Run `transcribe(audio_path) -> lyrics text` over every song with a reference and score it."""
    pairs = find_pairs(folder)
    if not pairs:
        raise ValueError(f"no audio file with a <name>{REF_SUFFIX} reference in {folder}")
    root = Path(folder)
    songs = []
    for audio, ref in pairs:
        started = time.time()
        hypothesis = transcribe(audio)
        entry = {"name": audio.relative_to(root).as_posix(), **score(read_reference(ref), hypothesis),
                 "seconds": round(time.time() - started, 1), "hypothesis": hypothesis}
        songs.append(entry)
        print(f"{entry['name']}: WER {entry['wer']:.1%}  CER {entry['cer']:.1%}", flush=True)
    return {"songs": songs, "overall": overall(songs)}


def table(result: dict[str, Any]) -> str:
    """A short text table of the result."""
    rows = [(s["name"], s["ref_words"], s["wer"], s["cer"]) for s in result["songs"]]
    total = result["overall"]
    width = max([len(r[0]) for r in rows] + [len("overall")])
    lines = [f"{'song':<{width}}  {'words':>6}  {'WER':>7}  {'CER':>7}", "-" * (width + 26)]
    lines += [f"{n:<{width}}  {w:>6}  {a:>7.1%}  {c:>7.1%}" for n, w, a, c in rows]
    lines += ["-" * (width + 26), f"{'overall':<{width}}  {total['ref_words']:>6}  {total['wer']:>7.1%}  "
                                   f"{total['cer']:>7.1%}"]
    return "\n".join(lines)


def make_transcriber(kind: str, device: str, precision: str | None, cache_dir: str | None):
    """`(transcribe(path) -> lyrics text, close)` for `acestep` or `whisper`, loaded the way the prep job does."""
    from rulzmusic import prepare

    repo = prepare.TRANSCRIBER_REPOS[kind]
    path = prepare.download_model(repo, cache_dir)
    model = prepare.load_transcriber(kind, path, device, prepare.resolve_precision(precision, device))

    def transcribe(audio: Path) -> str:
        wave, sr = prepare.load_audio(audio)
        return model.transcribe(wave, sr)["lyrics"]

    return transcribe, model.close


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("folder", help="audio files with a <name>.ref.txt reference beside each")
    parser.add_argument("--transcriber", choices=("acestep", "whisper"), required=True)
    parser.add_argument("--out", help="result JSON (default: <folder>/eval_lyrics_<transcriber>.json)")
    parser.add_argument("--device", default=None, help="cuda, cuda:N or cpu (default: cuda when available)")
    parser.add_argument("--precision", choices=("bf16", "nf4"), default=None)
    parser.add_argument("--hf-cache-dir", default=None)
    args = parser.parse_args(argv)
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    transcribe, close = make_transcriber(args.transcriber, device, args.precision, args.hf_cache_dir)
    try:
        result = evaluate(args.folder, transcribe)
    finally:
        close()
    result["transcriber"] = args.transcriber
    out = Path(args.out) if args.out else Path(args.folder) / f"eval_lyrics_{args.transcriber}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(table(result))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
