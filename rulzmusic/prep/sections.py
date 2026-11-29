# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
from __future__ import annotations

import re


def _norm(line: str) -> str:
    return re.sub(r"[^\w\s]", "", line.lower()).strip()


def _similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < 10 or abs(len(a) - len(b)) > max(3, len(a) // 3):
        return False  # short lines must match exactly
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def _block_overlap(lines: list[str], other: list[str]) -> float:
    """Fraction of ``lines`` that (fuzzily) occur in ``other`` - tolerant to ASR spelling variance."""
    if not lines or not other:
        return 0.0
    return sum(any(_similar(l, o) for o in other) for l in lines) / len(lines)


HALLUCINATION_RE = re.compile(
    r"(subtitles? by|subscribe|thanks? for watching|we'll be right back|amara\.org|字幕|作曲|作词|作詞|編曲|编曲|词曲|作品|制作|翻译|翻譯|"
    r"転載|ご視聴ありがとう|チャンネル登録|시청해 주셔서|구독)", re.I)


LOOP_RE = re.compile(r"(?i)((?:[^,，、\s]+\s+){0,6}?[^,，、\s]+)(?:[,，、\s]+\1(?=[,，、\s]|$)){2,}")


def collapse_loops(text: str) -> str:
    """'my heart, my heart, my heart, my heart' -> 'my heart' (decoder loops inside one line)."""
    previous = None
    while previous != text:
        previous = text
        text = LOOP_RE.sub(lambda m: m.group(1), text)
    return text.strip(" ,，、")


def clean_segments(chunks: list[tuple[float, float, str]], max_consecutive: int = 2,
                   max_total: int = 8) -> tuple[list[tuple[float, float, str]], int]:
    """Drop transcription hallucinations: credit/subtitle phrases, long runs of one line, and longer lines
    that are repeated an implausible number of times (short refrains such as "yeah" or "passion" are kept)."""
    chunks = [(a, b, collapse_loops(t)) for a, b, t in chunks]
    counts: dict[str, int] = {}
    for _, _, text in chunks:
        counts[_norm(text)] = counts.get(_norm(text), 0) + 1
    out, dropped, previous, run = [], 0, None, 0
    for start, end, text in chunks:
        key = _norm(text)
        if not key or HALLUCINATION_RE.search(text) or (counts[key] >= max_total and len(key) >= 8):
            dropped += 1
            continue
        run = run + 1 if key == previous else 1
        previous = key
        if run > max_consecutive:
            dropped += 1
            continue
        out.append((start, end, text))
    return out, dropped


def heuristic_sections(chunks: list[tuple[float, float, str]], gap_seconds: float = 2.5,
                       max_lines: int = 6) -> str:
    """Group transcribed lines into blocks; blocks that repeat elsewhere become [Chorus]."""
    if not chunks:
        return ""
    blocks, current, last_end = [], [], None
    for start, end, text in chunks:
        if current and ((last_end is not None and start - last_end > gap_seconds) or len(current) >= max_lines):
            blocks.append(current)
            current = []
        current.append(text)
        last_end = end
    if current:
        blocks.append(current)
    normed = [[_norm(l) for l in b if _norm(l)] for b in blocks]
    kinds = ["Chorus" if any(i != j and _block_overlap(lines, other) >= 0.6 for j, other in enumerate(normed))
             else "Verse" for i, lines in enumerate(normed)]
    out = []
    if chunks[0][0] > 8.0:
        out.append("[Intro]\n")
    previous = None
    for kind, block in zip(kinds, blocks):
        if kind != previous or kind == "Verse":
            out.append(f"[{kind}]")
        out.extend(block)
        out.append("")
        previous = kind
    return "\n".join(out).strip() + "\n"


def plain_to_sections(text: str) -> str:
    """LRCLIB plain lyrics: keep blank-line structure, tag repeated stanzas as chorus."""
    stanzas = [s.strip().splitlines() for s in re.split(r"\n\s*\n", text.strip()) if s.strip()]
    if not stanzas:
        return ""
    normed = [[_norm(l) for l in s if _norm(l)] for s in stanzas]
    out = []
    for i, stanza in enumerate(stanzas):
        repeated = any(i != j and _block_overlap(normed[i], normed[j]) >= 0.6 for j in range(len(stanzas)))
        out.append("[Chorus]" if repeated else "[Verse]")
        out.extend(l.strip() for l in stanza)
        out.append("")
    return "\n".join(out).strip() + "\n"


SECTION_SYSTEM = """You format song lyrics for a music generation model.
Output ONLY the lyrics with section tags such as [Intro], [Verse], [Pre-Chorus], [Chorus], [Bridge], [Outro],
each tag on its own line before its lines, one lyric line per line, a blank line between sections.
Repeated choruses must be written out in full each time they occur.
Fix obvious speech-recognition errors only when the correction is certain; never invent lines, never
add commentary, translations, chords or timestamps. If the text is clearly not lyrics, output an empty response."""


