"""Caption files as text: whatever an editor saved them as.

A caption written by PowerShell's ">" or Notepad's "Unicode" is UTF-16 with a BOM, one saved with a BOM is UTF-8 with a
leading U+FEFF, and an older tool may have left Windows-1252. read_caption_text() reads all of them (never raises for a
file that can be read): BOM first, then strict UTF-8, then Windows-1252. Captions are always written as plain UTF-8."""
from __future__ import annotations

import codecs
from pathlib import Path

_BOMS = (  # longest first: the UTF-32 LE mark starts with the UTF-16 LE one
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def decode_caption(raw: bytes) -> str:
    """The text of a caption file's bytes."""
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            try:
                return raw.decode(codec)
            except UnicodeDecodeError:
                break  # a mark that is no mark: read it as plain text below
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # the five bytes cp1252 leaves undefined become U+FFFD


def read_caption_text(path: str | Path) -> str:
    """The text of a caption file (OSError only when the file cannot be read at all)."""
    return decode_caption(Path(path).read_bytes())


_FORMS = {  # a mark -> the codec that writes the text after it (the mark itself is written as it was)
    codecs.BOM_UTF32_LE: "utf-32-le", codecs.BOM_UTF32_BE: "utf-32-be", codecs.BOM_UTF8: "utf-8",
    codecs.BOM_UTF16_LE: "utf-16-le", codecs.BOM_UTF16_BE: "utf-16-be",
}


def caption_form(raw: bytes) -> tuple[str, bytes]:
    """(codec, mark) of a caption file's bytes, as decode_caption reads them: a mark and its codec, else strict
    UTF-8, else Windows-1252 (no mark)."""
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            try:
                raw.decode(codec)
            except UnicodeDecodeError:
                break
            return _FORMS[bom], bom
    try:
        raw.decode("utf-8")
        return "utf-8", b""
    except UnicodeDecodeError:
        return "cp1252", b""


def encode_like(text: str, raw: bytes) -> bytes | None:
    """`text` as bytes of the same form as the caption file `raw` (its mark, its codec; line endings are the text's
    own, never translated). None when `raw` does not read back to the same bytes (a byte decode_caption could only
    guess at) or `text` cannot be written in that codec."""
    codec, bom = caption_form(raw)
    try:
        if bom + decode_caption(raw).encode(codec) != raw:
            return None
        return bom + text.encode(codec)
    except UnicodeError:
        return None
