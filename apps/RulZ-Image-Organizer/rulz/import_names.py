"""Import names: the face names other photo programs stored with the photos, for the faces RulZ found itself (no Qt).

Lightroom, digiKam, Windows Live Photo Gallery and Picasa keep a name and a box for each face: in an XMP sidecar, in
the JPEG itself, or in a ``.picasa.ini``. ``find_names`` reads those and matches the boxes with RulZ's faces, without
changing anything; ``apply_names`` gives the faces their names. Two rules stand above all others:

* **Files are only read.** No photo, sidecar or .picasa.ini is ever changed. They were written by other programs or
  strangers, so nothing in them is trusted: one that is broken, huge or odd costs that one file.
* **A wrong name is worse than a missing one.** Where two readings, two faces or two files are about as good as each
  other, nothing is imported; and what the user decided themselves is never changed.

Which picture a box is about. RulZ's boxes are for the picture as it is shown (turned as its EXIF says). The Metadata
Working Group's guidance wants them for the picture as it is stored, and digiKam 7 and Picasa do that. Windows Live
Photo Gallery, digiKam before 7 and RulZ itself store them for the picture as shown. Nothing in the file says which, but
for 90 degree turns the size in AppliedToDimensions can. So both readings are tried (``_decide``).
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import re
import stat as statmod
import struct
import time
import unicodedata
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable, Iterator
from xml.parsers import expat

from PIL import Image

from . import checks, imaging, xmp
from .db import Database
from .undo import _chunks

Progress = Callable[[int, int, str], None]
Box = tuple[float, float, float, float]   # left, top, width, height, as parts of the picture

# Where names come from (the keys of Found.sources)
SIDECAR = "XMP sidecars"
EMBEDDED = "photos"
PICASA = "Picasa files"

# What a face with a name in a file is to the library (FaceMatch.status)
NEW = "new"            # it has nobody, or is in an unnamed group: imported
OTHER = "other"        # RulZ put it with someone of another name: imported only when the user asks for it
ALREADY = "already"    # it is with a person of that name
KEPT = "kept"          # the user's own choice says something else: never changed

# Why something was left out (the keys of Found.skipped; photos unless it says otherwise)
AWAY = "on a drive or in a folder that can't be reached"
OUTSIDE = "in a folder that is a link to another place"
BROKEN = "files that can't be read"                                    # files
RESHAPED = "files with names for a picture of another shape"           # files
NOT_SURE = "with names that fit more than one way"
CONFLICT = "faces with different names in different files"             # faces
NO_FACE = "names without a matching face"                              # names
UNCLEAR = "names that fit more than one face, or none clearly"         # names
NO_NAME = "boxes without a name"                                       # boxes
BAD_BOX = "boxes that can't be right"                                  # boxes
# ... and checks.MISSING, CHANGED, UNREADABLE and xmp.SHARED, UNLISTED, LINKED, PHOTO_LINK

# Why apply_names left a face out (the keys of Applied.left_out)
CHANGED_SINCE = "changed since the names were read"
PERSON_GONE = "the person was renamed or removed since"
SAME_NAME = "more than one person has that name"

THREADS = 8               # for a drive that keeps one waiting (_read_ahead)
MAX_DEPTH = 64            # of elements in each other
MAX_ELEMENTS = 200_000    # in one file
MAX_NAMESPACE = 200       # characters of a namespace's address: real ones have fewer than 100
MAX_REGIONS = 500         # in one file, for one photo
MAX_NAME = 200            # characters: a longer one is no name
MAX_SEGMENTS = 5_000      # of a JPEG, before its picture data
JPEG_EXTS = {".jpg", ".jpeg", ".jpe", ".jfif"}


# ---- what comes out --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class FaceMatch:
    """A face of the library that has this name in a file, and what was known about it then: apply_names leaves it out
    when any of that is different now."""
    face_id: int
    photo_id: int
    status: str                 # NEW, OTHER, ALREADY or KEPT
    person_id: int | None       # who has it now, None for nobody
    person_name: str | None     # their name; None for nobody or an unnamed group
    assigned_by: str | None
    ignored: bool
    box: Box
    fp: str | None              # the photo's fingerprint


@dataclass
class FoundName:
    """One name (upper and lower case don't count), and the faces it belongs to."""
    name: str                   # as the library spells it, else as most files do
    person_id: int | None       # the person who has this name already; None: a new one is made
    problem: str | None = None  # why this name can't be imported, for the user; None: it can
    new: int = 0                # faces to import
    other: int = 0              # faces that RulZ put with someone else: imported with include_other
    already: int = 0            # faces that are this person's already
    kept: int = 0               # faces the user decided something else about
    unmatched: int = 0          # times the name is in a photo without a face for it (NO_FACE)
    unsure: int = 0             # times it isn't clear which face it is (UNCLEAR, NOT_SURE, CONFLICT)
    photos: int = 0             # photos with a matched face
    matches: list[FaceMatch] = field(default_factory=list)   # new + other + already + kept
    examples: list[int] = field(default_factory=list)        # up to 4 face ids to show, those to import first

    def to_import(self, include_other: bool = False) -> int:
        """How many faces get this name."""
        return 0 if self.problem else self.new + (self.other if include_other else 0)


@dataclass
class Found:
    """What ``find_names`` found. Nothing was changed yet."""
    people: list[FoundName] = field(default_factory=list)           # most faces to import first, then by name
    skipped: Counter = field(default_factory=Counter)               # reason -> how many
    details: list[tuple[str, str]] = field(default_factory=list)    # (path, what is with it)
    sources: Counter = field(default_factory=Counter)               # SIDECAR, EMBEDDED, PICASA -> files with names
    photos: int = 0                                                 # photos looked at
    stopped: bool = False                                           # the user stopped it: ``people`` is empty then

    def _skip(self, reason: str, path: str, why: str, n: int = 1) -> None:
        self.skipped[reason] += n
        self.details.append((path, why))


@dataclass
class Applied:
    """What ``apply_names`` did."""
    names: int = 0              # names that at least one face got
    new_people: int = 0         # ... of those, the ones a person was made for
    faces: int = 0              # faces that got a name, ``moved`` included
    moved: int = 0              # ... of those, the ones RulZ had put with someone else
    left_out: Counter = field(default_factory=Counter)              # reason -> faces


# ---- names -----------------------------------------------------------------------------------------------------------
# What other programs write where nobody gave a name (compared without case).
_PLACEHOLDERS = {"unknown", "unnamed", "unconfirmed", "unknown person", "unnamed person"}


def clean_name(text: str) -> str:
    """A name from a file as RulZ would keep it, "" when it is none. Characters that don't show go, the ones that turn
    the direction of the text above all: a name with those can look like another one."""
    # Looked at before the cache, which would keep a text of megabytes until RulZ is closed.
    return "" if len(text) > 4 * MAX_NAME else _clean_name(text)


@lru_cache(maxsize=20_000)
def _clean_name(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFC", xmp.xml_safe(text)).split())
    # Of the format characters only the two joiners stay: Persian and Indian names are spelled with them.
    text = "".join(c for c in text if c in "\u200c\u200d" or unicodedata.category(c) not in ("Cc", "Cf"))
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    if len(text) > MAX_NAME or "\ufffd" in text or not any(unicodedata.category(c)[0] in "LNS" for c in text):
        return ""
    return "" if text.lower() in _PLACEHOLDERS else text


@lru_cache(maxsize=20_000)
def name_key(name: str) -> str:
    """Two names are the same when this is. By lower(), as ``Database.person_by_name``: "Weiss" and "Weiß" are two."""
    text = "".join(c for c in unicodedata.normalize("NFC", name)
                   if c in "\u200c\u200d" or c.isspace() or unicodedata.category(c) not in ("Cc", "Cf"))
    return unicodedata.normalize("NFC", " ".join(text.split()).lower())


# ---- boxes -----------------------------------------------------------------------------------------------------------
_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", re.ASCII)


def _number(text) -> float | None:
    """float() takes too much: "nan", "infinity", "1_000"."""
    text = text.strip() if isinstance(text, str) and len(text) < 100 else ""
    value = float(text) if _NUMBER.fullmatch(text) else math.inf
    return value if math.isfinite(value) else None


def _box(left, top, w, h) -> Box | None:
    """The box within the picture, or None when it can't be one: it needs a size, and its middle in the picture (the
    MWG guidance says the same: ignore one with the middle outside, cut off what sticks out). One of less than a
    millionth is no face, and reckoning with it would end in zeros."""
    if None in (left, top, w, h) or not (0 < w <= 2 and 0 < h <= 2):
        return None
    if not (0 <= left + w / 2 <= 1 and 0 <= top + h / 2 <= 1):
        return None
    x0, y0, x1, y1 = max(0.0, left), max(0.0, top), min(1.0, left + w), min(1.0, top + h)
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 > 1e-6 and y1 - y0 > 1e-6 else None


def turned(box: Box, orientation: int) -> Box:
    """A box on the picture as it is stored -> the same place on the picture turned as its EXIF orientation says."""
    x, y, w, h = box
    right, below = 1 - x - w, 1 - y - h
    return {2: (right, y, w, h), 3: (right, below, w, h), 4: (x, below, w, h), 5: (y, x, h, w), 6: (below, x, h, w),
            7: (below, right, h, w), 8: (y, right, h, w)}.get(orientation, box)


def _iou(a: Box, b: Box) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / max(a[2] * a[3] + b[2] * b[3] - both, 1e-12)


# ---- which face a box is about ---------------------------------------------------------------------------------------
MAX_RATIO = 2.5   # a box can be so many times as long as the face RulZ found, or the other way round
CLEARLY = 0.2     # a second one has to fit so much worse
GOOD_FIT = 0.4    # a match that has to say alone how a photo was turned fits at least so well (_lone_guess)
UNSURE = -1       # match_boxes: there is a face, but not one for certain


def _misfit(a: Box, b: Box) -> float | None:
    """How badly two boxes fit as one face, 0 for the same box; None when they don't.

    Programs draw them very differently, from the eyes to the chin or around all the hair, so how much they overlap says
    little: a tight box in the middle of a loose one overlaps it by a fifth. But both have the face in the middle. So
    the middle of each has to be in the other, which those of two people side by side aren't, and the sizes have to be
    alike within MAX_RATIO. What is compared then is mostly how far apart the middles are."""
    if min(a[2], a[3], b[2], b[3]) <= 0:
        return None
    dx, dy = abs(a[0] + a[2] / 2 - b[0] - b[2] / 2), abs(a[1] + a[3] / 2 - b[1] - b[3] / 2)
    if dx > min(a[2], b[2]) / 2 or dy > min(a[3], b[3]) / 2:
        return None
    ratio = abs(math.log(a[2] * a[3] / (b[2] * b[3]))) / 2
    if ratio > math.log(MAX_RATIO):
        return None
    return math.hypot(2 * dx / (a[2] + b[2]), 2 * dy / (a[3] + b[3])) + 0.3 * ratio


def match_boxes(boxes: list[Box], faces: list[Box]) -> list[int | None]:
    """For each box from a file: which of ``faces`` it is (its place in the list), None for none, UNSURE when another
    face fits the box, or another box the face, nearly as well. No face is given out twice."""
    fits: list[list[tuple[float, int]]] = [[] for _ in boxes]
    rivals: list[list[tuple[float, int]]] = [[] for _ in faces]
    for i, box in enumerate(boxes):
        for j, face in enumerate(faces):
            how = _misfit(box, face)
            if how is not None:
                fits[i].append((how, j))
                rivals[j].append((how, i))
    for some in (*fits, *rivals):
        some.sort()

    def clear(some: list[tuple[float, int]]) -> bool:
        return len(some) == 1 or some[1][0] - some[0][0] >= CLEARLY

    out: list[int | None] = []
    for i, some in enumerate(fits):
        if not some:
            out.append(None)
            continue
        j = some[0][1]
        out.append(j if clear(some) and clear(rivals[j]) and rivals[j][0][1] == i else UNSURE)
    return out


# ---- what a file says ------------------------------------------------------------------------------------------------
class _Bad(Exception):
    """This file is left out; the text says why, for the user."""


@dataclass
class _Group:
    """The boxes of one kind in one file: they are all about the same picture, stored or turned."""
    source: str
    path: str
    regions: list[tuple[str, Box]]              # (clean name or "", box)
    size: tuple[float, float] | None = None     # the picture they were made for, as (width, height)
    shown: bool = False                         # known to be for the picture as shown: RulZ wrote them
    quarter: int = 0                            # Picasa: turned there by so many quarters, clockwise
    crop: Box | None = None                     # Picasa: cropped there
    odd: bool = False                           # Picasa: edited in a way that can't be followed
    bad: int = 0                                # boxes that can't be right


SEP = "\x01"   # can't be in XML, so not in a namespace either
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_MWG = "http://www.metadataworkinggroup.com/schemas/regions/"
_MP, _MPRI, _MPREG = (f"http://ns.microsoft.com/photo/1.2/{n}" for n in ("", "t/RegionInfo#", "t/Region#"))
_NOTE = "http://ns.adobe.com/xmp/note/" + SEP + "HasExtendedXMP"
_DESCRIPTION = _RDF + SEP + "Description"


class _Node:
    __slots__ = ("name", "attrs", "children", "text")

    def __init__(self, name: str, attrs: dict[str, str]):
        self.name, self.attrs, self.children, self.text = name, attrs, [], ""


class _Xmp:
    """The parts of an XMP packet that matter here: the regions, and the name of an extended packet.

    Only properties of the photo itself count, those directly in rdf:RDF/rdf:Description: deeper down XMP keeps what is
    known about other pictures, such as the ones a collage was made of."""

    WANTED = {_MWG + SEP + "Regions", _MP + SEP + "RegionInfo", _NOTE}

    def __init__(self, data: bytes):
        self.found: list[_Node] = []
        self.extended = ""
        self.by_rulz = False
        self._path: list[str] = []
        self._open: list[_Node] = []
        self._count = 0
        # The end of an embedded packet can be filled with zeros.
        if data[:2] not in (b"\xff\xfe", b"\xfe\xff") and b"\0" not in data[:2]:
            data = data.rstrip(b"\0")
        parser = expat.ParserCreate(namespace_separator=SEP)
        parser.buffer_text = True
        # An XMP packet has neither. They are what makes a small file grow without end or read other files. The parser
        # sees them in every encoding, a search in the bytes wouldn't.
        parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = self._refuse
        parser.StartElementHandler, parser.EndElementHandler = self._start, self._end
        parser.CharacterDataHandler = self._text
        parser.StartNamespaceDeclHandler = self._namespace
        try:
            parser.Parse(data, True)
        except (expat.ExpatError, ValueError, LookupError) as e:
            raise _Bad("it is damaged: not valid XMP") from e

    def _refuse(self, *_):
        raise _Bad("it has a document type or entities, which XMP never has")

    def _namespace(self, _prefix: str | None, uri: str | None) -> None:
        # The parser writes it out in front of every name that is in it: with a long one, a small file takes minutes.
        if len(uri or "") > MAX_NAMESPACE:
            raise _Bad("it has a namespace that is far too long")

    def _start(self, name: str, attrs: dict[str, str]) -> None:
        name = _uri(name)
        self._path.append(name)
        self._count += 1
        if len(self._path) > MAX_DEPTH or self._count > MAX_ELEMENTS:
            raise _Bad("it is too large or too deeply nested")
        if self._open:
            node = _Node(name, attrs)
            self._open[-1].children.append(node)
            self._open.append(node)
            return
        depth = len(self._path)
        if depth == 1:
            self.by_rulz = attrs.get("adobe:ns:meta/" + SEP + "xmptk", "").startswith(xmp.MARKER)
        if 2 <= depth <= 3 and name == _DESCRIPTION and self._in_rdf(depth - 2):
            self.extended = attrs.get(_NOTE, self.extended)
        elif 3 <= depth <= 4 and name in self.WANTED and self._path[-2] == _DESCRIPTION and self._in_rdf(depth - 3):
            self._open.append(_Node(name, attrs))

    def _in_rdf(self, at: int) -> bool:
        return self._path[at] == _RDF + SEP + "RDF"

    def _end(self, _name: str) -> None:
        self._path.pop()
        if self._open:
            node = self._open.pop()
            if not self._open:
                if node.name == _NOTE:
                    self.extended = _text(node) or ""
                else:
                    self.found.append(node)

    def _text(self, text: str) -> None:
        if self._open and len(self._open[-1].text) <= 4 * MAX_NAME:  # nothing longer is of use
            self._open[-1].text += text


def _uri(name: str) -> str:
    # Microsoft's page spells its namespaces with https, the programs write http.
    return "http" + name[5:] if name.startswith("https://ns.microsoft.com/photo/") else name


def _fields(node) -> dict[str, object]:
    """The properties of a structure, however they are written: as attributes, as elements, or either of them inside an
    rdf:Description. A value is a text or a node; None when it is there twice, as nobody knows which one counts."""
    out: dict[str, object] = {}
    if not isinstance(node, _Node):
        return out

    def put(name: str, value) -> None:
        out[name] = value if name not in out or out[name] == value else None

    for name, value in node.attrs.items():
        if SEP in name and not name.startswith(_RDF):
            put(_uri(name), value)
    for child in node.children:
        if child.name == _DESCRIPTION:
            for name, value in _fields(child).items():
                put(name, value)
        else:
            put(child.name, child)
    return out


def _text(value) -> str | None:
    if isinstance(value, _Node):
        return None if value.children else value.text
    return value


def _items(node) -> list[_Node]:
    """What is in the list that a property holds."""
    lists = [c for c in node.children if c.name in (_RDF + SEP + "Bag", _RDF + SEP + "Seq", _RDF + SEP + "Alt")
             ] if isinstance(node, _Node) else []
    out = [item for some in lists for item in some.children if item.name == _RDF + SEP + "li"]
    if len(out) > MAX_REGIONS:
        raise _Bad("it has too many boxes for one photo")
    return out


def _in_space(node, ending: str) -> dict[str, str | None]:
    """The fields of an Adobe structure (stArea, stDim) by their plain names."""
    return {name.split(SEP)[1]: _text(value) for name, value in _fields(node).items()
            if name.split(SEP)[0].endswith(ending)}


def _mwg(node: _Node) -> tuple[list, tuple[float, float] | None]:
    info = _fields(node)
    dim = _in_space(info.get(_MWG + SEP + "AppliedToDimensions"), "Dimensions#")
    w, h = _number(dim.get("w")), _number(dim.get("h"))
    size = (w, h) if w and h and w > 0 and h > 0 else None
    out = []
    for item in _items(info.get(_MWG + SEP + "RegionList")):
        region = _fields(item)
        kind = _MWG + SEP + "Type"
        if kind in region and (_text(region[kind]) or "").strip().lower() != "face":
            continue  # a pet, a bar code, where the camera focused
        area = _in_space(region.get(_MWG + SEP + "Area"), "Area#")
        x, y, w, h = (_number(area.get(k)) for k in "xywh")
        unit = (area.get("unit") or "normalized").strip().lower() if area.get("unit", "") is not None else "?"
        if unit == "pixel" and size and None not in (x, y, w, h):
            x, y, w, h = x / size[0], y / size[1], w / size[0], h / size[1]
        elif unit != "normalized":
            x = None
        box = None if None in (x, y, w, h) else _box(x - w / 2, y - h / 2, w, h)
        out.append((_text(region.get(_MWG + SEP + "Name")), box))
    return out, size


def _microsoft(node: _Node) -> list:
    out = []
    for item in _items(_fields(node).get(_MPRI + SEP + "Regions")):
        region = _fields(item)
        rect = region.get(_MPREG + SEP + "Rectangle")
        if rect is None and _MPREG + SEP + "Rectangle" not in region:
            continue  # someone who is in the photo, without a place
        # The page about it says "height and width" for the last two, but its example only fits as width and height.
        parts = [_number(p) for p in (_text(rect) or "").split(",", 4)]
        out.append((_text(region.get(_MPREG + SEP + "PersonDisplayName")), _box(*parts) if len(parts) == 4 else None))
    return out


def _group(source: str, path: str, raw: Iterable[tuple[str | None, Box | None]], **about) -> _Group | None:
    """The usable boxes, each once: some files have the same one twice. None when there are none at all."""
    group = _Group(source, path, [], **about)
    for name, box in raw:
        if box is None:
            group.bad += 1
            continue
        name = clean_name(name or "")
        if not any(name_key(n) == name_key(name) and _iou(b, box) >= 0.5 for n, b in group.regions):
            group.regions.append((name, box))
    return group if group.regions or group.bad else None


def read_packet(data: bytes, source: str, path: str) -> tuple[list[_Group], str]:
    """The regions in an XMP packet, and the GUID of the extended packet it names ("" for none). ``_Bad``: broken."""
    packet = _Xmp(data)
    out, count = [], 0
    for node in packet.found:
        raw, size = _mwg(node) if node.name.startswith(_MWG) else (_microsoft(node), None)
        count += len(raw)
        if count > MAX_REGIONS:
            raise _Bad("it has too many boxes for one photo")
        out.append(_group(source, path, raw, size=size, shown=packet.by_rulz))
    return [g for g in out if g is not None], packet.extended.strip()


# ---- XMP in a JPEG ---------------------------------------------------------------------------------------------------
_STANDARD = b"http://ns.adobe.com/xap/1.0/\0"
_EXTENSION = b"http://ns.adobe.com/xmp/extension/\0"


def _jpeg_packets(path: str) -> tuple[bytes | None, dict[bytes, list[tuple[int, int, bytes]]]]:
    """(the XMP packet, the parts of extended ones by GUID as (full length, offset, data)) of a JPEG. Reads only the
    segments before the picture data."""
    main, parts, held = None, defaultdict(list), 0
    with open(path, "rb", buffering=1 << 16) as f:
        if f.read(2) != b"\xff\xd8":
            return None, {}
        for _ in range(MAX_SEGMENTS):
            if f.read(1) != b"\xff":
                break
            marker = f.read(1)
            fill = 0
            while marker == b"\xff" and fill < 1000:  # a marker may have any number of these before it
                marker, fill = f.read(1), fill + 1
            if not marker or marker in b"\xda\xd9\xff\x00":  # the picture data, or the end
                break
            if marker == b"\x01" or b"\xd0" <= marker <= b"\xd7":
                continue  # these have no length
            head = f.read(2)
            if len(head) < 2 or (length := struct.unpack(">H", head)[0] - 2) < 0:
                break
            if marker != b"\xe1":
                f.seek(length, os.SEEK_CUR)
                continue
            data = f.read(length)
            if len(data) < length:
                break
            if data.startswith(_STANDARD):
                main = main or data[len(_STANDARD):]
            elif data.startswith(_EXTENSION) and len(data) >= len(_EXTENSION) + 40:
                guid, full, at = struct.unpack(">32sII", data[len(_EXTENSION):len(_EXTENSION) + 40])
                held += length
                if held > 2 * xmp.MAX_SIDECAR:
                    return main, {}  # far more than a photo ever has: not read
                parts[guid].append((full, at, data[len(_EXTENSION) + 40:]))
    return main, parts


def _joined(parts: list[tuple[int, int, bytes]]) -> bytes | None:
    """The extended packet, its parts in any order; None when one is missing or they don't fit together."""
    full, out, at = parts[0][0], [], 0
    if full > xmp.MAX_SIDECAR or any(p[0] != full for p in parts):
        return None
    for _, offset, data in sorted(set(parts), key=lambda p: p[:2]):
        if offset != at:
            return None
        out.append(data)
        at += len(data)
    return b"".join(out) if at == full else None


def read_jpeg(path: str) -> list[_Group]:
    """The regions in a JPEG's own XMP. ``_Bad`` when its main packet is broken."""
    main, parts = _jpeg_packets(path)
    if main is None:
        return []
    groups, guid = read_packet(main, EMBEDDED, path)
    more = parts.get(guid.encode("ascii", "replace")) if guid else None
    data = _joined(more) if more else None
    if data is not None:
        try:
            groups += read_packet(data, EMBEDDED, path)[0]
        except _Bad:
            pass  # as good as missing: the main packet stands by itself
    return groups


# ---- small files -----------------------------------------------------------------------------------------------------
def _read_file(path: str) -> bytes | None:
    """All of a small file next to a photo; None when it went away. ``_Bad`` for a link, or one that is too big."""
    st = xmp._lstat(path)
    if st is None:
        return None
    if xmp._is_link(st) or not statmod.S_ISREG(st.st_mode):
        raise _Bad("it is a link, not a file: not followed")
    if st.st_size > xmp.MAX_SIDECAR:
        raise _Bad("it is too large")
    with open(path, "rb") as f:
        data = f.read(xmp.MAX_SIDECAR + 1)
    if len(data) > xmp.MAX_SIDECAR:
        raise _Bad("it is too large")
    return data


# ---- .picasa.ini -----------------------------------------------------------------------------------------------------
_FACE = re.compile(r"rect64\(\s*([0-9a-f]{1,16})\s*\)\s*,\s*([0-9a-f]{1,16})", re.ASCII | re.IGNORECASE)
_CROP = {"crop": re.compile(r"rect64\(\s*([0-9a-f]{1,16})", re.ASCII | re.IGNORECASE),
         "filters": re.compile(r"crop64=\d+,([0-9a-f]{1,16})", re.ASCII | re.IGNORECASE)}
_ROTATE = re.compile(r"(?:rotate\()?\s*(-?\d{1,3})\s*\)?", re.ASCII)


def _rect64(digits: str) -> Box | None:
    """Left, top, right and bottom, 16 bits each. Zeros in front are left out in the file."""
    v = int(digits, 16)
    x0, y0, x1, y1 = (((v >> shift) & 0xFFFF) / 65536 for shift in (48, 32, 16, 0))
    return _box(x0, y0, x1 - x0, y1 - y0)


@dataclass
class _Ini:
    path: str
    photos: dict[str, dict[str, list[str]]]     # file name in lower case -> key -> its values
    names: dict[str, str | None]                # contact -> name; "": it has none here; None: two different ones


def _contact(ident: str) -> str:
    return ident.strip().lower().lstrip("0")


def _contact_name(value: str) -> str:
    """The name in a contact's line: ``Anna Smith;;``.

    Someone signed in to Google has ``joe_lh,4bd750800fb6a6b8`` there instead. That is the account's own name, the same
    for every face, and a number in Google's address book: taken for a name, everyone would be called joe."""
    name, semicolon, _ = value.partition(";")
    if len(name) > 4 * MAX_NAME:  # no name, and the patterns below would take very long
        return ""
    if re.search(r"_lh\s*(,|$)", name) or (not semicolon and re.search(r",\S*$", name)):
        return ""
    return clean_name(name)


def parse_ini(data: bytes, path: str) -> _Ini:
    """A .picasa.ini, by hand: configparser gives up on what these files have (the same section or key twice, % signs,
    lines without =)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("mbcs" if os.name == "nt" else "cp1252", "replace")
    out = _Ini(path, {}, {})
    contacts: dict[str, dict[str, set[str]]] = {"contacts2": {}, "contacts": {}}
    section = ""
    for line in re.split(r"[\r\n]+", text):
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].casefold()
            continue
        key, equals, value = line.partition("=")
        key, value = key.strip().lower(), value.strip()
        if not equals or not section:
            continue
        if section in contacts:
            contacts[section].setdefault(_contact(key), set()).add(_contact_name(value))
        elif key in ("faces", "rotate", "crop", "filters", "flipped"):
            values = out.photos.setdefault(section, {}).setdefault(key, [])
            if len(values) < 10:
                values.append(value)
    for some in contacts.values():  # the newer section first: the older one only adds to it
        for ident, names in some.items():
            if ident and out.names.get(ident, "") == "":
                names.discard("")
                out.names[ident] = None if len({name_key(n) for n in names}) > 1 else min(names, default="")
    out.photos = {name: values for name, values in out.photos.items() if "faces" in values}
    return out


def _picasa(ini: _Ini, name: str, everywhere: dict[str, str]) -> _Group | None:
    """The faces of one photo. ``everywhere``: names that all .picasa.ini files of the library agree on."""
    about = ini.photos[name.casefold()]
    raw, bad = [], 0
    for entry in ";".join(about["faces"]).split(";", MAX_REGIONS + 1):
        entry = entry.strip()
        if not entry:
            continue
        m = _FACE.fullmatch(entry)
        if m is None:
            bad += 1
            continue
        who = _contact(m[2])
        name = ini.names.get(who, "")
        raw.append((everywhere.get(who) if name == "" else name, _rect64(m[1])))
    if len(raw) + bad > MAX_REGIONS:
        raise _Bad("it has too many boxes for one photo")
    # Turning and cropping are edits that Picasa keeps here, while the photo stays as it is.
    turns = {int(m[1]) % 4 if (m := _ROTATE.fullmatch(v)) else -1 for v in about.get("rotate", ())} - {0}
    crops = {_rect64(m[1]) for key, rect in _CROP.items() for v in about.get(key, ()) for m in rect.finditer(v)
             } - {(0.0, 0.0, 65535 / 65536, 65535 / 65536)}
    flipped = any(v not in ("", "0", "no", "false") for v in about.get("flipped", ()))
    odd = flipped or len(turns) + len(crops) > 1 or -1 in turns or None in crops
    group = _group(PICASA, ini.path, raw, quarter=0 if odd else next(iter(turns), 0),
                   crop=None if odd else next(iter(crops), None), odd=odd)
    if group is None:
        return _Group(PICASA, ini.path, [], bad=bad) if bad else None
    group.bad += bad
    return group


# ---- the boxes of a file, on the picture as RulZ shows it -----------------------------------------------------------
def _same_shape(size: tuple[float, float], w: float, h: float) -> bool:
    # The size is from a file and can be absurd. So no logarithm: this may well be 0 or infinite.
    return 0.98 < size[0] / size[1] * (h / w) < 1.02


def _readings(g: _Group, orientation: int, w: int, h: int) -> tuple[list[list[Box]], int | None]:
    """The ways the boxes of a file can be meant, as boxes on the picture as shown (``w`` x ``h``, 0: not known), and
    which of them the size in the file speaks for, if it does. No way at all: they are for another picture."""
    boxes = [b for _, b in g.regions]
    stored = [turned(b, orientation) for b in boxes]
    if g.odd:
        return [], None
    if g.shown:
        return ([boxes], None) if not (g.size and w and h) or _same_shape(g.size, w, h) else ([], None)
    out, said = ([stored, boxes] if orientation != 1 else [boxes]), None
    if g.size and w and h:
        sideways = orientation >= 5
        fits = [_same_shape(g.size, h, w) if sideways else _same_shape(g.size, w, h), _same_shape(g.size, w, h)]
        fits = fits[:len(out)]
        if not any(fits):
            return [], None
        if fits.count(True) == 1 and len(out) > 1:
            said = fits.index(True)
    # Not documented: whether Picasa's boxes are for the photo or for what an edit in Picasa made of it. So both.
    if g.quarter:
        back = {1: 8, 2: 3, 3: 6}[g.quarter]  # as the EXIF orientation that undoes so many quarters
        out.append([turned(b, back) for b in boxes])
    if g.crop:
        x, y, cw, ch = g.crop
        out.append([(x + b[0] * cw, y + b[1] * ch, b[2] * cw, b[3] * ch) for b in boxes])
    return out, said


def _clearly_better(a: list, b: list) -> bool:
    """Does reading ``a`` find faces where ``b`` doesn't, or at least three times as many? Boxes that are the same face
    either way (in the middle of the picture, say) speak for neither."""
    differ = [(x, y) for x, y in zip(a, b) if x != y]
    mine, theirs = sum(x is not None for x, _ in differ), sum(y is not None for _, y in differ)
    return mine > 0 and mine >= 3 * theirs


def _decide(results: list[list], said: int | None) -> list | None:
    """Which reading of a file's boxes is the right one: what ``match_boxes`` gave for it, or None for "not sure".
    ``said``: the one the picture's size speaks for. That counts, unless the faces clearly say otherwise."""
    if said is not None:
        return None if any(_clearly_better(r, results[said]) for r in results) else results[said]
    for r in results:
        if all(r == other or _clearly_better(r, other) for other in results):
            return r
    return None


def _lone_guess(results: list[list], result: list, boxes: list[Box], faces: list[Box]) -> bool:
    """Does ``result`` rest on one match alone, and not a good one? ``boxes``: as that reading has them. When RulZ
    missed the face, the wrong reading can put its box on someone else's by chance. It seldom fits well there."""
    alone = [at for at, face in enumerate(result) if face is not None and face != UNSURE
             and any(r[at] != face for r in results)]
    return len(alone) == 1 and _misfit(boxes[alone[0]], faces[result[alone[0]]]) >= GOOD_FIT


def _agrees(group: _Group, result: list, known: dict[int, str]) -> bool:
    """Does this reading give at least one face the name another file is sure of, and none a different one?"""
    of_name = {k: f for f, k in known.items()}
    same = False
    for (name, _), face in zip(group.regions, result):
        if not name or face is None or face == UNSURE:
            continue
        key = name_key(name)
        if known.get(face, key) != key or (key in of_name and face not in known):
            return False
        same = same or face in known
    return same


@dataclass
class _Named:
    """What the files say about one photo."""
    faces: dict[int, str] = field(default_factory=dict)       # place in the photo's faces -> name
    clash: set[int] = field(default_factory=set)              # faces the files disagree about
    times: Counter = field(default_factory=Counter)           # key -> how often the name is in the photo
    unsure: Counter = field(default_factory=Counter)          # key -> how often it isn't clear whose face it is
    spelled: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    not_sure: bool = False                                    # nothing of this photo counts
    reshaped: list[str] = field(default_factory=list)         # files that are about another picture


def name_faces(groups: list[_Group], faces: list[Box], orientation: int, w: int, h: int) -> _Named:
    """Put together what all files say about a photo with these faces."""
    out = _Named()
    sure: list[tuple[_Group, list]] = []
    open_: list[tuple[_Group, list[list]]] = []
    unusable: Counter = Counter()                             # names in files that are about another picture
    for g in groups:
        times = Counter(name_key(n) for n, _ in g.regions if n)
        if not times:
            continue
        for n, _ in g.regions:
            if n:
                out.spelled[name_key(n)][n] += 1
        readings, said = _readings(g, orientation, w, h)
        if not readings:
            if g.odd:
                out.not_sure = True
            else:
                out.reshaped.append(g.path)
            unusable |= times
            continue
        out.times |= times  # the same names in two files are the same people
        results = [match_boxes(boxes, faces) for boxes in readings]
        result = _decide(results, said)
        if result is None or said is None and _lone_guess(results, result, readings[results.index(result)], faces):
            open_.append((g, results))
        else:
            sure.append((g, result))
    known: dict[int, str] = {}
    for g, result in sure:
        for (name, _), face in zip(g.regions, result):
            if name and face is not None and face != UNSURE:
                known.setdefault(face, name_key(name))
    for g, results in open_:  # another file can say which reading it is
        fit = [r for n, r in enumerate(results) if r not in results[:n] and _agrees(g, r, known)]
        if len(fit) != 1:
            out.not_sure = True
            break
        sure.append((g, fit[0]))
    only_there = Counter({key: n for key, n in unusable.items() if key not in out.times})
    if out.not_sure:
        out.times |= unusable
        out.unsure = Counter(out.times)
        return out

    says: dict[int, set[str]] = defaultdict(set)              # face -> names
    of_name: dict[str, list[set[int]]] = defaultdict(list)    # name -> its faces, for each file
    for g, result in sure:
        mine: dict[str, set[int]] = defaultdict(set)
        unsure: Counter = Counter()
        for (name, _), face in zip(g.regions, result):
            if not name:
                continue
            key = name_key(name)
            if face == UNSURE:
                unsure[key] += 1
            elif face is not None:
                mine[key].add(face)
                says[face].add(key)
        out.unsure |= unsure
        for key, some in mine.items():
            of_name[key].append(some)
    out.clash = {face for face, names in says.items() if len(names) > 1}
    for some in of_name.values():
        # Someone can be in a photo twice (a mirror, a collage), but then one file says so. Two files that each have the
        # name on another face contradict each other.
        together = set().union(*some)
        if together not in some:
            out.clash |= together
    for face, names in says.items():
        if face not in out.clash:
            out.faces[face] = next(iter(names))
    got = Counter(out.faces.values())
    for key, times in out.times.items():
        clash = sum(1 for face in out.clash if key in says[face])
        out.unsure[key] = min(times - min(times, got[key]), out.unsure[key] + clash)
    out.times += only_there
    out.unsure += only_there
    return out


# ---- reading the library's photos -----------------------------------------------------------------------------------
@dataclass
class _Folder:
    """What is in a photo's folder, listed once."""
    path: str
    names: dict[str, list[str]] = field(default_factory=dict)   # in lower case -> as spelled on the disk
    links: set[str] = field(default_factory=set)                # in lower case
    stems: Counter = field(default_factory=Counter)
    inis: list[_Ini] = field(default_factory=list)

    def is_link(self, name: str) -> bool:
        return name.casefold() in self.links

    def file(self, name: str) -> str | None:
        """The file of that name: spelled like that, else the only one that differs in upper and lower case."""
        there = self.names.get(name.casefold(), ())
        found = name if name in there else there[0] if len(there) == 1 else None
        return os.path.join(self.path, found) if found else None


def _list(path: str) -> _Folder:
    out = _Folder(path)
    with os.scandir(path) as entries:
        for e in entries:
            out.names.setdefault(e.name.casefold(), []).append(e.name)
            if e.is_symlink():  # the listing says so: no extra look at the file
                out.links.add(e.name.casefold())
    out.stems = xmp._Folders._stems_of(n for some in out.names.values() for n in some)
    return out


@dataclass
class _Read:
    """What was read for one photo (on a thread: no library here)."""
    groups: list[_Group] = field(default_factory=list)
    orientation: int = 1
    skips: list[tuple[str, str, str]] = field(default_factory=list)   # (reason, path, what is with it)


def _orientation(path: str) -> int:
    """The turn that ``imaging.load`` gives the photo, as its EXIF number. Reads the start of the file only."""
    with Image.open(path) as im:
        # pillow-heif turns a HEIC itself and says 1 from then on.
        n = im.info.get("original_orientation") or imaging._read_exif(im).get(imaging._ORIENTATION)
    return n if n in imaging._TURNS else 1


def _read_photo(row: dict, folder: _Folder, everywhere: dict[str, str], written: dict[str, str]) -> _Read:
    """Everything the files say about one photo. ``written``: what RulZ wrote as sidecars (path -> SHA-256)."""
    out = _Read()
    path = row["path"]
    name = os.path.basename(path)
    stem, ext = os.path.splitext(name)
    beside = [(sc, shared) for sc, shared in ((folder.file(name + ".xmp"), folder.stems[name.casefold()] > 0),
                                              (folder.file(stem + ".xmp"), folder.stems[stem.casefold()] > 1)) if sc]
    inis = [ini for ini in folder.inis if name.casefold() in ini.photos]
    is_jpeg = ext.lower() in JPEG_EXTS
    if not beside and not inis and not is_jpeg:
        return out
    stale = checks.row_reason(row)
    if stale is not None:
        out.skips.append((stale[0], path, stale[1]))
        return out
    if folder.is_link(name):
        out.skips.append((xmp.PHOTO_LINK, path, "the photo is a link: not followed"))
        return out

    def read(file: str, how: Callable[[], list[_Group]]) -> None:
        try:
            out.groups += how()
        except _Bad as e:
            out.skips.append((BROKEN, file, str(e)))
        except OSError as e:
            out.skips.append((BROKEN, file, f"it can't be read ({xmp._why(e)})"))

    def sidecar(file: str) -> list[_Group]:
        data = _read_file(file)
        if not data or written.get(file.lower()) == hashlib.sha256(data).hexdigest():
            return []  # RulZ's own words, unchanged: nothing new
        return read_packet(data, SIDECAR, file)[0]

    for file, shared in beside:
        if shared:
            out.skips.append((xmp.SHARED, file, "another picture or video has the same name: it isn't clear which one "
                                                "this sidecar is about"))
        else:
            read(file, lambda: sidecar(file))
    if is_jpeg:
        read(path, lambda: read_jpeg(path))
    for ini in inis:
        read(ini.path, lambda: [g] if (g := _picasa(ini, name, everywhere)) else [])
    if any(n for g in out.groups for n, _ in g.regions):
        try:
            out.orientation = _orientation(path)
            stale = checks.row_reason(row)  # again: the file may have been replaced while it was read
        except Exception as e:  # noqa: BLE001 - Pillow raises all sorts for a damaged picture
            stale = checks.UNREADABLE, f"the photo can't be read ({xmp._why(e)})"
        if stale is not None:
            out.groups.clear()
            out.skips.append((stale[0], path, stale[1]))
    return out


def _real(path: str) -> str:
    try:
        path = os.path.realpath(path)
    except (OSError, ValueError):
        pass
    return os.path.normcase(path)


class _Stopped(Exception):
    """``should_stop`` said so."""


def _folders_of(photos: list[dict], roots: dict[int, str], found: Found, should_stop: Callable[[], bool],
                progress: Progress) -> list[tuple[_Folder, list[dict]]]:
    """The folders that can be read, each with its photos and .picasa.ini."""
    by_folder: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in photos:
        by_folder[row["folder_id"], os.path.dirname(row["path"])].append(row)
    real: dict[int, str | None] = {}
    away: Counter = Counter()
    out = []
    for n, ((root_id, path), rows) in enumerate(by_folder.items()):
        if should_stop():
            raise _Stopped
        if n % 20 == 0:
            progress(0, 0, f"Looking for names in {len(by_folder):,} folder{'' if len(by_folder) == 1 else 's'}…")
        if root_id not in real:
            root = roots.get(root_id, "")
            real[root_id] = _real(root) if root and os.path.isdir(root) else None
        root = real[root_id]
        if root is None:
            away[root_id] += len(rows)
            continue
        here = _real(path)
        if here != root and not here.startswith(root.rstrip("\\/") + os.sep):
            found._skip(OUTSIDE, path, "this folder is a link to another place: not followed", len(rows))
            continue
        try:
            folder = _list(path)
        except (FileNotFoundError, NotADirectoryError):
            found._skip(checks.MISSING, path, "this folder is missing", len(rows))
            continue
        except OSError as e:
            found._skip(xmp.UNLISTED, path, f"this folder can't be read ({xmp._why(e)})", len(rows))
            continue
        for key in (".picasa.ini", "picasa.ini"):
            for name in folder.names.get(key, ()):
                file = os.path.join(path, name)
                try:
                    data = _read_file(file)
                    if data:
                        folder.inis.append(parse_ini(data, file))
                except _Bad as e:
                    found._skip(BROKEN, file, str(e))
                except OSError as e:
                    found._skip(BROKEN, file, f"it can't be read ({xmp._why(e)})")
        out.append((folder, rows))
    for root_id, n in away.items():
        found._skip(AWAY, roots.get(root_id, "?"), "this folder can't be reached: its photos were left out", n)
    return out


def _agreed(folders: list[tuple[_Folder, list[dict]]]) -> dict[str, str]:
    """The contacts that have one and the same name in every .picasa.ini that names them."""
    names: dict[str, Counter] = defaultdict(Counter)
    torn: set[str] = set()
    for folder, _ in folders:
        for ini in folder.inis:
            for ident, name in ini.names.items():
                if name:
                    names[ident][name] += 1
                elif name is None:
                    torn.add(ident)
    torn.update(ident for ident, some in names.items() if len({name_key(n) for n in some}) > 1)
    return {ident: _usual(some) for ident, some in names.items() if ident not in torn}


def _usual(spelled: Counter) -> str:
    return min(spelled, key=lambda n: (-spelled[n], n))


# ---- what the library says about a face ------------------------------------------------------------------------------
_FACE_SQL = ("SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, f.score, f.person_id, f.assigned_by, f.ignored, f.manual, "
             "p.fp, p.faces_done, p.error, pe.name AS person_name FROM faces f JOIN photos p ON p.id=f.photo_id "
             "LEFT JOIN people pe ON pe.id=f.person_id WHERE {} IN ({})")
# The answers "not the same person": pairs of faces, each with the person it has
_PAIRS_SQL = ("SELECT n.a, n.b, x.person_id, y.person_id FROM not_same n JOIN faces x ON x.id=n.a "
              "JOIN faces y ON y.id=n.b")


def _face_rows(db: Database, by: str, ids: list[int]):
    for chunk in _chunks(ids, 500):
        yield from db.q(_FACE_SQL.format(by, ",".join("?" * len(chunk))) + " ORDER BY f.photo_id, f.id", chunk)


class _People:
    """Everyone in the library, by name."""

    def __init__(self, db: Database):
        self.by_id = {r["id"]: r for r in db.q("SELECT id, name, hidden, merged FROM people")}
        self.by_key: dict[str, list[int]] = defaultdict(list)
        for r in self.by_id.values():
            if r["name"] and (key := name_key(r["name"])):
                self.by_key[key].append(r["id"])


def _judge(db: Database, wanted: dict[int, tuple[str, object]], people: _People) -> dict[int, str]:
    """What giving faces a name would mean: face id -> NEW, OTHER, ALREADY or KEPT. ``wanted``: face id -> (key of the
    name, row of ``_FACE_SQL``). The same rules when the names are found and when they are imported."""
    out: dict[int, str] = {}
    targets = {key: people.by_key.get(key, []) for key, _ in wanted.values()}
    for fid, (key, r) in wanted.items():
        owner = people.by_id.get(r["person_id"])
        if r["ignored"]:
            out[fid] = KEPT
        elif owner is None:
            out[fid] = NEW
        elif owner["id"] in targets[key]:
            out[fid] = ALREADY
        elif r["assigned_by"] != "auto" or r["manual"]:
            out[fid] = KEPT
        elif owner["name"]:
            out[fid] = OTHER
        else:
            # Someone unnamed whom the user hid is a decision too: a name would bring them back.
            out[fid] = KEPT if owner["hidden"] else NEW

    def may() -> list[int]:
        return [fid for fid, status in out.items() if status in (NEW, OTHER)]

    # What the files say counts below, also for a face that "not this person" keeps from getting its name. Otherwise a
    # refusal for one face would make another one free.
    asked = may()

    # "These are one person", said of an unnamed group: two names in it say otherwise.
    names_in: dict[int, set[str]] = defaultdict(set)
    group = {fid: pid for fid in asked if (pid := wanted[fid][1]["person_id"]) is not None
             and not people.by_id[pid]["name"]}
    for fid, pid in group.items():
        names_in[pid].add(wanted[fid][0])
    for fid, pid in group.items():
        if people.by_id[pid]["merged"] and len(names_in[pid]) > 1:
            out[fid] = KEPT

    # "Not this person"
    for chunk in _chunks(may(), 500):
        for fid, pid in db.q("SELECT face_id, person_id FROM rejections WHERE face_id IN "
                             f"({','.join('?' * len(chunk))})", chunk):
            if pid in targets[wanted[fid][0]]:
                out[fid] = KEPT

    # "These two are not the same person": one name must not bring them together. The answer is kept as pairs of faces
    # that speak for the two, so a face counts by itself and by the unnamed group it is in.
    pairs = db.q(_PAIRS_SQL)
    if not pairs:
        return out
    here: dict[tuple, set[str]] = defaultdict(set)   # a face or a person -> the names it would be brought together by
    for fid in asked:
        here["face", fid].add(wanted[fid][0])
        if fid in group:
            here["person", group[fid]].add(wanted[fid][0])
    for key, pids in targets.items():
        for pid in pids:
            here["person", pid].add(key)
    apart: set[tuple[str, tuple]] = set()
    for a, b, of_a, of_b in pairs:
        left, right = (("face", a), ("person", of_a)), (("face", b), ("person", of_b))
        keys = [set().union(*(here.get(t, ()) for t in side)) for side in (left, right)]
        for key in keys[0] & keys[1]:
            apart.update((key, t) for t in (*left, *right))
    for fid in may():
        key = wanted[fid][0]
        if (key, ("face", fid)) in apart or (fid in group and (key, ("person", group[fid])) in apart):
            out[fid] = KEPT
    return out


def _problem(name: str, pids: list[int]) -> str | None:
    return f"There are {len(pids)} people called {name} in your library. Give one of them another name, or merge " \
           "them." if len(pids) > 1 else None


# ---- finding ---------------------------------------------------------------------------------------------------------
def find_names(db: Database, progress: Progress | None = None, should_stop: Callable[[], bool] | None = None) -> Found:
    """Read the names other programs stored with the library's photos and match them with the faces RulZ found.

    For a background thread with its own connection. It only reads, the files and the library. ``progress(done, total,
    text)`` is called on this thread, with a total of 0 while it isn't known yet; ``should_stop()`` is asked between
    files, and when it says yes the result has ``stopped`` and no people. Videos are left out.

    It raises only for a library that can't be read (sqlite3.Error); what is wrong with a file is in ``skipped`` (how
    many, by reason) and ``details`` (which)."""
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)
    found = Found()
    roots = {r["id"]: r["path"] for r in db.q("SELECT id, path FROM folders")}
    photos = [dict(r) for r in db.q("SELECT id, folder_id, path, size, mtime, faces_done, error, width, height "
                                    "FROM photos WHERE kind=0 ORDER BY folder_id, path")]
    written = {r[0].lower(): r[1] for r in db.q("SELECT path, sha256 FROM xmp_written")}
    try:
        folders = _folders_of(photos, roots, found, should_stop, progress)
        read = _read_all(folders, written, found, should_stop, progress)
        progress(0, 0, "Matching the names with faces…")
        _match_all(db, read, found, should_stop)
    except _Stopped:
        return Found(stopped=True)
    return found


LOT = 16                # photos that a thread gets at a time: one costs far less than handing it over
SAMPLE_SECONDS = 0.25   # for so long one photo is read after the other, to see what takes the time


def _read_ahead(todo: Iterable, read: Callable[[object], _Read], should_stop: Callable[[], bool]
                ) -> Iterator[tuple[object, _Read]]:
    """(photo, what was read) for each of ``todo``, in order. On a drive that answers at once one thread is the fastest:
    more would only be in each other's way (three times slower, measured). On a network drive nearly all the time is
    waiting, and THREADS wait at once. So it is looked at now and then which one it is."""
    todo = iter(todo)
    stop = False

    def lot(some: list) -> list[_Read]:
        return [_Read() if stop else read(x) for x in some]

    pool = ThreadPoolExecutor(THREADS, thread_name_prefix="names")   # makes its threads when there is work for them
    try:
        more = True
        while more:
            began, worked, waited = time.perf_counter(), time.thread_time(), 0.0
            while more and waited < SAMPLE_SECONDS:
                if should_stop():
                    raise _Stopped
                more = False
                for x in todo:
                    more = True
                    yield x, read(x)
                    break
                waited = time.perf_counter() - began
            if not more or time.thread_time() - worked > waited / 2:
                continue
            running: deque = deque()
            given = 0
            while True:
                while given < 100 and len(running) < 2 * THREADS and (some := list(itertools.islice(todo, LOT))):
                    running.append((some, pool.submit(lot, some)))
                    given += 1
                if not running:
                    break
                while not running[0][1].done():
                    if should_stop():
                        raise _Stopped
                    wait([running[0][1]], timeout=0.1)
                some, job = running.popleft()
                yield from zip(some, job.result())
    finally:
        stop = True
        pool.shutdown(wait=True, cancel_futures=True)


def _read_all(folders: list[tuple[_Folder, list[dict]]], written: dict[str, str], found: Found, should_stop,
              progress: Progress) -> list[tuple[dict, _Read]]:
    """(photo, what its files say) for the photos with names."""
    everywhere = _agreed(folders)
    total = sum(len(rows) for _, rows in folders)
    out: list[tuple[dict, _Read]] = []
    files: set[tuple[str, str]] = set()
    reads = _read_ahead(((row, folder) for folder, rows in folders for row in rows),
                        lambda x: _read_photo(*x, everywhere, written), should_stop)
    with closing(reads):
        for (row, _), r in reads:
            found.photos += 1
            for skip in r.skips:
                found._skip(*skip)
            bad = max((g.bad for g in r.groups), default=0)
            if bad:
                found._skip(BAD_BOX, row["path"], f"{bad:,} box{'' if bad == 1 else 'es'} in it can't be right", bad)
            found.skipped[NO_NAME] += max((sum(not n for n, _ in g.regions) for g in r.groups), default=0)
            r.groups = [g for g in r.groups if any(n for n, _ in g.regions)]
            if r.groups:
                files.update((g.source, g.path) for g in r.groups)
                out.append((row, r))
            if found.photos % LOT == 0 or found.photos == total:
                progress(found.photos, total, f"Reading names… {found.photos:,} of {total:,} photo{'' if total == 1 else 's'}")
    if not found.skipped[NO_NAME]:
        del found.skipped[NO_NAME]
    found.sources.update(source for source, _ in files)
    return out


def _match_all(db: Database, read: list[tuple[dict, _Read]], found: Found, should_stop) -> None:
    """Fill ``found.people``."""
    own_tx = not db.conn.in_transaction
    if own_tx:
        db.x("BEGIN")  # one state of the library for all of it; a deferred one never holds up the window
    try:
        faces: dict[int, list] = defaultdict(list)
        for n, r in enumerate(_face_rows(db, "f.photo_id", [row["id"] for row, _ in read])):
            if n % 5000 == 0 and should_stop():
                raise _Stopped
            faces[r["photo_id"]].append(r)
        people = _People(db)
        by_key: dict[str, FoundName] = {}
        spelled: dict[str, Counter] = defaultdict(Counter)
        wanted: dict[int, tuple[str, object]] = {}

        def of(key: str) -> FoundName:
            return by_key.setdefault(key, FoundName("", None))

        for n, (row, r) in enumerate(read):
            if n % 500 == 0 and should_stop():
                raise _Stopped
            mine = faces.get(row["id"], [])
            named = name_faces(r.groups, [(f["x"], f["y"], f["w"], f["h"]) for f in mine], r.orientation,
                               row["width"] or 0, row["height"] or 0)
            path = row["path"]
            for file in named.reshaped:
                found._skip(RESHAPED, file, "its names are for a picture of another shape: the photo was cropped or "
                                            "turned since")
            if named.not_sure:
                found._skip(NOT_SURE, path, "the photo is turned or edited, and the names in it fit more than one way")
            if named.clash:
                found._skip(CONFLICT, path, "its files have different names for the same face", len(named.clash))
            for at, key in named.faces.items():
                wanted[mine[at]["id"]] = key, mine[at]
            got = Counter(named.faces.values())
            for key, times in named.times.items():
                spelled[key].update(named.spelled[key])
                name = of(key)
                unsure = named.unsure[key]
                missing = max(0, times - got[key] - unsure)
                name.unsure += unsure
                name.unmatched += missing
                shown = _usual(named.spelled[key])
                if missing:
                    found._skip(NO_FACE, path, f"no face found for {shown}", missing)
                if unsure and not (named.not_sure or named.clash or named.reshaped):
                    found._skip(UNCLEAR, path, f"it isn't clear which face is {shown}", unsure)
        status = _judge(db, wanted, people)
    finally:
        if own_tx:
            db.x("COMMIT")
    best: dict[str, list] = defaultdict(list)
    seen: dict[str, set[int]] = defaultdict(set)
    for fid, (key, f) in wanted.items():
        name, how = by_key[key], status[fid]
        name.matches.append(_as_seen(f, how))
        setattr(name, how, getattr(name, how) + 1)
        seen[key].add(f["photo_id"])
        best[key].append(((NEW, OTHER, ALREADY, KEPT).index(how), -(f["score"] or 0) * f["w"] * f["h"], fid))
    for key, name in by_key.items():
        pids = people.by_key.get(key, [])
        name.name = people.by_id[pids[0]]["name"] if len(pids) == 1 else _usual(spelled[key])
        name.person_id = pids[0] if len(pids) == 1 else None
        name.problem = _problem(name.name, pids)
        name.photos = len(seen[key])
        name.examples = [fid for *_, fid in sorted(best[key])[:4]]
    found.people = sorted(by_key.values(), key=lambda p: (-p.to_import(), name_key(p.name)))


def _as_seen(f, status: str) -> FaceMatch:
    return FaceMatch(f["id"], f["photo_id"], status, f["person_id"], f["person_name"] or None, f["assigned_by"],
                     bool(f["ignored"]), (f["x"], f["y"], f["w"], f["h"]), f["fp"])


# ---- importing -------------------------------------------------------------------------------------------------------
def apply_names(db: Database, found: Found, names: Iterable[str], include_other: bool = False) -> Applied:
    """Give the faces their names, for those of ``names`` (as ``FoundName.name``) that can be imported.

    Runs on the window's connection, inside the caller's ``db.undoable(...)``, as one transaction: all of it is saved or
    nothing (sqlite3.OperationalError for a busy library). ``include_other``: also the faces RulZ put with someone else.

    Only the matched faces get the name, not the rest of the unnamed group they are in: grouping makes mistakes, and the
    rest stays together, for "Same person?" to ask about. A face counts as named by the user from then on.

    Every face is looked at again first. One that is different from what ``find_names`` saw, by the user or a scan, is
    left out and counted, and so is a name whose person was renamed or removed. A person made under the name since gets
    the faces."""
    out = Applied()
    want = {name_key(n) for n in names}
    chosen = [p for p in found.people if name_key(p.name) in want]
    statuses = (NEW, OTHER) if include_other else (NEW,)
    with db.transaction():
        people = _People(db)
        old: dict[int, FaceMatch] = {}
        key_of: dict[int, str] = {}
        names_of: dict[str, str] = {}
        for p in chosen:
            key = name_key(p.name)
            matches = [m for m in p.matches if m.status in statuses]
            pids = people.by_key.get(key, [])
            if len(pids) > 1 or p.problem and not pids:
                out.left_out[SAME_NAME] += len(matches)
            elif p.person_id is not None and not pids:
                out.left_out[PERSON_GONE] += len(matches)
            else:
                names_of[key] = p.name
                for m in matches:
                    old[m.face_id], key_of[m.face_id] = m, key
        wanted = {}
        for r in _face_rows(db, "f.id", list(old)):
            fid = r["id"]
            if r["faces_done"] == 1 and not r["error"] and _as_seen(r, old[fid].status) == old[fid]:
                wanted[fid] = key_of[fid], r
        now = _judge(db, wanted, people)
        going = [fid for fid in wanted if now[fid] == old[fid].status]
        if len(old) > len(going):
            out.left_out[CHANGED_SINCE] += len(old) - len(going)
        target: dict[str, int] = {}
        for key in dict.fromkeys(key_of[fid] for fid in going):
            pids = people.by_key.get(key)
            if not pids:
                out.new_people += 1
            target[key] = pids[0] if pids else db.create_person(names_of[key])
        _give(db, {fid: target[key_of[fid]] for fid in going}, {fid: old[fid] for fid in going})
        out.names, out.faces = len(target), len(going)
        out.moved = sum(old[fid].status == OTHER for fid in going)
    return out


def _give(db: Database, goes_to: dict[int, int], old: dict[int, FaceMatch]) -> None:
    """``Database.assign_faces`` for many faces of many people at once: face id -> who gets it."""
    if not goes_to:
        return
    leaving: dict[int, list[int]] = defaultdict(list)   # unnamed groups -> the faces that go
    for fid, m in old.items():
        if m.person_id is not None and m.person_name is None:
            leaving[m.person_id].append(fid)
    emptied: set[int] = set()
    for chunk in _chunks(list(leaving), 500):
        emptied |= {pid for pid, n in db.q("SELECT person_id, COUNT(*) FROM faces WHERE ignored=0 AND person_id IN "
                                           f"({','.join('?' * len(chunk))}) GROUP BY person_id", chunk)
                    if n == len(leaving[pid])}
    told = db.q(_PAIRS_SQL)
    # An emptied group is deleted, so there is nobody left whom its faces are not.
    db.conn.executemany("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)",
                        [(fid, m.person_id) for fid, m in old.items()
                         if m.person_id is not None and m.person_id not in emptied])
    # Those that change in the same columns one after another: an undo takes them back in one go.
    order = sorted(goes_to, key=lambda fid: (old[fid].assigned_by == "user", fid))
    db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?",
                        [(goes_to[fid], fid) for fid in order])
    # What was said about a group ("not the same person") stays with its faces when all of them go, also to more than one
    # person. When others stay, those speak for it.
    gone = {fid: m.person_id for fid, m in old.items() if m.person_id is not None and m.person_id not in emptied}
    db.drop_pairs(list(gone) if told else [])
    db.cleanup_people()
    if told:
        _keep_apart(db, told, gone)


def _keep_apart(db: Database, told: list, gone: dict[int, int]) -> None:
    """Faces that spoke for a person in a "not the same person" answer are with someone else now, and their pairs went
    with them. The answer was about the person, so it stays: other faces of theirs speak for them from now on. Without
    this the next import would do what the user said no to.

    ``told``: the rows of ``_PAIRS_SQL`` before the import. ``gone``: the faces that left -> whom."""
    said: set[tuple] = set()
    for a, b, of_a, of_b in db.q(_PAIRS_SQL):
        for one, other in itertools.product((("face", a), ("person", of_a)), (("face", b), ("person", of_b))):
            said |= {(one, other), (other, one)}
    lost: dict[tuple, None] = {}                 # who isn't whom: a person whose face left, or a face that is there
    for a, b, of_a, of_b in told:
        if (a in gone or b in gone) and (of_a is None or of_a != of_b):
            two = tuple(("person", gone[f]) if f in gone else ("face", f) for f in (a, b))
            if two not in said:
                lost[two] = None

    @lru_cache(maxsize=None)
    def speak(what: str, ident: int) -> list[int]:
        return [ident] if what == "face" else db._spokesfaces(ident)

    for one, other in lost:
        left, right = speak(*one), speak(*other)
        db._add_pairs(itertools.product(left, right))
        for (what, pid), theirs, rest in ((one, left, right), (other, right, left)):
            if what != "person" or theirs or not rest:
                continue
            # A named person without a face left has none to pair up: the others are said not to be that person. All
            # faces of an unnamed group, as one stands for all there (_judge).
            db.conn.executemany(
                "INSERT OR IGNORE INTO rejections(face_id, person_id) SELECT f.id, pe.id FROM people pe, faces f "
                "WHERE pe.id=?1 AND (f.id=?2 OR f.person_id=(SELECT g.id FROM faces x JOIN people g "
                "ON g.id=x.person_id WHERE x.id=?2 AND g.name IS NULL))", [(pid, f) for f in rest])
