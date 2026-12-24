"""Import names (2.11.0), the part without a window (rulz/import_names.py): reading what other photo programs stored,
matching their boxes with the faces RulZ found, and giving the faces their names.

No file here comes from another program: the tests make their own, as the published formats describe them (the Metadata
Working Group's guidance, Microsoft's People Tagging, Adobe's XMP part 3, and what is known about .picasa.ini)."""
import hashlib
import itertools
import math
import os
import random
import struct
import sys
import threading
import time
import tracemalloc
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import pytest
from PIL import Image

from rulz import checks, clustering, config, imaging, import_names, xmp
from rulz.db import Database
from rulz.faces import DetectedFace, FaceAttrs
from rulz.import_names import (ALREADY, EMBEDDED, KEPT, NEW, OTHER, PICASA, SIDECAR, UNSURE, apply_names, clean_name,
                               find_names, match_boxes, turned)
from test_undo import dump

A, B, C = (0.1, 0.2, 0.1, 0.2), (0.55, 0.5, 0.1, 0.2), (0.8, 0.1, 0.1, 0.2)   # three places for a face


# ---- making files --------------------------------------------------------------------------------------------------
def back(box, orientation):
    """A box on the picture as shown -> on the picture as stored."""
    return turned(box, {6: 8, 8: 6}.get(orientation, orientation))


def mwg(regions, size=None, style="attributes", prefix="mwg-rs", kind="Face", unit="normalized"):
    """An MWG region list: ``regions`` are (name, (left, top, width, height))."""
    p, rows = prefix, []
    for name, (x, y, w, h) in regions:
        cx, cy = x + w / 2, y + h / 2
        if style == "attributes":
            named = "" if name is None else f" {p}:Name={quoteattr(name)}"
            typed = "" if kind is None else f' {p}:Type="{kind}"'
            rows.append(f'<rdf:li><rdf:Description{named}{typed}><{p}:Area stArea:x="{cx}" stArea:y="{cy}" '
                        f'stArea:w="{w}" stArea:h="{h}" stArea:unit="{unit}"/></rdf:Description></rdf:li>')
        else:
            named = "" if name is None else f"<{p}:Name>{escape(name)}</{p}:Name>"
            typed = "" if kind is None else f"<{p}:Type>{kind}</{p}:Type>"
            rows.append(f'<rdf:li rdf:parseType="Resource">{named}{typed}<{p}:Area rdf:parseType="Resource">'
                        f"<stArea:x>{cx}</stArea:x><stArea:y>{cy}</stArea:y><stArea:w>{w}</stArea:w>"
                        f"<stArea:h>{h}</stArea:h><stArea:unit>{unit}</stArea:unit></{p}:Area></rdf:li>")
    dims = f'<{p}:AppliedToDimensions stDim:w="{size[0]}" stDim:h="{size[1]}" stDim:unit="pixel"/>' if size else ""
    return (f'<{p}:Regions xmlns:{p}="http://www.metadataworkinggroup.com/schemas/regions/" rdf:parseType="Resource">'
            f"{dims}<{p}:RegionList><rdf:Bag>{''.join(rows)}</rdf:Bag></{p}:RegionList></{p}:Regions>")


def microsoft(regions, style="attributes", https=False):
    base = f"http{'s' if https else ''}://ns.microsoft.com/photo/1.2/"
    rows = []
    for name, box in regions:
        rect = ", ".join(f"{v:.6f}" for v in box)
        if style == "attributes":
            rows.append(f"<rdf:li><rdf:Description MPReg:Rectangle={quoteattr(rect)} "
                        f"MPReg:PersonDisplayName={quoteattr(name)}/></rdf:li>")
        else:
            rows.append(f'<rdf:li rdf:parseType="Resource"><MPReg:Rectangle>{rect}</MPReg:Rectangle>'
                        f"<MPReg:PersonDisplayName>{escape(name)}</MPReg:PersonDisplayName></rdf:li>")
    return (f'<MP:RegionInfo xmlns:MP="{base}" xmlns:MPRI="{base}t/RegionInfo#" xmlns:MPReg="{base}t/Region#" '
            f'rdf:parseType="Resource"><MPRI:Regions><rdf:Bag>{"".join(rows)}</rdf:Bag></MPRI:Regions></MP:RegionInfo>')


def packet(*inside, extended=None, toolkit="Other 1.0", encoding="utf-8"):
    note = f' xmlns:xmpNote="http://ns.adobe.com/xmp/note/" xmpNote:HasExtendedXMP="{extended}"' if extended else ""
    return (f'<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{toolkit}">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:stDim="http://ns.adobe.com/xap/1.0/sType/Dimensions#" '
            'xmlns:stArea="http://ns.adobe.com/xmp/sType/Area#">'
            f'<rdf:Description rdf:about=""{note}>{"".join(inside)}</rdf:Description></rdf:RDF></x:xmpmeta>'
            ).encode(encoding)


def app1(payload):
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def standard(data):
    return app1(b"http://ns.adobe.com/xap/1.0/\0" + data)


def extension(data, chunk, guid=None):
    """The segments of an extended packet, and its GUID."""
    guid = guid or hashlib.md5(data).hexdigest().upper()
    return [app1(b"http://ns.adobe.com/xmp/extension/\0" + guid.encode() + struct.pack(">II", len(data), at)
                 + data[at:at + chunk]) for at in range(0, len(data), chunk)], guid


def insert(path, *segments):
    """Put segments into a JPEG, after its first ones (JFIF, EXIF)."""
    data = path.read_bytes()
    at = 2
    while data[at + 1] in (0xE0, 0xE1):
        at += 2 + struct.unpack(">H", data[at + 2:at + 4])[0]
    path.write_bytes(data[:at] + b"".join(segments) + data[at:])


def rect64(box, short=True):
    x, y, w, h = box
    digits = "".join(f"{min(65535, round(v * 65536)):04x}" for v in (x, y, x + w, y + h))
    return digits.lstrip("0") if short else digits


# ---- making a library ------------------------------------------------------------------------------------------------
class Lib:
    def __init__(self, db, root):
        self.db, self.root = db, root
        root.mkdir(exist_ok=True)
        db.add_folder(str(root))

    def photo(self, name, boxes=(A,), size=(400, 300), orientation=1, embed=None, segments=(), folder=None):
        """A photo as the scan saw it, with a face at each of ``boxes`` (as shown). ``size``: as it is stored. Returns
        its path and the face ids. ``embed``: the XMP packet to put in it."""
        path = (folder or self.root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = Image.Exif()
        exif[274] = orientation
        kind = {".png": "PNG", ".tif": "TIFF", ".heic": "HEIF"}.get(path.suffix.lower(), "JPEG")
        Image.new("RGB", size, (90, 90, 160)).save(path, format=kind, exif=exif)
        if embed is not None:
            segments = (standard(embed), *segments)
        if segments:
            insert(path, *segments)
        shown = size[::-1] if orientation >= 5 else size
        self.db.x("INSERT INTO photos(folder_id, path, fp, width, height, faces_done) VALUES(1,?,?,?,?,1)",
                  (str(path), f"fp-{name}", *shown))
        self.scanned(path)
        pid = self.db.one("SELECT id FROM photos WHERE path=?", (str(path),))[0]
        return path, [self.face(pid, b) for b in boxes]

    def scanned(self, path):
        st = path.stat()
        self.db.x("UPDATE photos SET size=?, mtime=? WHERE path=?", (st.st_size, st.st_mtime, str(path)))

    def face(self, pid, box, person=None, by=None):
        vec = np.random.default_rng(len(self.db.q("SELECT id FROM faces"))).normal(size=128).astype(np.float32)
        fid = self.db.insert_face(pid, DetectedFace(box, 0.9, vec / np.linalg.norm(vec), FaceAttrs()))
        self.db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by, fid))
        return fid

    def give(self, fid, person, by="auto"):
        self.db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by, fid))
        self.db.cleanup_people()

    def name_of(self, fid):
        return self.db.one("SELECT pe.name FROM faces f LEFT JOIN people pe ON pe.id=f.person_id WHERE f.id=?",
                           (fid,))[0]


@pytest.fixture
def lib(db, tmp_path):
    db.enable_undo()
    return Lib(db, tmp_path / "pics")


def names(found):
    """name -> (new, other, already, kept, unmatched, unsure)"""
    return {p.name: (p.new, p.other, p.already, p.kept, p.unmatched, p.unsure) for p in found.people}


def where(found, status=NEW):
    """face id -> name"""
    return {m.face_id: p.name for p in found.people for m in p.matches if m.status == status}


def import_all(db, found=None, **kw):
    found = found or find_names(db)
    with db.undoable("Import"):
        return apply_names(db, found, [p.name for p in found.people], **kw)


# ---- the formats -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("style", ["attributes", "elements"])
@pytest.mark.parametrize("schema", ["mwg", "microsoft"])
@pytest.mark.parametrize("place", ["a.jpg.xmp", "a.xmp", "A.XMP", "in the photo"])
def test_reads_every_format_from_every_place(lib, style, schema, place):
    data = packet((mwg if schema == "mwg" else microsoft)([("Anna", A), ("Bob <&> Ç", B)], style=style))
    path, (a, b, c) = lib.photo("a.jpg", (A, B, C), embed=data if place == "in the photo" else None)
    if place != "in the photo":
        (lib.root / place).write_bytes(data)
    found = find_names(lib.db)
    assert where(found) == {a: "Anna", b: "Bob <&> Ç"}
    assert found.sources == {EMBEDDED if place == "in the photo" else SIDECAR: 1}
    assert found.photos == 1 and not found.skipped and not found.stopped


def test_any_prefix_and_the_https_spelling_of_microsofts_page(lib):
    _, (a,) = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)], prefix="zz")))
    _, (b,) = lib.photo("b.jpg", embed=packet(microsoft([("Bob", A)], https=True)))
    assert where(find_names(lib.db)) == {a: "Anna", b: "Bob"}


def test_pixels_and_other_units(lib):
    size = (400, 300)
    inside = mwg([("Anna", (40, 60, 40, 60))], size=size, unit="pixel")
    _, (a,) = lib.photo("a.jpg", size=size, embed=packet(inside))
    lib.photo("b.jpg", size=size, embed=packet(mwg([("Bob", (40, 60, 40, 60))], unit="pixel")))   # pixels of what?
    lib.photo("c.jpg", size=size, embed=packet(mwg([("Carl", A)], unit="inch")))
    found = find_names(lib.db)
    assert where(found) == {a: "Anna"} and found.skipped[import_names.BAD_BOX] == 2


def test_only_faces_count(lib):
    lib.photo("a.jpg", embed=packet(mwg([("Rex", A)], kind="Pet")))
    lib.photo("b.jpg", embed=packet(mwg([("Focus", A)], kind="Focus")))
    _, (c,) = lib.photo("c.jpg", embed=packet(mwg([("Carl", A)], kind=None)))
    subject = ('<dc:subject xmlns:dc="http://purl.org/dc/elements/1.1/"><rdf:Bag><rdf:li>Dora</rdf:li></rdf:Bag>'
               "</dc:subject>")
    lib.photo("d.jpg", embed=packet(subject))
    found = find_names(lib.db)
    assert where(found) == {c: "Carl"} and len(found.people) == 1


def test_regions_of_other_pictures_do_not_count(lib):
    """A collage keeps the XMP of the pictures it was made of (xmpMM:Pantry), regions included."""
    pantry = ('<xmpMM:Pantry xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"><rdf:Bag><rdf:li><rdf:Description>'
              + mwg([("Anna", A)]) + "</rdf:Description></rdf:li></rdf:Bag></xmpMM:Pantry>")
    lib.photo("a.jpg", embed=packet(pantry))
    assert not find_names(lib.db).people


def test_both_formats_in_one_file_are_one_name(lib):
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A)]), microsoft([("ANNA", A), ("Bob", B)])))
    (lib.root / "a.jpg.xmp").write_bytes(packet(mwg([("Anna", A), ("Anna", A)])))
    found = find_names(lib.db)
    assert names(found) == {"Anna": (1, 0, 0, 0, 0, 0), "Bob": (1, 0, 0, 0, 0, 0)}


@pytest.mark.parametrize("order", ["in order", "backwards", "before the main packet"])
def test_extended_xmp(lib, order):
    extended = packet(mwg([("Anna", A), ("Bob", B)]), "<!--" + "x" * 5000 + "-->")
    parts, guid = extension(extended, 1000)
    other, _ = extension(packet(mwg([("Eve", A)])), 1000)      # a left-over of an older packet
    main = standard(packet(microsoft([("Anna", A)]), extended=guid))
    segments = {"in order": [main, *parts, *other], "backwards": [main, *other, *parts[::-1]],
                "before the main packet": [*parts, *other, main]}[order]
    _, (a, b) = lib.photo("a.jpg", (A, B), segments=segments)
    assert where(find_names(lib.db)) == {a: "Anna", b: "Bob"}


@pytest.mark.parametrize("broken", ["a part missing", "another length", "overlapping", "not XML", "a huge length"])
def test_incomplete_extended_xmp_is_ignored(lib, broken):
    extended = packet(mwg([("Eve", A)]), "<!--" + "x" * 5000 + "-->")
    parts, guid = extension(extended, 1000)
    if broken == "a part missing":
        del parts[2]
    elif broken == "another length":
        parts[1] = extension(extended + b" ", 1000, guid)[0][1]
    elif broken == "overlapping":
        parts.insert(1, extension(extended, 900, guid)[0][1])
    elif broken == "not XML":
        parts, guid = extension(b"<x", 1000)
    else:
        parts = [app1(b"http://ns.adobe.com/xmp/extension/\0" + guid.encode() + struct.pack(">II", 0xFFFFFFFF, 0)
                      + b"x" * 100)]
    _, (a, b) = lib.photo("a.jpg", (A, B), segments=[standard(packet(mwg([("Bob", B)]), extended=guid)), *parts])
    assert where(find_names(lib.db)) == {b: "Bob"}


def test_only_the_segments_before_the_picture_are_read(lib):
    path, _ = lib.photo("a.jpg")
    path.write_bytes(path.read_bytes() + standard(packet(mwg([("Eve", A)]))))
    lib.scanned(path)
    assert not find_names(lib.db).people


# ---- .picasa.ini -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [".picasa.ini", "Picasa.ini", ".PICASA.INI"])
def test_picasa(lib, name):
    _, (a, b, c) = lib.photo("Im 100%.jpg", (A, B, C))
    _, (d,) = lib.photo("b.jpg")
    zero = (0.0, 0.004, 0.1, 0.2)     # a rectangle whose digits begin with zeros
    pid = lib.db.one("SELECT id FROM photos WHERE path LIKE '%b.jpg'")[0]
    e = lib.face(pid, zero)
    (lib.root / name).write_text(
        "[Picasa]\nname=100% of it\nodd line\n=\n[Contacts2]\n00a1=Anna Ä;;\nb2=Bob;;\n[contacts2]\nb2=Bob;;\n"
        f"[IM 100%.JPG]\nfaces=rect64({rect64(A)}),a1;rect64({rect64(B)}),b2;"
        f"rect64({rect64(C)}),ffffffffffffffff;nonsense\nbackuphash=1\n"
        f"[b.jpg]\nfaces=rect64({rect64(zero)}),A1\nfaces=rect64({rect64(A)}),b2;\n[gone.jpg]\nfaces=x\n[broken\n",
        encoding="utf-8")
    assert len(rect64(zero)) < 16
    found = find_names(lib.db)
    assert where(found) == {a: "Anna Ä", b: "Bob", d: "Bob", e: "Anna Ä"}
    assert found.skipped == {import_names.NO_NAME: 1, import_names.BAD_BOX: 1}
    assert found.sources == {PICASA: 1}


def test_picasa_contacts_of_a_google_account_are_no_names(lib):
    """[Contacts] of someone who was signed in has the account's own name for every face."""
    lib.photo("a.jpg", (A, B))
    (lib.root / ".picasa.ini").write_text(
        "[Contacts]\na1=joe_lh,4bd750800fb6a6b8\nc3=joe,4bd750800fb6a6b8\n[Contacts2]\nb2=joe_lh,pAaGvJzUJogbyOHe35\n"
        f"[a.jpg]\nfaces=rect64({rect64(A)}),a1;rect64({rect64(B)}),b2;rect64({rect64(C)}),c3\n")
    found = find_names(lib.db)
    assert not found.people and found.skipped == {import_names.NO_NAME: 3}


def test_picasa_older_contacts_and_names_from_other_folders(lib):
    faces = f"faces=rect64({rect64(A)}),a1;rect64({rect64(B)}),b2;rect64({rect64(C)}),c3\n"
    _, (a, b, c) = lib.photo("a.jpg", (A, B, C))
    (lib.root / ".picasa.ini").write_text("[Contacts2]\na1=Anna;;\n[Contacts]\na1=Old;;\nc3=Carl;;\nc3=Carla;;\n"
                                          "[a.jpg]\n"
                                          + faces)
    for n, more in enumerate(("b2=Bob;;\nd4=Dora;;\nc3=Carl;;", "b2=BOB;;\nd4=Doris;;\nb9=joe_lh,1", "b2=Bob;;")):
        sub = lib.root / f"s{n}"
        lib.photo("x.jpg", (), folder=sub)
        (sub / ".picasa.ini").write_text(f"[Contacts2]\n{more}\n")
    _, (d,) = lib.photo("d.jpg", folder=lib.root / "s4")
    (lib.root / "s4" / ".picasa.ini").write_text(f"[d.jpg]\nfaces=rect64({rect64(A)}),d4\n")
    found = find_names(lib.db)
    # a1: its own file, the newer section. b2: all others agree. c3: two names in its own file. d4: the others differ.
    assert where(found) == {a: "Anna", b: "Bob"}


def test_picasa_code_page(lib):
    _, (a,) = lib.photo("a.jpg")
    (lib.root / ".picasa.ini").write_bytes(f"[Contacts2]\na1=Jörg Müller;;\n[a.jpg]\nfaces=rect64({rect64(A)}),a1\n"
                                           .encode("cp1252"))
    assert where(find_names(lib.db)) == {a: "Jörg Müller"}


# ---- hostile and broken files ----------------------------------------------------------------------------------------
LAUGHS = ('<!DOCTYPE x [<!ENTITY a "aaaaaaaaaa">' + "".join(
    f'<!ENTITY {c} "{f"&{p};" * 10}">' for p, c in itertools.pairwise("abcdefghi")) + "]>")


def _hostile():
    good = packet(mwg([("Eve", A)])).decode()
    outside = '<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>'
    return {
        "laughs": (LAUGHS + good.replace("Eve", "&i;")).encode(),
        "external": (outside + good.replace("Eve", "&e;")).encode(),
        "doctype only": ("<!DOCTYPE x>" + good).encode(),
        "doctype in utf-16": ("<!DOCTYPE x>" + good).encode("utf-16"),
        "doctype in utf-16 be": b"\xfe\xff" + (LAUGHS + good).encode("utf-16-be"),
        "doctype in latin-1": ('<?xml version="1.0" encoding="iso-8859-1"?><!DOCTYPE x>' + good).encode("latin-1"),
        "unknown encoding": ('<?xml version="1.0" encoding="nonsense"?>' + good).encode(),
        "deep": b"<a>" * 100_000 + b"</a>" * 100_000,
        "deep inside": packet(mwg([("Eve", A)]).replace("</rdf:Bag>",
                                                        "<rdf:li>" * 90 + "</rdf:li>" * 90 + "</rdf:Bag>")),
        "many elements": packet("<rdf:a/>" * 300_000),
        "a long namespace": packet(f'<x:a xmlns:x="{"u" * 1_000_000}">' + "<x:b/>" * 20_000 + "</x:a>"),
        "a long namespace without a prefix": packet(f'<a xmlns="{"u" * 1_000_000}">' + "<b/>" * 20_000 + "</a>"),
        "many regions": packet(mwg([("Eve", A)] * 501)),
        "cut off": good[:-40].encode(),
        "unbound prefix": good.replace("xmlns:stArea", "xmlns:other").encode(),
        "two roots": (good + good).encode(),
        "bytes": bytes(range(256)) * 20,
    }


@pytest.mark.parametrize("what", list(_hostile()))
def test_a_hostile_file_costs_only_itself(lib, what):
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Bob", B)])))
    bad = _hostile()[what]
    fits = len(bad) < 60_000            # in one segment of a JPEG
    lib.photo("c.jpg", embed=bad if fits else None)
    (lib.root / "a.jpg.xmp").write_bytes(bad)
    began = time.monotonic()
    found = find_names(lib.db)
    assert time.monotonic() - began < 10
    assert where(found) == {b: "Bob"} and [p.name for p in found.people] == ["Bob"]
    assert found.skipped[import_names.BROKEN] == (2 if fits else 1)
    assert [p for p, why in found.details if p.endswith(".xmp") and why] == [str(lib.root / "a.jpg.xmp")]


def test_sidecars_in_other_encodings_are_read(lib):
    for n, encoding in enumerate(("utf-16", "utf-8-sig")):
        lib.photo(f"{n}.jpg")
        (lib.root / f"{n}.xmp").write_bytes(packet(mwg([("Çağla", A)]), encoding=encoding))
    lib.photo("z.jpg", embed=packet(mwg([("Çağla", A)])) + b"\n" + b" " * 500 + b"\0" * 9)
    assert names(find_names(lib.db)) == {"Çağla": (3, 0, 0, 0, 0, 0)}


def test_a_huge_file_is_not_read(lib, monkeypatch):
    lib.photo("a.jpg")
    for name in ("a.xmp", ".picasa.ini"):
        with open(lib.root / name, "wb") as f:
            f.truncate(xmp.MAX_SIDECAR + 1)
    found = find_names(lib.db)
    assert found.skipped == {import_names.BROKEN: 2} and all("too large" in why for _, why in found.details)


@pytest.mark.parametrize("line", ["a=" + "," * 300_000 + " x", "a=" + "_lh" * 100_000 + " x",
                                  "a=x" + " " * 300_000 + "x", "a=" + ";" * 300_000, "=" * 300_000, "[" * 300_000])
def test_long_lines_in_a_picasa_file_take_no_time(line):
    """A pattern that starts over at every comma would need hours for a file of 16 MB."""
    began = time.monotonic()
    import_names.parse_ini(f"[Contacts2]\n{line}\n[a.jpg]\nfaces={line}\nrotate={line}\ncrop={line}\n".encode(), "x")
    assert time.monotonic() - began < 2


def test_the_limit_of_boxes_is_for_the_whole_file(lib):
    """Many lists with a few boxes each are as much work as one long one."""
    lib.photo("a.jpg")
    some = mwg([(f"P{n}", (n / 200, 0.5, 0.004, 0.01)) for n in range(100)])
    (lib.root / "a.xmp").write_bytes(packet(some * 6))
    found = find_names(lib.db)
    assert not found.people and found.skipped == {import_names.BROKEN: 1}


def test_a_long_text_does_not_pile_up(lib):
    lib.photo("a.jpg")
    (lib.root / "a.xmp").write_bytes(packet(mwg([("x&#10;" * 1_000_000, A)], style="elements").replace("&amp;", "&")))
    began = time.monotonic()
    assert not find_names(lib.db).people and time.monotonic() - began < 10


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs links")
def test_a_long_name_is_not_kept_in_memory():
    clean_name("Anna")
    tracemalloc.start()
    try:
        for n in range(5):
            assert clean_name("A" * 2_000_000 + str(n)) == ""
        assert tracemalloc.get_traced_memory()[0] < 1_000_000
    finally:
        tracemalloc.stop()


def test_links_are_not_followed(lib, tmp_path):
    secret = tmp_path / "outside"
    secret.mkdir()
    (secret / "x.xmp").write_bytes(packet(mwg([("Eve", A)])))
    (secret / "ini").write_text(f"[Contacts2]\na1=Eve;;\n[a.jpg]\nfaces=rect64({rect64(A)}),a1\n")
    lib.photo("a.jpg")
    (lib.root / "a.xmp").symlink_to(secret / "x.xmp")
    (lib.root / "a.jpg.xmp").mkdir()
    (lib.root / ".picasa.ini").symlink_to(secret / "ini")
    # a photo, and a whole folder, that are somewhere else
    path, _ = lib.photo("b.jpg", embed=packet(mwg([("Eve", A)])))
    path.rename(secret / "b.jpg")
    path.symlink_to(secret / "b.jpg")
    path, _ = lib.photo("c.jpg", folder=lib.root / "sub", embed=packet(mwg([("Eve", A)])))
    (lib.root / "sub").rename(secret / "sub")
    (lib.root / "sub").symlink_to(secret / "sub")
    found = find_names(lib.db)
    assert not found.people
    assert found.skipped == {import_names.BROKEN: 3, xmp.PHOTO_LINK: 1, import_names.OUTSIDE: 1}


def test_a_linked_photo_in_another_spelling():
    """Windows doesn't care about case: the library can have the photo's name in another one than the folder."""
    folder = import_names._Folder("x", links={"img.jpg"})
    assert folder.is_link("IMG.JPG") and folder.is_link("img.jpg") and not folder.is_link("img2.jpg")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
def test_a_pipe_does_not_hang(lib):
    lib.photo("a.jpg")
    os.mkfifo(lib.root / "a.xmp")
    assert find_names(lib.db).skipped == {import_names.BROKEN: 1}


@pytest.mark.parametrize("seed", range(4))
def test_damaged_files_never_stop_the_job(lib, seed):
    """Bytes changed, cut and doubled at random, in every kind of file."""
    rng = random.Random(seed)
    data = packet(mwg([("Anna", A), ("Bob", B)], size=(400, 300)), microsoft([("Anna", A)], style="elements"))
    parts, guid = extension(data, 300)
    ini = (f"[Contacts2]\na1=Anna;;\n[p0.jpg]\nfaces=rect64({rect64(A)}),a1;\nrotate=rotate(1)\n"
           "crop=rect64(0fff)").encode()

    def hurt(raw):
        raw = bytearray(raw)
        for _ in range(rng.randint(1, 6)):
            at = rng.randrange(len(raw))
            what = rng.randrange(4)
            if what == 0:
                raw[at] = rng.randrange(256)
            elif what == 1:
                del raw[at:at + rng.randint(1, 30)]
            elif what == 2:
                raw[at:at] = raw[at:at + 50]
            else:
                raw[at:at] = bytes(rng.randrange(256) for _ in range(3))
            if not raw:
                break
        return bytes(raw)

    for n in range(40):
        path, _ = lib.photo(f"p{n}.jpg", (A, B), orientation=rng.randint(1, 8), size=(40, 30))
        (lib.root / f"p{n}.xmp").write_bytes(hurt(data))
        raw = path.read_bytes()
        insert(path, standard(packet(mwg([("Anna", A)]), extended=guid)), *parts)
        head = len(path.read_bytes()) - len(raw) + 100
        raw = path.read_bytes()
        path.write_bytes(hurt(raw[:head]) + raw[head:])
        lib.scanned(path)
    (lib.root / ".picasa.ini").write_bytes(hurt(ini))
    found = find_names(lib.db)
    assert found.photos == 40 and not found.stopped
    import_all(lib.db, found)


@pytest.mark.parametrize("raw", [
    b"", b"\xff", b"\xff\xd8", b"\xff\xd8\xff", b"\xff\xd8" + b"\xff" * 50_000, b"\xff\xd8\xff\xe1\x00\x00",
    b"\xff\xd8\xff\xe1\x00\x01", b"\xff\xd8\xff\xe1\xff\xff" + b"x", b"\xff\xd8" + b"\xff\x01" * 50_000,
    b"\xff\xd8" + b"\xff\xe0\x00\x02" * 50_000, b"PNG nothing"])
def test_odd_jpegs_end(tmp_path, raw):
    (tmp_path / "a.jpg").write_bytes(raw)
    assert import_names.read_jpeg(str(tmp_path / "a.jpg")) == []


@pytest.mark.parametrize("values", [
    ("nan", ".3", ".1", ".2"), ("inf", ".3", ".1", ".2"), (".2", ".3", "0", ".2"), (".2", ".3", "-.1", ".2"),
    ("1.4", ".3", ".1", ".2"), (".2", "-.3", ".1", ".2"), (".2", ".3", "1e300", "1e300"), ("1e999", ".3", ".1", ".2"),
    ("0,2", ".3", ".1", ".2"), ("", ".3", ".1", ".2"), ("1_0", ".3", ".1", ".2"), ("٢", ".3", ".1", ".2")])
def test_boxes_that_cannot_be_right(lib, values):
    text = mwg([("Anna", (0.1, 0.2, 0.1, 0.2))])
    for key, value in zip("xywh", values):
        start = text.index(f'stArea:{key}="') + len(f'stArea:{key}="')
        text = text[:start] + value + text[text.index('"', start):]
    lib.photo("a.jpg", embed=packet(text))
    found = find_names(lib.db)
    assert not found.people and found.skipped == {import_names.BAD_BOX: 1}


def test_microsoft_rectangles_that_cannot_be_right(lib):
    for n, rect in enumerate(("0.1, 0.2, 0.1", "0.1, 0.2, 0.1, 0.2, 0.3", "a, b, c, d", "0,1, 0,2, 0,1, 0,2", "",
                              "1," * 9)):
        text = microsoft([("Anna", A)])
        start = text.index('Rectangle="') + len('Rectangle="')
        lib.photo(f"{n}.jpg", embed=packet(text[:start] + rect + text[text.index('"', start):]))
    found = find_names(lib.db)
    assert not found.people and found.skipped == {import_names.BAD_BOX: 6}


def test_a_box_that_sticks_out_is_cut_off(lib):
    _, (a,) = lib.photo("a.jpg", [(0.0, 0.0, 0.1, 0.2)], embed=packet(mwg([("Anna", (-0.04, -0.08, 0.16, 0.3))])))
    assert where(find_names(lib.db)) == {a: "Anna"}


@pytest.mark.parametrize("raw, clean", [
    ("  Anna \n  Smith ", "Anna Smith"), ("A\u0308nne", "\u00c4nne"), ("An\u202ena\u202c", "Anna"),
    ("\ufeffAn\u200bna\x07", "Anna"), ("Unknown", ""), (" UNNAMED ", ""), ("unconfirmed", ""), ("", ""), ("?", ""),
    (" . - ", ""), ("\u202e", ""), ("x" * 201, ""), ("x" * 200, "x" * 200), ("J\ufffdrg", ""), ("李雷", "李雷"),
    ("می\u200cخواهم", "می\u200cخواهم"), ("7", "7"), ("Unknown Soldier", "Unknown Soldier")])
def test_clean_names(raw, clean):
    assert clean_name(raw) == clean


# ---- which photos and sidecars count ---------------------------------------------------------------------------------
def test_a_sidecar_that_two_pictures_share_is_not_guessed(lib):
    named = packet(mwg([("Anna", A)]))
    lib.photo("a.jpg")
    (lib.root / "A.MOV").write_bytes(b"")
    (lib.root / "a.xmp").write_bytes(named)
    lib.photo("b.jpg")
    (lib.root / "b.CR2").write_bytes(b"")
    (lib.root / "b.xmp").write_bytes(named)
    _, (c,) = lib.photo("c.jpg")
    (lib.root / "c.txt").write_bytes(b"")
    (lib.root / "c.xmp").write_bytes(named)
    _, (d,) = lib.photo("d.jpg")
    lib.photo("d.png")
    (lib.root / "d.jpg.xmp").write_bytes(named)       # says which one it is about
    lib.photo("e.jpg")
    (lib.root / "e.jpg.png").write_bytes(b"")         # e.jpg.xmp can be either's
    (lib.root / "e.jpg.xmp").write_bytes(named)
    found = find_names(lib.db)
    assert set(where(found)) == {c, d}
    assert found.skipped == {xmp.SHARED: 3}
    assert sorted(os.path.basename(p) for p, _ in found.details) == ["a.xmp", "b.xmp", "e.jpg.xmp"]


def test_the_librarys_own_sidecars_are_left_out_until_someone_changes_them(lib):
    _, (a, b) = lib.photo("a.jpg", (A, B), orientation=3)
    anna = lib.db.create_person("Anna")
    lib.give(a, anna, "user")
    assert xmp.write_sidecars(lib.db).written == 1
    sidecar = lib.root / "a.xmp"
    found = find_names(lib.db)
    assert not found.people and not found.skipped and not found.sources
    sidecar.write_bytes(sidecar.read_bytes().replace(b"Anna", b"Bert"))      # another program
    assert where(find_names(lib.db), KEPT) == {a: "Bert"}
    lib.db.x("DELETE FROM xmp_written")                                       # another RulZ library wrote it
    sidecar.write_bytes(sidecar.read_bytes().replace(b"Bert", b"Anna"))
    lib.db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL")
    # RulZ's boxes are for the picture as shown. Here that isn't guessed: someone is opposite Anna, where the other
    # reading would find them.
    lib.db.x("UPDATE faces SET x=?, y=? WHERE id=?", (1 - A[0] - A[2], 1 - A[1] - A[3], b))
    assert where(find_names(lib.db)) == {a: "Anna"}


def test_photos_that_changed_or_are_gone(lib):
    named = packet(mwg([("Anna", A)]))
    for n in "abcdef":
        lib.photo(f"{n}.jpg", embed=named)
    (lib.root / "a.jpg").unlink()
    with open(lib.root / "b.jpg", "ab") as f:
        f.write(b"x")
    lib.db.x("UPDATE photos SET faces_done=0 WHERE path LIKE '%c.jpg'")
    lib.db.x("UPDATE photos SET error='no' WHERE path LIKE '%d.jpg'")
    lib.db.x("UPDATE photos SET kind=1 WHERE path LIKE '%e.jpg'")            # a video: none of this is about it
    lib.photo("g.jpg", folder=lib.root / "gone").__getitem__(0).unlink()
    (lib.root / "gone").rmdir()
    found = find_names(lib.db)
    assert names(found) == {"Anna": (1, 0, 0, 0, 0, 0)}
    assert found.skipped == {checks.MISSING: 2, checks.CHANGED: 2, checks.UNREADABLE: 1}


def test_a_photo_replaced_while_it_is_read(lib, monkeypatch):
    path, _ = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    real = import_names._orientation

    def slow(p):
        path.write_bytes(path.read_bytes() + b"another picture")
        return real(p)
    monkeypatch.setattr(import_names, "_orientation", slow)
    found = find_names(lib.db)
    assert not found.people and found.skipped == {checks.CHANGED: 1}


def test_a_drive_that_is_away_is_said_once(lib, tmp_path):
    for n in range(5):
        lib.photo(f"{n}.jpg", folder=lib.root / f"f{n}")
    lib.root.rename(tmp_path / "moved")
    found = find_names(lib.db)
    assert found.skipped == {import_names.AWAY: 5} and len(found.details) == 1 and not found.people


def test_files_that_are_not_there_are_never_opened(lib, monkeypatch):
    for n in range(20):
        lib.photo(f"{n}.jpg")
        lib.photo(f"{n}x.png")
    lists, opened = [], []
    real_list, real_open = os.scandir, open
    monkeypatch.setattr(os, "scandir", lambda p: lists.append(p) or real_list(p))
    monkeypatch.setattr("builtins.open", lambda p, *a, **k: opened.append(str(p)) or real_open(p, *a, **k))
    assert find_names(lib.db).photos == 40
    assert len(lists) == 1
    assert sorted(opened) == sorted(str(lib.root / f"{n}.jpg") for n in range(20))


def test_nothing_on_the_disk_or_in_the_library_changes(lib):
    lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    (lib.root / "a.xmp").write_bytes(packet(mwg([("Anna", A)])))
    (lib.root / ".picasa.ini").write_text(f"[Contacts2]\na1=Anna;;\n[a.jpg]\nfaces=rect64({rect64(A)}),a1\n")

    def state():
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in lib.root.iterdir()}
    before, library = state(), dump(lib.db)
    changes = lib.db.conn.total_changes
    found = find_names(lib.db)
    assert state() == before and dump(lib.db) == library and lib.db.conn.total_changes == changes
    assert found.sources == {EMBEDDED: 1, SIDECAR: 1, PICASA: 1}
    import_all(lib.db, found)
    assert state() == before


# ---- which face ------------------------------------------------------------------------------------------------------
def test_programs_draw_their_boxes_differently():
    face = (0.4, 0.4, 0.1, 0.13)
    fits = [face, (0.36, 0.33, 0.18, 0.23), (0.43, 0.43, 0.05, 0.07), (0.3, 0.3, 0.24, 0.3)]
    for box in fits:
        assert match_boxes([box], [face]) == [0], box
    for box in [(0.1, 0.1, 0.8, 0.8), (0.44, 0.46, 0.02, 0.02), (0.5, 0.4, 0.1, 0.13), (0.4, 0.55, 0.1, 0.13),
                (0.46, 0.4, 0.1, 0.13)]:
        assert match_boxes([box], [face]) == [None], box


def test_two_that_fit_about_as_well_are_not_sure():
    left, right = (0.40, 0.4, 0.1, 0.1), (0.48, 0.4, 0.1, 0.1)
    assert match_boxes([(0.44, 0.4, 0.1, 0.1)], [left, right]) == [UNSURE]       # between two faces
    assert match_boxes([(0.36, 0.4, 0.1, 0.1), (0.44, 0.4, 0.1, 0.1)], [left]) == [UNSURE, UNSURE]
    assert match_boxes([left, right], [left, right]) == [0, 1]
    assert match_boxes([left, (0.42, 0.42, 0.1, 0.1)], [left]) == [0, UNSURE]
    assert match_boxes([], [left]) == [] and match_boxes([left], []) == [None]


def _oracle(boxes, faces):
    """What match_boxes promises, worked out the long way with corners and exact comparisons of every pair."""
    def misfit(a, b):
        ax, ay, bx, by = (a[0] * 2 + a[2]) / 2, (a[1] * 2 + a[3]) / 2, (b[0] * 2 + b[2]) / 2, (b[1] * 2 + b[3]) / 2
        inside = all(p[0] <= x <= p[0] + p[2] and p[1] <= y <= p[1] + p[3] for p, x, y in ((a, bx, by), (b, ax, ay)))
        longer = math.sqrt(a[2] * a[3]) / math.sqrt(b[2] * b[3])
        if not inside or not 1 / 2.5 <= longer <= 2.5:
            return math.inf
        return math.sqrt(((ax - bx) / ((a[2] + b[2]) / 2)) ** 2 + ((ay - by) / ((a[3] + b[3]) / 2)) ** 2) \
            + 0.3 * abs(math.log(longer))
    table = [[misfit(b, f) for f in faces] for b in boxes]
    out = []
    for i, row in enumerate(table):
        if not faces or min(row) == math.inf:
            out.append(None)
            continue
        j = row.index(min(row))
        others = [v for n, v in enumerate(row) if n != j] + [table[n][j] for n in range(len(boxes)) if n != i]
        out.append(j if all(v - row[j] >= 0.2 for v in others) else UNSURE)
    return out


def test_random_boxes_against_an_oracle():
    rng = random.Random(11)
    seen = {"none": 0, "unsure": 0, "face": 0}
    for _ in range(4000):
        crowd = rng.choice((0.05, 0.3, 1.0))      # some pictures are full of faces
        faces = [(rng.random() * crowd, rng.random() * crowd, rng.uniform(.02, .2), rng.uniform(.02, .2))
                 for _ in range(rng.randint(0, 7))]
        boxes = []
        for f in rng.sample(faces, rng.randint(0, len(faces))):
            grow, slide = math.exp(rng.uniform(-1.1, 1.1)), rng.choice((0, .1, .5))
            w, h = f[2] * grow, f[3] * grow * rng.uniform(.8, 1.25)
            boxes.append((f[0] + f[2] / 2 - w / 2 + rng.uniform(-slide, slide) * f[2],
                          f[1] + f[3] / 2 - h / 2 + rng.uniform(-slide, slide) * f[3], w, h))
        boxes += [(rng.random() * crowd, rng.random() * crowd, .1, .1) for _ in range(rng.randint(0, 2))]
        got = match_boxes(boxes, faces)
        assert got == _oracle(boxes, faces), (boxes, faces)
        hits = [j for j in got if j is not None and j != UNSURE]
        assert len(hits) == len(set(hits))
        for j in got:
            seen["none" if j is None else "unsure" if j == UNSURE else "face"] += 1
    assert min(seen.values()) > 1000, seen


def test_a_region_without_a_face_is_listed_and_makes_none(lib):
    path, (a,) = lib.photo("a.jpg", embed=packet(mwg([("Anna", A), ("Bob", B)])))
    found = find_names(lib.db)
    assert names(found) == {"Anna": (1, 0, 0, 0, 0, 0), "Bob": (0, 0, 0, 0, 1, 0)}
    assert found.skipped == {import_names.NO_FACE: 1} and found.details == [(str(path), "no face found for Bob")]
    import_all(lib.db, found)
    assert lib.db.one("SELECT COUNT(*) FROM faces")[0] == 1 and lib.db.person_by_name("Bob") is None


# ---- turned photos ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("ext", [".jpg", ".tif"])
def test_turned_is_what_rulz_shows(tmp_path, orientation, ext):
    """A red patch at a place of the stored picture is, in the picture RulZ shows, where ``turned`` says."""
    w, h, box = 320, 160, (0.1, 0.2, 0.2, 0.3)
    im = Image.new("RGB", (w, h), "white")
    im.paste((255, 0, 0), (int(box[0] * w), int(box[1] * h), int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)))
    exif = Image.Exif()
    exif[274] = orientation
    path = tmp_path / f"a{ext}"
    im.save(path, exif=exif)
    assert import_names._orientation(str(path)) == orientation
    li = imaging.load(str(path), 1000)
    assert li.full_size == ((h, w) if orientation >= 5 else (w, h))
    ys, xs = np.nonzero(np.asarray(li.image)[:, :, 1] < 128)
    sw, sh = li.image.size
    seen = (xs.min() / sw, ys.min() / sh, (xs.max() + 1 - xs.min()) / sw, (ys.max() + 1 - ys.min()) / sh)
    assert seen == pytest.approx(turned(box, orientation), abs=0.02)
    assert back(turned(box, orientation), orientation) == pytest.approx(box)


@pytest.mark.parametrize("meant", ["stored", "shown"])
def test_a_heic_with_a_sidecar(lib, meant):
    """A HEIC is turned while it is opened; its EXIF still tells other programs how."""
    _, (a, b) = lib.photo("a.heic", (A, B), orientation=6)
    assert import_names._orientation(str(lib.root / "a.heic")) == 6
    (lib.root / "a.xmp").write_bytes(packet(mwg([(n, back(p, 6) if meant == "stored" else p)
                                                 for n, p in (("Anna", A), ("Bob", B))])))
    assert where(find_names(lib.db)) == {a: "Anna", b: "Bob"}


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("meant", ["stored", "shown"])
@pytest.mark.parametrize("schema", ["with the size", "mwg", "microsoft"])
def test_both_readings_of_a_turned_photo(lib, orientation, meant, schema):
    """The faces say which reading it is, whatever the program meant; the size as well, when it is there."""
    size = (400, 300)
    shown = size[::-1] if orientation >= 5 else size
    regions = [(n, back(b, orientation) if meant == "stored" else b) for n, b in (("Anna", A), ("Bob", B))]
    inside = microsoft(regions) if schema == "microsoft" else mwg(
        regions, size=(size if meant == "stored" else shown) if schema == "with the size" else None)
    _, (a, b, c) = lib.photo("a.jpg", (A, B, C), size=size, orientation=orientation, embed=packet(inside))
    found = find_names(lib.db)
    assert where(found) == {a: "Anna", b: "Bob"} and not found.skipped


@pytest.mark.parametrize("orientation", range(2, 9))
def test_when_nothing_decides_nothing_is_imported(lib, orientation):
    """Two people sit where the other one is when the picture is turned: every reading finds two faces."""
    other = back(A, orientation)
    regions = [("Anna", A), ("Bob", other)] if other != A else [("Anna", A)]
    pair = [A, other, turned(A, orientation)]
    lib.photo("a.jpg", [p for n, p in enumerate(pair) if p not in pair[:n]], size=(300, 300), orientation=orientation,
              embed=packet(mwg(regions, size=(300, 300))))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.NOT_SURE: 1}
    assert all(p.unsure == 1 and not p.new for p in found.people)


@pytest.mark.parametrize("orientation", (5, 6, 7, 8))
@pytest.mark.parametrize("meant", ["stored", "shown"])
def test_the_size_decides_a_quarter_turn(lib, orientation, meant):
    """The same pair in a picture that isn't square: its size says which reading it is."""
    size, spot = (400, 300), (0.1, 0.2, 0.15, 0.15)
    shown = turned(spot, orientation)
    regions = [("Anna", spot)]
    _, faces = lib.photo("a.jpg", [spot, shown], size=size, orientation=orientation,
                         embed=packet(mwg(regions, size=size if meant == "stored" else size[::-1])))
    assert where(find_names(lib.db)) == {faces[meant == "stored"]: "Anna"}


def test_the_size_does_not_win_against_the_faces(lib):
    """A program that turned the size but not the boxes: that can't be trusted, so nothing is taken."""
    regions = [("Anna", A), ("Bob", B), ("Carl", C)]
    lib.photo("a.jpg", (A, B, C), size=(400, 300), orientation=6, embed=packet(mwg(regions, size=(400, 300))))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.NOT_SURE: 1}


def test_a_face_in_the_middle_is_the_same_either_way(lib):
    middle = (0.45, 0.4, 0.1, 0.2)
    _, (a,) = lib.photo("a.jpg", (middle,), orientation=3, embed=packet(microsoft([("Anna", middle)])))
    assert where(find_names(lib.db)) == {a: "Anna"}


def test_a_single_match_that_says_how_a_photo_was_turned_must_be_a_good_one(lib):
    """Else it may be chance: RulZ missed the face, and the wrong reading puts the box near someone else."""
    near = (A[0] + 0.04, A[1] + 0.04, A[2], A[3])
    lib.photo("a.jpg", (A,), orientation=3, embed=packet(microsoft([("Anna", near)])))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.NOT_SURE: 1}
    # The same box is good enough where nothing has to be guessed ...
    _, (b,) = lib.photo("b.jpg", (A,), embed=packet(microsoft([("Bob", near)])))
    _, (c,) = lib.photo("c.jpg", (A,), orientation=6, embed=packet(mwg([("Carl", near)], size=(300, 400))))
    # ... where a second one says the same, and a good one does alone.
    _, (d, e) = lib.photo("d.jpg", (A, C), orientation=3, embed=packet(microsoft([("Dora", near), ("Emil", C)])))
    _, (f,) = lib.photo("f.jpg", (A,), orientation=3, embed=packet(microsoft([("Finn", A)])))
    assert where(find_names(lib.db)) == {b: "Bob", c: "Carl", d: "Dora", e: "Emil", f: "Finn"}


def test_a_poor_match_isnt_better_for_another_that_is_unsure(lib):
    """A box between two faces says nothing for certain, so the poor match next to it still stands alone."""
    near, between = (0.10, 0.10, 0.10, 0.10), (0.30, 0.60, 0.12, 0.12)
    faces = ((0.145, 0.10, 0.10, 0.10), (0.29, 0.60, 0.12, 0.12), (0.31, 0.60, 0.12, 0.12))
    lib.photo("a.jpg", faces, orientation=3, embed=packet(microsoft([("Anna", near), ("Bob", between)])))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.NOT_SURE: 1}


def test_another_file_can_say_which_reading_it_is(lib):
    """Microsoft's boxes never say it, the MWG ones next to them do."""
    spot, opposite = A, back(A, 3)
    _, (a, b) = lib.photo("a.jpg", (spot, opposite), orientation=3,
                          embed=packet(microsoft([("Anna", spot), ("Bob", opposite)])))
    assert not where(find_names(lib.db))
    third = (0.45, 0.7, 0.1, 0.2)
    c = lib.face(1, third)
    # digiKam stores Anna and Carl as the picture is stored; only one reading finds Carl
    (lib.root / "a.jpg.xmp").write_bytes(packet(mwg([("Anna", back(spot, 3)), ("Carl", back(third, 3))]), toolkit="d"))
    lib.db.x("DELETE FROM faces WHERE id=?", (b,))
    assert where(find_names(lib.db)) == {a: "Anna", c: "Carl"}


@pytest.mark.parametrize("orientation, size", [(1, (300, 400)), (1, (400, 200)), (6, (400, 200)), (3, (300, 400))])
def test_names_for_a_picture_of_another_shape_do_not_count(lib, orientation, size):
    """Cropped, or turned for good, by a program that left the boxes as they were."""
    path, _ = lib.photo("a.jpg", orientation=orientation, size=(400, 300), embed=packet(mwg([("Anna", A)], size=size)))
    found = find_names(lib.db)
    assert names(found) == {"Anna": (0, 0, 0, 0, 0, 1)} and found.skipped == {import_names.RESHAPED: 1}


@pytest.mark.parametrize("orientation", (1, 3, 6))
@pytest.mark.parametrize("size", [("1e-320", "1e10"), ("1e-300", "1e300"), ("1e300", "1e-300"), ("1e308", "1")])
def test_an_absurd_size_costs_only_its_file(lib, size, orientation):
    lib.photo("a.jpg", orientation=orientation, embed=packet(mwg([("Anna", A)], size=size)))
    lib.photo("b.jpg", orientation=orientation, embed=packet(mwg([("Anna", A)], size=size, unit="pixel")))
    (lib.root / "b.xmp").write_bytes(packet(mwg([("Anna", A)], size=size), toolkit=xmp.MARKER + "9"))
    _, (c,) = lib.photo("c.jpg", embed=packet(mwg([("Carl", A)])))
    found = find_names(lib.db)
    assert where(found) == {c: "Carl"} and found.skipped[import_names.RESHAPED] == 2


def test_a_smaller_copy_keeps_its_names(lib):
    _, (a,) = lib.photo("a.jpg", size=(400, 300), embed=packet(mwg([("Anna", A)], size=(4032, 3024))))
    assert where(find_names(lib.db)) == {a: "Anna"}


@pytest.mark.parametrize("orientation", (1, 6))
@pytest.mark.parametrize("edit", ["rotate=rotate(1)", "rotate=rotate(2)", "crop=rect64(20003000f000e000)",
                                  "filters=enhance=1;crop64=1,20003000f000e000;", "rotate=rotate(0)"])
@pytest.mark.parametrize("meant", ["the photo", "the edit"])
def test_edits_in_picasa(lib, edit, orientation, meant):
    """It isn't documented what the boxes of an edited photo are for, so the faces have to say it."""
    if meant == "the edit" and "rotate(0)" in edit:
        pytest.skip("no edit")
    faces = [(0.3, 0.3, 0.08, 0.1), (0.6, 0.5, 0.08, 0.1), (0.7, 0.3, 0.08, 0.1)]

    def written(box):
        if meant == "the photo":
            return back(box, orientation)
        if "rotate" in edit:
            return turned(box, 6 if "(1)" in edit else 3)
        x, y, w, h = 0x2000 / 65536, 0x3000 / 65536, 0xD000 / 65536, 0xB000 / 65536
        return (box[0] - x) / w, (box[1] - y) / h, box[2] / w, box[3] / h
    _, ids = lib.photo("a.jpg", faces, orientation=orientation)
    (lib.root / ".picasa.ini").write_text(
        f"[Contacts2]\na=Anna;;\nb=Bob;;\nc=Carl;;\n[a.jpg]\n{edit}\nfaces="
        + ";".join(f"rect64({rect64(written(f))}),{c}" for f, c in zip(faces, "abc")) + "\n")
    assert where(find_names(lib.db)) == dict(zip(ids, ("Anna", "Bob", "Carl")))


@pytest.mark.parametrize("edit", ["rotate=rotate(1)\ncrop=rect64(20003000f000e000)", "flipped=1", "rotate=odd",
                                  "crop=rect64(5)", "rotate=rotate(1)\nrotate=rotate(2)"])
def test_edits_in_picasa_that_cannot_be_followed(lib, edit):
    lib.photo("a.jpg")
    (lib.root / ".picasa.ini").write_text(f"[Contacts2]\na=Anna;;\n[a.jpg]\n{edit}\nfaces=rect64({rect64(A)}),a\n")
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.NOT_SURE: 1}


# ---- several files, several faces ------------------------------------------------------------------------------------
def test_files_that_disagree(lib):
    path, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Bob", B)])))
    (lib.root / "a.xmp").write_bytes(packet(mwg([("Eve", A), ("bob", B)])))
    found = find_names(lib.db)
    assert where(found) == {b: "Bob"} or where(found) == {b: "bob"}
    assert found.skipped == {import_names.CONFLICT: 1}
    assert {p.name: p.unsure for p in found.people if not p.new} == {"Anna": 1, "Eve": 1}


def test_files_that_have_a_name_on_different_faces(lib):
    lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A)])))
    (lib.root / "a.xmp").write_bytes(packet(mwg([("Anna", B)])))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.CONFLICT: 2}


def test_someone_in_a_photo_twice(lib):
    """A mirror or a collage: one file has the name on both."""
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Anna", B)])))
    (lib.root / "a.xmp").write_bytes(packet(mwg([("Anna", B)])))
    found = find_names(lib.db)
    assert where(found) == {a: "Anna", b: "Anna"} and found.people[0].photos == 1
    assert import_all(lib.db, found).faces == 2


def test_two_names_on_one_face_in_one_file(lib):
    lib.photo("a.jpg", embed=packet(mwg([("Anna", A), ("Eve", A)])))
    found = find_names(lib.db)
    assert not where(found) and found.skipped == {import_names.UNCLEAR: 2}


# ---- what may be changed ---------------------------------------------------------------------------------------------
def test_every_kind_of_face(lib):
    db = lib.db
    people = {n: db.create_person(n) for n in ("anna", "Bob", "Kept")}
    groups = [db.create_person() for _ in range(4)]
    made = {}

    def one(what, person=None, by=None, sql=None):
        path, (fid,) = lib.photo(f"{what}.jpg", embed=packet(mwg([("Anna", A)])))
        lib.db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by, fid))
        if sql:
            db.x(sql, (fid,))
        made[what] = fid
        return fid
    one("nobody")
    one("taken away from someone", by="user")
    one("drawn", sql="UPDATE faces SET manual=1 WHERE id=?")
    one("in a group", groups[0], "auto")
    one("guessed", people["Bob"], "auto")
    one("right already", people["anna"], "auto")
    one("right by the user", people["anna"], "user")
    one("named by the user", people["Bob"], "user")
    one("drawn and named", people["Bob"], "user", "UPDATE faces SET manual=1 WHERE id=?")
    one("put in a group by the user", groups[1], "user")
    one("in a group the user hid", groups[2], "auto")
    one("not a face", by="user", sql="UPDATE faces SET ignored=1 WHERE id=?")
    one("not this person", sql=f"INSERT INTO rejections VALUES(?, {people['anna']})")
    one("a guess, not this person", people["Bob"], "auto", f"INSERT INTO rejections VALUES(?, {people['anna']})")
    db.set_hidden(groups[2], True)
    db.cleanup_people()
    kept = {w for w in made if made[w] >= made["named by the user"]}
    found = find_names(db)
    assert set(where(found)) == {made[w] for w in ("nobody", "taken away from someone", "drawn", "in a group")}
    assert set(where(found, OTHER)) == {made["guessed"]}
    assert set(where(found, ALREADY)) == {made["right already"], made["right by the user"]}
    assert set(where(found, KEPT)) == {made[w] for w in kept} and len(kept) == 7
    p, = found.people
    assert (p.name, p.person_id, p.problem) == ("anna", people["anna"], None)
    assert p.to_import() == 4 and p.to_import(True) == 5 and p.photos == 14 and len(p.examples) == 4
    before = {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces")}
    done = import_all(db, found, include_other=True)
    assert (done.names, done.new_people, done.faces, done.moved, dict(done.left_out)) == (1, 0, 5, 1, {})
    after = {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces")}
    changed = {fid for fid in before if before[fid] != after[fid]}
    assert changed == {made[w] for w in ("nobody", "taken away from someone", "drawn", "in a group", "guessed")}
    assert all(db.q("SELECT person_id, assigned_by FROM faces WHERE id=?", (f,))[0][:] == (people["anna"], "user")
               for f in changed)
    assert db.undo_last().status == "done"
    assert {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces")} == before


def test_a_guess_moves_only_when_asked(lib):
    _, (a,) = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    bob = lib.db.create_person("Bob")
    lib.give(a, bob)
    found = find_names(lib.db)
    done = import_all(lib.db, found)
    assert not done.faces and not done.names and lib.name_of(a) == "Bob" and not lib.db.person_by_name("Anna")
    assert not lib.db.undo_steps()
    assert import_all(lib.db, found, include_other=True).moved == 1
    assert lib.name_of(a) == "Anna" and lib.db.person_by_name("Bob")   # someone with a name stays, faces or not
    assert (a, bob) in lib.db.rejected_pairs()                         # and grouping doesn't take the face back


def test_two_people_with_that_name(lib):
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Bob", B)])))
    for n in ("Anna", "ANNA"):
        lib.db.create_person(n)
    found = find_names(lib.db)
    anna = next(p for p in found.people if p.name == "Anna")
    assert "2 people" in anna.problem and anna.person_id is None and anna.to_import(True) == 0
    assert found.people[0].name == "Bob"        # nothing to import for Anna: she comes last
    done = import_all(lib.db, found)
    assert done.faces == 1 and done.left_out == {import_names.SAME_NAME: 1} and lib.name_of(a) is None


def test_names_differ_by_case_and_accents_only_in_spelling(lib):
    db = lib.db
    pid = db.create_person("José  Ña")                # as the user typed it, two spaces and all
    for n, name in enumerate(("JOSE\u0301 N\u0303A", "José Ña", "josé ña")):
        lib.photo(f"{n}.jpg", embed=packet(mwg([(name, A)])))
    lib.photo("w.jpg", (A, B), embed=packet(mwg([("Weiss", A), ("Weiß", B)])))
    found = find_names(db)
    assert {p.name: p.person_id for p in found.people} == {"José  Ña": pid, "Weiss": None, "Weiß": None}
    assert import_all(db, found).new_people == 2


def test_hidden_people_stay_hidden(lib):
    _, (a,) = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    pid = lib.db.create_person("Anna")
    lib.db.set_hidden(pid, True)
    import_all(lib.db)
    assert lib.db.person(pid).hidden and lib.db.person(pid).face_count == 1


def test_told_apart(lib):
    """"These two are not the same person" holds, whether it is about the name or about two groups that would get it."""
    db = lib.db

    def group(tag, name, n=2):
        pid = db.create_person()
        ids = [lib.photo(f"{tag}{i}.jpg", embed=packet(mwg([(name, A)])))[1][0] for i in range(n)]
        for f in ids:
            lib.give(f, pid)
        return pid, ids
    anna = db.create_person("Anna")
    known = lib.photo("known.jpg")[1][0]
    lib.give(known, anna, "user")
    g1, not_anna = group("g1", "Anna", 12)
    db.say_not_same(g1, anna)
    g2, one = group("g2", "Bob")
    g3, two = group("g3", "Bob")
    db.say_not_same(g2, g3)
    g4, free = group("g4", "Bob")
    # A regroup left this one without a group, but it still speaks for "not Anna".
    alone = not_anna[0]
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=?", (alone,))
    found = find_names(db)
    assert set(where(found, KEPT)) == {*not_anna, *one, *two}
    assert set(where(found)) == set(free)
    import_all(db, found, include_other=True)
    assert db.not_same_people() == {(anna, g1), (g2, g3)} or db.not_same_people() == {(g1, anna), (g2, g3)}


def test_a_group_the_user_merged_does_not_get_two_names(lib):
    db = lib.db
    a, b = (lib.photo(f"{n}.jpg", embed=packet(mwg([(n, A)])))[1][0] for n in ("Anna", "Bob"))
    one, other = db.create_person(), db.create_person()
    db.x("UPDATE faces SET assigned_by='auto', person_id=CASE id WHEN ? THEN ? ELSE ? END", (a, one, other))
    db.merge_people([other], one)
    found = find_names(db)
    assert not where(found) and set(where(found, KEPT)) == {a, b}
    lib.db.x("UPDATE people SET merged=0")            # RulZ's own mistake: each gets their name
    assert where(find_names(db)) == {a: "Anna", b: "Bob"}


def test_the_rest_of_a_group_stays_and_is_asked_about(lib):
    """Only the matched faces get the name. The others keep their group: "Same person?" offers it, and a regroup brings
    them to the person, with what grouping knows about them by then."""
    db = lib.db
    rng = np.random.default_rng(3)
    who = rng.normal(size=128)
    who /= np.linalg.norm(who)
    pid, ids = db.create_person(), []
    for n in range(8):
        ids += lib.photo(f"{n}.jpg", embed=packet(mwg([("Anna", A)])) if n < 4 else None)[1]
        v = 0.8 * who + 0.6 * (lambda r: r / np.linalg.norm(r))(rng.normal(size=128))
        db.x("UPDATE faces SET embedding=?, person_id=?, assigned_by='auto' WHERE id=?",
             ((v / np.linalg.norm(v)).astype(np.float32).tobytes(), pid, ids[-1]))
    db.cleanup_people()
    import_all(db)
    anna = db.person_by_name("Anna")
    assert [lib.name_of(f) for f in ids] == ["Anna"] * 4 + [None] * 4
    assert db.person(pid).face_count == 4 and db.person(pid).cover_face_id in ids[4:]
    clustering.cluster(db)
    assert db.person(pid).face_count == 4
    assert [(s.a, s.b) for s in clustering.merge_suggestions(db)] == [(pid, anna.id)]
    clustering.regroup(db)
    assert db.person(anna.id).face_count == 8


def test_a_group_that_goes_as_a_whole_keeps_what_was_said_about_it(lib):
    db = lib.db
    group, bob = db.create_person(), db.create_person("Bob")
    ids = [lib.photo(f"{n}.jpg", embed=packet(mwg([("Anna", A)])))[1][0] for n in range(3)]
    for f in ids:
        lib.give(f, group)
    lib.give(lib.photo("bob.jpg")[1][0], bob, "user")
    db.say_not_same(group, bob)
    before = dump(db)
    import_all(db)
    anna = db.person_by_name("Anna").id
    assert db.person(group) is None and db.not_same_people() == {(min(anna, bob), max(anna, bob))}
    assert not db.rejected_pairs()
    assert db.undo_last().status == "done" and dump(db) == before


def test_a_group_that_two_names_divide_keeps_what_was_said_about_it(lib):
    """The group is gone, but its faces are still not those of the other one, whoever they belong to now."""
    db = lib.db
    group = db.create_person()
    ids = [lib.photo(f"{n}.jpg", embed=packet(mwg([(n, A)])))[1][0] for n in ("Anna", "Dora")]
    for f in ids:
        lib.give(f, group)
    his = lib.photo("other.jpg")[1][0]
    other = db.create_person()
    lib.give(his, other)
    db.say_not_same(group, other)
    before = dump(db)
    assert import_all(db).faces == 2
    assert db.person(group) is None and sorted(db.not_same_pairs()) == [(f, his) for f in ids]
    after = {tuple(sorted((db.person_by_name(n).id, other))) for n in ("Anna", "Dora")}
    assert db.not_same_people() == after
    assert db.undo_last().status == "done" and dump(db) == before


def test_told_apart_holds_when_the_faces_that_spoke_for_someone_leave(lib):
    """The user said that Bob and Carl are two. The face that stood for Bob is Dora, so Bob has none left: that is no
    reason to give Carl's face to Bob the next time."""
    db = lib.db
    bob, carl = db.create_person("Bob"), db.create_person("Carl")
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Dora", A), ("Bob", B)])))
    lib.give(a, bob)
    lib.give(b, carl)
    db.say_not_same(bob, carl)
    before = dump(db)
    assert import_all(db, include_other=True).faces == 1
    after = dump(db)
    for _ in range(2):
        found = find_names(db)
        assert where(found, KEPT) == {b: "Bob"} and not import_all(db, found, include_other=True).faces
    assert (lib.name_of(a), lib.name_of(b)) == ("Dora", "Carl") and dump(db) == after
    assert db.undo_last().status == "done" and dump(db) == before


@pytest.mark.parametrize("other", ["named", "a group", "nobody"])
def test_the_faces_that_stay_speak_for_their_person(lib, other):
    """An unnamed group is not Bob. All its faces that said so become Anna: what is left of it still isn't him."""
    db = lib.db
    spoke = [lib.photo(f"a{n}.jpg", embed=packet(mwg([("Anna", A)])))[1][0] for n in range(3)]
    his = lib.photo("b.jpg")[1][0]
    bob = db.create_person("Bob" if other == "named" else None)
    lib.give(his, bob, "user")
    group = db.create_person()
    for f in spoke:
        db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (group, f))
    db.say_not_same(group, bob)
    tag = packet(mwg([("Bob", A)])) if other == "named" else None
    rest = [lib.photo(f"r{n}.jpg", embed=tag)[1][0] for n in range(2)]
    for f in rest:
        lib.give(f, group)
    if other == "nobody":               # a regroup left him without a group
        db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=?", (his,))
        db.cleanup_people()
    before = dump(db)
    import_all(db)
    assert [lib.name_of(f) for f in spoke] == ["Anna"] * 3 and db.person(group).face_count == 2
    assert set(db.not_same_pairs()) == {(his, f) for f in rest}
    found = find_names(db)
    assert set(where(found, KEPT)) == (set(rest) if other == "named" else set()) and not import_all(db, found).faces
    assert db.undo_last().status == "done" and dump(db) == before


def test_a_refused_name_still_counts_as_what_the_file_says(lib):
    """Two faces of a group that the user merged have two names in the files. That the user refused one of them doesn't
    make the other one right."""
    db = lib.db
    a, b = (lib.photo(f"{n}.jpg", embed=packet(mwg([(n, A)])))[1][0] for n in ("Anna", "Bob"))
    group, bob = db.create_person(), db.create_person("Bob")
    for f in (a, b):
        lib.give(f, group)
    db.x("UPDATE people SET merged=1 WHERE id=?", (group,))
    assert set(where(find_names(db), KEPT)) == {a, b}
    db.reject_faces([b], bob)
    assert set(where(find_names(db), KEPT)) == {a, b}


# ---- importing -------------------------------------------------------------------------------------------------------
def _some_library(lib, rng):
    """Named and unnamed people, guesses and decisions, answers, and files that say something about all of it."""
    db = lib.db
    people = [db.create_person(n) for n in ("Anna", "Bob", "Carl", None, None, None, None)]
    who = ("Anna", "bob", "Dora", "Emil", "Carl")
    spots = [(x, y, 0.1, 0.12) for x in (0.05, 0.3, 0.6, 0.85) for y in (0.1, 0.5)]
    ids = []
    for n in range(30):
        here = rng.sample(spots, rng.randint(0, 5))
        regions = [(rng.choice(who), b) for b in here if rng.random() < .8] + [("Emil", (0.5, 0.8, 0.1, 0.1))]
        inside = rng.choice((mwg, microsoft))([(m, back(b, o)) for m, b in regions]) if (
            o := rng.choice((1, 1, 6, 3))) else ""
        ids += lib.photo(f"{n}.jpg", here, orientation=o, embed=packet(inside))[1]
    for f in ids:
        p = rng.choice((None, None, *people))
        db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?",
             (p, rng.choice(("auto", "auto", "user")) if p else rng.choice((None, "user")), f))
        if rng.random() < .15:
            db.reject_faces([f], rng.choice(people[:3]))
    db.ignore_faces(rng.sample(ids, 3))
    db.cleanup_people()
    left = [p for p in people if db.person(p) and db.person(p).face_count]
    for a, b in itertools.combinations(left, 2):
        if rng.random() < .15:
            db.say_not_same(a, b)
    db.x("UPDATE people SET hidden=1 WHERE id=?", (rng.choice(people),))
    return ids


@pytest.mark.parametrize("seed", range(12))
def test_undo_brings_everything_back_and_a_second_import_changes_nothing(lib, seed):
    db, rng = lib.db, random.Random(seed)
    _some_library(lib, rng)
    before = dump(db)
    decided = {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces WHERE ignored=1 OR (assigned_by='user' AND "
                                              "person_id IS NOT NULL)")}
    said = db.rejected_pairs()
    had = {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces")}
    apart = db.not_same_people()
    found = find_names(db)
    other = bool(seed % 2)
    done = import_all(db, found, include_other=other)
    assert done.faces == sum(p.to_import(other) for p in found.people) > 0 and not done.left_out
    # what the user decided is as it was
    now = {r["id"]: tuple(r) for r in db.q("SELECT * FROM faces")}
    assert all(now[f] == row for f, row in decided.items())
    assert not said & {(f, p) for f, p in db.q("SELECT id, person_id FROM faces") if now[f] != had[f]}
    named = {p for p, in db.q("SELECT id FROM people WHERE name IS NOT NULL")}
    assert {p for p in apart if set(p) <= named} <= db.not_same_people() | {
        p for p in apart if any(m.person_id in p and m.status == OTHER for f in found.people for m in f.matches)}
    assert not db.q("PRAGMA foreign_key_check")
    after = dump(db)
    # again: everything is there already
    again = find_names(db)
    assert sum(p.new for p in again.people) == 0 and (not other or sum(p.other for p in again.people) == 0)
    assert import_all(db, again, include_other=other).faces == 0
    assert dump(db) == after and len(db.undo_steps()) == 1
    assert db.undo_last().status == "done"
    assert dump(db) == before


def test_only_the_chosen_names(lib):
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Bob", B)])))
    found = find_names(lib.db)
    with lib.db.undoable("x"):
        done = apply_names(lib.db, found, ["bob", "Nobody"])
    assert (done.names, done.new_people, done.faces) == (1, 1, 1) and lib.name_of(a) is None and lib.name_of(b) == "Bob"
    assert not apply_names(lib.db, found, []).faces


def test_what_changed_since_is_left_out(lib):
    db = lib.db
    group, bob = db.create_person(), db.create_person("Bob")
    ids = {}
    for what in ("same", "named", "ignored", "deleted", "read again", "waiting", "moved", "renamed group", "rejected",
                 "box", "gone photo"):
        _, (ids[what],) = lib.photo(f"{what}.jpg", embed=packet(mwg([("Anna", A)])))
    lib.give(ids["renamed group"], group)
    lib.give(ids["rejected"], bob)
    found = find_names(db)
    db.assign_faces([ids["named"]], bob)
    db.ignore_faces([ids["ignored"]])
    db.delete_faces([ids["deleted"]])
    db.x("UPDATE photos SET fp='new' WHERE path LIKE '%read again.jpg'")
    db.x("UPDATE photos SET faces_done=0 WHERE path LIKE '%waiting.jpg'")
    lib.give(ids["moved"], bob)
    db.rename_person(group, "Someone")
    anna = db.create_person("Anna")                   # made since: she gets the faces
    db.reject_faces([ids["rejected"]], anna)
    db.x("UPDATE faces SET x=0.3 WHERE id=?", (ids["box"],))
    db.delete_photos([db.one("SELECT photo_id FROM faces WHERE id=?", (ids["gone photo"],))[0]])
    done = import_all(db, found, include_other=True)
    assert done.faces == 1 and done.new_people == 0 and done.left_out == {import_names.CHANGED_SINCE: 10}
    assert db.one("SELECT person_id FROM faces WHERE id=?", (ids["same"],))[0] == anna
    assert db.person(anna).face_count == 1


def test_a_person_renamed_or_removed_since(lib):
    db = lib.db
    lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Bob", B)])))
    anna, bob = db.create_person("Anna"), db.create_person("Bob")
    found = find_names(db)
    db.rename_person(anna, "Anna Smith")
    db.x("DELETE FROM people WHERE id=?", (bob,))
    new = db.create_person("BOB")
    done = import_all(db, found)
    assert done.left_out == {import_names.PERSON_GONE: 1} and done.faces == 1 and db.person(new).face_count == 1
    assert [r[0] for r in db.q("SELECT name FROM people ORDER BY id")] == ["Anna Smith", "BOB"]


def test_a_busy_library_changes_nothing(lib):
    _, (a,) = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    found = find_names(lib.db)
    ui = Database(timeout=0.1)
    ui.enable_undo()
    before = dump(lib.db)
    lib.db.x("BEGIN IMMEDIATE")
    try:
        with pytest.raises(Exception, match="locked"):
            with ui.undoable("Import"):
                apply_names(ui, found, ["Anna"])
    finally:
        lib.db.x("ROLLBACK")
    assert dump(lib.db) == before and not ui.undo_steps()
    with ui.undoable("Import"):
        assert apply_names(ui, found, ["Anna"]).faces == 1
    ui.close()


def test_a_failure_in_the_middle_changes_nothing(lib, monkeypatch):
    lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    found, before = find_names(lib.db), dump(lib.db)
    monkeypatch.setattr(lib.db, "cleanup_people", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        import_all(lib.db, found)
    assert dump(lib.db) == before


# ---- running as a job ------------------------------------------------------------------------------------------------
def test_order_progress_and_a_separate_thread(lib):
    for n in range(40):
        lib.photo(f"{n:02}.jpg", (A, B), embed=packet(mwg([("Bob", A), *([("Anna", B)] if n < 9 else [])])))
    lib.photo("z.jpg", (), embed=packet(mwg([("Zoe", A)])))
    lib.photo("y.jpg", (), embed=packet(mwg([("Adam", A)])))
    seen, out = [], []

    def job():
        db = Database()
        try:
            out.append(find_names(db, lambda *a: seen.append(a), lambda: False))
        finally:
            db.close()
    t = threading.Thread(target=job)
    t.start()
    t.join(30)
    assert [p.name for p in out[0].people] == ["Bob", "Anna", "Adam", "Zoe"]
    assert all(isinstance(text, str) and 0 <= done <= total for done, total, text in seen)
    assert (42, 42) in {(d, t) for d, t, _ in seen}
    assert "Reading names… 42 of 42 photos" in [text for *_, text in seen]


@pytest.mark.parametrize("after", [0, 1, 3, 7])
def test_stopping(lib, after):
    for n in range(200):
        lib.photo(f"{n}.jpg", embed=packet(mwg([("Anna", A)])), size=(8, 8))
    asked = itertools.count()
    found = find_names(lib.db, None, lambda: next(asked) >= after)
    assert found.stopped and not found.people
    assert not lib.db.conn.in_transaction
    assert not [t for t in threading.enumerate() if t.name.startswith("names")]


@pytest.mark.parametrize("after", [None, 0, 3, 12])
def test_a_slow_drive_is_read_by_several_threads(lib, monkeypatch, after):
    """What waits is read ahead, in order, and a stop doesn't wait for the rest."""
    for n in range(300):
        lib.photo(f"{n:03}.jpg", (A, B), embed=packet(mwg([(f"P{n:03}", A)])), size=(8, 8))
    real, threads = import_names.read_jpeg, set()

    def slow(path):
        threads.add(threading.current_thread().name)
        time.sleep(0.02)
        return real(path)
    monkeypatch.setattr(import_names, "read_jpeg", slow)
    monkeypatch.setattr(import_names, "SAMPLE_SECONDS", 0.02)
    done, asked = [], itertools.count()
    began = time.monotonic()
    found = find_names(lib.db, lambda d, t, _: done.append(d), lambda: after is not None and next(asked) >= after)
    took = time.monotonic() - began
    assert not [t for t in threading.enumerate() if t.name.startswith("names")]
    if after is None:
        assert len(threads) > 4 and took < 4                       # one after the other it is 6 s of waiting alone
        assert found.photos == 300 and len(where(found)) == 300 and done.count(300) == 1
    else:
        assert found.stopped and not found.people and took < 4


def test_an_error_while_reading_leaves_no_thread(lib, monkeypatch):
    lib.photo("a.jpg")
    monkeypatch.setattr(import_names, "_read_photo", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        find_names(lib.db)
    assert not lib.db.conn.in_transaction


def test_an_empty_library(db):
    found = find_names(db)
    assert not found.people and not found.skipped and not found.stopped and found.photos == 0
    assert import_all(db, found).faces == 0


def test_no_window_code():
    """The core works without Qt."""
    import subprocess
    code = "import sys; import rulz.import_names; sys.exit(any(m.startswith('PySide6') for m in sys.modules))"
    root = os.path.dirname(os.path.dirname(os.path.abspath(import_names.__file__)))
    assert subprocess.run([sys.executable, "-c", code], cwd=root).returncode == 0
