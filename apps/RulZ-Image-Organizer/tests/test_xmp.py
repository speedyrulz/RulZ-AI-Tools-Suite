"""XMP sidecars, written on request (rulz/xmp.py): the content, the one gate every write goes through, the photos
that are skipped, the record of what RulZ wrote, and that Copy to folder never touches a sidecar."""
import os
import sqlite3
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from rulz import config, transfer, xmp
from rulz.faces import DetectedFace, FaceAttrs

EMB = np.ones(128, np.float32) / np.sqrt(128)
NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "mwg-rs": "http://www.metadataworkinggroup.com/schemas/regions/",
    "stArea": "http://ns.adobe.com/xmp/sType/Area#",
    "stDim": "http://ns.adobe.com/xap/1.0/sType/Dimensions#",
}
FOREIGN = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><!-- Lightroom --></x:xmpmeta>'


def _photo(db, folder, name, size=(200, 100), save=True):
    """A photo on disk and in the library, as the scan saw it (its real size and time)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if save:
        Image.new("RGB", size, (90, 90, 160)).save(path, format="PNG" if name.lower().endswith(".png") else "JPEG")
    row = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    if row is None:
        db.add_folder(str(folder))
        row = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    st = path.stat() if save else None
    pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, faces_done) "
               "VALUES(?,?,?,?,?,?,?,1)", (row[0], str(path), st.st_size if st else 1, st.st_mtime if st else 1.0,
                                           f"fp-{name}", size[0], size[1])).lastrowid
    return pid, path


def _face(db, pid, person, box=(0.2, 0.2, 0.2, 0.4), ignored=False):
    fid = db.insert_face(pid, DetectedFace(box, 0.9, EMB, FaceAttrs()))
    db.x("UPDATE faces SET person_id=?, assigned_by='user', ignored=? WHERE id=?", (person, int(ignored), fid))
    return fid


def _named(db, tmp_path, name="a.jpg", who="Anna", folder="p"):
    pid, path = _photo(db, tmp_path / folder, name)
    person = db.create_person(who)
    _face(db, pid, person)
    return pid, path, person


def _parse(path):
    return ET.parse(path).getroot()


def _li(root, path):
    return [e.text for e in root.findall(path, NS)]


def _names(path):
    return _li(_parse(path), ".//dc:subject/rdf:Bag/rdf:li")


def _leftovers(folder):
    return [n for n in os.listdir(folder) if n.endswith(".xmp-part")]


# ---- content ---------------------------------------------------------------------------------------------------
def test_sidecar_name_is_the_photo_name_with_xmp():
    assert xmp.sidecar_path(r"D:\Pics\a b.jpg") == r"D:\Pics\a b.xmp"
    assert xmp.sidecar_path("/x/y/IMG_1.HEIC") == "/x/y/IMG_1.xmp"


def test_content_parses_with_names_regions_rating_and_marker(db, tmp_path):
    pid, path = _photo(db, tmp_path / "p", "a.jpg", (200, 100))
    anna, bob = db.create_person("Anna & <Co>"), db.create_person("Bob")
    _face(db, pid, anna, (0.1, 0.2, 0.2, 0.4))
    _face(db, pid, bob, (0.6, 0.1, 0.1, 0.2))
    _face(db, pid, db.create_person(None), (0.4, 0.4, 0.1, 0.1))     # unnamed: not in the sidecar
    _face(db, pid, bob, (0.8, 0.8, 0.1, 0.1), ignored=True)          # ignored: not in the sidecar
    db.set_favorite([pid])
    res = xmp.write_sidecars(db)
    assert res.written == 1
    sc = tmp_path / "p" / "a.xmp"
    root = _parse(sc)  # well-formed XML
    assert _li(root, ".//dc:subject/rdf:Bag/rdf:li") == ["Anna & <Co>", "Bob"]
    assert root.find(".//xmp:Rating", NS).text == "5"
    assert root.find(".//xmp:CreatorTool", NS).text == f"RulZ Image Organizer {config.APP_VERSION}"
    dim = root.find(".//mwg-rs:AppliedToDimensions", NS)
    assert dim.get("{%s}w" % NS["stDim"]) == "200" and dim.get("{%s}h" % NS["stDim"]) == "100"
    regions = root.findall(".//mwg-rs:RegionList/rdf:Bag/rdf:li/rdf:Description", NS)
    assert len(regions) == 2
    area = regions[0].find("mwg-rs:Area", NS)
    a = lambda k: float(area.get("{%s}%s" % (NS["stArea"], k)))  # noqa: E731
    assert (a("x"), a("y"), a("w"), a("h")) == pytest.approx((0.2, 0.4, 0.2, 0.4))  # the centre, normalized
    assert regions[0].get("{%s}Name" % NS["mwg-rs"]) == "Anna & <Co>"
    assert not os.path.exists(str(path) + ".xmp")


def test_rating_only_for_favourites_and_a_photo_with_nothing_to_say_gets_none(db, tmp_path):
    p1, _ = _photo(db, tmp_path / "p", "named.jpg")
    p2, _ = _photo(db, tmp_path / "p", "fav.jpg")
    _photo(db, tmp_path / "p", "plain.jpg")
    _face(db, p1, db.create_person("Anna"))
    db.set_favorite([p2])
    assert xmp.write_sidecars(db).written == 2
    assert _parse(tmp_path / "p" / "named.xmp").find(".//xmp:Rating", NS) is None
    fav = _parse(tmp_path / "p" / "fav.xmp")
    assert fav.find(".//xmp:Rating", NS).text == "5" and fav.find(".//dc:subject", NS) is None
    assert not (tmp_path / "p" / "plain.xmp").exists()


def test_control_characters_and_lone_surrogates_are_left_out_of_names(db, tmp_path):
    pid, path = _photo(db, tmp_path / "p", "a.jpg")
    _face(db, pid, db.create_person("An" + chr(1) + "na" + chr(0xFFFE) + " B" + chr(0x1F) + "."))
    _face(db, pid, db.create_person(chr(2) + chr(3)), (0.6, 0.1, 0.1, 0.2))  # nothing usable: no name at all
    res = xmp.write_sidecars(db)
    assert res.written == 1 and not res.failed
    assert _names(tmp_path / "p" / "a.xmp") == ["Anna B."]   # parses: nothing XML can't hold is left
    assert xmp.xml_safe("a\tb\nc" + chr(0x10000)) == "a\tb\nc" + chr(0x10000)
    # a lone surrogate (Windows file names can carry one) would not even encode
    name = xmp.xml_safe("Zo" + chr(0xD800) + "e")
    assert name == "Zoe"
    data = xmp.build(xmp.Want(1, "x.jpg", 10, 10, False, [(name, 0.1, 0.1, 0.2, 0.2)]))
    assert ET.fromstring(data) is not None


# ---- the gate --------------------------------------------------------------------------------------------------
def test_gate_creates_a_missing_sidecar_and_records_its_hash(db, tmp_path):
    sc = str(tmp_path / "a.xmp")
    assert xmp.write_sidecar(db, sc, b"one") == xmp.CREATED
    assert open(sc, "rb").read() == b"one"
    assert xmp.recorded(db, sc) == xmp.sha256(b"one")
    assert xmp.recorded(db, sc.upper()) == xmp.sha256(b"one")   # keyed by path, case ignored
    assert _leftovers(tmp_path) == []


def test_gate_replaces_its_own_unchanged_sidecar_and_skips_identical_content(db, tmp_path):
    sc = str(tmp_path / "a.xmp")
    xmp.write_sidecar(db, sc, b"one")
    assert xmp.write_sidecar(db, sc, b"two") == xmp.REPLACED
    assert open(sc, "rb").read() == b"two" and xmp.recorded(db, sc) == xmp.sha256(b"two")
    stamp = os.stat(sc).st_mtime_ns
    assert xmp.write_sidecar(db, sc, b"two") == xmp.SAME
    assert os.stat(sc).st_mtime_ns == stamp
    assert _leftovers(tmp_path) == []


def test_gate_leaves_its_own_sidecar_alone_once_another_program_changed_it(db, tmp_path):
    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")
    sc.write_bytes(b"one, edited in Lightroom")
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.CHANGED
    assert sc.read_bytes() == b"one, edited in Lightroom"
    assert xmp.recorded(db, str(sc)) == xmp.sha256(b"one")   # still what RulZ wrote: never ours again unless reverted


def test_gate_never_touches_a_sidecar_it_has_no_record_of(db, tmp_path):
    sc = tmp_path / "a.xmp"
    sc.write_bytes(FOREIGN)
    assert xmp.write_sidecar(db, str(sc), b"ours") == xmp.FOREIGN
    # even one that looks exactly like RulZ's own output
    sc.write_bytes(b"ours")
    assert xmp.write_sidecar(db, str(sc), b"new") == xmp.FOREIGN
    assert sc.read_bytes() == b"ours" and xmp.recorded(db, str(sc)) is None


def test_gate_leaves_a_sidecar_changed_between_the_check_and_the_replace(db, tmp_path, monkeypatch):
    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")
    real = xmp._new_temp

    def meanwhile(folder, data):  # another program writes while RulZ prepares its file
        tmp = real(folder, data)
        sc.write_bytes(b"theirs")
        return tmp

    monkeypatch.setattr(xmp, "_new_temp", meanwhile)
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.CHANGED
    assert sc.read_bytes() == b"theirs" and _leftovers(tmp_path) == []


def test_gate_checks_again_before_every_retry(db, tmp_path, monkeypatch):
    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")
    real_replace = os.replace
    tries = []

    def busy_once(src, dst):
        tries.append(dst)
        if len(tries) == 1:
            sc.write_bytes(b"theirs")  # an indexer held it, and meanwhile another program wrote it
            raise PermissionError(13, "in use")
        return real_replace(src, dst)

    monkeypatch.setattr(xmp.os, "replace", busy_once)
    monkeypatch.setattr(xmp.time, "sleep", lambda s: None)
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.CHANGED
    assert len(tries) == 1 and sc.read_bytes() == b"theirs" and _leftovers(tmp_path) == []


def test_gate_retries_a_locked_file_and_reports_a_lasting_lock(db, tmp_path, monkeypatch):
    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")
    real_replace = os.replace
    tries = []

    def busy(src, dst):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError(13, "in use")
        return real_replace(src, dst)

    monkeypatch.setattr(xmp.os, "replace", busy)
    monkeypatch.setattr(xmp.time, "sleep", lambda s: None)
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.REPLACED and sc.read_bytes() == b"two"
    monkeypatch.setattr(xmp.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError(13, "in use")))
    with pytest.raises(PermissionError):
        xmp.write_sidecar(db, str(sc), b"three")
    assert sc.read_bytes() == b"two" and _leftovers(tmp_path) == []
    assert xmp.recorded(db, str(sc)) == xmp.sha256(b"two")


def test_gate_never_creates_over_a_file_that_appears_meanwhile(db, tmp_path, monkeypatch):
    sc = tmp_path / "a.xmp"
    real = xmp._new_temp

    def meanwhile(folder, data):
        tmp = real(folder, data)
        sc.write_bytes(FOREIGN)  # another program makes the sidecar at the same moment
        return tmp

    monkeypatch.setattr(xmp, "_new_temp", meanwhile)
    assert xmp.write_sidecar(db, str(sc), b"ours") == xmp.TAKEN
    assert sc.read_bytes() == FOREIGN and xmp.recorded(db, str(sc)) is None and _leftovers(tmp_path) == []


def test_gate_makes_nothing_when_no_new_sidecar_is_wanted(db, tmp_path, monkeypatch):
    sc = tmp_path / "a.xmp"
    assert xmp.write_sidecar(db, str(sc), b"empty", create=False) == xmp.NOTHING
    assert not sc.exists()
    xmp.write_sidecar(db, str(sc), b"one")
    real = xmp._new_temp

    def deleted_meanwhile(folder, data):
        tmp = real(folder, data)
        os.remove(sc)  # the user deleted it while RulZ was writing
        return tmp

    monkeypatch.setattr(xmp, "_new_temp", deleted_meanwhile)
    assert xmp.write_sidecar(db, str(sc), b"empty", create=False) == xmp.NOTHING
    assert not sc.exists() and _leftovers(tmp_path) == []


def test_gate_only_ever_removes_its_own_temporary_file(db, tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    mine = folder / ".rulz-someone.xmp-part"   # looks like ours, but this call didn't make it
    mine.write_bytes(b"not yours")
    sc = folder / "a.xmp"
    monkeypatch.setattr(xmp, "_claim", lambda tmp, final: (_ for _ in ()).throw(OSError(5, "disk error")))
    with pytest.raises(OSError):
        xmp.write_sidecar(db, str(sc), b"ours")
    assert sorted(os.listdir(folder)) == [mine.name] and mine.read_bytes() == b"not yours"


def test_gate_uses_a_random_exclusive_temporary_name(db, tmp_path, monkeypatch):
    made = []
    real = os.open

    def spy(path, flags, *a, **kw):
        if str(path).endswith(".xmp-part"):
            made.append((str(path), flags))
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", spy)
    xmp.write_sidecar(db, str(tmp_path / "a.xmp"), b"x")
    xmp.write_sidecar(db, str(tmp_path / "b.xmp"), b"x")
    assert len(made) == 2 and made[0][0] != made[1][0]
    for path, flags in made:
        assert os.path.dirname(path) == str(tmp_path) and os.path.basename(path).startswith(".rulz-")
        assert flags & os.O_CREAT and flags & os.O_EXCL


def test_links_are_recognised_even_without_the_privilege_to_make_one():
    class St:
        st_mode = 0o100644
        st_file_attributes = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT (a junction, a symlink, a OneDrive placeholder)

    assert xmp._is_link(St())


def test_gate_never_follows_or_replaces_a_link(db, tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_bytes(b"precious")
    sc = tmp_path / "a.xmp"
    try:
        os.symlink(target, sc)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks can't be made here")
    xmp._remember(db, str(sc), xmp.sha256(b"precious"))   # even with a matching record
    assert xmp.write_sidecar(db, str(sc), b"ours") == xmp.LINK
    assert target.read_bytes() == b"precious" and os.path.islink(sc)


def test_gate_leaves_a_reparse_point_alone_even_with_a_matching_record(db, tmp_path, monkeypatch):
    import types

    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")   # recorded, unchanged: would be replaced if it were a plain file
    real_lstat = os.lstat

    def lstat(p):
        st = real_lstat(p)
        if os.path.normcase(str(p)) != os.path.normcase(str(sc)):
            return st
        fake = types.SimpleNamespace(**{k: getattr(st, k) for k in dir(st) if k.startswith("st_")})
        fake.st_file_attributes = 0x400   # a junction, symlink or cloud placeholder, as Windows reports it
        return fake

    monkeypatch.setattr(xmp.os, "lstat", lstat)
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.LINK
    assert xmp.write_sidecar(db, str(sc), b"two", create=False) == xmp.LINK
    assert sc.read_bytes() == b"one" and _leftovers(tmp_path) == []


def test_a_hard_linked_sidecar_is_replaced_not_written_through(db, tmp_path):
    sc = tmp_path / "a.xmp"
    xmp.write_sidecar(db, str(sc), b"one")
    other = tmp_path / "other.xmp"
    try:
        os.link(sc, other)
    except OSError:
        pytest.skip("hard links can't be made here")
    assert xmp.write_sidecar(db, str(sc), b"two") == xmp.REPLACED
    assert sc.read_bytes() == b"two" and other.read_bytes() == b"one"


# ---- the job ---------------------------------------------------------------------------------------------------
def test_second_run_writes_nothing_and_a_rename_rewrites(db, tmp_path):
    pid, path, anna = _named(db, tmp_path)
    assert xmp.write_sidecars(db).written == 1
    sc = tmp_path / "p" / "a.xmp"
    stamp = os.stat(sc).st_mtime_ns
    res = xmp.write_sidecars(db)
    assert (res.written, res.same) == (0, 1) and os.stat(sc).st_mtime_ns == stamp
    assert "already up to date" in res.summary()
    db.rename_person(anna, "Anna Smith")
    assert xmp.write_sidecars(db).written == 1 and _names(sc) == ["Anna Smith"]


def test_nothing_is_ever_deleted_names_taken_away_are_rewritten_out(db, tmp_path):
    pid, path, anna = _named(db, tmp_path)
    db.set_favorite([pid])
    xmp.write_sidecars(db)
    sc = tmp_path / "p" / "a.xmp"
    db.x("UPDATE faces SET person_id=NULL WHERE photo_id=?", (pid,))
    db.set_favorite([pid], False)
    res = xmp.write_sidecars(db)
    assert res.written == 1 and sc.exists()    # still there, without the stale name or rating
    root = _parse(sc)
    assert root.find(".//dc:subject", NS) is None and root.find(".//xmp:Rating", NS) is None
    assert root.find(".//xmp:CreatorTool", NS) is not None
    # the photo leaves the library: its sidecar stays, and so does the record
    db.delete_photos([pid])
    xmp.write_sidecars(db)
    assert sc.exists()


def test_a_photo_with_nothing_to_say_and_a_foreign_sidecar_is_left_alone_and_not_listed(db, tmp_path):
    pid, path = _photo(db, tmp_path / "p", "a.jpg")
    sc = tmp_path / "p" / "a.xmp"
    sc.write_bytes(FOREIGN)
    res = xmp.write_sidecars(db)
    assert sc.read_bytes() == FOREIGN and res.total == 0 and not res.problems


def test_another_programs_sidecar_is_counted_and_listed(db, tmp_path):
    pid, path, anna = _named(db, tmp_path)
    sc = tmp_path / "p" / "a.xmp"
    sc.write_bytes(FOREIGN)
    res = xmp.write_sidecars(db)
    assert (res.written, res.foreign) == (0, 1) and sc.read_bytes() == FOREIGN
    assert "from another program" in res.summary() and res.problems[0][0] == str(sc)


def test_a_changed_sidecar_is_counted_and_listed(db, tmp_path):
    pid, path, anna = _named(db, tmp_path)
    xmp.write_sidecars(db)
    sc = tmp_path / "p" / "a.xmp"
    sc.write_bytes(sc.read_bytes() + b"<!-- crs:Exposure2012 +0.5 -->")
    db.rename_person(anna, "Anna Smith")
    res = xmp.write_sidecars(db)
    assert (res.written, res.changed) == (0, 1) and b"Exposure2012" in sc.read_bytes()
    assert "changed by another program" in res.summary()


def test_photos_themselves_are_never_written(db, tmp_path):
    pid, path, anna = _named(db, tmp_path)
    before = path.read_bytes()
    xmp.write_sidecars(db)
    assert path.read_bytes() == before


def test_only_the_asked_photos_or_the_persons_photos_are_looked_at(db, tmp_path):
    p1, _, anna = _named(db, tmp_path, "a.jpg", "Anna")
    p2, _, bob = _named(db, tmp_path, "b.jpg", "Bob")
    p3, _ = _photo(db, tmp_path / "p", "c.jpg")
    _face(db, p3, bob)
    _face(db, p3, anna, (0.6, 0.1, 0.1, 0.2))
    res = xmp.write_sidecars(db, ("photos", [p2]))
    assert res.written == 1 and sorted(n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")) == ["b.xmp"]
    res = xmp.write_sidecars(db, ("person", anna))
    assert res.written == 2
    assert sorted(n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")) == ["a.xmp", "b.xmp", "c.xmp"]
    assert _names(tmp_path / "p" / "c.xmp") == ["Bob", "Anna"]   # everyone named in it, not only that person


def test_cancel_stops_cleanly(db, tmp_path):
    for i in range(4):
        _named(db, tmp_path, f"p{i}.jpg", f"P{i}")
    seen = []
    res = xmp.write_sidecars(db, progress=lambda n, t, m: seen.append(n), should_stop=lambda: len(seen) >= 2)
    assert res.stopped and res.written == 2 and "stopped early" in res.summary()
    assert _leftovers(tmp_path / "p") == []


def test_a_write_that_fails_is_counted_and_listed_not_raised(db, tmp_path, monkeypatch):
    _named(db, tmp_path)
    monkeypatch.setattr(xmp, "_new_temp", lambda folder, data: (_ for _ in ()).throw(PermissionError(13, "denied")))
    res = xmp.write_sidecars(db)
    assert res.failed == 1 and "could not be written" in res.summary() and "denied" in res.problems[0][1]


# ---- photos that are skipped -----------------------------------------------------------------------------------
def test_a_missing_or_changed_photo_or_one_not_read_again_is_skipped_and_listed(db, tmp_path):
    p_missing, path_missing, _ = _named(db, tmp_path, "missing.jpg", "A")
    p_size, path_size, _ = _named(db, tmp_path, "size.jpg", "B")
    p_time, path_time, _ = _named(db, tmp_path, "time.jpg", "C")
    p_pending, _, _ = _named(db, tmp_path, "pending.jpg", "D")
    p_error, _, _ = _named(db, tmp_path, "error.jpg", "E")
    p_ok, _, _ = _named(db, tmp_path, "ok.jpg", "F")
    os.remove(path_missing)
    with open(path_size, "ab") as f:
        f.write(b"edited")                             # replaced or edited since the scan
    st = path_time.stat()
    os.utime(path_time, (st.st_atime, st.st_mtime + 30))
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (p_pending,))
    db.x("UPDATE photos SET error='OSError: broken' WHERE id=?", (p_error,))
    res = xmp.write_sidecars(db)
    assert res.written == 1 and os.path.exists(tmp_path / "p" / "ok.xmp")
    assert res.skipped == 5
    assert dict(res.reasons) == {"file missing": 1, "changed since the last scan": 3,
                                 "couldn't be read at the last scan": 1}
    listed = {os.path.basename(p): why for p, why in res.problems}
    assert "scan first" in listed["size.jpg"] and "scan first" in listed["time.jpg"]
    assert "scan first" in listed["pending.jpg"] and "couldn't be read" in listed["error.jpg"]
    assert sorted(n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")) == ["ok.xmp"]


def test_a_time_within_a_second_counts_as_unchanged_like_the_scan(db, tmp_path):
    pid, path, _ = _named(db, tmp_path)
    db.x("UPDATE photos SET mtime=mtime-0.5 WHERE id=?", (pid,))
    assert xmp.write_sidecars(db).written == 1


def test_two_pictures_with_one_name_get_no_sidecar_case_and_raw_included(db, tmp_path):
    _named(db, tmp_path, "a.jpg", "Anna")
    _named(db, tmp_path, "a.png", "Bob")              # two library photos
    _named(db, tmp_path, "b.jpg", "Cleo")
    (tmp_path / "p" / "B.CR2").write_bytes(b"raw")    # a raw file another program keeps next to it, upper case
    _named(db, tmp_path, "c.jpg", "Dan")
    (tmp_path / "p" / "c.txt").write_bytes(b"notes")  # not a picture: no matter
    res = xmp.write_sidecars(db)
    assert res.written == 1 and res.reasons[xmp.SHARED] == 3
    assert sorted(n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")) == ["c.xmp"]


def test_a_photo_and_a_video_with_one_name_get_no_sidecar(db, tmp_path):
    _named(db, tmp_path, "IMG_1.HEIC", "Anna")
    (tmp_path / "p" / "IMG_1.MOV").write_bytes(b"live photo")
    res = xmp.write_sidecars(db)
    assert (res.written, res.skipped) == (0, 1) and res.reasons[xmp.SHARED] == 1
    assert sorted(os.listdir(tmp_path / "p")) == ["IMG_1.HEIC", "IMG_1.MOV"]


def test_a_picture_added_while_the_job_runs_is_seen(db, tmp_path):
    _named(db, tmp_path, "0.jpg", "Anna")
    _named(db, tmp_path, "a.jpg", "Bob")

    def progress(n, total, message):
        if n == 1:  # the folder was listed for the first photo
            (tmp_path / "p" / "a.cr2").write_bytes(b"raw")

    res = xmp.write_sidecars(db, progress=progress)
    assert (res.written, res.skipped) == (1, 1) and res.reasons[xmp.SHARED] == 1
    assert sorted(os.listdir(tmp_path / "p")) == ["0.jpg", "0.xmp", "a.cr2", "a.jpg"]


def test_a_folder_is_listed_again_only_when_its_time_changed(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"x")
    folders, listed, real = xmp._Folders(), [], os.listdir
    monkeypatch.setattr(xmp.os, "listdir", lambda p: listed.append(1) or real(p))
    assert folders.stems(str(tmp_path))["a"] == 1 and folders.stems(str(tmp_path))["a"] == 1
    assert len(listed) == 1
    (tmp_path / "a.png").write_bytes(b"x")
    st = os.stat(tmp_path)
    os.utime(tmp_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))  # whatever the clock's resolution
    assert folders.stems(str(tmp_path))["a"] == 2 and len(listed) == 2


def test_a_photo_that_is_a_link_is_skipped(db, tmp_path, monkeypatch):
    import types

    _, path, _ = _named(db, tmp_path, "a.jpg", "Anna")
    _named(db, tmp_path, "b.jpg", "Bob")
    real_lstat = os.lstat

    def lstat(p, *args, **kw):
        st = real_lstat(p, *args, **kw)
        if os.path.normcase(str(p)) != os.path.normcase(str(path)):
            return st
        fake = types.SimpleNamespace(**{k: getattr(st, k) for k in dir(st) if k.startswith("st_")})
        fake.st_file_attributes = 0x400  # a symlink or other reparse point, as Windows reports it
        return fake

    monkeypatch.setattr(xmp.os, "lstat", lstat)
    res = xmp.write_sidecars(db)
    assert (res.written, res.skipped) == (1, 1) and res.reasons["photo is a link"] == 1
    assert res.problems[0][0] == str(path) and "link" in res.problems[0][1]
    assert sorted(n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")) == ["b.xmp"]


def test_a_database_error_for_one_photo_is_counted_and_the_rest_carry_on(db, tmp_path, monkeypatch):
    _named(db, tmp_path, "a.jpg", "Anna")
    _named(db, tmp_path, "b.jpg", "Bob")
    real = xmp._remember

    def remember(d, path, digest):
        if path.endswith("a.xmp"):
            raise sqlite3.OperationalError("database is locked")
        real(d, path, digest)

    monkeypatch.setattr(xmp, "_remember", remember)
    res = xmp.write_sidecars(db)
    assert (res.written, res.failed, res.stopped) == (1, 1, False)
    assert [(os.path.basename(p), "database is locked" in why) for p, why in res.problems] == [("a.xmp", True)]
    assert xmp.recorded(db, str(tmp_path / "p" / "b.xmp")) and not xmp.recorded(db, str(tmp_path / "p" / "a.xmp"))


def test_a_raw_and_jpeg_library_without_names_lists_nothing(db, tmp_path):
    for n in range(3):
        _photo(db, tmp_path / "p", f"img{n}.jpg")
        (tmp_path / "p" / f"img{n}.nef").write_bytes(b"raw")
    res = xmp.write_sidecars(db)
    assert res.total == 0 and res.skipped == 0 and not res.problems
    assert res.summary() == "No photos with named people or favourites"


def test_a_folder_that_cant_be_listed_is_skipped(db, tmp_path, monkeypatch):
    _named(db, tmp_path)
    real = os.listdir
    monkeypatch.setattr(xmp.os, "listdir",
                        lambda p: (_ for _ in ()).throw(PermissionError(13, "denied")) if str(p).endswith("p") else
                        real(p))
    res = xmp.write_sidecars(db)
    assert res.written == 0 and res.reasons["folder can't be read"] == 1


def test_a_sidecar_name_that_is_a_link_or_folder_is_skipped(db, tmp_path):
    pid, path, _ = _named(db, tmp_path)
    (tmp_path / "p" / "a.xmp").mkdir()
    res = xmp.write_sidecars(db)
    assert res.written == 0 and res.reasons["sidecar name is a link"] == 1
    assert os.path.isdir(tmp_path / "p" / "a.xmp")


# ---- the library -----------------------------------------------------------------------------------------------
def test_the_old_state_table_and_setting_are_dropped_on_open(data_dir):
    from rulz.db import Database

    db = Database()
    db.x("CREATE TABLE xmp_state(photo_id INTEGER PRIMARY KEY, sig TEXT NOT NULL)")
    db.x("INSERT INTO xmp_state VALUES(1, 'x')")
    db.set_setting("xmp_sidecars", "1")
    db.close()
    db = Database()
    try:
        assert db.one("SELECT 1 FROM sqlite_master WHERE name='xmp_state'") is None
        assert db.get_setting("xmp_sidecars") is None
        assert db.one("SELECT 1 FROM sqlite_master WHERE name='xmp_written'") is not None
    finally:
        db.close()


def test_a_busy_library_still_opens_with_the_old_table(data_dir):
    from rulz.db import Database

    db = Database()
    db.x("CREATE TABLE xmp_state(photo_id INTEGER PRIMARY KEY, sig TEXT NOT NULL)")
    db.close()
    lock = sqlite3.connect(str(config.db_path()), isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")   # the scanner is saving: no other writer gets in
    try:
        db = Database(timeout=0.2)    # must not raise: the old table just stays for now
        try:
            assert db.one("SELECT 1 FROM sqlite_master WHERE name='xmp_state'") is not None
        finally:
            db.close()
    finally:
        lock.execute("ROLLBACK")
        lock.close()


# ---- Copy to folder never touches a sidecar --------------------------------------------------------------------
def test_copy_and_move_take_only_the_photo(db, tmp_path):
    pid, path, _ = _named(db, tmp_path)
    xmp.write_sidecars(db)
    sc = tmp_path / "p" / "a.xmp"
    out = tmp_path / "out"
    res = transfer.transfer_photos(db, [pid], str(out), keep_originals=True)
    assert res.copied == 1 and sorted(os.listdir(out)) == ["a.jpg"] and sc.exists()
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "moved"), keep_originals=False)
    assert res.moved == 1 and sorted(os.listdir(tmp_path / "moved")) == ["a.jpg"]
    assert sc.exists()  # the old sidecar stays where it was


@pytest.mark.parametrize("keep", [True, False], ids=["copy", "move"])
def test_a_photo_is_never_placed_next_to_a_sidecar_with_its_name(db, tmp_path, keep):
    pid, path, _ = _named(db, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "A.XMP").write_bytes(FOREIGN)
    (out / "a (2).xmp").write_bytes(FOREIGN)
    res = transfer.transfer_photos(db, [pid], str(out), keep_originals=keep)
    assert res.copied + res.moved == 1 and sorted(os.listdir(out)) == ["A.XMP", "a (2).xmp", "a (3).jpg"]
    assert (out / "A.XMP").read_bytes() == (out / "a (2).xmp").read_bytes() == FOREIGN


def test_two_photos_of_one_batch_never_share_a_sidecar_name(db, tmp_path):
    p1, _, _ = _named(db, tmp_path, "a.jpg", "Anna", folder="p")
    p2, _, _ = _named(db, tmp_path, "A.png", "Bob", folder="q")
    res = transfer.transfer_photos(db, [p1, p2], str(tmp_path / "out"), keep_originals=True)
    assert res.copied == 2 and sorted(os.listdir(tmp_path / "out")) == ["A (2).png", "a.jpg"]


def test_the_library_folder_check_resolves_junctions_and_case(db, tmp_path):
    import subprocess

    lib = tmp_path / "Library" / "Pics"
    lib.mkdir(parents=True)
    db.add_folder(str(lib))
    assert transfer.inside_library(db, str(tmp_path / "LIBRARY" / "pics" / "sub"))
    assert transfer.contains(str(tmp_path / "LIBRARY"), str(lib / "x"))
    assert not transfer.contains(str(lib / "x"), str(lib))
    if os.name != "nt":
        pytest.skip("junctions are a Windows thing")
    link = tmp_path / "link"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(lib)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("a junction can't be made here")
    assert transfer.inside_library(db, str(link / "new"))


def test_copy_temp_files_are_random_and_another_file_with_a_temp_like_name_is_never_touched(db, tmp_path,
                                                                                            monkeypatch):
    pid, path, _ = _named(db, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    old_style = out / ".a.jpg.rulz-part"      # the name older versions would have used: someone else's now
    old_style.write_bytes(b"not ours")
    real = transfer.shutil.copy2
    monkeypatch.setattr(transfer.shutil, "copy2", lambda s, d: (_ for _ in ()).throw(OSError(28, "disk full")))
    res = transfer.transfer_photos(db, [pid], str(out), keep_originals=True)
    assert res.copied == 0 and res.skipped == 1
    assert sorted(os.listdir(out)) == [".a.jpg.rulz-part"] and old_style.read_bytes() == b"not ours"
    monkeypatch.setattr(transfer.shutil, "copy2", real)
    res = transfer.transfer_photos(db, [pid], str(out), keep_originals=True)
    assert res.copied == 1 and sorted(os.listdir(out)) == [".a.jpg.rulz-part", "a.jpg"]


def test_cancel_works_in_the_copy_pre_pass(db, tmp_path):
    p1, _, _ = _named(db, tmp_path, "a.jpg", "Anna")
    p2, _, _ = _named(db, tmp_path, "b.jpg", "Bob")
    fid = db.one("SELECT id FROM folders")[0]
    for i in range(250):  # a big library: the pre-pass over every photo row takes a while
        db.x("INSERT INTO photos(folder_id, path, size, mtime, fp) VALUES(?,?,1,1.0,?)",
             (fid, str(tmp_path / "gone" / f"x{i}.jpg"), f"fpx{i}"))
    calls = []

    def stop():
        calls.append(1)
        return len(calls) >= 2   # Cancel is pressed while the pre-pass runs

    res = transfer.transfer_photos(db, [p1, p2], str(tmp_path / "out"), keep_originals=True, should_stop=stop)
    assert res.stopped and res.copied == 0 and res.skipped == 2 and os.listdir(tmp_path / "out") == []
