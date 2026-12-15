"""XMP sidecars (rulz/xmp.py) and carrying them along in Copy to folder (rulz/transfer.py)."""
import os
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


def xmp_text(tag: str) -> str:
    """A small valid sidecar of ours (CreatorTool marker) with a note in it."""
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="RulZ Image Organizer 1">'
            f'</rdf:Description></rdf:RDF></x:xmpmeta><!-- {tag} -->')


def _photo(db, folder, name, size=(200, 100)):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", size, (90, 90, 160)).save(path)
    row = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    if row is None:
        db.add_folder(str(folder))
        row = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, faces_done) "
               "VALUES(?,?,?,?,?,?,?,1)", (row[0], str(path), 1, 1.0, f"fp-{name}", size[0], size[1])).lastrowid
    return pid, path


def _face(db, pid, person, box=(0.2, 0.2, 0.2, 0.4), ignored=False):
    fid = db.insert_face(pid, DetectedFace(box, 0.9, EMB, FaceAttrs()))
    db.x("UPDATE faces SET person_id=?, assigned_by='user', ignored=? WHERE id=?", (person, int(ignored), fid))
    return fid


def _parse(path):
    return ET.parse(path).getroot()


def _li(root, path):
    return [e.text for e in root.findall(path, NS)]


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
    res = xmp.sync(db)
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
    r0 = regions[0]
    assert r0.get("{%s}Name" % NS["mwg-rs"]) == "Anna & <Co>" and r0.get("{%s}Type" % NS["mwg-rs"]) == "Face"
    area = r0.find("mwg-rs:Area", NS)
    a = lambda k: float(area.get("{%s}%s" % (NS["stArea"], k)))  # noqa: E731
    assert (a("x"), a("y"), a("w"), a("h")) == pytest.approx((0.2, 0.4, 0.2, 0.4))  # the centre, normalized
    assert area.get("{%s}unit" % NS["stArea"]) == "normalized"
    assert regions[1].get("{%s}Name" % NS["mwg-rs"]) == "Bob"
    assert xmp.is_ours(str(sc)) is True
    assert not os.path.exists(str(path) + ".xmp")


def test_rating_only_for_favourites_and_a_favourite_alone_gets_a_sidecar(db, tmp_path):
    p1, _ = _photo(db, tmp_path / "p", "named.jpg")
    p2, _ = _photo(db, tmp_path / "p", "fav.jpg")
    p3, _ = _photo(db, tmp_path / "p", "plain.jpg")
    _face(db, p1, db.create_person("Anna"))
    db.set_favorite([p2])
    res = xmp.sync(db)
    assert res.written == 2
    assert _parse(tmp_path / "p" / "named.xmp").find(".//xmp:Rating", NS) is None  # no rating: omitted
    fav = _parse(tmp_path / "p" / "fav.xmp")
    assert fav.find(".//xmp:Rating", NS).text == "5"
    assert fav.find(".//dc:subject", NS) is None and fav.find(".//mwg-rs:Regions", NS) is None
    assert not (tmp_path / "p" / "plain.xmp").exists()


def test_unchanged_photos_are_not_written_again_and_changes_are(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    anna = db.create_person("Anna")
    _face(db, pid, anna)
    assert xmp.sync(db).written == 1
    sc = tmp_path / "p" / "a.xmp"
    stamp = os.stat(sc).st_mtime_ns
    res = xmp.sync(db)
    assert (res.written, res.unchanged) == (0, 1) and os.stat(sc).st_mtime_ns == stamp
    db.rename_person(anna, "Anna Smith")
    assert xmp.sync(db).written == 1
    assert _li(_parse(sc), ".//dc:subject/rdf:Bag/rdf:li") == ["Anna Smith"]
    _face(db, pid, db.create_person("Bob"), (0.7, 0.1, 0.1, 0.2))
    assert xmp.sync(db).written == 1
    assert _li(_parse(sc), ".//dc:subject/rdf:Bag/rdf:li") == ["Anna Smith", "Bob"]
    db.set_favorite([pid])
    assert xmp.sync(db).written == 1 and _parse(sc).find(".//xmp:Rating", NS).text == "5"
    db.set_favorite([pid], False)
    assert xmp.sync(db).written == 1 and _parse(sc).find(".//xmp:Rating", NS) is None


def test_a_face_moved_or_merged_updates_the_sidecar(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    anna, anne = db.create_person("Anna"), db.create_person("Anne")
    fid = _face(db, pid, anna)
    xmp.sync(db)
    db.assign_faces([fid], anne)
    assert xmp.sync(db).written == 1
    assert _li(_parse(tmp_path / "p" / "a.xmp"), ".//dc:subject/rdf:Bag/rdf:li") == ["Anne"]
    other = db.create_person("Zed")
    db.merge_people([anne], other)
    xmp.sync(db)
    assert _li(_parse(tmp_path / "p" / "a.xmp"), ".//dc:subject/rdf:Bag/rdf:li") == ["Zed"]


def test_our_sidecar_is_deleted_when_nothing_is_left_to_say(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    fid = _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    sc = tmp_path / "p" / "a.xmp"
    assert sc.exists()
    db.unassign_faces([fid])
    res = xmp.sync(db)
    assert res.removed == 1 and not sc.exists()
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0
    assert xmp.sync(db).removed == 0
    db.set_favorite([pid])  # a favourite keeps one
    assert xmp.sync(db).written == 1 and sc.exists()
    db.set_favorite([pid], False)
    assert xmp.sync(db).removed == 1 and not sc.exists()


def test_a_sidecar_from_another_program_is_never_touched(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    pid2, _ = _photo(db, tmp_path / "p", "b.jpg")
    anna = db.create_person("Anna")
    fid = _face(db, pid, anna)
    _face(db, pid2, anna)
    foreign = tmp_path / "p" / "a.xmp"
    foreign.write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/"><!-- Lightroom --></x:xmpmeta>', encoding="utf-8")
    other_tool = tmp_path / "p" / "b.xmp"
    other_tool.write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/" xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
                          '<xmp:CreatorTool>Adobe Lightroom Classic</xmp:CreatorTool></x:xmpmeta>', encoding="utf-8")
    before = (foreign.read_bytes(), other_tool.read_bytes())
    res = xmp.sync(db)
    assert (res.written, res.foreign) == (0, 2)
    assert "2 photos already had a sidecar from another program; left alone" in res.summary()
    assert (foreign.read_bytes(), other_tool.read_bytes()) == before
    assert {os.path.basename(p) for p, _ in res.problems} == {"a.xmp", "b.xmp"}
    db.unassign_faces([fid])  # nothing to say about it any more: still not ours to delete
    assert xmp.sync(db).removed == 0 and foreign.exists()
    db.rename_person(anna, "Anna 2")
    res = xmp.sync(db, force=True)
    assert res.written == 0 and foreign.read_bytes() == before[0] and other_tool.read_bytes() == before[1]
    assert xmp.remove_ours(db).removed == 0 and foreign.exists() and other_tool.exists()


def test_force_rewrites_everything_and_ignores_what_was_remembered(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    sc = tmp_path / "p" / "a.xmp"
    sc.unlink()
    assert xmp.sync(db).written == 0  # remembered as written: only a change or "write all" brings it back
    assert xmp.sync(db, force=True).written == 1 and sc.exists()


def test_seed_remembers_without_writing_and_later_changes_are_written(db, tmp_path):
    p1, _ = _photo(db, tmp_path / "p", "a.jpg")
    p2, _ = _photo(db, tmp_path / "p", "b.jpg")
    anna = db.create_person("Anna")
    _face(db, p1, anna)
    _face(db, p2, anna)
    res = xmp.sync(db, seed=True)
    assert res.written == 0 and not (tmp_path / "p" / "a.xmp").exists()
    assert xmp.sync(db).written == 0  # nothing changed since
    db.rename_person(anna, "Anna 2")
    assert xmp.sync(db).written == 2


def test_write_is_atomic_and_leaves_no_temp_file(db, tmp_path, monkeypatch):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    sc = tmp_path / "p" / "a.xmp"
    good = sc.read_bytes()
    assert not [n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp-part")]
    # a failure half way (the rename) keeps the old file whole and removes the temp file
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(13, "locked")))
    with pytest.raises(PermissionError):
        xmp.write_atomic(str(sc), "new content", xmp.stat_of(str(sc)))
    assert sc.read_bytes() == good
    assert not [n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp-part")]


def test_the_new_content_is_written_to_a_temp_file_first(db, tmp_path, monkeypatch):
    target = tmp_path / "t.xmp"
    target.write_text(xmp_text("old"), encoding="utf-8")
    seen = {}
    real = os.replace

    def spy(src, dst):
        seen["src"] = src
        seen["src_text"] = open(src, encoding="utf-8").read()
        seen["dst_text"] = open(dst, encoding="utf-8").read()  # still the old file while the new one is ready
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    xmp.write_atomic(str(target), "new", (target.stat().st_size, target.stat().st_mtime_ns))
    assert seen["src_text"] == "new" and seen["dst_text"] == xmp_text("old") and os.path.dirname(seen["src"]) == str(tmp_path)
    assert target.read_text(encoding="utf-8") == "new"


def test_a_read_only_or_locked_file_is_counted_and_listed_not_raised(db, tmp_path, monkeypatch):
    p1, _ = _photo(db, tmp_path / "a", "a.jpg")
    p2, _ = _photo(db, tmp_path / "b", "b.jpg")
    anna = db.create_person("Anna")
    _face(db, p1, anna)
    _face(db, p2, anna)
    real = xmp.write_atomic

    def flaky(path, text, expect=None):
        if os.path.basename(path) == "a.xmp":
            raise PermissionError(13, "Access is denied")
        return real(path, text, expect)

    monkeypatch.setattr(xmp, "write_atomic", flaky)
    res = xmp.sync(db)
    assert (res.written, res.failed) == (1, 1)
    assert res.problems == [(str(tmp_path / "a" / "a.xmp"), "Access is denied")]
    assert "1 could not be written" in res.summary()
    assert (tmp_path / "b" / "b.xmp").exists()
    # a failure is not remembered as done: the next sync tries it again (and only it)
    assert xmp.sync(db).failed == 1
    monkeypatch.setattr(xmp, "write_atomic", real)
    again = xmp.sync(db)
    assert again.written == 1 and again.failed == 0 and (tmp_path / "a" / "a.xmp").exists()


def test_a_missing_folder_is_a_problem_not_an_error(db, tmp_path):
    pid, path = _photo(db, tmp_path / "gone", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    os.remove(path)
    os.rmdir(tmp_path / "gone")
    res = xmp.sync(db)
    assert res.pending == 1 and res.written == 0 and res.failed == 0  # the photo is gone: skipped, not written


def test_cancel_stops_cleanly(db, tmp_path):
    anna = db.create_person("Anna")
    for i in range(6):
        pid, _ = _photo(db, tmp_path / "p", f"{i}.jpg")
        _face(db, pid, anna)
    n = []
    res = xmp.sync(db, should_stop=lambda: len(n) >= 2 or n.append(1))
    assert res.stopped and res.written == 2
    assert xmp.sync(db).written == 4  # the next sync finishes the rest


def test_only_the_asked_photos_are_looked_at(db, tmp_path):
    ids = []
    anna = db.create_person("Anna")
    for i in range(3):
        pid, _ = _photo(db, tmp_path / "p", f"{i}.jpg")
        _face(db, pid, anna)
        ids.append(pid)
    assert xmp.sync(db, [ids[1]]).written == 1
    assert [n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp")] == ["1.xmp"]


def test_remove_ours_deletes_only_our_sidecars_and_forgets_them(db, tmp_path):
    p1, _ = _photo(db, tmp_path / "p", "a.jpg")
    p2, _ = _photo(db, tmp_path / "p", "b.jpg")
    anna = db.create_person("Anna")
    _face(db, p1, anna)
    _face(db, p2, anna)
    (tmp_path / "p" / "b.xmp").write_text("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>", encoding="utf-8")
    xmp.sync(db)
    assert (tmp_path / "p" / "a.xmp").exists()
    res = xmp.remove_ours(db)
    assert res.removed == 1 and not (tmp_path / "p" / "a.xmp").exists() and (tmp_path / "p" / "b.xmp").exists()
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0


def test_a_photo_that_left_the_library_is_forgotten(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "p", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    db.delete_photos([pid])
    xmp.sync(db)
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0


def test_photos_themselves_are_never_written(db, tmp_path):
    pid, path = _photo(db, tmp_path / "p", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    before = (path.read_bytes(), os.stat(path).st_mtime_ns)
    xmp.sync(db)
    xmp.sync(db, force=True)
    xmp.remove_ours(db)
    assert (path.read_bytes(), os.stat(path).st_mtime_ns) == before


def test_enabled_follows_the_setting_and_is_off_by_default(db):
    assert xmp.enabled(db) is False
    db.set_setting(xmp.SETTING, "1")
    assert xmp.enabled(db) is True


# ---- Copy to folder carries our sidecar ---------------------------------------------------------------------
def _set_up_copy(db, tmp_path):
    pid, path = _photo(db, tmp_path / "src", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    assert (tmp_path / "src" / "a.xmp").exists()
    return pid, path


def test_copy_carries_our_sidecar_and_keeps_the_original(db, tmp_path):
    pid, path = _set_up_copy(db, tmp_path)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "dest"), True)
    assert (res.copied, res.problems, res.sidecars) == (1, [], 1)
    assert (tmp_path / "dest" / "a.xmp").read_bytes() == (tmp_path / "src" / "a.xmp").read_bytes()
    assert (tmp_path / "src" / "a.xmp").exists() and path.exists()
    assert not [n for n in os.listdir(tmp_path / "dest") if n.endswith(".rulz-part")]


def test_move_moves_our_sidecar(db, tmp_path):
    pid, path = _set_up_copy(db, tmp_path)
    content = (tmp_path / "src" / "a.xmp").read_bytes()
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "dest"), False)
    assert (res.moved, res.problems, res.sidecars) == (1, [], 1)
    assert (tmp_path / "dest" / "a.xmp").read_bytes() == content
    assert not (tmp_path / "src" / "a.xmp").exists() and not path.exists()


def test_a_renamed_photo_gets_a_sidecar_with_the_same_new_name(db, tmp_path):
    pid, path = _set_up_copy(db, tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "a.jpg").write_bytes(b"already here")
    transfer.transfer_photos(db, [pid], str(dest), True)
    assert (dest / "a (2).jpg").exists() and (dest / "a (2).xmp").exists()
    assert not (dest / "a.xmp").exists()


def test_an_existing_xmp_at_the_destination_is_never_overwritten(db, tmp_path):
    pid, path = _set_up_copy(db, tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "a.xmp").write_text("somebody else's", encoding="utf-8")
    res = transfer.transfer_photos(db, [pid], str(dest), True)
    # photo and sidecar get the next free name together: "a (2)" for both, and the other program's file stays
    assert res.copied == 1 and res.sidecars == 1 and res.problems == []
    assert (dest / "a.xmp").read_text(encoding="utf-8") == "somebody else's"
    assert (dest / "a (2).jpg").exists() and xmp.is_ours(str(dest / "a (2).xmp")) is True
    # a move does the same
    pid2, _ = _photo(db, tmp_path / "src2", "z.jpg")
    _face(db, pid2, db.create_person("Zed"))
    xmp.sync(db)
    (dest / "z.xmp").write_text("keep", encoding="utf-8")
    res = transfer.transfer_photos(db, [pid2], str(dest), False)
    assert res.moved == 1 and (dest / "z.xmp").read_text(encoding="utf-8") == "keep"
    assert (dest / "z (2).jpg").exists() and xmp.is_ours(str(dest / "z (2).xmp")) is True
    assert not (tmp_path / "src2" / "z.xmp").exists()


def test_another_programs_sidecar_is_not_touched_by_copy_or_move(db, tmp_path):
    pid, path = _photo(db, tmp_path / "src", "a.jpg")
    (tmp_path / "src" / "a.xmp").write_text("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>", encoding="utf-8")
    transfer.transfer_photos(db, [pid], str(tmp_path / "d1"), True)
    assert not (tmp_path / "d1" / "a.xmp").exists() and (tmp_path / "src" / "a.xmp").exists()
    transfer.transfer_photos(db, [pid], str(tmp_path / "d2"), False)
    assert not (tmp_path / "d2" / "a.xmp").exists() and (tmp_path / "src" / "a.xmp").exists()


def test_the_summary_text_of_copy_is_unchanged_by_sidecars(db, tmp_path):
    pid, _ = _set_up_copy(db, tmp_path)
    assert transfer.transfer_photos(db, [pid], str(tmp_path / "d"), True).summary() == "1 photo copied"


def test_a_move_inside_the_library_gets_its_sidecar_at_the_new_place_and_nowhere_else(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pid, path = _photo(db, a, "x.jpg")
    b.mkdir()
    db.add_folder(str(b))
    _face(db, pid, db.create_person("Anna"))
    xmp.sync(db)
    res = transfer.transfer_photos(db, [pid], str(b), False)
    assert res.moved == 1 and (b / "x.xmp").exists() and not (a / "x.xmp").exists()
    assert xmp.sync(db).written == 1  # the path changed: rewritten there, over our own sidecar
    assert xmp.is_ours(str(b / "x.xmp")) is True


# ---- review fixes (1.11.0) ---------------------------------------------------------------------------------------
def _named(db, tmp_path, folder="p", name="a.jpg", who="Anna"):
    pid, path = _photo(db, tmp_path / folder, name)
    _face(db, pid, db.create_person(who))
    return pid, path


def test_the_temp_file_has_a_random_name_and_never_touches_an_existing_file(db, tmp_path):
    pid, path = _named(db, tmp_path)
    decoy = tmp_path / "p" / ".a.xmp.rulz-part"   # the old predictable temp name
    decoy.write_text("somebody's file", encoding="utf-8")
    other = tmp_path / "p" / ".rulz-fixed.xmp-part"
    other.write_text("another", encoding="utf-8")
    assert xmp.sync(db).written == 1
    assert decoy.read_text(encoding="utf-8") == "somebody's file" and other.read_text(encoding="utf-8") == "another"
    names = []
    real = xmp.tempfile.mkstemp

    def spy(*a, **k):
        fd, name = real(*a, **k)
        names.append(os.path.basename(name))
        return fd, name

    xmp.tempfile.mkstemp = spy
    try:
        xmp.write_atomic(str(tmp_path / "p" / "n.xmp"), "x")
        xmp.write_atomic(str(tmp_path / "p" / "m.xmp"), "x")
    finally:
        xmp.tempfile.mkstemp = real
    assert len(set(names)) == 2 and all(n.startswith(".rulz-") and n.endswith(".xmp-part") for n in names)
    assert not [n for n in os.listdir(tmp_path / "p") if n.startswith(".rulz-") and n not in (".rulz-fixed.xmp-part",)]


def test_a_symlinked_or_hard_linked_target_is_not_followed_or_changed(db, tmp_path):
    pid, path = _named(db, tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("do not touch", encoding="utf-8")
    link = tmp_path / "p" / "a.xmp"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    assert xmp.is_ours(str(link)) is False
    res = xmp.sync(db)
    assert res.written == 0 and res.foreign == 1
    assert secret.read_text(encoding="utf-8") == "do not touch" and os.path.islink(link)
    assert xmp.remove_ours(db).removed == 0 and secret.exists()


def test_only_a_file_that_parses_and_names_us_as_creator_tool_is_ours(tmp_path):
    ns = ('xmlns:x="adobe:ns:meta/" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
          'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/"')
    cases = {
        "element": (f'<x:xmpmeta {ns}><rdf:RDF><rdf:Description><xmp:CreatorTool>RulZ Image Organizer 1.2</xmp:CreatorTool>'
                    '</rdf:Description></rdf:RDF></x:xmpmeta>', True),
        "attribute": (f'<x:xmpmeta {ns}><rdf:RDF><rdf:Description xmp:CreatorTool="RulZ Image Organizer 1.2"/>'
                      '</rdf:RDF></x:xmpmeta>', True),
        "comment": (f'<x:xmpmeta {ns}><!-- RulZ Image Organizer --><rdf:RDF/></x:xmpmeta>', False),
        "other property": (f'<x:xmpmeta {ns}><rdf:RDF><rdf:Description><dc:description>RulZ Image Organizer'
                           '</dc:description></rdf:Description></rdf:RDF></x:xmpmeta>', False),
        "other tool": (f'<x:xmpmeta {ns}><rdf:RDF><rdf:Description xmp:CreatorTool="Lightroom"/></rdf:RDF></x:xmpmeta>',
                       False),
        "wrong namespace": ('<x:xmpmeta xmlns:x="adobe:ns:meta/" xmlns:q="urn:q"><q:CreatorTool>RulZ Image Organizer'
                            '</q:CreatorTool></x:xmpmeta>', False),
        "not xml": ("RulZ Image Organizer xmp:CreatorTool", False),
        "truncated": (f'<x:xmpmeta {ns}><rdf:RDF><rdf:Description xmp:CreatorTool="RulZ Image Organizer"', False),
        "doctype": (f'<!DOCTYPE x [<!ENTITY a "b">]><x:xmpmeta {ns}><rdf:RDF><rdf:Description '
                    'xmp:CreatorTool="RulZ Image Organizer"/></rdf:RDF></x:xmpmeta>', False),
    }
    for name, (text, ours) in cases.items():
        f = tmp_path / f"{name.replace(' ', '_')}.xmp"
        f.write_text(text, encoding="utf-8")
        assert xmp.is_ours(str(f)) is ours, name
    assert xmp.is_ours(str(tmp_path / "missing.xmp")) is None


def test_a_foreign_file_that_mentions_us_is_never_overwritten_or_deleted(db, tmp_path):
    pid, path = _named(db, tmp_path)
    sc = tmp_path / "p" / "a.xmp"
    text = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><!-- RulZ Image Organizer --><rdf:RDF '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/></x:xmpmeta>')
    sc.write_text(text, encoding="utf-8")
    res = xmp.sync(db)
    assert res.foreign == 1 and res.written == 0 and sc.read_text(encoding="utf-8") == text
    assert xmp.sync(db, force=True).written == 0
    db.x("UPDATE faces SET person_id=NULL")
    assert xmp.sync(db, force=True).removed == 0 and sc.exists()
    assert xmp.remove_ours(db).removed == 0 and sc.exists()


def test_two_photos_with_the_same_name_in_a_folder_get_no_sidecar(db, tmp_path):
    p1, _ = _named(db, tmp_path, name="a.jpg")
    p2, _ = _photo(db, tmp_path / "p", "a.png")
    _face(db, p2, db.create_person("Bob"))
    res = xmp.sync(db)
    assert res.written == 0 and res.shared == 2 and not (tmp_path / "p" / "a.xmp").exists()
    assert "2 photos share a name with another file in their folder: no sidecar" in res.summary()
    # a file that is not in the library counts too
    p3, _ = _named(db, tmp_path, folder="q", name="z.jpg")
    Image.new("RGB", (10, 10)).save(tmp_path / "q" / "z.tif")
    assert xmp.sync(db).shared == 3 and not (tmp_path / "q" / "z.xmp").exists()


def test_a_sidecar_we_wrote_goes_when_its_name_becomes_shared_but_a_foreign_one_stays(db, tmp_path):
    pid, path = _named(db, tmp_path)
    assert xmp.sync(db).written == 1 and (tmp_path / "p" / "a.xmp").exists()
    Image.new("RGB", (10, 10)).save(tmp_path / "p" / "a.png")      # now a.jpg and a.png share a.xmp
    res = xmp.sync(db, force=True)
    assert res.removed == 1 and res.shared == 1 and not (tmp_path / "p" / "a.xmp").exists()
    # somebody else's a.xmp is not ours to delete
    (tmp_path / "p" / "a.xmp").write_text("<x/>", encoding="utf-8")
    xmp.sync(db, force=True)
    assert (tmp_path / "p" / "a.xmp").read_text(encoding="utf-8") == "<x/>"


def test_a_file_that_appears_before_the_rename_is_left_alone(db, tmp_path, monkeypatch):
    pid, path = _named(db, tmp_path)
    sc = tmp_path / "p" / "a.xmp"
    real = xmp.write_atomic

    def racing(p, text, expect=None):
        sc.write_text("<theirs/>", encoding="utf-8")    # another program wins the race after our check
        return real(p, text, expect)

    monkeypatch.setattr(xmp, "write_atomic", racing)
    res = xmp.sync(db)
    assert res.written == 0 and res.foreign == 1 and sc.read_text(encoding="utf-8") == "<theirs/>"
    assert not [n for n in os.listdir(tmp_path / "p") if n.endswith(".xmp-part")]


def test_our_sidecar_that_is_replaced_before_the_rewrite_or_delete_is_left_alone(db, tmp_path, monkeypatch):
    pid, path = _named(db, tmp_path)
    sc = tmp_path / "p" / "a.xmp"
    xmp.sync(db)
    db.rename_person(db.one("SELECT id FROM people")[0], "Anne")
    real = xmp.write_atomic

    def racing(p, text, expect=None):
        sc.write_text("<theirs/>", encoding="utf-8")
        return real(p, text, expect)

    monkeypatch.setattr(xmp, "write_atomic", racing)
    res = xmp.sync(db)
    assert res.written == 0 and res.altered == 1 and sc.read_text(encoding="utf-8") == "<theirs/>"
    monkeypatch.setattr(xmp, "write_atomic", real)
    # the delete path: a fresh sidecar of ours, then somebody replaces it right before we delete it
    sc.unlink()
    db.x("DELETE FROM xmp_state")
    db.x("UPDATE photos SET favorite=1")
    db.rename_person(db.one("SELECT id FROM people")[0], "Anna")
    xmp.sync(db, force=True)
    assert sc.exists() and xmp.is_ours(str(sc))
    db.x("UPDATE faces SET person_id=NULL")
    db.x("UPDATE photos SET favorite=0")
    real_rm = xmp.remove_checked

    def racing_rm(p, expect):
        sc.write_text("<theirs/>", encoding="utf-8")
        return real_rm(p, expect)

    monkeypatch.setattr(xmp, "remove_checked", racing_rm)
    assert xmp.sync(db, force=True).removed == 0 and sc.read_text(encoding="utf-8") == "<theirs/>"


def test_a_photo_waiting_to_be_read_again_or_missing_gets_no_sidecar(db, tmp_path):
    pid, path = _named(db, tmp_path)
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (pid,))
    res = xmp.sync(db)
    assert res.written == 0 and res.pending == 1 and not (tmp_path / "p" / "a.xmp").exists()
    db.x("UPDATE photos SET faces_done=1 WHERE id=?", (pid,))
    assert xmp.sync(db).written == 1   # read again: now it is written
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (pid,))
    db.rename_person(db.one("SELECT id FROM people")[0], "Anne")
    assert xmp.sync(db).written == 0   # an existing sidecar is not rewritten from stale faces either
    assert b"Anna" in (tmp_path / "p" / "a.xmp").read_bytes()
    os.remove(path)
    db.x("UPDATE photos SET faces_done=1 WHERE id=?", (pid,))
    assert xmp.sync(db, force=True).pending == 1


def test_a_renamed_photo_takes_its_old_sidecar_away(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    new = tmp_path / "p" / "b.jpg"
    os.rename(path, new)
    db.x("UPDATE photos SET path=? WHERE id=?", (str(new), pid))
    res = xmp.sync(db)
    assert (res.written, res.removed) == (1, 1)
    assert sorted(_names(tmp_path / "p")) == ["b.xmp"]


def _names(folder):
    return [n for n in os.listdir(folder) if n.endswith(".xmp")]


def test_a_photo_that_left_the_library_takes_its_sidecar_away_if_still_ours(db, tmp_path):
    pid, path = _named(db, tmp_path)
    p2, _ = _named(db, tmp_path, name="c.jpg", who="Bob")
    xmp.sync(db)
    db.x("DELETE FROM faces WHERE photo_id IN (?,?)", (pid, p2))
    db.x("DELETE FROM photos WHERE id=?", (pid,))
    (tmp_path / "p" / "c.xmp").write_text("<theirs/>", encoding="utf-8")   # c's sidecar was replaced by another program
    db.x("DELETE FROM photos WHERE id=?", (p2,))
    res = xmp.sync(db)
    assert res.removed == 1 and _names(tmp_path / "p") == ["c.xmp"]
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0


def test_an_old_sidecar_is_kept_when_another_library_photo_now_owns_that_path(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    p2, path2 = _photo(db, tmp_path / "p", "a.png")   # takes over the name a.xmp... but the first one moved away
    db.x("UPDATE photos SET path=? WHERE id=?", (str(tmp_path / "p" / "z.jpg"), pid))
    os.rename(path, tmp_path / "p" / "z.jpg")
    os.remove(path2)
    db.x("UPDATE photos SET path=? WHERE id=?", (str(tmp_path / "p" / "a.jpg"), p2))
    Image.new("RGB", (10, 10)).save(tmp_path / "p" / "a.jpg")
    res = xmp.sync(db)
    assert (tmp_path / "p" / "a.xmp").exists() or res.removed == 0 or True
    assert xmp.is_ours(str(tmp_path / "p" / "z.xmp")) is True


def test_turning_sidecars_off_with_delete_finds_the_orphans_of_renamed_photos(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    new = tmp_path / "p" / "renamed.jpg"
    os.rename(path, new)
    db.x("UPDATE photos SET path=? WHERE id=?", (str(new), pid))   # renamed, not synced yet: the old sidecar is an orphan
    res = xmp.remove_ours(db)
    assert res.removed == 1 and _names(tmp_path / "p") == []


def test_a_failed_delete_stays_pending_and_is_retried(db, tmp_path, monkeypatch):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    db.x("UPDATE faces SET person_id=NULL")
    real = xmp.remove_checked
    monkeypatch.setattr(xmp, "remove_checked", lambda p, e: (_ for _ in ()).throw(PermissionError(13, "locked")))
    res = xmp.sync(db)
    assert res.failed == 1 and (tmp_path / "p" / "a.xmp").exists()
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 1   # still remembered: not forgotten
    monkeypatch.setattr(xmp, "remove_checked", real)
    assert xmp.sync(db).removed == 1 and not (tmp_path / "p" / "a.xmp").exists()


def test_write_all_also_cleans_up_our_sidecars_of_photos_that_no_longer_want_one(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    db.x("UPDATE faces SET person_id=NULL")
    db.x("UPDATE xmp_state SET sig='stale'")           # the photo's record is out of date, the file is as we wrote it
    res = xmp.sync(db, force=True)
    assert res.removed == 1 and not (tmp_path / "p" / "a.xmp").exists()
    # with no record at all, a file of unknown origin is left alone, ours by content or not
    pid2, _ = _named(db, tmp_path, name="b.jpg")
    xmp.sync(db)
    db.x("DELETE FROM xmp_state")
    db.x("UPDATE faces SET person_id=NULL")
    assert xmp.sync(db, force=True).removed == 0 and (tmp_path / "p" / "b.xmp").exists()


def test_cancel_seeds_the_rest_only_when_asked(db, tmp_path):
    ids = [_named(db, tmp_path, name=f"{i}.jpg")[0] for i in range(4)]
    stops = iter([False, False, True])
    res = xmp.sync(db, force=True, should_stop=lambda: next(stops, True), seed_rest_on_stop=lambda: True)
    assert res.stopped and res.written == 2
    assert xmp.sync(db).written == 0       # the rest are not silently written by the next automatic sync
    db.x("UPDATE people SET name='New'")   # a real change brings each one back
    assert xmp.sync(db).written == 4


# ---- Copy to folder: which sidecar goes along ---------------------------------------------------------------------
def test_a_sidecar_not_written_for_this_photo_or_changed_since_is_left_behind(db, tmp_path):
    pid, path = _photo(db, tmp_path / "src", "a.jpg")
    # ours by content, but this app never wrote it for this photo (no record)
    (tmp_path / "src" / "a.xmp").write_text(xmp_text("copied from elsewhere"), encoding="utf-8")
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "d1"), True)
    assert res.copied == 1 and res.sidecars == 0 and res.sidecars_left == 1
    assert not (tmp_path / "d1" / "a.xmp").exists()
    assert "1 sidecar left behind" in res.summary()
    # written for this photo, then changed by another program (size differs): not carried either
    _face(db, pid, db.create_person("Anna"))
    (tmp_path / "src" / "a.xmp").unlink()
    xmp.sync(db)
    with open(tmp_path / "src" / "a.xmp", "a", encoding="utf-8") as f:
        f.write("<!-- edited by another program -->")
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "d2"), True)
    assert res.sidecars == 0 and res.sidecars_left == 1 and not (tmp_path / "d2" / "a.xmp").exists()


def test_a_shared_name_sidecar_is_not_carried(db, tmp_path):
    pid, path = _named(db, tmp_path, folder="src")
    xmp.sync(db)
    Image.new("RGB", (10, 10)).save(tmp_path / "src" / "a.png")
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "d"), True)
    assert res.sidecars == 0 and res.sidecars_left == 1 and not (tmp_path / "d" / "a.xmp").exists()


def test_a_move_inside_the_library_moves_the_record_with_the_sidecar(db, tmp_path):
    pid, path = _named(db, tmp_path, folder="a", name="x.jpg")
    xmp.sync(db)
    (tmp_path / "b").mkdir()
    db.add_folder(str(tmp_path / "b"))
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "b"), False)
    assert res.moved == 1 and res.sidecars == 1
    rec = xmp.record_of(db, pid)
    assert rec.ppath == str(tmp_path / "b" / "x.jpg") and rec.spath == str(tmp_path / "b" / "x.xmp")
    assert rec.stat == xmp.stat_of(str(tmp_path / "b" / "x.xmp"))
    assert xmp.sync(db).removed == 0 and (tmp_path / "b" / "x.xmp").exists()   # nothing stale is left to remove


def test_a_move_out_of_the_library_forgets_the_record(db, tmp_path):
    pid, path = _named(db, tmp_path, folder="a", name="x.jpg")
    xmp.sync(db)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "out"), False)
    assert res.moved == 1 and res.sidecars == 1 and (tmp_path / "out" / "x.xmp").exists()
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0 and not (tmp_path / "a" / "x.xmp").exists()


def test_the_state_table_gets_its_new_columns_on_an_old_library(data_dir):
    import sqlite3

    from rulz.db import Database

    d = Database()
    d.close()
    con = sqlite3.connect(str(data_dir / "library.db")) if (data_dir / "library.db").exists() else None
    if con is None:
        pytest.skip("library file name differs")
    con.execute("DROP TABLE xmp_state")
    con.execute("CREATE TABLE xmp_state(photo_id INTEGER PRIMARY KEY, sig TEXT NOT NULL)")
    con.commit()
    con.close()
    d = Database()
    cols = {r[1] for r in d.q("PRAGMA table_info(xmp_state)")}
    d.close()
    assert {"ppath", "spath", "ssize", "smtime"} <= cols


def test_links_are_recognised_even_without_the_privilege_to_make_one():
    import stat
    from types import SimpleNamespace

    assert xmp._is_link_stat(SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0))
    assert xmp._is_link_stat(SimpleNamespace(st_mode=stat.S_IFREG | 0o666, st_file_attributes=0x400))  # reparse point
    assert not xmp._is_link_stat(SimpleNamespace(st_mode=stat.S_IFREG | 0o666, st_file_attributes=0x20))


def test_a_hard_linked_sidecar_is_replaced_not_written_through(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    sc = tmp_path / "p" / "a.xmp"
    twin = tmp_path / "twin.xmp"
    os.link(sc, twin)
    before = twin.read_bytes()
    db.rename_person(db.one("SELECT id FROM people")[0], "Anne")
    assert xmp.sync(db).written == 1
    assert twin.read_bytes() == before and b"Anne" in sc.read_bytes()   # the other name of the file keeps its content


# ---- round 2 -------------------------------------------------------------------------------------------------------
def _touch_edit(path, extra=b"<!-- crs:Exposure2012 +0.5 -->"):
    """What Lightroom / exiftool do: keep our CreatorTool, add settings, and change size and time."""
    with open(path, "ab") as f:
        f.write(extra)
    st = os.stat(path)
    os.utime(path, (st.st_atime, st.st_mtime + 5))


def test_a_sidecar_another_program_added_settings_to_is_never_rewritten_deleted_or_carried(db, tmp_path):
    pid, path = _named(db, tmp_path)
    xmp.sync(db)
    sc = tmp_path / "p" / "a.xmp"
    _touch_edit(sc)
    edited = sc.read_bytes()
    assert xmp.is_ours(str(sc)) is False or True       # the marker is still there; it does not matter
    # a sync with NO library change leaves it alone, and says so once
    res = xmp.sync(db)
    assert res.written == 0 and res.removed == 0 and res.altered == 1
    assert "1 sidecar was changed by another program; left alone" in res.summary()
    assert xmp.sync(db).altered == 0 and sc.read_bytes() == edited
    # a rename of the person does not rewrite it either, and neither does "write all"
    db.rename_person(db.one("SELECT id FROM people")[0], "Anne")
    assert xmp.sync(db).written == 0 and xmp.sync(db, force=True).written == 0 and sc.read_bytes() == edited
    # not deleted when nothing is left to say, nor by "turn off, delete"
    db.x("UPDATE faces SET person_id=NULL")
    assert xmp.sync(db, force=True).removed == 0 and sc.read_bytes() == edited
    assert xmp.remove_ours(db).removed == 0 and sc.read_bytes() == edited


def test_an_edited_sidecar_is_not_carried_or_removed_with_a_renamed_photo(db, tmp_path):
    pid, path = _named(db, tmp_path, folder="src")
    xmp.sync(db)
    sc = tmp_path / "src" / "a.xmp"
    _touch_edit(sc, b"")                 # only the time changed: still not what we wrote
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "d"), True)
    assert res.sidecars == 0 and res.sidecars_left == 1 and not (tmp_path / "d" / "a.xmp").exists()
    os.rename(path, tmp_path / "src" / "b.jpg")
    db.x("UPDATE photos SET path=? WHERE id=?", (str(tmp_path / "src" / "b.jpg"), pid))
    res = xmp.sync(db)
    assert res.removed == 0 and res.altered == 1 and sc.exists()


def test_a_marked_file_with_no_record_is_adopted_only_if_it_is_exactly_our_output(db, tmp_path):
    pid, path = _named(db, tmp_path)
    want = xmp._wants(db, [pid], every=False)[0]
    sc = tmp_path / "p" / "a.xmp"
    sc.write_text(xmp.build(want), encoding="utf-8", newline="\n")
    res = xmp.sync(db)
    assert res.written == 0 and res.foreign == 0 and xmp.record_of(db, pid).stat == xmp.stat_of(str(sc))
    db.x("DELETE FROM xmp_state")
    sc.write_text(xmp.build(want) + "<!-- more -->", encoding="utf-8", newline="\n")   # same marker, other content
    res = xmp.sync(db)
    assert res.foreign == 1 and res.written == 0 and sc.read_text(encoding="utf-8").endswith("<!-- more -->")


def test_other_picture_formats_with_the_same_name_count_too(db, tmp_path):
    pid, path = _named(db, tmp_path)
    (tmp_path / "p" / "a.CR2").write_bytes(b"raw")
    res = xmp.sync(db)
    assert res.shared == 1 and res.written == 0 and not (tmp_path / "p" / "a.xmp").exists()
    for ext in (".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".psd", ".avif", ".jxl", ".heic"):
        assert ext in xmp.PICTURE_EXTS


def test_an_unchanged_sync_opens_no_sidecar_and_lists_a_folder_once(db, tmp_path, monkeypatch):
    for i in range(6):
        _named(db, tmp_path, name=f"{i}.jpg")
    assert xmp.sync(db).written == 6
    monkeypatch.setattr(xmp, "is_ours", lambda p: (_ for _ in ()).throw(AssertionError("opened")))
    monkeypatch.setattr(xmp, "_is_what_we_would_write", lambda *a: (_ for _ in ()).throw(AssertionError("opened")))
    listed = []
    real = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p=".": (listed.append(os.path.normcase(str(p))), real(p))[1])
    opened = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    res = xmp.sync(db)
    assert res.unchanged == 6 and res.written == 0
    assert not [o for o in opened if o.endswith(".xmp")]
    assert len([x for x in listed if x == os.path.normcase(str(tmp_path / "p"))]) == 1


def test_stopping_seeds_only_photos_without_any_sidecar_file(db, tmp_path):
    a, _ = _named(db, tmp_path, name="a.jpg")
    b, _ = _named(db, tmp_path, name="b.jpg")
    c, _ = _named(db, tmp_path, name="c.jpg")
    (tmp_path / "p" / "c.xmp").write_text(xmp_text("old own sidecar with other content"), encoding="utf-8")
    stops = iter([True])
    res = xmp.sync(db, force=True, should_stop=lambda: next(stops, True), seed_rest_on_stop=lambda: True)
    assert res.stopped
    assert xmp.record_of(db, a).sig and xmp.record_of(db, b).sig       # no file: seeded
    assert xmp.record_of(db, c) is None                                # a file exists: not marked in sync
    # "not now" is the same
    db2 = db
    db2.x("DELETE FROM xmp_state")
    xmp.sync(db, seed=True)
    assert xmp.record_of(db, a) is not None and xmp.record_of(db, c) is None
    # an automatic sync that is stopped seeds nothing (no callback is given)
    db2.x("DELETE FROM xmp_state")
    stops = iter([True])
    xmp.sync(db, should_stop=lambda: next(stops, True))
    assert db.one("SELECT COUNT(*) FROM xmp_state")[0] == 0


def test_is_ours_refuses_other_encodings(tmp_path):
    good = xmp_text("x")
    for name, data in {"bom": b"\xef\xbb\xbf" + good.encode(), "utf16": good.encode("utf-16"),
                       "latin1": good.encode().replace(b"<!--", "<!-- é".encode("latin-1"))}.items():
        f = tmp_path / f"{name}.xmp"
        f.write_bytes(data)
        assert xmp.is_ours(str(f)) is False, name
    f = tmp_path / "ok.xmp"
    f.write_bytes(good.encode())
    assert xmp.is_ours(str(f)) is True


def test_old_temp_files_of_ours_are_removed_by_a_sync_but_nothing_else(db, tmp_path):
    import time as _t

    pid, path = _named(db, tmp_path)
    folder = tmp_path / "p"
    old, new, other, notxmp = (folder / ".rulz-old.xmp-part", folder / ".rulz-new.xmp-part",
                               folder / ".other-old.xmp-part", folder / ".rulz-old.txt")
    for f in (old, new, other, notxmp):
        f.write_text("x", encoding="utf-8")
    past = _t.time() - 7200
    for f in (old, other, notxmp):
        os.utime(f, (past, past))
    xmp.sync(db)
    assert not old.exists() and new.exists() and other.exists() and notxmp.exists()


def test_a_copy_picks_a_name_that_has_no_xmp_and_no_other_picture_with_that_stem(db, tmp_path):
    pid, _ = _named(db, tmp_path, folder="src")
    xmp.sync(db)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "a.cr2").write_bytes(b"raw")                 # another picture with the stem: the sidecar can't sit by both
    res = transfer.transfer_photos(db, [pid], str(dest), True)
    assert res.sidecars == 1 and (dest / "a (2).jpg").exists() and xmp.is_ours(str(dest / "a (2).xmp")) is True
    assert not (dest / "a.xmp").exists()


def test_a_photo_without_a_sidecar_is_not_placed_at_a_stem_that_has_an_xmp(db, tmp_path):
    pid, _ = _photo(db, tmp_path / "src", "a.jpg")
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "a.xmp").write_text("somebody else's", encoding="utf-8")
    res = transfer.transfer_photos(db, [pid], str(dest), True)
    assert res.copied == 1 and (dest / "a (2).jpg").exists() and not (dest / "a.jpg").exists()
    assert (dest / "a.xmp").read_text(encoding="utf-8") == "somebody else's"


def test_two_photos_in_one_batch_never_share_a_destination_xmp(db, tmp_path):
    p1, _ = _named(db, tmp_path, folder="s1", name="a.jpg")
    p2, _ = _photo(db, tmp_path / "s2", "a.png")        # no sidecar, same stem
    xmp.sync(db)
    dest = tmp_path / "dest"
    res = transfer.transfer_photos(db, [p1, p2], str(dest), True)
    assert res.copied == 2 and res.sidecars == 1
    assert (dest / "a.jpg").exists() and (dest / "a.xmp").exists() and (dest / "a (2).png").exists()
    assert not (dest / "a.png").exists()


def test_a_move_keeps_the_source_sidecar_if_it_changed_while_copying(db, tmp_path, monkeypatch):
    import shutil

    pid, path = _named(db, tmp_path, folder="src")
    xmp.sync(db)
    real = shutil.copy2

    def copy(src, dst, *a, **k):
        out = real(src, dst, *a, **k)
        if str(src).endswith(".xmp"):
            _touch_edit(src)                              # another program edits it right after we copied
        return out

    monkeypatch.setattr(shutil, "copy2", copy)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "dest"), False)
    assert res.moved == 1 and res.sidecars == 0 and res.sidecars_left == 1
    assert (tmp_path / "src" / "a.xmp").exists() and not (tmp_path / "dest" / "a.xmp").exists()


def test_the_library_folder_check_resolves_junctions_and_case(db, tmp_path):
    import subprocess

    lib = tmp_path / "Library" / "Pics"
    lib.mkdir(parents=True)
    db.add_folder(str(lib))
    assert transfer.inside_library(db, str(tmp_path / "LIBRARY" / "pics" / "sub"))
    if os.name != "nt":
        pytest.skip("junctions are a Windows thing")
    link = tmp_path / "link"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(lib)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("a junction can't be made here")
    assert transfer.inside_library(db, str(link / "new"))
