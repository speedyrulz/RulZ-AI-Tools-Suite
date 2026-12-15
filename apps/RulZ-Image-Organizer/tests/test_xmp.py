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
    assert not [n for n in os.listdir(tmp_path / "p") if n.endswith(".rulz-part")]
    # a failure half way (the rename) keeps the old file whole and removes the temp file
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(13, "locked")))
    with pytest.raises(PermissionError):
        xmp.write_atomic(str(sc), "new content")
    assert sc.read_bytes() == good
    assert not [n for n in os.listdir(tmp_path / "p") if n.endswith(".rulz-part")]


def test_the_new_content_is_written_to_a_temp_file_first(db, tmp_path, monkeypatch):
    target = tmp_path / "t.xmp"
    target.write_text("old", encoding="utf-8")
    seen = {}
    real = os.replace

    def spy(src, dst):
        seen["src"] = src
        seen["src_text"] = open(src, encoding="utf-8").read()
        seen["dst_text"] = open(dst, encoding="utf-8").read()  # still the old file while the new one is ready
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    xmp.write_atomic(str(target), "new")
    assert seen["src_text"] == "new" and seen["dst_text"] == "old" and os.path.dirname(seen["src"]) == str(tmp_path)
    assert target.read_text(encoding="utf-8") == "new"


def test_a_read_only_or_locked_file_is_counted_and_listed_not_raised(db, tmp_path, monkeypatch):
    p1, _ = _photo(db, tmp_path / "a", "a.jpg")
    p2, _ = _photo(db, tmp_path / "b", "b.jpg")
    anna = db.create_person("Anna")
    _face(db, p1, anna)
    _face(db, p2, anna)
    real = xmp.write_atomic

    def flaky(path, text):
        if os.path.basename(path) == "a.xmp":
            raise PermissionError(13, "Access is denied")
        return real(path, text)

    monkeypatch.setattr(xmp, "write_atomic", flaky)
    res = xmp.sync(db)
    assert (res.written, res.failed) == (1, 1)
    assert res.problems == [(str(tmp_path / "a" / "a.xmp"), "Access is denied")]
    assert "1 could not be written" in res.summary()
    assert (tmp_path / "b" / "b.xmp").exists()
    # not tried again until something changes (or "write all"); a change brings it back
    assert xmp.sync(db).failed == 0
    monkeypatch.setattr(xmp, "write_atomic", real)
    assert xmp.sync(db, force=True).written == 2


def test_a_missing_folder_is_a_problem_not_an_error(db, tmp_path):
    pid, path = _photo(db, tmp_path / "gone", "a.jpg")
    _face(db, pid, db.create_person("Anna"))
    os.remove(path)
    os.rmdir(tmp_path / "gone")
    res = xmp.sync(db)
    assert res.failed == 1 and res.written == 0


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
    assert res.copied == 1 and res.sidecars == 0 and res.problems == []
    assert (dest / "a.xmp").read_text(encoding="utf-8") == "somebody else's"
    # a move: the photo goes, the sidecar can't go along and stays where it was
    pid2, _ = _photo(db, tmp_path / "src2", "z.jpg")
    _face(db, pid2, db.create_person("Zed"))
    xmp.sync(db)
    (dest / "z.xmp").write_text("keep", encoding="utf-8")
    res = transfer.transfer_photos(db, [pid2], str(dest), False)
    assert res.moved == 1 and (dest / "z.xmp").read_text(encoding="utf-8") == "keep"
    assert (tmp_path / "src2" / "z.xmp").exists()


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
