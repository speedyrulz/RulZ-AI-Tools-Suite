"""Export training set and Export for family tree (rulz/export.py)."""
import csv
import os
from datetime import datetime

import numpy as np
from PIL import Image

from rulz import export, imaging
from rulz.export import ExportResult, TrainingOptions, shoulders_square
from rulz.faces import DetectedFace, FaceAttrs

EMB = np.ones(128, np.float32) / np.sqrt(128)


def _photo(db, folder, name, size=(1600, 1200), taken=None, shade=120, save=True):
    """A photo on disk and in the library as the scan saw it (its real size and time). ``taken``: also written to
    the file as its EXIF date (the family export reads the date from the file)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if save:
        exif = Image.Exif()
        if taken is not None:
            exif[306] = datetime.fromtimestamp(taken).strftime("%Y:%m:%d %H:%M:%S")
        Image.new("RGB", size, (shade, 90, 160)).save(path, quality=90, exif=exif)
    fid = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    if fid is None:
        db.add_folder(str(folder))
        fid = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))
    st = path.stat() if path.exists() else None
    pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, taken_at, faces_done) "
               "VALUES(?,?,?,?,?,?,?,?,1)",
               (fid[0], str(path), st.st_size if st else 1, st.st_mtime if st else 1.0, f"fp-{name}", size[0],
                size[1], taken)).lastrowid
    return pid, path


def _rescanned(db, pid, path):
    """The library row follows the file, as a scan would (a file changed on purpose by a test)."""
    st = os.stat(path)
    db.x("UPDATE photos SET size=?, mtime=? WHERE id=?", (st.st_size, st.st_mtime, pid))


def _face(db, pid, person, box=(0.4, 0.3, 0.2, 0.25), by="user", ignored=False):
    fid = db.insert_face(pid, DetectedFace(box, 0.9, EMB, FaceAttrs()))
    db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?", (person, by, int(ignored), fid))
    return fid


def _files(folder, ext=None):
    return sorted(n for n in os.listdir(folder) if not n.startswith(".") and (ext is None or n.endswith(ext)))


# ---- geometry ------------------------------------------------------------------------------------------------
def test_shoulders_square_is_about_2_2_faces_and_a_little_below_the_face():
    left, top, side = shoulders_square((0.4, 0.3, 0.1, 0.15), 2000, 1500)
    face = max(0.1 * 2000, 0.15 * 1500)
    assert side == round(face * 2.2)
    cx = (0.4 + 0.05) * 2000
    cy = (0.3 + 0.075) * 1500
    assert abs((left + side / 2) - cx) <= 1
    assert (top + side / 2) > cy  # the square's centre is below the face's centre: shoulders fit
    assert (top + side / 2) - cy < 0.2 * side


def test_shoulders_square_stays_inside_the_image():
    for box in [(0.0, 0.0, 0.2, 0.2), (0.85, 0.8, 0.15, 0.2), (0.4, 0.9, 0.1, 0.1), (0.0, 0.8, 0.3, 0.2)]:
        left, top, side = shoulders_square(box, 800, 600)
        assert 0 <= left and 0 <= top and left + side <= 800 and top + side <= 600 and side >= 1


def test_shoulders_square_shrinks_to_a_small_image_and_is_square():
    left, top, side = shoulders_square((0.1, 0.1, 0.8, 0.8), 400, 300)  # a face that fills the photo
    assert side == 300 and 0 <= left <= 100 and top == 0


def test_fit_long_side_never_scales_up():
    assert export.fit_long_side((4000, 3000), 1024) == (1024, 768)
    assert export.fit_long_side((900, 600), 1024) == (900, 600)
    assert export.fit_long_side((4000, 3000), 0) == (4000, 3000)
    assert export.fit_long_side((600, 900), 768) == (512, 768)


def test_safe_name():
    assert export.safe_name("Anna / Smith?") == "Anna Smith"
    assert export.safe_name("  ..  ") == "Person"
    assert export.safe_name(None, "Unnamed") == "Unnamed"
    assert export.safe_name('A"B:C') == "ABC"


# ---- training set --------------------------------------------------------------------------------------------
def _anna(db, tmp_path, n=3, **kw):
    person = db.create_person("Anna")
    made = []
    for i in range(n):
        pid, path = _photo(db, tmp_path / "pics", f"p{i}.jpg", taken=1_600_000_000 + i, **kw)
        made.append((pid, path, _face(db, pid, person)))
    return person, made


def test_training_set_default_crops_to_1024_square_jpegs(db, tmp_path):
    person, made = _anna(db, tmp_path, 2, size=(3000, 2000))
    out = tmp_path / "out"
    res = export.export_training_set(db, person, str(out), TrainingOptions())
    assert (res.written, res.skipped, res.problems, res.stopped) == (2, 0, [], False)
    assert _files(out) == ["Anna_0001.jpg", "Anna_0002.jpg"]
    with Image.open(out / "Anna_0001.jpg") as im:
        # 0.2*3000=600 px face (longer of 600 and 500), square of 2.2 faces = 1320 px, scaled to 1024
        assert im.size == (1024, 1024) and im.mode == "RGB" and im.format == "JPEG"
        assert not im.info.get("exif") and not im.info.get("icc_profile")
    assert res.summary().startswith("2 images written")


def test_training_set_sizes_and_no_upscaling(db, tmp_path):
    person, made = _anna(db, tmp_path, 1, size=(1600, 1200))
    # square = 2.2 * max(0.2*1600=320, 0.25*1200=300) = 704 px
    for size, want in [(768, 704), (1024, 704), (1536, 704), (0, 704), (512, 512)]:
        out = tmp_path / f"out{size}"
        export.export_training_set(db, person, str(out), TrainingOptions(size=size))
        with Image.open(out / "Anna_0001.jpg") as im:
            assert im.size == (want, want), size


def test_training_set_whole_photo_long_side(db, tmp_path):
    person, made = _anna(db, tmp_path, 1, size=(3000, 2000))
    for size, want in [(1024, (1024, 683)), (768, (768, 512)), (0, (3000, 2000)), (4096, (3000, 2000))]:
        out = tmp_path / f"w{size}"
        export.export_training_set(db, person, str(out), TrainingOptions(crop="photo", size=size))
        with Image.open(out / "Anna_0001.jpg") as im:
            assert im.size == want, size


def test_whole_photo_once_per_photo_but_face_crops_one_per_face(db, tmp_path):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "two.jpg", size=(2000, 1500))
    _face(db, pid, person, (0.1, 0.3, 0.2, 0.25))
    _face(db, pid, person, (0.6, 0.3, 0.2, 0.25))
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    assert export.export_training_set(db, person, str(out1), TrainingOptions()).written == 2
    assert export.export_training_set(db, person, str(out2), TrainingOptions(crop="photo")).written == 1


def test_exif_orientation_is_applied(db, tmp_path):
    person = db.create_person("Anna")
    folder = tmp_path / "pics"
    folder.mkdir()
    im = Image.new("RGB", (1200, 800), (10, 10, 10))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 clockwise on display: the picture is 800 x 1200 as seen
    im.save(folder / "r.jpg", exif=exif)
    pid, _ = _photo(db, folder, "r.jpg", size=(800, 1200), save=False)
    _face(db, pid, person, (0.3, 0.3, 0.4, 0.3))
    out = tmp_path / "o"
    export.export_training_set(db, person, str(out), TrainingOptions(crop="photo", size=0))
    with Image.open(out / "Anna_0001.jpg") as r:
        assert r.size == (800, 1200)
        assert not r.getexif()


def test_ignored_and_other_peoples_faces_are_never_used(db, tmp_path):
    person, made = _anna(db, tmp_path, 2)
    other = db.create_person("Bob")
    pid, _ = _photo(db, tmp_path / "pics", "bob.jpg")
    _face(db, pid, other)
    _face(db, made[0][0], person, (0.1, 0.1, 0.1, 0.1), ignored=True)  # "not a face"
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert res.written == 2


def test_only_alone_filter(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    bob = db.create_person("Bob")
    _face(db, made[0][0], bob, (0.05, 0.05, 0.1, 0.1))          # with a named other
    _face(db, made[1][0], None, (0.05, 0.05, 0.1, 0.1), by=None)  # with an unassigned face
    _face(db, made[2][0], bob, (0.05, 0.05, 0.1, 0.1), ignored=True)  # an ignored face doesn't count
    assert export.count_training_faces(db, person) == 3
    assert export.count_training_faces(db, person, only_alone=True) == 1
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions(only_alone=True))
    assert res.written == 1


def test_only_alone_counts_the_person_twice_as_alone(db, tmp_path):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "two.jpg")
    _face(db, pid, person, (0.1, 0.3, 0.2, 0.25))
    _face(db, pid, person, (0.6, 0.3, 0.2, 0.25))
    assert export.count_training_faces(db, person, only_alone=True) == 2


def test_only_confirmed_filter(db, tmp_path):
    person = db.create_person("Anna")
    for i, by in enumerate(["user", "auto", None, "user"]):
        pid, _ = _photo(db, tmp_path / "pics", f"c{i}.jpg", taken=1_600_000_000 + i)
        _face(db, pid, person, by=by)
    assert export.count_training_faces(db, person) == 4
    assert export.count_training_faces(db, person, only_confirmed=True) == 2
    assert export.export_training_set(db, person, str(tmp_path / "o"),
                                      TrainingOptions(only_confirmed=True)).written == 2


def test_both_filters_together(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    db.x("UPDATE faces SET assigned_by='auto' WHERE id=?", (made[0][2],))
    bob = db.create_person("Bob")
    _face(db, made[1][0], bob, (0.05, 0.05, 0.1, 0.1))
    assert export.count_training_faces(db, person, True, True) == 1


def test_small_faces_are_skipped_with_the_reason(db, tmp_path):
    person = db.create_person("Anna")
    big, _ = _photo(db, tmp_path / "pics", "big.jpg", size=(2000, 1500))
    _face(db, big, person, (0.4, 0.3, 0.2, 0.2))      # 400 px
    small, _ = _photo(db, tmp_path / "pics", "small.jpg", size=(2000, 1500))
    _face(db, small, person, (0.4, 0.3, 0.05, 0.05))  # 100 px on the source: too small
    edge, _ = _photo(db, tmp_path / "pics", "edge.jpg", size=(2000, 1500))
    _face(db, edge, person, (0.4, 0.3, 128 / 2000, 0.05))  # exactly 128 px: fine
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert (res.written, res.skipped) == (2, 1)
    assert res.reasons["too small"] == 1
    assert "1 skipped (1 too small)" in res.summary()


def test_missing_and_unreadable_files_are_skipped_and_listed(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    os.remove(made[0][1])
    made[1][1].write_bytes(b"not a picture")
    _rescanned(db, made[1][0], made[1][1])  # the scan saw it, but it can't be opened as a picture
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert (res.written, res.skipped) == (1, 2)
    assert dict(res.reasons) == {"file missing": 1, "unreadable": 1}
    paths = {p for p, _ in res.problems}
    assert paths == {str(made[0][1]), str(made[1][1])}
    assert any("missing" in why for _, why in res.problems)


def test_numbering_continues_and_nothing_is_overwritten(db, tmp_path):
    person, made = _anna(db, tmp_path, 2)
    out = tmp_path / "out"
    out.mkdir()
    (out / "Anna_0007.jpg").write_bytes(b"mine")
    (out / "Anna_0008.txt").write_bytes(b"orphan text")
    (out / "other.jpg").write_bytes(b"x")
    res = export.export_training_set(db, person, str(out), TrainingOptions(write_txt=True, trigger="annaperson"))
    assert res.written == 2
    assert _files(out, ".jpg") == ["Anna_0007.jpg", "Anna_0009.jpg", "Anna_0010.jpg", "other.jpg"]
    assert (out / "Anna_0007.jpg").read_bytes() == b"mine"
    assert (out / "Anna_0008.txt").read_bytes() == b"orphan text"
    again = export.export_training_set(db, person, str(out), TrainingOptions())  # run twice: it continues
    assert again.written == 2
    assert "Anna_0011.jpg" in _files(out) and "Anna_0012.jpg" in _files(out)
    assert not [n for n in os.listdir(out) if n.endswith(".rulz-part")]


def test_txt_has_trigger_word_then_ai_tags(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    db.x("UPDATE photos SET fp='fp0' WHERE id=?", (made[0][0],))
    db.ai_save_tags([(made[0][0], "fp0", ["red sweater", "smiling", "outdoors"], "m")])
    db.ai_save_tags([(made[1][0], "STALE", ["old tag"], "m")])  # the file changed since: ignored
    out = tmp_path / "out"
    res = export.export_training_set(db, person, str(out),
                                     TrainingOptions(write_txt=True, trigger="  anna_person "))
    assert res.texts == 3
    texts = {n: (out / n).read_text(encoding="utf-8") for n in _files(out, ".txt")}
    assert texts["Anna_0001.txt"] == "anna_person, red sweater, smiling, outdoors\n"
    assert texts["Anna_0002.txt"] == "anna_person\n"  # no (current) tags: only the trigger word
    assert texts["Anna_0003.txt"] == "anna_person\n"


def test_txt_without_tags_or_trigger_is_written_empty(db, tmp_path):
    person, made = _anna(db, tmp_path, 2)
    db.x("UPDATE photos SET fp='fp0' WHERE id=?", (made[0][0],))
    db.ai_save_tags([(made[0][0], "fp0", ["tag a", "tag b"], "m")])
    out = tmp_path / "out"
    res = export.export_training_set(db, person, str(out), TrainingOptions(write_txt=True))
    assert res.written == res.texts == 2  # one per image, as the tick box says
    assert _files(out, ".txt") == ["Anna_0001.txt", "Anna_0002.txt"]
    assert (out / "Anna_0001.txt").read_text(encoding="utf-8") == "tag a, tag b\n"
    assert (out / "Anna_0002.txt").read_bytes() == b""


def test_a_caption_name_taken_at_the_last_moment_is_listed(db, tmp_path, monkeypatch):
    person, made = _anna(db, tmp_path, 1)
    out = tmp_path / "out"
    real = export._save_jpeg

    def save(im, dest):
        (out / "Anna_0001.txt").write_bytes(b"theirs")  # another program, after the name was found free
        real(im, dest)

    monkeypatch.setattr(export, "_save_jpeg", save)
    res = export.export_training_set(db, person, str(out), TrainingOptions(write_txt=True, trigger="anna"))
    assert (res.written, res.texts) == (1, 0)
    assert res.problems == [(str(out / "Anna_0001.txt"), "caption not written: name taken")]
    assert (out / "Anna_0001.txt").read_bytes() == b"theirs"
    assert _files(out) == ["Anna_0001.jpg", "Anna_0001.txt"]


def test_no_txt_by_default(db, tmp_path):
    person, made = _anna(db, tmp_path, 1)
    db.x("UPDATE photos SET fp='fp0' WHERE id=?", (made[0][0],))
    db.ai_save_tags([(made[0][0], "fp0", ["tag"], "m")])
    export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions(trigger="x"))
    assert _files(tmp_path / "o", ".txt") == []


def test_cancel_stops_cleanly_between_images(db, tmp_path):
    person, made = _anna(db, tmp_path, 6)
    seen = []

    def stop():
        return len(seen) >= 2

    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions(),
                                     progress=lambda n, t, m: seen.append(n), should_stop=stop)
    assert res.stopped and res.written == 2 and res.skipped == 4
    assert "stopped early" in res.summary()
    assert _files(tmp_path / "o") == ["Anna_0001.jpg", "Anna_0002.jpg"]
    assert not [n for n in os.listdir(tmp_path / "o") if n.endswith(".rulz-part")]


def test_unusable_folder_is_reported_not_raised(db, tmp_path):
    person, made = _anna(db, tmp_path, 2)
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    res = export.export_training_set(db, person, str(blocker / "sub"), TrainingOptions())
    assert res.written == 0 and res.skipped == 2 and res.problems


def test_photos_are_not_changed(db, tmp_path):
    person, made = _anna(db, tmp_path, 2)
    before = [p.read_bytes() for _, p, _ in made]
    export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions(write_txt=True, trigger="t"))
    assert [p.read_bytes() for _, p, _ in made] == before


def test_unnamed_person_uses_a_plain_prefix(db, tmp_path):
    person = db.create_person(None)
    pid, _ = _photo(db, tmp_path / "pics", "u.jpg")
    _face(db, person=person, pid=pid)
    export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert _files(tmp_path / "o") == ["Person_0001.jpg"]


def test_icc_profile_is_dropped_from_the_output(db, tmp_path):
    from PIL import ImageCms

    person = db.create_person("Anna")
    folder = tmp_path / "pics"
    folder.mkdir()
    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGB", (1000, 800), (200, 50, 50)).save(folder / "i.jpg", icc_profile=prof)
    pid, _ = _photo(db, folder, "i.jpg", size=(1000, 800), save=False)
    _face(db, pid, person, (0.3, 0.3, 0.3, 0.3))
    export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    with Image.open(tmp_path / "o" / "Anna_0001.jpg") as r:
        assert not r.info.get("icc_profile")


# ---- family tree -----------------------------------------------------------------------------------------------
def _tree(db, tmp_path):
    person = db.create_person("Anna Smith")
    bob = db.create_person("Bob")
    taken = datetime(2019, 6, 2, 14, 31, 5).timestamp()
    p1, f1 = _photo(db, tmp_path / "pics", "a one.jpg", size=(1500, 1000), taken=taken)
    face1 = _face(db, p1, person, (0.3, 0.3, 0.2, 0.3))
    _face(db, p1, bob, (0.7, 0.3, 0.1, 0.2))
    _face(db, p1, None, (0.05, 0.3, 0.1, 0.2), by=None)  # an unnamed face is not listed
    p2, f2 = _photo(db, tmp_path / "pics", "b.jpg", size=(1500, 1000), taken=None)
    _face(db, p2, person, (0.3, 0.3, 0.2, 0.3))
    album = db.create_album("Summer; 2019")
    db.add_to_album(album, [p1])
    db.add_to_album(db.create_album("Another"), [p1])
    return person, (p1, f1), (p2, f2), face1


def test_family_tree_copies_with_date_names_portrait_and_csv(db, tmp_path):
    person, (p1, f1), (p2, f2), face1 = _tree(db, tmp_path)
    db.set_cover(person, face1)
    out = tmp_path / "tree"
    res = export.export_family_tree(db, person, str(out))
    assert (res.written, res.skipped, res.problems) == (2, 0, [])
    names = _files(out)
    assert names == ["Anna Smith_2019-06-02_a one.jpg", "Anna Smith_undated_b.jpg", "photos.csv", "portrait.jpg"]
    assert (out / "Anna Smith_2019-06-02_a one.jpg").read_bytes() == f1.read_bytes()  # an exact copy
    assert f1.exists() and f2.exists()  # copied, never moved
    with Image.open(out / "portrait.jpg") as im:
        assert im.size[0] == im.size[1] and 0 < im.size[0] <= 1024
    assert res.extras == ["portrait.jpg", "photos.csv"]
    assert "2 photos copied" in res.summary() and "portrait.jpg" in res.summary()


def test_family_tree_csv_columns_bom_and_rows(db, tmp_path):
    person, (p1, f1), (p2, f2), face1 = _tree(db, tmp_path)
    out = tmp_path / "tree"
    export.export_family_tree(db, person, str(out))
    raw = (out / "photos.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 with a BOM, for Excel
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    assert rows[0] == ["File", "Date taken", "Original path", "Other people", "Albums"]
    by_file = {r[0]: r for r in rows[1:]}
    r1 = by_file["Anna Smith_2019-06-02_a one.jpg"]
    assert r1[1] == "2019-06-02 14:31:05" and r1[2] == str(f1)
    assert r1[3] == "Bob"  # only named people, not Anna herself
    assert r1[4] == "Another; Summer; 2019"
    r2 = by_file["Anna Smith_undated_b.jpg"]
    assert r2[1] == "" and r2[3] == "" and r2[4] == "" and r2[2] == str(f2)


def test_family_tree_never_overwrites(db, tmp_path):
    person, (p1, f1), (p2, f2), face1 = _tree(db, tmp_path)
    out = tmp_path / "tree"
    out.mkdir()
    (out / "Anna Smith_2019-06-02_a one.jpg").write_bytes(b"old")
    (out / "portrait.jpg").write_bytes(b"old portrait")
    (out / "photos.csv").write_bytes(b"old csv")
    res = export.export_family_tree(db, person, str(out))
    assert res.written == 2
    assert (out / "Anna Smith_2019-06-02_a one.jpg").read_bytes() == b"old"
    assert (out / "Anna Smith_2019-06-02_a one (2).jpg").read_bytes() == f1.read_bytes()
    assert (out / "portrait.jpg").read_bytes() == b"old portrait" and (out / "portrait (2).jpg").exists()
    assert (out / "photos.csv").read_bytes() == b"old csv" and (out / "photos (2).csv").exists()
    rows = list(csv.reader((out / "photos (2).csv").read_bytes().decode("utf-8-sig").splitlines()))
    assert "Anna Smith_2019-06-02_a one (2).jpg" in [r[0] for r in rows]  # the csv names what was really written
    res2 = export.export_family_tree(db, person, str(out))  # a second run: more copies, still nothing replaced
    assert res2.written == 2 and (out / "Anna Smith_undated_b (2).jpg").exists()


def test_family_tree_missing_file_is_listed(db, tmp_path):
    person, (p1, f1), (p2, f2), face1 = _tree(db, tmp_path)
    os.remove(f2)
    res = export.export_family_tree(db, person, str(tmp_path / "tree"))
    assert (res.written, res.skipped) == (1, 1)
    assert res.problems and res.problems[0][0] == str(f2)
    rows = list(csv.reader((tmp_path / "tree" / "photos.csv").read_bytes().decode("utf-8-sig").splitlines()))
    assert len(rows) == 2


def test_family_tree_portrait_falls_back_to_the_biggest_face(db, tmp_path):
    person = db.create_person("Anna")
    p1, _ = _photo(db, tmp_path / "pics", "x.jpg", size=(2000, 1500))
    _face(db, p1, person, (0.1, 0.1, 0.05, 0.05))
    big = _face(db, p1, person, (0.5, 0.3, 0.3, 0.4))
    out = tmp_path / "tree"
    export.export_family_tree(db, person, str(out))
    with Image.open(out / "portrait.jpg") as im:
        # 0.4*1500 = 600 px face, square of 1320 > 1024 so it is scaled down to 1024
        assert im.size == (1024, 1024)


def test_family_tree_cancel_stops_cleanly(db, tmp_path):
    person = db.create_person("Anna")
    for i in range(5):
        pid, _ = _photo(db, tmp_path / "pics", f"p{i}.jpg", taken=1_600_000_000 + i * 86400, size=(400, 300))
        _face(db, pid, person)
    calls = []
    res = export.export_family_tree(db, person, str(tmp_path / "tree"), progress=lambda *a: calls.append(a),
                                    should_stop=lambda: len(calls) >= 2)
    assert res.stopped and res.written == 2 and res.skipped == 3
    names = _files(tmp_path / "tree")
    assert len([n for n in names if n.startswith("Anna_")]) == 2 and "photos.csv" in names
    assert not [n for n in os.listdir(tmp_path / "tree") if n.endswith(".rulz-part")]


def test_family_tree_file_names_drop_forbidden_characters(db, tmp_path):
    person = db.create_person('Anna "Nan" <Smith>')
    pid, _ = _photo(db, tmp_path / "pics", "x.jpg", size=(400, 300), taken=1_600_000_000)
    _face(db, pid, person)
    out = tmp_path / "t"
    export.export_family_tree(db, person, str(out))
    assert any(n.startswith("Anna Nan Smith_") for n in os.listdir(out))


# ---- review fixes (1.11.0) ---------------------------------------------------------------------------------------
def test_an_export_into_a_library_folder_is_refused_before_anything_is_written(db, tmp_path):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "a.jpg")
    _face(db, pid, person)
    inside = tmp_path / "pics" / "export"
    for fn, args in ((export.export_training_set, (TrainingOptions(),)), (export.export_family_tree, ())):
        res = fn(db, person, str(inside), *args)
        assert res.written == 0 and "part of your library" in res.problems[0][1]
        assert not inside.exists()
    # the library folder itself, too
    res = export.export_training_set(db, person, str(tmp_path / "pics"), TrainingOptions())
    assert res.written == 0 and res.problems


def test_photos_waiting_to_be_read_again_are_left_out_and_counted(db, tmp_path):
    person = db.create_person("Anna")
    p1, _ = _photo(db, tmp_path / "pics", "a.jpg")
    p2, _ = _photo(db, tmp_path / "pics", "b.jpg")
    _face(db, p1, person)
    _face(db, p2, person)
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (p2,))  # replaced on disk: faces not read from it yet
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert res.written == 1 and res.reasons["changed since the last scan"] == 1
    assert "1 skipped (1 changed since the last scan)" in res.summary()
    assert res.problems == [(str(tmp_path / "pics" / "b.jpg"), "it changed since the last scan: scan first")]
    res = export.export_family_tree(db, person, str(tmp_path / "t"))
    assert res.written == 1 and res.reasons["changed since the last scan"] == 1
    assert _files(tmp_path / "t", ".jpg") == sorted(_files(tmp_path / "t", ".jpg"))
    assert not any("b.jpg" in n for n in os.listdir(tmp_path / "t"))


def test_a_cancel_while_the_only_photo_is_copied_makes_no_portrait(db, tmp_path, monkeypatch):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "p.jpg")
    _face(db, pid, person)
    cancelled, seen = [], []
    real = export.transfer._copy_in

    def copy_in(*a, **k):
        cancelled.append(1)  # Cancel is pressed during the copy
        return real(*a, **k)

    monkeypatch.setattr(export.transfer, "_copy_in", copy_in)
    res = export.export_family_tree(db, person, str(tmp_path / "t"), progress=lambda n, t, m: seen.append((n, t)),
                                    should_stop=lambda: bool(cancelled))
    assert res.stopped and (res.written, res.skipped) == (1, 0) and "stopped early" in res.summary()
    assert _files(tmp_path / "t") == ["Anna_undated_p.jpg", "photos.csv"]  # the CSV as for any other cancel
    assert seen == [(0, 1)]  # never shown as finished


def test_a_cancelled_family_export_makes_no_portrait_but_writes_the_csv(db, tmp_path):
    person = db.create_person("Anna")
    for i in range(3):
        pid, _ = _photo(db, tmp_path / "pics", f"p{i}.jpg")
        _face(db, pid, person)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 2  # after the second photo

    res = export.export_family_tree(db, person, str(tmp_path / "t"), should_stop=stop)
    assert res.stopped and res.written == 2
    assert "portrait.jpg" not in os.listdir(tmp_path / "t") and "photos.csv" in os.listdir(tmp_path / "t")
    with open(tmp_path / "t" / "photos.csv", encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.reader(f))) == 3  # header + the two copied


def test_the_colour_profile_is_applied_on_the_original_mode_before_rgb(db, tmp_path, monkeypatch):
    """A CMYK photo must go through its CMYK profile, not through a naive CMYK -> RGB first. Pillow can't make a
    CMYK profile, so this checks the order: the profile step sees a CMYK image."""
    person = db.create_person("Anna")
    folder = tmp_path / "pics"
    folder.mkdir()
    Image.new("CMYK", (1000, 800), (10, 200, 30, 5)).save(folder / "c.jpg", icc_profile=b"not a real profile " * 20)
    pid, _ = _photo(db, folder, "c.jpg", size=(1000, 800), save=False)
    _face(db, pid, person, (0.3, 0.3, 0.3, 0.3))
    seen = []
    real = imaging._profile_to_srgb

    def spy(im, icc):
        seen.append(im.mode)
        return real(im, icc)

    monkeypatch.setattr(imaging, "_profile_to_srgb", spy)
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions())
    assert res.written == 1 and seen == ["CMYK"]
    with Image.open(tmp_path / "o" / "Anna_0001.jpg") as r:
        assert r.mode == "RGB"


def test_profile_step_converts_rgb_photos_with_a_non_srgb_profile():
    from PIL import ImageCms

    im = Image.new("RGB", (4, 4), (200, 60, 60))
    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert imaging._profile_to_srgb(im, prof).mode == "RGB"      # sRGB: unchanged
    assert imaging._profile_to_srgb(im, b"junk").mode == "RGB"   # broken profile: unchanged, no error


def test_the_count_matches_what_the_export_writes(db, tmp_path):
    person = db.create_person("Anna")
    other = db.create_person("Bob")
    p1, _ = _photo(db, tmp_path / "pics", "a.jpg")
    _face(db, p1, person, (0.1, 0.1, 0.2, 0.25))
    _face(db, p1, person, (0.6, 0.1, 0.2, 0.25))      # two faces: two crops, one whole photo
    _face(db, p1, other, (0.4, 0.5, 0.1, 0.1))
    p2, _ = _photo(db, tmp_path / "pics", "b.jpg")
    _face(db, p2, person, (0.4, 0.3, 0.02, 0.02))     # far too small: left out
    p3, _ = _photo(db, tmp_path / "pics", "c.jpg")
    _face(db, p3, person, (0.4, 0.3, 0.2, 0.25))
    p4, _ = _photo(db, tmp_path / "pics", "d.jpg")
    _face(db, p4, person, (0.4, 0.3, 0.2, 0.25))
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (p4,))  # waiting to be read again: left out
    for crop, alone in (("face", False), ("photo", False), ("face", True), ("photo", True)):
        n = export.count_training_faces(db, person, only_alone=alone, crop=crop)
        res = export.export_training_set(db, person, str(tmp_path / f"o-{crop}-{alone}"),
                                         TrainingOptions(crop=crop, only_alone=alone))
        assert n == res.written, (crop, alone, n, res.written)
    assert export.count_training_faces(db, person) == 3
    assert export.count_training_faces(db, person, crop="photo") == 2


def test_the_count_is_one_query_not_a_fetch_of_every_face(db, tmp_path, monkeypatch):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "a.jpg")
    _face(db, pid, person)
    monkeypatch.setattr(export, "training_faces", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    assert export.count_training_faces(db, person) == 1


# ---- round 2 -------------------------------------------------------------------------------------------------------
def test_csv_cells_that_start_like_a_formula_are_defused(db, tmp_path):
    person = db.create_person("=Anna")           # the person's name is not in the CSV, other people's names are
    other = db.create_person("@Bob")
    pid, path = _photo(db, tmp_path / "pics", "a.jpg")
    _face(db, pid, person)
    _face(db, pid, other, (0.7, 0.3, 0.1, 0.2))
    album = db.create_album("-sum")
    db.add_to_album(album, [pid])
    res = export.export_family_tree(db, person, str(tmp_path / "t2"))
    with open(tmp_path / "t2" / "photos.csv", encoding="utf-8-sig", newline="") as f:
        row = list(csv.reader(f))[1]
    assert row[3] == "'@Bob" and row[4] == "'-sum"     # nothing starts with = + - @
    assert export._cell("\tx") == "'\tx" and export._cell("plain") == "plain" and export._cell("") == ""


def test_csv_with_a_surrogate_cell_is_written_not_raised(db, tmp_path):
    res = ExportResult(dest=str(tmp_path / "o"), kind="family")
    os.makedirs(res.dest)
    export._write_csv(res, [["a\udc80.jpg", "", "C:\\x\udcff", "", ""]], set())
    assert res.extras == ["photos.csv"] and not res.problems
    assert "a" in (tmp_path / "o" / "photos.csv").read_text(encoding="utf-8-sig")


# ---- round 3 -------------------------------------------------------------------------------------------------------
def test_photos_changed_since_the_scan_or_unreadable_then_are_left_out_of_both_exports(db, tmp_path):
    person = db.create_person("Anna")
    made = {}
    for name in ("ok", "size", "time", "error", "missing"):
        pid, path = _photo(db, tmp_path / "pics", f"{name}.jpg")
        _face(db, pid, person)
        made[name] = (pid, path)
    with open(made["size"][1], "ab") as f:
        f.write(b"edited")                                    # replaced or edited since the last scan
    st = made["time"][1].stat()
    os.utime(made["time"][1], (st.st_atime, st.st_mtime + 30))
    db.x("UPDATE photos SET error='OSError: broken' WHERE id=?", (made["error"][0],))
    os.remove(made["missing"][1])
    for run in (lambda: export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions()),
                lambda: export.export_family_tree(db, person, str(tmp_path / "t"))):
        res = run()
        assert res.written == 1 and res.skipped == 4
        assert dict(res.reasons) == {"changed since the last scan": 2, "couldn't be read at the last scan": 1,
                                     "file missing": 1}
        listed = {os.path.basename(p): why for p, why in res.problems}
        assert "scan first" in listed["size.jpg"] and "scan first" in listed["time.jpg"]
        assert "couldn't be read" in listed["error.jpg"] and "missing" in listed["missing.jpg"]
    assert [n for n in os.listdir(tmp_path / "t") if n.endswith(".jpg") and n != "portrait.jpg"] == ["Anna_undated_ok.jpg"]


def test_the_portrait_is_not_made_from_a_photo_changed_since_the_scan(db, tmp_path):
    person = db.create_person("Anna")
    pid, path = _photo(db, tmp_path / "pics", "a.jpg", size=(1500, 1000))
    face = _face(db, pid, person, (0.3, 0.3, 0.2, 0.3))
    db.set_cover(person, face)
    with open(path, "ab") as f:
        f.write(b"edited")
    res = export.export_family_tree(db, person, str(tmp_path / "t"))
    assert "portrait.jpg" not in os.listdir(tmp_path / "t")
    assert any("portrait.jpg" in why and "scan first" in why for _, why in res.problems)


def test_the_family_date_is_read_from_the_exif_when_it_is_exported(db, tmp_path):
    person = db.create_person("Anna")
    pid, path = _photo(db, tmp_path / "pics", "a.jpg", taken=datetime(2001, 2, 3, 4, 5, 6).timestamp())
    _face(db, pid, person)
    plain, _ = _photo(db, tmp_path / "pics", "b.jpg")       # no EXIF date at all
    _face(db, plain, person)
    # what the library says does not matter: the scan's file-time stand-in, or anything else
    db.x("UPDATE photos SET taken_at=? WHERE id=?", (datetime(2020, 1, 1).timestamp(), pid))
    db.x("UPDATE photos SET taken_at=mtime WHERE id=?", (plain,))
    res = export.export_family_tree(db, person, str(tmp_path / "t"))
    assert res.written == 2
    names = _files(tmp_path / "t", ".jpg")
    assert "Anna_2001-02-03_a.jpg" in names and "Anna_undated_b.jpg" in names
    with open(tmp_path / "t" / "photos.csv", encoding="utf-8-sig", newline="") as f:
        rows = {r[0]: r for r in csv.reader(f)}
    assert rows["Anna_2001-02-03_a.jpg"][1] == "2001-02-03 04:05:06" and rows["Anna_undated_b.jpg"][1] == ""
    assert imaging.read_taken_at(str(tmp_path / "nothing.jpg")) is None


def test_export_temp_files_are_random_and_only_ours_are_removed(db, tmp_path, monkeypatch):
    person, made = _anna(db, tmp_path, 1)
    out = tmp_path / "o"
    out.mkdir()
    theirs = out / ".Anna_0001.jpg.rulz-part"     # the fixed name older versions used: not ours to remove
    theirs.write_bytes(b"someone else's")
    monkeypatch.setattr(export, "_save_jpeg", lambda im, dest: (_ for _ in ()).throw(OSError(28, "disk full")))
    res = export.export_training_set(db, person, str(out), TrainingOptions())
    assert res.written == 0 and res.reasons["not written"] == 1
    assert sorted(os.listdir(out)) == [theirs.name] and theirs.read_bytes() == b"someone else's"
    made_temps = []
    real = export.transfer.tempfile.mkstemp
    monkeypatch.setattr(export.transfer.tempfile, "mkstemp", lambda **kw: made_temps.append(kw) or real(**kw))
    monkeypatch.setattr(export, "_save_jpeg", lambda im, dest: im.save(dest, "JPEG"))
    res = export.export_training_set(db, person, str(out), TrainingOptions())
    assert res.written == 1 and made_temps and made_temps[0]["dir"] == str(out)
    assert sorted(os.listdir(out)) == [theirs.name, "Anna_0001.jpg"]


def test_an_export_stops_when_its_folder_is_added_to_the_library(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    out = tmp_path / "out"
    calls = []

    def progress(n, total, msg):
        calls.append(n)
        if len(calls) == 2:   # while the second photo is written the user adds a folder that holds the export
            db.add_folder(str(tmp_path / "out"))

    res = export.export_training_set(db, person, str(out), TrainingOptions(), progress=progress)
    assert res.stopped and any(export.ADDED == why for _, why in res.problems)
    written = _files(out, ".jpg")
    assert len(written) == res.written == 2   # the third photo is not written
    db.x("DELETE FROM folders WHERE path=?", (str(out),))
    tree = tmp_path / "tree"
    calls.clear()

    def progress2(n, total, msg):
        calls.append(n)
        if len(calls) == 2:
            db.add_folder(str(tree))

    res = export.export_family_tree(db, person, str(tree), progress=progress2)
    assert res.stopped and any(export.ADDED == why for _, why in res.problems)
    names = os.listdir(tree)
    assert "portrait.jpg" not in names and "photos.csv" not in names and len(names) == res.written == 2


def test_the_family_export_reads_the_library_once_at_the_start(db, tmp_path):
    person, (p1, f1), (p2, f2), face1 = _tree(db, tmp_path)
    bob = db.one("SELECT id FROM people WHERE name='Bob'")[0]
    p3, _ = _photo(db, tmp_path / "pics", "c.jpg", size=(1500, 1000))
    _face(db, p3, person, (0.3, 0.3, 0.2, 0.3))
    _face(db, p3, bob, (0.7, 0.3, 0.1, 0.2))

    def progress(n, total, msg):
        if n == 1:   # while the files are copied: a rename, a new album, a new photo of her
            db.rename_person(bob, "Robert")
            db.add_to_album(db.create_album("Later"), [p1, p3])
            new, _ = _photo(db, tmp_path / "pics", "d.jpg", size=(1500, 1000))
            _face(db, new, person, (0.3, 0.3, 0.2, 0.3))

    res = export.export_family_tree(db, person, str(tmp_path / "tree"), progress=progress)
    assert res.written == 3 and res.total == 3
    with open(tmp_path / "tree" / "photos.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))[1:]
    assert len(rows) == 3
    assert [r[3] for r in rows if r[3]] == ["Bob", "Bob"]        # the names as they were when it started
    assert all("Later" not in r[4] for r in rows)


def test_whole_photo_uses_the_biggest_face_that_is_big_enough_and_the_count_agrees(db, tmp_path):
    person = db.create_person("Anna")
    pid, _ = _photo(db, tmp_path / "pics", "a.jpg", size=(2000, 2000))
    _face(db, pid, person, (0.1, 0.1, 0.07, 0.01))   # 140 px wide, small area: big enough
    _face(db, pid, person, (0.5, 0.5, 0.06, 0.06))   # bigger area, but 120 px: too small
    n = export.count_training_faces(db, person, crop="photo")
    res = export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions(crop="photo"))
    assert n == res.written == 1 and res.skipped == 0
    pid2, _ = _photo(db, tmp_path / "pics", "b.jpg", size=(2000, 2000))
    _face(db, pid2, person, (0.5, 0.5, 0.03, 0.03))  # none big enough: counted out, skipped once
    n = export.count_training_faces(db, person, crop="photo")
    res = export.export_training_set(db, person, str(tmp_path / "o2"), TrainingOptions(crop="photo"))
    assert n == res.written == 1 and res.reasons["too small"] == 1


def test_the_count_leaves_out_photos_that_could_not_be_read(db, tmp_path):
    person, made = _anna(db, tmp_path, 3)
    db.x("UPDATE photos SET error='x' WHERE id=?", (made[0][0],))
    n = export.count_training_faces(db, person)
    assert n == export.export_training_set(db, person, str(tmp_path / "o"), TrainingOptions()).written == 2


def test_transparent_palette_and_alpha_pictures_with_a_profile_end_up_on_white(tmp_path, monkeypatch):
    from PIL import ImageCms

    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    # treat the sRGB profile as another one, so the conversion really runs
    monkeypatch.setattr(ImageCms, "getProfileDescription", lambda p: "Display P3")
    pal = Image.new("P", (8, 8), 0)
    pal.putpalette([255, 0, 0] + [0, 0, 0] * 255)
    pal.info["transparency"] = 0                                   # all of it transparent
    pal.save(tmp_path / "p.png", icc_profile=prof, transparency=0)
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(tmp_path / "a.png", icc_profile=prof)
    Image.new("LA", (8, 8), (0, 0)).save(tmp_path / "la.png", icc_profile=prof)
    seen = []
    real = ImageCms.profileToProfile
    monkeypatch.setattr(ImageCms, "profileToProfile",
                        lambda im, *a, **k: seen.append((im.mode, k.get("outputMode"))) or real(im, *a, **k))
    for name in ("p.png", "a.png", "la.png"):
        li = imaging.load(str(tmp_path / name), 64, srgb=True)
        assert li.image.mode == "RGB" and li.image.getpixel((3, 3)) == (255, 255, 255), name
    assert seen == [("RGBA", "RGBA"), ("RGBA", "RGBA"), ("L", "RGB")]
    li = imaging.load(str(tmp_path / "p.png"), 64)              # without srgb (the scan): no profile step at all
    assert seen == [("RGBA", "RGBA"), ("RGBA", "RGBA"), ("L", "RGB")] and li.image.getpixel((3, 3)) == (255, 255, 255)
