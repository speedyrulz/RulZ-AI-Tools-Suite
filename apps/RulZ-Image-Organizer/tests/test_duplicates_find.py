"""Finding identical and look-alike photos (rulz/duplicates.py, the hashes in rulz/imaging.py)."""
import os
import random
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from rulz import duplicates, imaging, recycle
from rulz.duplicates import ALIKE, IDENTICAL, Request, find
from rulz.faces import DetectedFace, FaceAttrs


# ---- pictures ----------------------------------------------------------------------------------------------------
def scene(seed, shift=0, size=(1200, 900)):
    """A drawn "photo": a lit background, things in it, and someone standing ``shift`` pixels further right."""
    w, h = size
    r, n = random.Random(seed), np.random.default_rng(seed)
    top, low = (np.array([r.randint(20, 235) for _ in range(3)], float) for _ in range(2))
    y = np.linspace(0, 1, h)[:, None, None]
    a = np.broadcast_to(top * (1 - y) + low * y, (h, w, 3)).copy()
    light = Image.fromarray((n.random((12, 16)) * 255).astype("uint8")).resize(size, Image.Resampling.BICUBIC)
    a += (np.asarray(light, float)[:, :, None] - 128) * .35
    im = Image.fromarray(a.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for _ in range(r.randint(4, 10)):
        x, yy, s = r.randint(0, w), r.randint(0, h), r.randint(60, 300)
        box = [x - s, yy - s, x + s * r.uniform(.3, 1), yy + s * r.uniform(.3, 1)]
        (d.ellipse if r.random() < .5 else d.rectangle)(box, fill=tuple(r.randint(0, 255) for _ in range(3)))
    sx, sy = int(w * .3) + shift, int(h * .35)
    d.ellipse([sx, sy, sx + 110, sy + 140], fill=(225, 180, 150))
    d.rectangle([sx - 60, sy + 140, sx + 170, h], fill=(40, 60, 120))
    return im.filter(ImageFilter.GaussianBlur(1.2))


def page(seed, size=(1200, 900), dark=False):
    """A screenshot of text."""
    r, words = random.Random(seed), "the of and to in is you that it he was for on are as with his they at be".split()
    im = Image.new("RGB", size, (30, 30, 30) if dark else (255, 255, 255))
    d, font = ImageDraw.Draw(im), ImageFont.load_default(20)
    for y in range(30, size[1] - 30, 28):
        if r.random() > .15:
            d.text((40, y), " ".join(r.choice(words) for _ in range(r.randint(4, 20))), font=font,
                   fill=(220,) * 3 if dark else (20, 20, 20))
    return im


def _jpeg(im, path, quality=90):
    im.save(path, "JPEG", quality=quality)
    return path


def _alike(a, b):
    (p1, d1), (p2, d2) = a, b
    if None in (p1, p2):
        return False
    return (bin((p1 ^ p2) & (2 ** 64 - 1)).count("1") <= duplicates.PHASH_BITS
            and bin((d1 ^ d2) & (2 ** 64 - 1)).count("1") <= duplicates.DHASH_BITS)


# ---- the hashes and their limits ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def scenes():
    return [scene(i) for i in range(24)]


def test_resized_recompressed_and_brighter_copies_look_alike(scenes, tmp_path):
    missed = []
    for n, im in enumerate(scenes):
        w, h = im.size
        h0 = imaging.look_hashes(im)
        copies = {"half": im.resize((w // 2, h // 2)), "quarter": im.resize((w // 4, h // 4)),
                  "bright": ImageEnhance.Brightness(im).enhance(1.08), "dark": ImageEnhance.Brightness(im).enhance(.92),
                  "contrast": ImageEnhance.Contrast(im).enhance(1.08)}
        for q in (30, 60):
            copies[f"q{q}"] = imaging.load(str(_jpeg(im, tmp_path / "c.jpg", q)), 1600).image
        missed += [(n, k) for k, c in copies.items() if not _alike(h0, imaging.look_hashes(c))]
    assert len(missed) <= 2, missed  # of 168


def test_different_pictures_and_pages_of_text_dont(scenes):
    for pics in (scenes, [page(i) for i in range(12)] + [page(i + 50, dark=True) for i in range(8)]):
        hashes = [imaging.look_hashes(p) for p in pics]
        assert not [(i, j) for i in range(len(pics)) for j in range(i) if _alike(hashes[i], hashes[j])]


def test_burst_frames_with_a_clearly_moved_subject_dont(scenes):
    for n, im in enumerate(scenes):
        assert not _alike(imaging.look_hashes(im), imaging.look_hashes(scene(n, shift=160))), n


def test_plain_pictures_have_no_hash():
    y, x = np.mgrid[0:600, 0:800] / 600
    noise = np.random.default_rng(1).normal(0, 3, (600, 800))
    for sky in (np.full((600, 800), 130.), 100 + 90 * y, 60 + 60 * x + 50 * y, 80 + 90 * y * y):
        im = Image.fromarray((sky + noise).clip(0, 255).astype("uint8")).convert("RGB")
        assert imaging.look_hashes(im) == (None, None)


class _Engine:
    body = None

    def detect(self, bgr):
        return []


def test_hashes_fit_sqlite_and_both_routes_agree(db, scenes, tmp_path):
    from rulz import config, scanner

    for n in range(6):
        p = _jpeg(scenes[n].resize((4000, 3000)), tmp_path / f"{n}.jpg")  # decoded at a reduced scale
        meta = scanner._prepare({"path": str(p), "id": n + 1}, _Engine)[3]
        st = os.stat(p)
        assert scanner._read_meta(str(p), st.st_size, st.st_mtime)[0] == meta
        assert meta[:2] == imaging.look_hashes(imaging.load(str(p), config.DETECT_MAX_SIDE).image)
        assert all(-2 ** 63 <= v < 2 ** 63 for v in meta[:2])
        assert tuple(db.one("SELECT ?, typeof(?)", (meta[0], meta[0]))) == (meta[0], "integer")


def test_bit_counts_with_and_without_numpy_2():
    a = np.random.default_rng(3).integers(0, 2 ** 63, (5, 7), dtype=np.int64).view(np.uint64)
    want = [[bin(int(v)).count("1") for v in row] for row in a]
    assert duplicates._bits(a).tolist() == want and duplicates._bits_by_table(a).tolist() == want
    assert duplicates._bits_by_table(a[0]).tolist() == want[0]


# ---- a library of small files with given rows --------------------------------------------------------------------
def version(db, pid):
    return tuple(db.one("SELECT size, mtime, fp FROM photos WHERE id=?", (pid,)))


class Lib:
    """Photos whose rows say what the test wants (hashes, size in pixels), over small real files."""

    def __init__(self, db, folder):
        self.db, self.folder = db, folder
        folder.mkdir(parents=True, exist_ok=True)
        db.add_folder(str(folder))
        self.fid = db.folders()[0]["id"]

    def add(self, name, data=None, phash=0x0F0F, dhash=0, size=(400, 300), taken=None, mtime=1_600_000_000, **cols):
        p = self.folder / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(data if data is not None else name.encode() * 50)
        os.utime(p, (mtime, mtime))
        n = p.stat().st_size
        pid = self.db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, taken_at, faces_done, "
                        "phash, dhash, meta_done) VALUES(?,?,?,?,?,?,?,?,1,?,?,1)",
                        (self.fid, str(p), n, mtime, imaging.fingerprint(str(p), n), *size,
                         taken if taken is not None else mtime, phash, dhash)).lastrowid
        for c, v in cols.items():
            self.db.x(f"UPDATE photos SET {c}=? WHERE id=?", (v, pid))
        return pid

    def path(self, pid):
        return self.db.one("SELECT path FROM photos WHERE id=?", (pid,))[0]

    def req(self, removed, keeper, kind=IDENTICAL):
        return Request(removed, self.path(removed), version(self.db, removed), keeper, self.path(keeper),
                       version(self.db, keeper), kind)

    def ids(self):
        return {r[0] for r in self.db.q("SELECT id FROM photos")}


def add_face(db, pid, box, person=None, by=None, ignored=0, manual=0):
    from rulz import config

    emb = np.ones(128, np.float32) / np.sqrt(128)
    fid = db.insert_face(pid, DetectedFace(box, 0.9, emb, FaceAttrs()), manual=bool(manual))
    db.x("UPDATE faces SET person_id=?, assigned_by=?, ignored=? WHERE id=?", (person, by, ignored, fid))
    p = config.face_crop_path(fid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"crop")
    return fid


@pytest.fixture
def lib(db, tmp_path):
    return Lib(db, tmp_path / "photos")


def _groups(groups):
    return [[m.id for m in g.members] for g in groups]


SAME = b"same picture" * 100


def test_identical_files_are_found_by_what_is_in_them(db, lib):
    a, b = lib.add("a.jpg", SAME), lib.add("sub/renamed.jpg", SAME)
    lib.add("c.jpg", b"x" * len(SAME), phash=None)
    lib.add("e1.jpg", b""), lib.add("e2.jpg", b"")
    found = find(db)
    assert _groups(found.identical) == [[a, b]] and not found.alike  # copies of one file aren't listed twice
    assert found.identical[0].kind == IDENTICAL and found.pending == 0
    m = found.identical[0].members[0]
    assert (m.path, m.size, m.width, m.height, m.problem) == (lib.path(a), len(SAME), 400, 300, None)


def test_look_alikes_need_both_hashes_and_the_shape(db, lib):
    a = lib.add("a.jpg", size=(800, 600))
    b = lib.add("b.jpg", phash=0x0F0F ^ 0b1111, dhash=0b11111)                  # just close enough
    lib.add("far.jpg", phash=0x0F0F ^ 0b11111)
    lib.add("far2.jpg", dhash=0b111111)
    lib.add("wide.jpg", size=(420, 300))                                        # 5% wider
    c = lib.add("c.jpg", size=(408, 300))                                       # 2% wider
    lib.add("plain.jpg", phash=None, dhash=None)
    lib.add("negative.jpg", phash=-1, dhash=-1)
    found = find(db).alike
    assert len(found) == 1 and found[0].kind == ALIKE and {m.id for m in found[0].members} == {a, b, c}


def test_groups_are_disjoint_and_never_chained(db, lib):
    """a - b - c, each 4 bits from the next: b goes with a (the best one), c doesn't follow it."""
    a = lib.add("a.jpg", phash=0, size=(1600, 1200))
    b = lib.add("b.jpg", phash=0b1111, size=(800, 600))
    c = lib.add("c.jpg", phash=0b11111111, size=(400, 300))
    assert _groups(find(db).alike) == [[a, b]]
    d = lib.add("d.jpg", phash=0b11111111, size=(404, 303))
    assert sorted(_groups(find(db).alike)) == sorted([[a, b], [d, c]])


def test_held_photos_are_in_neither_list(db, lib):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    c = lib.add("c.jpg", size=(800, 600))
    assert _groups(find(db).identical) == [[a, b]] and _groups(find(db).alike) == [[c, a]]
    for n, pid in enumerate((a, c)):
        db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,0,0)",
             (f"g{n}", lib.path(pid), pid))
        found = find(db)
        assert not found.identical and _groups(found.alike) == ([[c, b]] if pid == a else [])
    db.x("UPDATE recycle_guards SET state=1")  # only the left-over guard: nothing is unsure
    assert _groups(find(db).identical) == [[a, b]] and _groups(find(db).alike) == [[c, a]]


def test_identical_files_are_one_photo_among_look_alikes(db, lib):
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 3), ("b", 1), ("c", 2)))
    big = lib.add("big.jpg", size=(800, 600))
    found = find(db)
    assert _groups(found.identical) == [[b, c, a]] and _groups(found.alike) == [[big, b]]  # the one to keep
    assert found.alike[0].members[1].version == version(db, b)
    db.set_favorite([a])
    found = find(db)
    assert _groups(found.identical) == [[a, b, c]] and _groups(found.alike) == [[big, a]]
    os.unlink(lib.path(a))  # it can't stand for the others any more
    assert _groups(find(db).alike) == [[big, b]]


def test_random_libraries_agree_with_a_plain_search(db, lib, monkeypatch):
    monkeypatch.setattr(duplicates, "_ROWS", 7)   # many block borders
    monkeypatch.setattr(duplicates, "_COLS", 31)
    r = random.Random(5)
    base = [(r.getrandbits(62), r.getrandbits(62)) for _ in range(12)]
    rows = {}
    for n in range(300):
        p, d = r.choice(base)
        for _ in range(r.randint(0, 4)):
            p ^= 1 << r.randrange(63)
        for _ in range(r.randint(0, 5)):
            d ^= 1 << r.randrange(63)
        w = r.randint(380, 420)
        rows[lib.add(f"{n:03}.jpg", phash=p, dhash=d, size=(w, 300))] = (p, d, w)
    groups = _groups(find(db).alike)
    grouped = [i for g in groups for i in g]
    assert len(set(grouped)) == len(grouped) and len(groups) > 12

    def near(a, b):
        (p, d, s), (q, e, t) = rows[a], rows[b]
        return bin(p ^ q).count("1") <= 4 and bin(d ^ e).count("1") <= 5 and max(s, t) / min(s, t) <= 1.03 + 1e-9

    assert all(near(g[0], i) for g in groups for i in g[1:])
    left = sorted(set(rows) - set(grouped))
    assert not [(a, b) for a in left for b in left if a < b and near(a, b)]  # nothing was missed


def test_which_photo_is_suggested_to_keep(db, lib):
    """Each photo added beats the ones before on the next more important point."""
    def first():
        return find(db).alike[0].members[0].id

    lib.add("long name.jpg", b"1" * 100, mtime=1000)
    steps = [("the shorter path", ("short.jpg", b"2" * 100), dict(mtime=1000)),
             ("the older file", ("older but long name.jpg", b"3" * 100), dict(mtime=900)),
             ("the bigger file", ("c.jpg", b"4" * 200), dict(mtime=2000)),
             ("a real date", ("d.jpg", b"5" * 50), dict(mtime=3000, taken=5000)),
             ("the user's work", ("e.jpg", b"6" * 50), dict(mtime=3000, favorite=1)),
             ("pixels", ("f.jpg", b"7" * 50), dict(mtime=3000, size=(404, 303)))]
    for why, args, kw in steps:
        assert lib.add(*args, **kw) == first(), why
    assert _groups(find(db).alike) == _groups(find(db).alike)


def test_named_drawn_faces_and_albums_count_as_work(db, lib):
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))

    def first():
        return _groups(find(db).identical)[0][0]

    assert first() == a
    add_face(db, b, (.1, .1, .2, .2), manual=1)
    assert first() == b
    db.add_to_album(db.create_album("x"), [c])
    add_face(db, c, (.1, .1, .2, .2), person=db.create_person("Mom"), by="user")
    assert first() == c


def test_photos_that_cant_be_relied_on_arent_offered(db, lib):
    ids = [lib.add(f"{n}.jpg", SAME) for n in range(7)]
    db.x("UPDATE photos SET error='bad' WHERE id=?", (ids[2],))
    db.x("UPDATE photos SET faces_done=0 WHERE id=?", (ids[3],))
    os.unlink(lib.path(ids[4]))
    os.utime(lib.path(ids[5]), (5, 5))
    os.unlink(lib.path(ids[6]))
    os.link(lib.path(ids[0]), lib.path(ids[6]))  # the same file under two names
    found = find(db)
    assert len(found.identical) == 1 and set(_groups(found.identical)[0]) == {ids[0], ids[1]}
    assert found.pending == 1
    db.x("UPDATE photos SET phash=NULL, dhash=NULL, meta_done=0")
    assert find(db).pending == 6  # the unreadable one isn't waited for


def test_a_folder_that_is_away_is_left_out(db, lib):
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    assert find(db).identical
    os.rename(lib.folder, lib.folder.with_name("away"))
    assert not find(db).identical


def test_not_duplicates_is_remembered(db, lib):
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in zip("abc", (1, 2, 3)))
    duplicates.dismiss(db, [c, a])
    assert [tuple(r) for r in db.q("SELECT a, b FROM dup_dismissed")] == [(a, c)]
    assert _groups(find(db).identical) == [[a, b]]  # c matches b, but a is in that group
    duplicates.dismiss(db, [a, b])
    assert _groups(find(db).identical) == [[b, c]]
    duplicates.dismiss(db, [a, b, c, 999])
    assert not find(db).identical
    db.delete_photos([a])
    assert [tuple(r) for r in db.q("SELECT a, b FROM dup_dismissed")] == [(b, c)]
    with pytest.raises(ValueError):
        duplicates.dismiss(db, list(range(duplicates.MAX_DISMISS + 1)))


def test_why_a_photo_cant_be_removed_is_told(db, lib, monkeypatch):
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    monkeypatch.setattr(recycle, "_read_volume", lambda root: recycle._Volume("it is on a network drive"))
    assert [m.problem for m in find(db).identical[0].members] == ["it is on a network drive"] * 2


def test_finding_can_be_cancelled(db, lib):
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    with pytest.raises(duplicates.Cancelled):
        find(db, lambda: True)


def fill(db, folder, count):
    """Rows of ``count`` different photos of one shape (no files)."""
    fid = db.x("INSERT INTO folders(path) VALUES(?)", (str(folder),)).lastrowid
    h = np.random.default_rng(1).integers(-2 ** 63, 2 ** 63 - 1, (count, 2), dtype=np.int64).tolist()
    with db.transaction():
        db.conn.executemany("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, faces_done, phash, "
                            "dhash, meta_done) VALUES(?,?,?,1,?,400,300,1,?,?,1)",
                            [(fid, str(folder / f"{i}.jpg"), i + 1, str(i), p, d) for i, (p, d) in enumerate(h)])


def test_finding_is_fast_enough(db, tmp_path):
    """20,000 photos of one shape (for 100,000 the comparing takes 25 times as long)."""
    fill(db, tmp_path, 20_000)
    t = time.perf_counter()
    found = find(db)
    took = time.perf_counter() - t
    print(f"[duplicates timing] 20,000 photos compared in {took:.2f} s")
    assert not found.alike and took < 20
