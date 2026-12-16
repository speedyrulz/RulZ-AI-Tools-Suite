"""The SCHEMA of older releases, as they made a new library (from git history), for the 1.10.0 id upgrade tests."""

# de6b287b
ORIGINAL = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1    -- 0: added before attributes existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
"""

# 7074ebcf
V1_8_0 = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
"""

# b17ae3b2
V1_9_0 = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    favorite INTEGER NOT NULL DEFAULT 0      -- 1: the user marked it as a favourite
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
-- "People together": the other faces in a photo, read from the index alone (no face rows).
CREATE INDEX IF NOT EXISTS ix_faces_photo_ignored_person ON faces(photo_id, ignored, person_id);
-- Albums. Deleting an album, or a photo, only removes the link: never a photo file.
CREATE TABLE IF NOT EXISTS albums(
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS album_photos(
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at REAL,
    PRIMARY KEY(album_id, photo_id)
);
CREATE INDEX IF NOT EXISTS ix_album_photos_photo ON album_photos(photo_id);
"""

# 1f74fd3d (with the index its migrations add)
V1_10_0 = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
-- AUTOINCREMENT on photos, people, faces and albums (1.10.0): a deleted row's id is never handed to a new row,
-- so an undo can't mistake a new row for the one it logged. Older libraries are rebuilt once (upgrade_ids).
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    favorite INTEGER NOT NULL DEFAULT 0      -- 1: the user marked it as a favourite
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
-- "People together": the other faces in a photo, read from the index alone (no face rows).
CREATE INDEX IF NOT EXISTS ix_faces_photo_ignored_person ON faces(photo_id, ignored, person_id);
-- Albums. Deleting an album, or a photo, only removes the link: never a photo file.
CREATE TABLE IF NOT EXISTS albums(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS album_photos(
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at REAL,
    PRIMARY KEY(album_id, photo_id)
);
CREATE INDEX IF NOT EXISTS ix_album_photos_photo ON album_photos(photo_id);
-- Undo history (see undo.py): the user's last 50 steps. Values are untyped, so BLOBs and REALs stay exact.
CREATE TABLE IF NOT EXISTS undo_steps(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- never reused: a step's set-aside crop files are named by it
    label TEXT,
    at REAL,
    app_version TEXT
);
CREATE TABLE IF NOT EXISTS undo_changes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- the order the changes were made in
    step_id INTEGER NOT NULL,
    tbl TEXT NOT NULL,
    op TEXT NOT NULL,                        -- 'I' insert, 'U' update, 'D' delete
    k1, k2,                                  -- the row's key: id, or the two columns of a link table
    fp,                                      -- a face added or removed: its photo's fingerprint then
    pdone                                    -- ... and its photo's faces_done then (0: being read again)
);
CREATE INDEX IF NOT EXISTS ix_undo_changes_step ON undo_changes(step_id);
CREATE TABLE IF NOT EXISTS undo_values(
    change_id INTEGER NOT NULL,
    col TEXT NOT NULL,
    old, new,                                -- insert: new only; delete: old only (the whole row)
    PRIMARY KEY(change_id, col)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_photos_favorite ON photos(favorite) WHERE favorite=1;
"""

# 1.11.0: the last release before duplicates (photos without hashes, position or meta_done; no guards table).
V1_11_0 = """CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
-- AUTOINCREMENT on photos, people, faces and albums (1.10.0): a deleted row's id is never handed to a new row,
-- so an undo can't mistake a new row for the one it logged. Older libraries are rebuilt once (upgrade_ids).
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    favorite INTEGER NOT NULL DEFAULT 0      -- 1: the user marked it as a favourite
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
-- "People together": the other faces in a photo, read from the index alone (no face rows).
CREATE INDEX IF NOT EXISTS ix_faces_photo_ignored_person ON faces(photo_id, ignored, person_id);
-- Albums. Deleting an album, or a photo, only removes the link: never a photo file.
CREATE TABLE IF NOT EXISTS albums(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS album_photos(
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at REAL,
    PRIMARY KEY(album_id, photo_id)
);
CREATE INDEX IF NOT EXISTS ix_album_photos_photo ON album_photos(photo_id);
-- XMP sidecars (see xmp.py): the SHA-256 of the exact bytes RulZ last wrote at each sidecar path. A sidecar is only
-- ever replaced while it still hashes to this; no foreign key: the photo can go, the file stays.
CREATE TABLE IF NOT EXISTS xmp_written(
    path TEXT PRIMARY KEY COLLATE NOCASE,
    sha256 TEXT NOT NULL,
    written_at REAL
);
-- Undo history (see undo.py): the user's last 50 steps. Values are untyped, so BLOBs and REALs stay exact.
CREATE TABLE IF NOT EXISTS undo_steps(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- never reused: a step's set-aside crop files are named by it
    label TEXT,
    at REAL,
    app_version TEXT
);
CREATE TABLE IF NOT EXISTS undo_changes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- the order the changes were made in
    step_id INTEGER NOT NULL,
    tbl TEXT NOT NULL,
    op TEXT NOT NULL,                        -- 'I' insert, 'U' update, 'D' delete
    k1, k2,                                  -- the row's key: id, or the two columns of a link table
    fp,                                      -- a face added or removed: its photo's fingerprint then
    pdone                                    -- ... and its photo's faces_done then (0: being read again)
);
CREATE INDEX IF NOT EXISTS ix_undo_changes_step ON undo_changes(step_id);
CREATE TABLE IF NOT EXISTS undo_values(
    change_id INTEGER NOT NULL,
    col TEXT NOT NULL,
    old, new,                                -- insert: new only; delete: old only (the whole row)
    PRIMARY KEY(change_id, col)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_photos_favorite ON photos(favorite) WHERE favorite=1;
"""

# 916b9154
V1_14_0 = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
-- AUTOINCREMENT on photos, people, faces and albums (1.10.0): a deleted row's id is never handed to a new row,
-- so an undo can't mistake a new row for the one it logged. Older libraries are rebuilt once (upgrade_ids).
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    favorite INTEGER NOT NULL DEFAULT 0,     -- 1: the user marked it as a favourite
    phash INTEGER, dhash INTEGER,            -- what the picture looks like (imaging.look_hashes); NULL: too plain
    lat REAL, lon REAL,                      -- where it was taken, from its EXIF
    meta_done INTEGER NOT NULL DEFAULT 0     -- 0: the four above weren't read from this file yet
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
-- "People together": the other faces in a photo, read from the index alone (no face rows).
CREATE INDEX IF NOT EXISTS ix_faces_photo_ignored_person ON faces(photo_id, ignored, person_id);
-- Albums. Deleting an album, or a photo, only removes the link: never a photo file.
CREATE TABLE IF NOT EXISTS albums(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS album_photos(
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at REAL,
    PRIMARY KEY(album_id, photo_id)
);
CREATE INDEX IF NOT EXISTS ix_album_photos_photo ON album_photos(photo_id);
-- XMP sidecars (see xmp.py): the SHA-256 of the exact bytes RulZ last wrote at each sidecar path. A sidecar is only
-- ever replaced while it still hashes to this; no foreign key: the photo can go, the file stays.
CREATE TABLE IF NOT EXISTS xmp_written(
    path TEXT PRIMARY KEY COLLATE NOCASE,
    sha256 TEXT NOT NULL,
    written_at REAL
);
-- Photos on their way to the Recycle Bin (see recycle.py): the second name each one has until it is safely there.
-- No foreign keys: the row must outlive the photo's.
CREATE TABLE IF NOT EXISTS recycle_guards(
    id INTEGER PRIMARY KEY,
    guard_path TEXT NOT NULL,
    original_path TEXT NOT NULL,
    photo_id INTEGER,
    keeper_id INTEGER,
    state INTEGER NOT NULL DEFAULT 0,        -- 1: in the bin and the library is updated, only the guard is left
    at REAL
);
-- "Not duplicates": pairs of photos (a < b) that are never shown together again (see duplicates.py).
CREATE TABLE IF NOT EXISTS dup_dismissed(
    a INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    b INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY(a, b),
    CHECK(a < b)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_dup_dismissed_b ON dup_dismissed(b);
-- Undo history (see undo.py): the user's last 50 steps. Values are untyped, so BLOBs and REALs stay exact.
CREATE TABLE IF NOT EXISTS undo_steps(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- never reused: a step's set-aside crop files are named by it
    label TEXT,
    at REAL,
    app_version TEXT
);
CREATE TABLE IF NOT EXISTS undo_changes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- the order the changes were made in
    step_id INTEGER NOT NULL,
    tbl TEXT NOT NULL,
    op TEXT NOT NULL,                        -- 'I' insert, 'U' update, 'D' delete
    k1, k2,                                  -- the row's key: id, or the two columns of a link table
    fp,                                      -- a face added or removed: its photo's fingerprint then
    pdone                                    -- ... and its photo's faces_done then (0: being read again)
);
CREATE INDEX IF NOT EXISTS ix_undo_changes_step ON undo_changes(step_id);
CREATE TABLE IF NOT EXISTS undo_values(
    change_id INTEGER NOT NULL,
    col TEXT NOT NULL,
    old, new,                                -- insert: new only; delete: old only (the whole row)
    PRIMARY KEY(change_id, col)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_photos_favorite ON photos(favorite) WHERE favorite=1;
"""
