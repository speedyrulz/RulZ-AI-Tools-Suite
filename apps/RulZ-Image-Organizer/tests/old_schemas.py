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
