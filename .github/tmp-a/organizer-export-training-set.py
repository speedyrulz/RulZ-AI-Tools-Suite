"""Image Organizer: Export > training set (face and shoulders, 1024 px, the defaults) of a person in 24 photos of
12 megapixels. Usage: <python with the app's packages> this.py <checkout root>"""
import hashlib, json, os, shutil, statistics, sys, tempfile, time

PHOTOS, W, H = 24, 4000, 3000


def main():
    root = sys.argv[1]
    with tempfile.TemporaryDirectory() as home:
        os.environ["RULZ_DATA_DIR"] = os.path.join(home, "data")
        os.makedirs(os.environ["RULZ_DATA_DIR"])
        sys.path.insert(0, os.path.join(root, "apps", "RulZ-Image-Organizer"))
        import numpy as np
        from PIL import Image
        from rulz import export
        from rulz.db import Database
        r = np.random.default_rng(4)
        pics = os.path.join(home, "pics")
        os.makedirs(pics)
        paths = []
        for n in range(PHOTOS):
            p = os.path.join(pics, f"{n:03d}.jpg")
            if n < 6:  # smooth shapes and a little noise, as a photo
                img = Image.fromarray(r.integers(0, 256, (H // 100, W // 100, 3), np.uint8))
                img = np.asarray(img.resize((W, H), Image.Resampling.BICUBIC)).astype(np.int16)
                img = np.clip(img + r.normal(0, 5, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(p, quality=92)
            else:
                shutil.copyfile(paths[n % 6], p)
            paths.append(p)
        db = Database(os.path.join(home, "data", "library.db"))
        with db.transaction():
            pid = db.create_person("One")
            db.conn.execute("INSERT INTO folders(id, path, added_at) VALUES(1, ?, 0)", (pics,))
            for n, p in enumerate(paths):
                st = os.stat(p)
                db.conn.execute("INSERT INTO photos(id, folder_id, path, size, mtime, width, height, taken_at, faces_done) "
                                "VALUES(?,1,?,?,?,?,?,?,1)", (n + 1, p, st.st_size, st.st_mtime, W, H, n))
                db.conn.execute("INSERT INTO faces(photo_id, x, y, w, h, score, person_id, assigned_by) "
                                "VALUES(?,?,.3,.12,.2,.9,?,'user')", (n + 1, .2 + n / 60, pid))

        def once(n):
            out = os.path.join(home, f"out{n}")
            w, c = time.perf_counter(), time.process_time()
            res = export.export_training_set(db, pid, out, export.TrainingOptions())
            w, c = time.perf_counter() - w, time.process_time() - c
            h = hashlib.sha256()
            for name in sorted(os.listdir(out)):
                with open(os.path.join(out, name), "rb") as f:
                    h.update(name.encode() + f.read())
            shutil.rmtree(out)
            return w, c, f"{res.written} written, {h.hexdigest()[:16]}"

        start, runs = time.perf_counter(), [once(0)]
        while len(runs) < 6 and (len(runs) < 3 or time.perf_counter() - start < 45):  # the old code is slow
            runs.append(once(len(runs)))
        runs = runs[1:]  # the first is the warm-up
        assert len({x[2] for x in runs}) == 1
        print(json.dumps({"id": "organizer-export-training-set",
                          "metric": f"seconds, training set of {PHOTOS} photos of {W}x{H}",
                          "value": round(statistics.median(x[0] for x in runs), 2),
                          "runs": [round(x[0], 2) for x in runs], "cpu": [round(x[1], 2) for x in runs],
                          "check": runs[0][2]}))
        db.close()


if __name__ == "__main__":
    main()
