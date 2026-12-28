"""Image Organizer: "Split a person" (split_person_clusters) for a person with 4,500 faces, while half the processor
cores have other work, as during a scan. Usage: <python with the app's packages> this.py <checkout root> [idle]"""
import hashlib, json, multiprocessing as mp, os, statistics, sys, tempfile, time

FACES = 4500


def busy():
    while True:
        sum(range(10000))


def main():
    root, idle = sys.argv[1], "idle" in sys.argv[2:]
    with tempfile.TemporaryDirectory() as home:
        os.environ["RULZ_DATA_DIR"] = home
        sys.path.insert(0, os.path.join(root, "apps", "RulZ-Image-Organizer"))
        import numpy as np
        from rulz import clustering
        from rulz.db import Database
        r = np.random.default_rng(5)
        base = r.normal(size=128)
        looks = base + r.normal(size=(6, 128)) * .8  # one person's six looks (ages, light, glasses)
        vecs = looks[r.integers(0, 6, FACES)] + r.normal(size=(FACES, 128)) * .9
        vecs = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float32)
        db = Database(os.path.join(home, "library.db"))
        with db.transaction():
            pid = db.create_person("One")
            db.conn.execute("INSERT INTO folders(id, path, added_at) VALUES(1, '/p', 0)")
            db.conn.executemany("INSERT INTO photos(id, folder_id, path, size, mtime) VALUES(?,1,?,1,0)",
                                [(n + 1, f"/p/{n}.jpg") for n in range(FACES)])
            db.conn.executemany(
                "INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, assigned_by) "
                "VALUES(?,.1,.1,.1,.1,.9,?,?,'auto')", [(n + 1, v.tobytes(), pid) for n, v in enumerate(vecs)])

        def once():
            clustering._last_tree = None  # the window asks for someone else each time
            w, c = time.perf_counter(), time.process_time()
            view = clustering.split_person_clusters(db, pid)
            return time.perf_counter() - w, time.process_time() - c, view

        others = [] if idle else [mp.get_context("spawn").Process(target=busy, daemon=True)
                                  for _ in range(max(1, (os.cpu_count() or 4) // 2))]  # as many as a scan keeps busy
        for p in others:
            p.start()
        time.sleep(0 if idle else 1.5)
        runs, start = [], time.perf_counter()
        while len(runs) < 6 and (not runs or time.perf_counter() - start < 40):  # the old code takes too long for 6
            runs.append(once())
        for p in others:
            p.kill()
        if len(runs) > 3:
            runs = runs[1:]  # the warm-up
        view = runs[-1][2]
        shown = (view.step, view.steps, sorted(sorted(c) for c in view.clusters), sorted(view.unsure))
        print(json.dumps({
            "id": "organizer-split-person-busy", "metric": f"seconds, split a person with {FACES} faces, "
            + ("nothing else running" if idle else "half the cores busy with other work"),
            "value": round(statistics.median(x[0] for x in runs), 3), "runs": [round(x[0], 3) for x in runs],
            "cpu": [round(x[1], 3) for x in runs],
            "check": f"{view.steps} steps, groups {[len(c) for c in view.clusters]}, "
                     + hashlib.sha256(repr(shown).encode()).hexdigest()[:16]}))
        db.close()


if __name__ == "__main__":
    main()
