"""RulZ Training Captioner: a bulk edit of many captions, its undo and its redo, in the real main window.
usage: python captioner-save-side-by-side.py <checkout root> [captions] [ms]
ms: a slower disk, pretended: every fsync takes this many milliseconds more (0: this machine's disk as it is)."""
import gc, hashlib, json, os, shutil, statistics, sys, tempfile, time

root, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600
SLOW = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0
base = tempfile.mkdtemp(prefix="save-", dir=os.environ.get("BENCH_DIR") or None)
os.environ.update(QT_QPA_PLATFORM="offscreen", QT_LOGGING_RULES="*=false", RULZ_CAPTIONER_DIR=base + "/cfg", RULZ_EVENTS_DIR="",
                  RULZ_SEND_DIR="", RULZ_VAST_MACHINES_FILE=base + "/m.json")
os.makedirs(base + "/cfg")
with open(base + "/cfg/settings.json", "w") as f:
    f.write('{"theme":"dark","ui":"new"}')
sys.path.insert(0, root + "/apps/Rulz-Training-Captioner")
os.chdir(sys.path[0])
if SLOW:
    fsync = os.fsync
    os.fsync = lambda fd: (time.sleep(SLOW), fsync(fd))[1]
try:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication, QMessageBox
    from captioner import main_window, theme
    app = QApplication([])
    theme.set_look(True, 90)
    theme.apply(app, "dark")
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Yes)
    d = base + "/imgs"
    os.makedirs(d)
    img = QImage(64, 64, QImage.Format_RGB32)
    img.fill(0x336699)
    img.save(d + "/00000.png")
    for i in range(1, N):
        os.link(d + "/00000.png", f"{d}/{i:05}.png")
    for i in range(N):
        if i % 5:  # every fifth image has no caption file yet
            with open(f"{d}/{i:05}.txt", "w") as f:
                f.write(f"a photo of a woman in the street, number {i}, soft light, " * 4)
    w = main_window.MainWindow()
    w.resize(1600, 1000)
    w.show()
    w._add([d], True)
    end = time.monotonic() + 60
    while (len(w.model.items) < N or w.model._review_timer.isActive() or w.model.pending) and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.002)
    assert len(w.model.items) == N, len(w.model.items)
    sha = hashlib.sha256()

    def files():
        for i in range(N):
            p = f"{d}/{i:05}.txt"
            sha.update(open(p, "rb").read() if os.path.exists(p) else b"-")

    def timed(what):
        gc.collect()
        getattr(os, "sync", lambda: None)()
        t, c = time.perf_counter(), time.process_time()
        r = what()
        return time.perf_counter() - t, time.process_time() - c, r
    runs, cpu, parts = [], [], []
    for rep in range(6):  # the first one is the warm-up
        caps = [it["caption"] for it in w.model.items]
        out = [timed(lambda: w._apply_changes([(r, c + f" edit {rep}") for r, c in enumerate(caps)], "find and replace"))]
        files()
        for step in (w.undo, w.redo):
            out.append(timed(step))
            files()
            sha.update(w.statusBar().currentMessage().encode())
        sha.update(repr(out[0][2]).encode())
        sha.update(repr([(s["label"], len(s["changes"])) for s in w.model.history.undo]).encode())
        w.undo()
        if rep:
            runs.append(sum(o[0] for o in out))
            cpu.append(sum(o[1] for o in out))
            parts.append([o[0] for o in out])
    print(json.dumps({
        "cpus": os.cpu_count(),
        "id": "captioner-save-side-by-side", "metric": f"seconds to edit, undo and redo {N} captions" + (f", {SLOW * 1000:g} ms more per fsync (pretended)" if SLOW else ""),
        "value": round(statistics.median(runs), 3), "runs": [round(r, 3) for r in runs],
        "cpu_s": round(statistics.median(cpu), 3),
        "edit_undo_redo_s": [round(statistics.median(p[i] for p in parts), 3) for i in range(3)],
        "check": sha.hexdigest()[:16]}), flush=True)
finally:
    shutil.rmtree(base, ignore_errors=True)
os._exit(0)  # not part of what is measured: the window's teardown
