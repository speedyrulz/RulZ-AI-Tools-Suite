"""Image Preparer: seconds from "add 1,500 pictures and scroll to the end of the list" until every card on screen has
its thumbnail. Usage: <python with the app's packages> this.py <checkout root>"""
import hashlib, json, os, statistics, sys, tempfile, time

PICTURES, W, H = 1500, 1600, 1200


def main():
    root = sys.argv[1]
    with tempfile.TemporaryDirectory() as home:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        for name in ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
            os.environ[name] = home
        os.environ["RULZ_SEND_DIR"] = os.environ["RULZ_EVENTS_DIR"] = ""
        sys.path.insert(0, os.path.join(root, "apps", "RulZ-Image-Preparer"))
        import cv2
        import numpy as np
        from PySide6.QtCore import QEventLoop, QSettings, QTimer
        from PySide6.QtWidgets import QApplication
        app = QApplication([])
        from rulz import config
        settings = QSettings(os.path.join(home, "settings.ini"), QSettings.Format.IniFormat)
        config.settings = lambda: settings  # never the real registry
        from rulz.ui.main_window import MainWindow

        r = np.random.default_rng(3)
        files = []
        for n in range(10):  # smooth shapes and a little noise, as a photo
            small = r.integers(0, 256, (H // 50, W // 50, 3), np.uint8)
            img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
            img = np.clip(img.astype(np.int16) + r.normal(0, 5, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
            files.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        paths = []
        for n in range(PICTURES):
            p = os.path.join(home, f"{n:05d}.jpg")
            if n < 10:
                with open(p, "wb") as f:
                    f.write(files[n])
            else:
                os.link(paths[n % 10], p)
            paths.append(p)

        def pause(ms):
            loop = QEventLoop()
            QTimer.singleShot(ms, loop.quit)
            loop.exec()

        def once():
            win = MainWindow()
            win.resize(1500, 950)
            win.show()
            pause(100)
            start = time.perf_counter()
            win.add_paths(paths)
            bar = win.grid.verticalScrollBar()
            while bar.maximum() == 0:
                pause(5)
            bar.setValue(bar.maximum())
            pause(1)
            shown = win._on_screen(win.items)
            assert len(shown) >= 10 and win.items[-1] in shown
            while any(it.thumb is None for it in shown):
                pause(5)
            seconds = time.perf_counter() - start
            seen = hashlib.sha256(b"".join(it.thumb.tobytes() for it in shown)).hexdigest()[:16]
            win.close()
            win.deleteLater()
            pause(20)
            return seconds, f"{len(shown)} cards {seen}"

        start, runs = time.perf_counter(), [once()]
        while len(runs) < 6 and (len(runs) < 3 or time.perf_counter() - start < 40):  # the old code is slow
            runs.append(once())
        runs = runs[1:]  # the first is the warm-up
        checks = {x[1] for x in runs}
        assert len(checks) == 1, checks
        print(json.dumps({"id": "preparer-thumbs-on-screen-first",
                          "metric": f"seconds until the cards on screen are filled, {PICTURES} pictures of {W}x{H} added, "
                                    "scrolled to the end", "value": round(statistics.median(x[0] for x in runs), 3),
                          "runs": [round(x[0], 3) for x in runs], "check": checks.pop()}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
