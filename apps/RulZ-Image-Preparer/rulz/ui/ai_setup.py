"""One-time setup for the AI features: installs Python packages, then downloads model files.

Best quality mode needs PyTorch and the FBCNN model; Auto crop needs PyTorch, Transformers and SAM 3.1; the Remove brush
needs onnxruntime and the big-LaMa model.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import re
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QProgressBar, QVBoxLayout,
)

from .. import ai_jpeg, ai_mask, config, remove


class _Download(QThread):
    """Downloads (url, destination, size, sha256 check) files one after another."""

    progress = Signal(int, int)  # bytes done, total
    failed = Signal(str)
    done = Signal()

    def __init__(self, files: list[tuple[str, Path, int, callable]]):
        super().__init__()
        self.files = files
        self._cancel = False

    def cancel(self):
        self._cancel = True

    # A read waits at most SOCKET_TIMEOUT seconds and the cancel flag is looked at between small reads, so
    # Cancel never waits long on a stalled connection. A connection that gives no bytes for STALL_LIMIT seconds
    # in total fails the download (as the old single 30 s timeout did); a dropped one is reopened and resumed.
    SOCKET_TIMEOUT = 5
    STALL_LIMIT = 30
    CHUNK = 1 << 16
    MAX_FAILS = 8  # attempts in a row that bring no new byte

    def run(self):
        total = sum(size for _, _, size, _ in self.files)
        base = 0  # bytes of the files finished before this one
        try:
            # A download cancelled a moment ago may still be ending (it lets go within SOCKET_TIMEOUT): it must
            # not write to the same .part file as this one, so wait for it first.
            for old in list(_orphans):
                if old is not self:
                    while not old.wait(200):
                        if self._cancel:
                            raise RuntimeError("Cancelled")
            for url, dest, size, check in self.files:
                part = dest.with_name(dest.name + ".part")
                self._fetch(url, part, size, base, total)
                if not check(part):
                    # Without this the next try would resume the same bad bytes and fail the same way.
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"{dest.name} didn't match the expected file (size/checksum)")
                part.replace(dest)
                base += size
            self.done.emit()
        except Exception as e:  # noqa: BLE001
            # The .part file stays (a cancel or a lost connection resumes from it next time); it is deleted
            # only when it is known to be bad.
            self.failed.emit(str(e))

    def _wait(self, seconds: float):
        """Sleep, but wake up for a cancel."""
        end = time.monotonic() + seconds
        while not self._cancel and time.monotonic() < end:
            time.sleep(0.05)

    def _fetch(self, url: str, part: Path, size: int, base: int, total: int):
        """Gets url into part (resuming a part already there) until it holds `size` bytes."""
        # Here, not at the top: only this one-time download needs them, and they took ~55 ms of every start.
        import http.client
        import urllib.error
        import urllib.request

        last_new_byte = time.monotonic()
        fails = 0
        restarts = 0
        last_emit = 0.0
        err = "connection lost"
        while True:
            if self._cancel:
                raise RuntimeError("Cancelled")
            have = part.stat().st_size if part.exists() else 0
            if have > size:  # not a part of this file
                part.unlink()
                have = 0
            if have == size:
                self.progress.emit(base + have, total)
                return
            self.progress.emit(base + have, total)
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            progressed = False
            try:
                with urllib.request.urlopen(req, timeout=self.SOCKET_TIMEOUT) as r:
                    if self._cancel:  # cancelled while waiting for the answer: don't touch the file
                        raise RuntimeError("Cancelled")
                    if have and r.status == 206:
                        m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range") or "")
                        if not m or int(m.group(1)) != have:  # not the bytes asked for
                            raise _Restart("The server sent the wrong part of the file")
                        mode = "ab"
                    else:  # 200: a fresh start, or the server ignored Range and sends it all again
                        mode, have = "wb", 0
                    with open(part, mode) as f:
                        # read1 returns what has arrived; read(n) would wait for all n bytes and, on a slow link, time out and
                        # throw away a part-filled chunk
                        while chunk := r.read1(self.CHUNK):
                            if self._cancel:
                                raise RuntimeError("Cancelled")
                            f.write(chunk)
                            have += len(chunk)
                            progressed = True
                            last_new_byte = time.monotonic()
                            if last_new_byte - last_emit > 0.1:
                                last_emit = last_new_byte
                                self.progress.emit(base + have, total)
                if have >= size:
                    self.progress.emit(base + have, total)
                    return
                err = "connection closed before the file was complete"
            except _Restart as e:
                part.unlink(missing_ok=True)
                restarts += 1
                if restarts > 3:
                    raise RuntimeError(str(e)) from None
                continue
            except urllib.error.HTTPError as e:
                if e.code == 416 and have < size:  # the bytes asked for don't exist: the part is bad
                    part.unlink(missing_ok=True)
                    restarts += 1
                    if restarts > 3:
                        raise RuntimeError("The server refused the download (HTTP 416)") from None
                    continue
                if e.code < 500 and e.code not in (408, 429):
                    raise RuntimeError(f"HTTP {e.code} {e.reason}") from None
                err = f"HTTP {e.code}"
            except (OSError, http.client.HTTPException) as e:
                err = str(e) or type(e).__name__
            # A dropped or stalled connection: try again from what is on disk, unless nothing has arrived for
            # too long or too many tries in a row brought nothing.
            fails = 0 if progressed else fails + 1
            if time.monotonic() - last_new_byte >= self.STALL_LIMIT:
                raise RuntimeError(f"No data for {self.STALL_LIMIT} s ({err})")
            if fails >= self.MAX_FAILS:
                raise RuntimeError(err)
            self._wait(0.5)


class _Restart(Exception):
    """The .part file can't be continued: delete it and ask for the whole file."""


# Downloads that Cancel left running (a connect that hasn't timed out yet); kept so Qt doesn't destroy a
# running thread, dropped when it ends.
_orphans: list[_Download] = []


def finish_downloads():
    """Before the app exits: wait for cancelled downloads still ending, so no running thread is destroyed. A read
    lets go within SOCKET_TIMEOUT; one that was checking a finished file's checksum ends once that is done."""
    orphans = list(_orphans)
    for dl in orphans:
        dl.cancel()
    for dl in orphans:
        dl.wait()


def _python_exe() -> str:
    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    return str(console if exe.name.lower() == "pythonw.exe" and console.exists() else exe)


def _torch_pin() -> list[str]:
    """The installed PyTorch as a requirement, so adding torchvision doesn't swap PyTorch for another build."""
    try:
        return [f"torch=={importlib.metadata.version('torch')}"]
    except importlib.metadata.PackageNotFoundError:
        return []


class _SetupDialog(QDialog):
    """Runs pip for whatever packages are missing, then downloads whatever model files are missing."""

    title = ""
    intro = ""
    packages_label = ""
    model_label = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.title)
        self.setMinimumWidth(540)
        self._proc: QProcess | None = None
        self._dl: _Download | None = None
        self._pip: list[list[str]] = []
        self._stopped = False

        intro = QLabel(self.intro + "\n\n" + "\n".join(f"• {s}" for s in self.steps()) +
                       "\n\nFiles are stored on this PC; nothing is uploaded.")
        intro.setWordWrap(True)
        self.status = QLabel(objectName="Muted")
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)  # hard to read on the red; the download's words give the MB
        self.bar.hide()
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(400)
        self.log.setMinimumHeight(140)
        self.log.hide()
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Set up")
        self.buttons.button(QDialogButtonBox.Ok).setProperty("primary", True)
        self.buttons.accepted.connect(self._start)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.addWidget(intro)
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        lay.addWidget(self.log)
        lay.addWidget(self.buttons)

    # ---- what each feature needs ------------------------------------------
    def steps(self) -> list[str]:
        raise NotImplementedError

    def packages_needed(self) -> bool:
        raise NotImplementedError

    def requirements(self) -> list[list[str]]:
        """pip install runs (their arguments) that add the missing packages, in order."""
        raise NotImplementedError

    def downloads(self) -> list[tuple[str, Path, int, callable]]:
        raise NotImplementedError

    # ---- steps -------------------------------------------------------------
    def _start(self):
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
        self._next()

    def _next(self):
        if self._stopped:
            return
        importlib.invalidate_caches()
        if self.packages_needed():
            if getattr(sys, "frozen", False):
                self._fail("These packages can't be added to the packaged app. Run it from source to use this.")
                return
            self._pip = self.requirements()
            self._install()
        elif self.downloads():
            self._download()
        else:
            self.accept()

    def _install(self):
        self.status.setText(f"Installing {self.packages_label}… (this can take several minutes)")
        self.bar.setRange(0, 0)
        self.bar.show()
        self.log.show()
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(
            lambda: self.log.appendPlainText(bytes(self._proc.readAllStandardOutput()).decode(errors="replace").rstrip())
        )
        self._proc.finished.connect(self._install_done)
        self._proc.errorOccurred.connect(self._install_error)
        self._proc.start(_python_exe(), ["-m", "pip", "install", "--progress-bar", "off", *self._pip.pop(0)])

    def _install_error(self, error):
        """Python itself could not be started (blocked, or gone): `finished` never comes then, and the window said
        "Installing…" for good. After any other error it does come."""
        if error != QProcess.FailedToStart or self._stopped or self._proc is None:
            return
        reason, self._proc = self._proc.errorString(), None
        self._fail(f"Installing {self.packages_label} failed: Python could not be started ({reason}).")

    def _install_done(self, code, _status):
        self._proc = None
        if self._stopped:
            return
        if code != 0:
            self._fail(f"Installing {self.packages_label} failed - see the messages above.")
            return
        if self._pip:
            self._install()
            return
        importlib.invalidate_caches()
        if self.packages_needed():  # pip succeeded but the packages still don't import
            self._fail(f"{self.packages_label} installed but can't be loaded. Restart the app and try again.")
            return
        self._next()

    def _download(self):
        files = self.downloads()
        try:
            for _, dest, _, _ in files:
                dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._fail(f"The folder for the AI model could not be made: {e.strerror or e}\n{dest.parent}")
            return
        self.status.setText(f"Downloading {self.model_label}…")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.show()
        self._dl = _Download(files)
        self._dl.progress.connect(self._dl_progress)
        self._dl.failed.connect(lambda msg: self._stopped or self._fail(f"Download failed: {msg}"))
        self._dl.done.connect(self._next)
        self._dl.start()

    def _dl_progress(self, got: int, total: int):
        self.bar.setValue(int(got * 100 / max(1, total)))
        self.status.setText(f"Downloading {self.model_label}… {got / 1e6:.0f} / {total / 1e6:.0f} MB")

    def _fail(self, msg: str):
        self.status.setText(msg)
        self.bar.hide()
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setText("Try again")
        ok.setEnabled(True)

    def reject(self):
        """Cancel, Esc and the window's close button all come here: stop pip or the download first, so
        nothing carries on hidden (and a later try doesn't race it for the same files)."""
        self._stopped = True  # a step that finishes right now mustn't start the next one
        if self._proc is not None:
            self._proc.kill()
            self._proc.waitForFinished(3000)
        if self._dl is not None and self._dl.isRunning():
            self._dl.cancel()
            # The thread looks at the flag between small reads, but a read on a stalled connection can take up
            # to its socket timeout: don't hold the window for that, let the thread end by itself.
            if not self._dl.wait(1500):
                dl = self._dl
                for sig in (dl.progress, dl.failed, dl.done):
                    sig.disconnect()
                _orphans.append(dl)
                dl.finished.connect(lambda: _orphans.remove(dl) if dl in _orphans else None)
                if dl.isFinished() and dl in _orphans:  # it ended before the line above: nothing will remove it
                    _orphans.remove(dl)
        super().reject()

    def done(self, r):
        # The download's last signal came from inside its run(): it must have ended before this window, which holds
        # it, is deleted (see _set_up). One that Cancel left running is held by _orphans instead.
        if self._dl is not None and self._dl not in _orphans:
            self._dl.wait()
        super().done(r)


def _set_up(dialog: type[_SetupDialog], parent) -> bool:
    """Run a setup window; True when it finished. Deleted afterwards: it is the main window's child, and each one
    opened (also a cancelled one) stayed in memory until the app closed."""
    dlg = dialog(parent)
    try:
        return dlg.exec() == QDialog.Accepted
    finally:
        dlg.deleteLater()


class AISetupDialog(_SetupDialog):
    title = "Set up Best quality mode"
    intro = ("Best quality mode removes JPEG damage with an AI model (FBCNN, Apache-2.0) that runs on "
             "your graphics card. It needs a one-time setup:")
    packages_label = "PyTorch"
    model_label = "the FBCNN model"

    def steps(self):
        out = []
        if not ai_jpeg.torch_installed():
            out.append("PyTorch with NVIDIA GPU support (about 3 GB download)")
        if not ai_jpeg.model_ok():
            out.append("The FBCNN JPEG model (288 MB) from github.com/jiaxi-jiang/FBCNN")
        return out

    def packages_needed(self):
        return not ai_jpeg.torch_installed()

    def requirements(self):
        return [["-r", str(config.resource_path("requirements-ai.txt"))]]

    def downloads(self):
        if ai_jpeg.model_ok():
            return []
        return [(ai_jpeg.MODEL_URL, ai_jpeg.model_path(), ai_jpeg.MODEL_SIZE, ai_jpeg.verify_download)]


class CropSetupDialog(_SetupDialog):
    title = "Set up Auto crop"
    intro = ("Auto crop finds what you describe with SAM 3.1 (Meta's Segment Anything 3.1, SAM License), "
             "an AI model that runs on your graphics card. It needs a one-time setup:")
    packages_label = "the AI packages"
    model_label = "SAM 3.1"

    def steps(self):
        out = []
        if not ai_mask.torch_installed():
            out.append("PyTorch with NVIDIA GPU support (about 3 GB download)")
        if not ai_mask.libs_installed():
            out.append("Transformers and TorchVision, which run SAM 3.1 (about 100 MB)")
        missing = ai_mask.files_left()
        if missing:
            mb = sum(size for _, size, _ in missing) / 1e6
            out.append(f"The SAM 3.1 model ({mb:,.0f} MB) from huggingface.co/{ai_mask.REPO}")
        return out

    def packages_needed(self):
        return ai_mask.status() in (ai_mask.NO_TORCH, ai_mask.NO_LIBS)

    def requirements(self):
        runs = []
        if not (ai_mask.torch_installed() and ai_jpeg.package_installed("torchvision")):
            runs.append(["-r", str(config.resource_path("requirements-ai.txt")), *_torch_pin(), "torchvision"])
        runs.append(["-r", str(config.resource_path("requirements-crop.txt"))])
        return runs

    def downloads(self):
        d = ai_mask.model_dir()
        return [(ai_mask.file_url(name), d / name, size, lambda p, s=size, h=sha: ai_mask.verify_download(p, s, h))
                for name, size, sha in ai_mask.files_left()]


class RemoveSetupDialog(_SetupDialog):
    title = "Set up the Remove brush"
    intro = ("The Remove brush fills what you paint over, such as a watermark or a date, with an AI model (big-LaMa, "
             "Apache-2.0) that runs on your processor: no graphics card is needed. It needs a one-time setup:")
    packages_label = "onnxruntime"
    model_label = "the big-LaMa model"

    def steps(self):
        out = []
        if self.packages_needed():
            out.append("onnxruntime, which runs the model (about 20 MB)")
        out += [f"The big-LaMa model ({size / 1e6:.0f} MB) from huggingface.co/{remove.REPO}"
                for _, _, size, _ in self.downloads()]
        return out

    def packages_needed(self):
        return not remove.runtime_installed()

    def requirements(self):
        return [["-r", str(config.resource_path("requirements-remove.txt"))]]

    def downloads(self):
        return remove.downloads()


def _ensure(part, dialog: type[_SetupDialog], parent) -> bool:
    """True when this part (a module with status() and READY) can run; otherwise offers its setup and returns the
    outcome."""
    return part.status() == part.READY or _set_up(dialog, parent) and part.status() == part.READY


def ensure_ready(parent) -> bool:
    """Whether Best quality can run, after its setup was offered where it can't."""
    return _ensure(ai_jpeg, AISetupDialog, parent)


def cpu_warning() -> str:
    """A sentence to add to "AI is working" texts when Best quality runs on the CPU (PyTorch has no CUDA): about
    a minute per megapixel, so a big photo takes many minutes and looked stuck. Empty on a GPU or while the
    model isn't loaded yet (device() is None; asking torch here would import it on the GUI thread)."""
    if ai_jpeg.device() == "cpu":
        return "It runs on the CPU and is very slow (minutes per picture)."
    return ""


def ensure_crop_ready(parent) -> bool:
    """Whether Auto crop can search, after its setup was offered where it can't."""
    return _ensure(ai_mask, CropSetupDialog, parent)


def ensure_remove_ready(parent) -> bool:
    """Whether the Remove brush can fill, after its setup was offered where it can't. Called when the brush is chosen,
    and before a save or a crop of pictures with its strokes."""
    return _ensure(remove, RemoveSetupDialog, parent)
