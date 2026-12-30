import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QRadioButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from .check import CHECKS, MGIT_LIMIT, SDXL_LIMIT
from . import config, placeholders, theme, video
from .config import VIDEO_SYSTEM, VIDEO_USER, detect_gpus
from .ignore_ui import IgnoredList


def find_llama_server():
    return config.find_llama_server(os.path.dirname(os.path.abspath(sys.argv[0])))


class PathRow(QWidget):
    def __init__(self, text, filt, folder=False, what=""):
        super().__init__()
        self.edit = QLineEdit(text)
        b = QPushButton("Browse…")
        if what:  # three rows look alike to a screen reader
            b.setAccessibleName(f"Browse for {what}")
        b.clicked.connect(lambda: self._browse(filt))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(b)

    def _browse(self, filt):
        p, _ = QFileDialog.getOpenFileName(self, "Select file", self.edit.text(), filt)
        if p:
            self.edit.setText(os.path.normpath(p))


class _Sections(QWidget):
    """The tabs as sections down one column (the new look's Settings side panel): each tab's name, then its page."""

    def __init__(self):
        super().__init__()
        self.setObjectName("sideBody")
        self._col = QVBoxLayout(self)
        self._col.setContentsMargins(0, 0, 0, 0)
        self._col.setSpacing(12)

    def addTab(self, page, name):  # noqa: N802 (QTabWidget's name)
        title = QLabel(name)
        title.setObjectName("cardTitle")
        if self._col.count():
            self._col.addSpacing(16)
        self._col.addWidget(title)
        page.setObjectName("sideBody")
        self._col.addWidget(page)


class SettingsForm(QWidget):
    """Every setting of the Settings dialog. ``sections``: the tabs as sections down one column."""

    def __init__(self, s, sections=False, parent=None):
        super().__init__(parent)
        self.s = dict(s)
        self.sections = sections
        self.gpus = detect_gpus()
        tabs = _Sections() if sections else QTabWidget()

        # ---- backend
        w = QWidget()
        f = QFormLayout(w)
        self.r_managed = QRadioButton("Managed llama.cpp (app starts llama-server for you)")
        self.r_external = QRadioButton("External OpenAI-compatible servers (LM Studio, Ollama, vLLM, running llama-server…)")
        self.r_managed.setChecked(s["backend"] == "managed")
        self.r_external.setChecked(s["backend"] != "managed")
        self._add_choice(f, self.r_managed)
        self.server = PathRow(s["llama_server"] or find_llama_server(), "llama-server (llama-server.exe);;All files (*)",
                              what="llama-server")
        self.model = PathRow(s["model"], "GGUF models (*.gguf);;All files (*)", what="the model")
        self.mmproj = PathRow(s["mmproj"], "GGUF projector (*.gguf);;All files (*)", what="the vision projector")
        f.addRow("llama-server.exe", self.server)
        f.addRow("Model (.gguf)", self.model)
        f.addRow("Vision projector (mmproj)", self.mmproj)
        self.ctx = QSpinBox(); self.ctx.setRange(512, 262144); self.ctx.setSingleStep(512); self.ctx.setValue(s["ctx_size"])
        self.ngl = QSpinBox(); self.ngl.setRange(0, 999); self.ngl.setValue(s["ngl"])
        self.port = QSpinBox(); self.port.setRange(1024, 65000); self.port.setValue(s["base_port"])
        self.extra = QLineEdit(s["extra_args"]); self.extra.setPlaceholderText("e.g. --flash-attn on --no-mmproj-offload")
        f.addRow("Context per request", self.ctx)
        f.addRow("GPU layers (-ngl)", self.ngl)
        f.addRow("First port", self.port)
        f.addRow("Extra llama-server args", self.extra)
        f.addRow(QLabel(""))
        self._add_choice(f, self.r_external)
        self.urls = QPlainTextEdit(s["external_urls"]); self.urls.setFixedHeight(70)
        self.urls.setTabChangesFocus(True)
        self.urls.setPlaceholderText("One base URL per line, e.g. http://127.0.0.1:1234/v1\nList several to caption in parallel.")
        self.ext_model = QLineEdit(s["external_model"]); self.ext_model.setPlaceholderText("model name (required by LM Studio/Ollama)")
        self.key = QLineEdit(s["api_key"]); self.key.setEchoMode(QLineEdit.Password)
        f.addRow("Endpoint URLs", self.urls)
        f.addRow("Model name", self.ext_model)
        f.addRow("API key (optional)", self.key)
        tabs.addTab(w, "Backend")

        # ---- GPUs
        w = QWidget()
        v = QVBoxLayout(w)
        if self.gpus:
            v.addWidget(QLabel("GPUs to use (managed backend):"))
        else:
            v.addWidget(QLabel("nvidia-smi not found — no GPU selection; llama-server will choose its own devices."))
        self.gpu_checks = []
        for idx, name, mem in self.gpus:
            c = QCheckBox(f"GPU {idx}: {name}" + (f"  ({mem / 1024:.0f} GB)" if mem else ""))
            # Show what will run. These used to all show ticked when none were saved, but no GPU saved
            # runs one llama-server that picks its own GPUs, and pressing OK then saved them all ticked,
            # quietly switching to one server per GPU in Parallel mode.
            c.setChecked(idx in s["gpus"])
            c.toggled.connect(self._gpu_note_update)
            self.gpu_checks.append((idx, c))
            v.addWidget(c)
        self.gpu_note = QLabel("No GPU ticked: one llama-server starts and picks the GPUs itself (it spreads "
                               "one copy of the model over all of them). Tick GPUs to choose.")
        self.gpu_note.setWordWrap(True)
        v.addWidget(self.gpu_note)
        self._gpu_note_update()
        self.m_parallel = QRadioButton("Parallel — one model copy per GPU, images are shared out between them (fastest; model must fit on one card)")
        self.m_split = QRadioButton("Split — one model spread across the selected GPUs (for models too big for one card)")
        self.m_parallel.setChecked(s["gpu_mode"] != "split")
        self.m_split.setChecked(s["gpu_mode"] == "split")
        v.addSpacing(8)
        self._add_choice(v, self.m_parallel)
        self._add_choice(v, self.m_split)
        self.tsplit = QLineEdit(s["tensor_split"])
        self.tsplit.setPlaceholderText("blank = automatic; or ratios per GPU, e.g. 16,16 or 3,2")
        f2 = QFormLayout()
        f2.addRow("Tensor split (split mode)", self.tsplit)
        self.slots = QSpinBox(); self.slots.setRange(1, 16); self.slots.setValue(s["slots_per_server"])
        f2.addRow("Concurrent requests per server", self.slots)
        v.addLayout(f2)
        v.addWidget(QLabel("Extra concurrent requests use more VRAM (context is multiplied) but can raise throughput.\n"
                           "For the external backend this is the number of simultaneous requests per URL."))
        v.addStretch(1)
        tabs.addTab(w, "GPUs")

        # ---- generation
        w = QWidget()
        f = QFormLayout(w)
        self.temp = QDoubleSpinBox(); self.temp.setRange(0, 2); self.temp.setSingleStep(0.1); self.temp.setValue(s["temperature"])
        self.maxtok = QSpinBox(); self.maxtok.setRange(16, 8192); self.maxtok.setValue(s["max_tokens"])
        self.side = QSpinBox(); self.side.setRange(256, 4096); self.side.setSingleStep(128); self.side.setValue(s["max_image_side"])
        self.single = QCheckBox("Collapse captions to a single line"); self.single.setChecked(s["single_line"])
        f.addRow("Temperature", self.temp)
        f.addRow("Max new tokens", self.maxtok)
        f.addRow("Resize longest image side to (px)", self.side)
        f.addRow(self.single)
        self.nothink = QCheckBox("Disable thinking / reasoning (recommended; thinking models are much slower)")
        self.nothink.setChecked(s["disable_thinking"])
        self._add_choice(f, self.nothink)
        self.budget = QSpinBox()
        self.budget.setRange(-1, 32768)
        self.budget.setSingleStep(256)
        self.budget.setSpecialValueText("Unlimited")
        self.budget.setSuffix(" tokens")
        self.budget.setValue(s["thinking_budget"])
        self.budget.setToolTip("Maximum tokens the model may spend thinking before it must answer.\n"
                               "Added on top of 'Max new tokens'. Enforced by the managed llama-server.\n"
                               "Unlimited: no token cap at all; only the context size limits the reply.")
        self.budget.setEnabled(not s["disable_thinking"])
        self.nothink.toggled.connect(lambda on: self.budget.setEnabled(not on))
        f.addRow("Thinking limit", self.budget)
        tabs.addTab(w, "Generation")

        # ---- video clips (2.0.0)
        w = QWidget()
        v = QVBoxLayout(w)
        intro = QLabel("A clip (.mp4 .mov .webm .mkv .avi .m4v) is captioned from a few evenly spaced still frames "
                       "that ffmpeg pulls out of it and the app sends together in ONE request, in time order. The "
                       "model must read several images at once. A clip uses the system prompt and user message "
                       "below instead of the main prompt and any folder's own prompts; the prefix, suffix and "
                       "trigger word still apply. " + placeholders.HINT + ". Needs ffmpeg and ffprobe on PATH "
                       "(winget install Gyan.FFmpeg).")
        intro.setWordWrap(True)
        v.addWidget(intro)
        f4 = QFormLayout()
        self.vframes = QSpinBox(); self.vframes.setRange(video.MIN_FRAMES, video.MAX_FRAMES)
        self.vframes.setValue(video.clamp_frames(s.get("video_frames", 4)))
        self.vframes.setToolTip("How many frames of each clip the model sees (1 to 8). More frames cost more "
                                "context.")
        f4.addRow("Frames per clip", self.vframes)
        self.vside = QSpinBox(); self.vside.setRange(256, 4096); self.vside.setSingleStep(128)
        self.vside.setValue(int(s.get("video_max_side", 768)))
        self.vside.setToolTip("Longest side of each frame in px. The smaller of this and 'Resize longest image "
                              "side to' is used: several frames at a large size can overflow the context.")
        f4.addRow("Frame size (longest side, px)", self.vside)
        v.addLayout(f4)
        v.addWidget(QLabel("Video system prompt"))
        self.vsystem = QPlainTextEdit(s.get("video_system", VIDEO_SYSTEM)); self.vsystem.setFixedHeight(80)
        self.vsystem.setTabChangesFocus(True)
        v.addWidget(self.vsystem)
        v.addWidget(QLabel("Video user message"))
        self.vuser = QPlainTextEdit(s.get("video_user", VIDEO_USER)); self.vuser.setFixedHeight(80)
        self.vuser.setTabChangesFocus(True)
        v.addWidget(self.vuser)
        again = QPushButton("Use the default video prompt")
        again.clicked.connect(lambda: (self.vsystem.setPlainText(VIDEO_SYSTEM), self.vuser.setPlainText(VIDEO_USER)))
        v.addWidget(again, 0, Qt.AlignLeft)
        v.addStretch(1)
        tabs.addTab(w, "Video clips")

        # ---- caption check
        w = QWidget()
        v = QVBoxLayout(w)
        listed = theme.where("listed by Show ▸ Needs review", "listed by the Review chip")
        intro = QLabel(f"Captions the check finds get a ! mark and are {listed}. "
                       "Hover over a card to see what was found. Look for:")
        intro.setWordWrap(True)
        v.addWidget(intro)
        off = set(s["review_skip"].split(","))
        self.review_checks = []
        for code, label in CHECKS:
            c = QCheckBox(label)
            c.setChecked(code not in off)
            self.review_checks.append((code, c))
            self._add_choice(v, c)
        f3 = QFormLayout()
        self.flag_words = QLineEdit(s["flag_words"])
        self.flag_words.setPlaceholderText("comma separated, e.g. ohwx, blonde hair, watermark")
        self.flag_words.setToolTip("Whole words or phrases, any case. For example your trigger word, if "
                                   "your trainer adds it itself (RulZ Trainer does),\nor features a "
                                   "character LoRA's captions should leave out.")
        f3.addRow("Flagged words", self.flag_words)
        self.required_words = QLineEdit(s["required_words"])
        self.required_words.setPlaceholderText("comma separated, e.g. {trigger}")
        self.required_words.setToolTip("A caption is flagged when it lacks any of these (whole words or phrases, "
                                       "any case; the prefix counts).\nPlaceholders are allowed: {trigger} "
                                       "is filled with the Trigger word for each image.")
        f3.addRow("Required words", self.required_words)
        self.banned_words = QLineEdit(s["banned_words"])
        self.banned_words.setPlaceholderText("comma separated, e.g. blonde hair, watermark")
        self.banned_words.setToolTip("Captions that contain any of these (whole words or phrases, any case) "
                                     "are flagged.\nEdit \u25b8 Remove banned words\u2026 removes them after a "
                                     "preview.")
        f3.addRow("Banned words", self.banned_words)
        self._add_token_limit(f3, s.get("token_limit", 0))
        v.addSpacing(8)
        v.addLayout(f3)
        v.addStretch(1)
        tabs.addTab(w, "Caption check")

        # ---- favorite and ignored vast.ai machines (the lists are shared by all RulZ apps; Un-ignore applies at once)
        self.ignored = IgnoredList()
        tabs.addTab(self.ignored, "vast.ai machines")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(tabs)
        theme.pad_spins(*self.findChildren(QAbstractSpinBox))
        if sections:  # a narrow panel: labels above their fields
            for form in self.findChildren(QFormLayout):
                form.setRowWrapPolicy(QFormLayout.WrapAllRows)
            for lbl in self.findChildren(QLabel):
                lbl.setWordWrap(True)

    def _add_token_limit(self, form, limit):
        """Training for: the token limit of the usual text encoders, or a number of one's own."""
        self.train_for = QComboBox()
        for name, value in (("Off", 0), (f"SDXL ({SDXL_LIMIT} tokens)", SDXL_LIMIT),
                            (f"MGIT ({MGIT_LIMIT} tokens)", MGIT_LIMIT), ("Custom", -1)):
            self.train_for.addItem(name, value)
        limit = max(0, limit)
        at = self.train_for.findData(limit)
        self.train_for.setCurrentIndex(at if at >= 0 else self.train_for.findData(-1))
        self.custom_limit = QSpinBox()
        self.custom_limit.setRange(1, max(100_000, limit))
        self.custom_limit.setSuffix(" tokens")
        self.custom_limit.setValue(limit or 150)
        self.train_for.setToolTip("A longer caption is flagged \"too long\". The count is an estimate: it includes a "
                                  "trigger word the caption lacks\nand, at SDXL's limit, its start and end tokens.")
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.train_for, 1)
        lay.addWidget(self.custom_limit)
        custom = self.train_for.findData(-1)
        self.custom_limit.setVisible(self.train_for.currentIndex() == custom)
        self.train_for.currentIndexChanged.connect(lambda i: self.custom_limit.setVisible(i == custom))
        form.addRow("Training for", row)

    def _token_limit(self):
        value = self.train_for.currentData()
        return self.custom_limit.value() if value < 0 else value

    def _add_choice(self, layout, button):
        """A radio button or tick box. In the side panel a long text is cut where its explanation starts (at a
        dash, a colon or a bracket) and the rest is a wrapped hint under it: the panel is too narrow for it."""
        text = button.text()
        hint = ""
        if self.sections and len(text) > 40:
            for mark in (" — ", ": ", " ("):
                head, sep, rest = text.partition(mark)
                if sep and head:
                    hint = (rest[:-1] if mark == " (" and rest.endswith(")") else rest)
                    button.setText(head)
                    break
        add = layout.addRow if isinstance(layout, QFormLayout) else layout.addWidget
        add(button)
        if hint:
            lbl = QLabel(hint[:1].upper() + hint[1:])
            lbl.setObjectName("hint")
            lbl.setWordWrap(True)
            lbl.setContentsMargins(36, 0, 0, 0)
            add(lbl)

    def _gpu_note_update(self, *_):
        self.gpu_note.setVisible(bool(self.gpu_checks) and not any(c.isChecked() for _, c in self.gpu_checks))

    def set_values(self, values):
        """Show new values of some settings (a prompt's remembered ones); the other fields keep what they hold."""
        fields = {"temperature": self.temp.setValue, "max_tokens": self.maxtok.setValue,
                  "max_image_side": self.side.setValue, "single_line": self.single.setChecked,
                  "required_words": self.required_words.setText}
        for key, value in values.items():
            if key in fields:
                fields[key](value)

    def result_settings(self):
        s = dict(self.s)

        def path(row):  # Explorer's "Copy as path" puts the path in quotes
            return row.edit.text().strip().strip('"').strip()
        s.update(
            backend="managed" if self.r_managed.isChecked() else "external",
            llama_server=path(self.server), model=path(self.model),
            mmproj=path(self.mmproj), ctx_size=self.ctx.value(), ngl=self.ngl.value(),
            base_port=self.port.value(), extra_args=self.extra.text(),
            external_urls=self.urls.toPlainText(), external_model=self.ext_model.text().strip(),
            api_key=self.key.text().strip(),
            # nvidia-smi found nothing (it timed out, say): there are no boxes, so keep the saved choice
            gpus=[i for i, c in self.gpu_checks if c.isChecked()] if self.gpu_checks else list(self.s.get("gpus", [])),
            gpu_mode="split" if self.m_split.isChecked() else "parallel",
            tensor_split=self.tsplit.text().strip(), slots_per_server=self.slots.value(),
            temperature=self.temp.value(), max_tokens=self.maxtok.value(),
            max_image_side=self.side.value(), single_line=self.single.isChecked(),
            video_frames=self.vframes.value(), video_max_side=self.vside.value(),
            video_system=self.vsystem.toPlainText().strip(), video_user=self.vuser.toPlainText().strip(),
            disable_thinking=self.nothink.isChecked(), thinking_budget=self.budget.value(),
            flag_words=self.flag_words.text().strip(),
            required_words=self.required_words.text().strip(), banned_words=self.banned_words.text().strip(),
            review_skip=",".join(code for code, c in self.review_checks if not c.isChecked()),
            token_limit=self._token_limit(),
        )
        return s


class SettingsDialog(QDialog):
    """The old look's Settings: the form in tabs, with OK and Cancel."""

    def __init__(self, s, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(640, 560)
        self.form = SettingsForm(s, parent=self)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.form)
        lay.addWidget(bb)

    def __getattr__(self, name):  # the form's fields, as the dialog had them
        form = self.__dict__.get("form")
        if form is None:
            raise AttributeError(name)
        return getattr(form, name)

    def result_settings(self):
        return self.form.result_settings()
