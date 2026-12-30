"""The new look's frame (2.4.0 preview): one screen with the 72px rail, the page header, the command bar, the selection
bar, the prompt panel on the left and the grid. Tags and words, Log, Activity, Settings and Help open as side panels.

There is no menu bar: its commands are the header's Add, Export and vast.ai menus, the command bar's Edit menu, the
selection bar and the side panels. They are the window's own actions, so every shortcut works as before. The frame
arranges the window's controls and gives them back in ``teardown``, so a look switch keeps what they hold.
"""
import html

from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
                               QMenu, QMenuBar, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
                               QStatusBar, QToolButton, QVBoxLayout, QWidget)

from ... import config, theme, vast
from ...settings_dialog import SettingsForm
from ...wheel import NoWheel
from . import style

RAIL_W = 72
HEADER_H = 72
LEFT_W, LEFT_W_NARROW, NARROW_BELOW, FOLDED_W = 380, 340, 1456, 56
SIDE_W = 440
SIDE_W_SETTINGS = 560  # its forms need more room than the other panels
POLL_MS = 250
CHECK_MS = 150   # during a run, a big selection is looked through for flagged captions at most this often
CHECK_AT_ONCE = 500  # ...and one of this size or less right away
VAST_POLLS = 12  # Activity reads the vast.ai runs again every so many polls (3 seconds)
SIDES = ("activity", "tags", "log", "settings", "help")
SIDE_TITLES = {"activity": "Activity", "tags": "Tags and words", "log": "Log", "settings": "Settings", "help": "Help"}
CHIPS = (("all", "All"), ("missing", "Missing"), ("captioned", "Captioned"), ("review", "Review"), ("failed", "Failed"),
         ("unchecked", "Not checked"))
WIKI = "https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Training-Captioner"
HELP = (
    ("Captioning", "Add images or folders, write a prompt on the left, then press Caption all. Each caption is saved "
                   "as a .txt file next to its image. A caption you type in a card is saved when you leave the box."),
    ("Second prompt", "Every image is asked about twice and gets one caption: the second answer, or both on one line. "
                      "Write {previous} in the second prompt where the first answer goes. Not for clips, Revise, "
                      "vast.ai or Compare."),
    ("Filters", "The chips under the title show all images, those missing a caption, the captioned ones, the ones the "
                "caption check flags for review, the ones that failed and the ones not marked as checked. Under Review "
                "you can pick one problem. Search finds names and caption text; Sort changes the order, which Caption "
                "all and Preview follow."),
    ("Review and restore", "After a run, Review changes steps through the captions it wrote: keep, revert or edit "
                           "each. Edit, Restore points brings back the captions of earlier runs and bulk changes, also after "
                           "the app was closed."),
    ("Check against image", "Edit, Check against image asks the model to compare captions with their images. A caption with a "
                            "detail it thinks doesn't match goes to Review; what a caption leaves out is only listed in "
                            "the preview. The model can be wrong, and no caption is changed: edit it, or mark it as "
                            "checked. Not for vast.ai."),
    ("Side panels", "The rail opens Tags and words (count, filter, rename or delete tags), the Log, Help, the light or "
                    "dark theme and Settings. The ring at the top opens Activity: the run, the local servers and open "
                    "vast.ai runs."),
)
KEYS = (("Ctrl+O", "Add images"), ("Ctrl+Shift+O", "Add a folder"), ("Ctrl+Enter", "Caption all"),
        ("Ctrl+Shift+Enter", "Caption selected"), ("Esc", "Stop the run, or close a side panel"),
        ("Ctrl+Z / Ctrl+Y", "Undo / redo"), ("Ctrl+H", "Find and replace"), ("Del", "Remove the selected images"),
        ("Space", "Preview the image"), ("Ctrl+M", "Mark as checked"), ("Ctrl+Shift+M", "Remove the checked mark"),
        ("Ctrl+Shift+Enter in Preview", "Checked, go to the next"), ("F6", "Move between the prompt, the command bar and the grid"),
        ("Ctrl+,", "Settings"))


def _icon_button(tip, slot=None):
    b = QToolButton()
    b.setObjectName("iconButton")
    b.setToolTip(tip)
    b.setAccessibleName(tip.split(" (")[0])
    if slot is not None:
        b.clicked.connect(lambda _=False: slot())
    return b


def _button(text, slot=None, kind=None, tip=""):
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if tip:
        b.setToolTip(tip)
    b.setAutoDefault(False)
    if slot is not None:
        b.clicked.connect(lambda _=False: slot())
    return b


def _menu_button(text, entries):
    """A button with a menu of the window's actions (None: a separator)."""
    b = _button(text)
    b.setProperty("menu", True)
    m = QMenu(b)
    for a in entries:
        m.addSeparator() if a is None else m.addAction(a)
    m.setToolTipsVisible(True)  # an entry that is off says why
    b.setMenu(m)
    return b


def _label(text, name=None, wrap=False):
    lbl = QLabel(text)
    if name:
        lbl.setObjectName(name)
    lbl.setWordWrap(wrap)
    return lbl


class RailButton(QToolButton):
    """A rail icon button; ``dot`` draws the accent dot (news in the log)."""

    def __init__(self, tip, slot):
        super().__init__()
        self.setObjectName("railButton")
        self.setToolTip(tip)
        self.setAccessibleName(tip.split(" (")[0])
        self.setCheckable(True)
        self.dot = False
        self.clicked.connect(lambda _=False: slot())

    def set_dot(self, on):
        if on != self.dot:
            self.dot = on
            self.setAccessibleDescription("New lines" if on else "")
            self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.dot:
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.colors()["RED"]))
            d = style.px(9)
            p.drawEllipse(self.width() - d - style.px(8), style.px(8), d, d)
            p.end()


class RunRing(QToolButton):
    """The running ring at the top of the rail: the run's progress (a turning arc when it has no count), a dot while
    local servers are loaded. Opens Activity."""

    def __init__(self, slot):
        super().__init__()
        self.setObjectName("railButton")
        self.setToolTip("Activity: the run, the local servers and vast.ai runs")
        self.setAccessibleName("Activity")
        self.setCheckable(True)
        self.running, self.value, self.maximum, self.servers, self.turn = False, 0, 0, False, 0
        self.doing = "Captioning"
        self.clicked.connect(lambda _=False: slot())

    def set_state(self, running, value, maximum, servers):
        changed = (running, value, maximum, servers) != (self.running, self.value, self.maximum, self.servers)
        self.running, self.value, self.maximum, self.servers = running, value, maximum, servers
        if running and maximum <= 0:
            self.turn = (self.turn + 30) % 360
            changed = True
        if changed:
            self.setAccessibleDescription(self.describe())
            self.update()

    def describe(self):
        if not self.running:
            return "Nothing running" + (", servers loaded" if self.servers else "")
        if self.maximum > 0:
            return f"{self.doing}, {self.value} of {self.maximum}"
        return "Working"

    def paintEvent(self, e):
        super().paintEvent(e)
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side = style.px(26)
        r = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        pen = QPen(QColor(c["BORDER_STRONG"]), style.px(3))
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawEllipse(r)
        if self.running:
            pen.setColor(QColor(c["RED"]))
            p.setPen(pen)
            if self.maximum > 0:
                span = -int(360 * 16 * min(1.0, max(0, self.value) / self.maximum))
                p.drawArc(r, 90 * 16, span or -16)
            else:
                p.drawArc(r, -self.turn * 16, 100 * 16)
        if self.servers:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["RED"] if not self.running else c["TEXT"]))
            d = style.px(8)
            p.drawEllipse(QRectF(r.center().x() - d / 2, r.center().y() - d / 2, d, d))
        p.end()


class _Keys(QObject):
    """Escape closes the side panel when the focus is in it, before the window's Esc (which stops a run) sees it."""

    def __init__(self, frame):
        super().__init__(frame)
        self.frame = frame

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.ShortcutOverride, QEvent.KeyPress) and ev.key() == Qt.Key_Escape and not ev.modifiers():
            f = self.frame
            if QApplication.activePopupWidget() is not None:
                return False  # Esc closes the open menu or list first
            if f.side_name and not f.side.isHidden():
                focus = QApplication.focusWidget() or obj
                if isinstance(focus, QWidget) and (focus is f.side or f.side.isAncestorOf(focus)):
                    if isinstance(focus, QComboBox) and focus.view().isVisible():
                        return False  # Esc closes the open list first
                    if t == QEvent.ShortcutOverride:
                        ev.accept()
                        return True
                    f.close_side()
                    return True
        return False


class NewFrame(QObject):
    new = True

    def __init__(self, window):
        super().__init__(window)  # goes with the window: its timer and key filter too
        self.w = window
        self.page = style.PAGE
        self.side_name = ""
        self.folded = bool(window.s.get("prompt_folded", False))
        self.polls = 0
        self.icons = []  # [button, lucide name, colour name]
        self._taken = []  # the window's controls this frame holds

    # ------------------------------------------------------------------ building
    def build(self):
        w = self.w
        px = style.px
        w.takeCentralWidget()
        mb = QMenuBar()
        w.setMenuBar(mb)
        mb.hide()
        sb = QStatusBar()
        w.setStatusBar(sb)
        sb.hide()
        sb.messageChanged.connect(self._status)

        self.root = root = QWidget()
        root.setObjectName("page")
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        column = QWidget()
        column.setObjectName("page")
        col = QVBoxLayout(column)
        col.setContentsMargins(px(24), 0, px(24), px(16))
        col.setSpacing(px(12))
        col.addWidget(self._header())
        col.addWidget(self._command_bar())
        col.addWidget(self._selection_bar())
        body = QHBoxLayout()
        body.setSpacing(px(16))
        body.addWidget(self._prompt_panel())
        body.addWidget(self._grid_area(), 1)
        col.addLayout(body, 1)
        rail = self._rail()  # made last: the first Tab stop is the page, not the rail
        row.addWidget(rail)
        row.addWidget(column, 1)
        self._side_panel(root)
        hold = self.hold = QWidget(root)  # the window's controls the new look does not show
        hold.hide()
        for c in (w.filter_box, w.stats, w.progress):
            c.setParent(hold)
            self._taken.append(c)
        w.setCentralWidget(root)
        root.show()
        root.installEventFilter(self)
        w.addActions(w.all_actions())  # no menu bar: the window holds the actions, so every shortcut still works

        self.keys = _Keys(self)
        QApplication.instance().installEventFilter(self.keys)
        for keys, step in ((Qt.Key_F6, 1), ("Shift+F6", -1)):
            sc = QShortcut(QKeySequence(keys), root)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(lambda s=step: self._cycle(s))
        self.poll = QTimer(self, interval=POLL_MS)
        self.poll.timeout.connect(self._poll)
        self.poll.start()
        # Qt tells of every group of cards that leaves the selection by itself, thousands for one Remove or one filter:
        # the bar is brought up to date once they are done
        self.sel_timer = QTimer(self, singleShot=True, interval=0)
        self.sel_timer.timeout.connect(self._selection_changed)
        self.check_timer = QTimer(self, singleShot=True, interval=CHECK_MS)
        self.check_timer.timeout.connect(self._show_checked)
        self.sel_model = w.grid.selectionModel()
        self.sel_model.selectionChanged.connect(self._selection_moved)
        w.proxy.modelReset.connect(self._selection_moved)
        self._paint_icons()
        self._fit()
        self.stats_changed()
        self._selection_changed()
        self._poll()
        after, w._side_after = getattr(w, "_side_after", ""), ""
        if after:
            self.open_side(after)
            w._settings_draft = None  # only for this rebuild: opened later, Settings shows the settings in use
        else:
            w.grid.setFocus(Qt.OtherFocusReason)  # start on the content, as the old look does

    def _header(self):
        w, px = self.w, style.px
        head = QWidget()
        head.setObjectName("pageHeader")
        head.setFixedHeight(px(HEADER_H) + px(16))
        h = QHBoxLayout(head)
        h.setContentsMargins(0, px(16), 0, 0)
        h.setSpacing(px(8))
        titles = QVBoxLayout()
        titles.setSpacing(0)
        self.title = _label("Captions", "pageTitle")
        self.sub = _label("", "pageSub")
        titles.addWidget(self.title)
        titles.addWidget(self.sub)
        h.addLayout(titles)
        h.addSpacing(px(16))
        # the status bar's messages (the new look shows no status bar), on two lines in a narrow window
        self.note = _label("", "pageNote", True)
        self.note_full = ""
        self.note.setTextFormat(Qt.PlainText)  # part of it can come from a rented machine: never read as HTML
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        h.addWidget(self.note, 1)
        self.note.installEventFilter(self)  # its width decides how much of a message fits
        self.review_btn = _button("", w.a_review.trigger, None, "Step through the captions the run wrote: keep, "
                                  "revert or edit each")
        self.review_btn.hide()  # only after a run (see review_changed)
        self.review_count = 0
        h.addWidget(self.review_btn)
        self.undo = _icon_button("Undo (Ctrl+Z)", w.a_undo.trigger)
        self.redo = _icon_button("Redo (Ctrl+Y)", w.a_redo.trigger)
        self.icons += [[self.undo, "undo-2", "MUTED"], [self.redo, "redo-2", "MUTED"]]
        h.addWidget(self.undo)
        h.addWidget(self.redo)
        self.add_btn = _menu_button("Add", (w.a_add, w.a_folder, w.a_folder_r))
        self.export_btn = _menu_button("Export", (w.a_export, w.a_send))
        self.export_btn.menu().aboutToShow.connect(w._update_send_action)
        self.vast_btn = _menu_button("vast.ai", (w.a_vast, w.a_vast_runs, None, w.a_vast_fav, w.a_vast_ignore))
        for b in (self.add_btn, self.export_btn, self.vast_btn):
            h.addWidget(b)
        # Caption all: the one primary button, with Caption selected and Re-caption flagged on its arrow
        split = self.caption_split = QWidget()
        sl = QHBoxLayout(split)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(px(2))
        self.caption_btn = _button("Caption all", w.a_cap_all.trigger, "primary", "Ctrl+Enter")
        self.caption_more = more = QPushButton()
        more.setObjectName("primary")
        more.setToolTip("More ways to caption")
        more.setAccessibleName("More ways to caption")
        more.setAutoDefault(False)
        more.setFixedWidth(px(40))
        more.setStyleSheet("padding: 0;")
        self.caption_menu = m = QMenu(more)
        m.addAction(w.a_cap_sel)
        m.addAction(w.a_recap)
        more.clicked.connect(lambda: m.exec(more.mapToGlobal(QPoint(0, more.height()))))
        self.icons.append([more, "chevron-down", "ACCENT_FG"])
        sl.addWidget(self.caption_btn)
        sl.addWidget(more)
        h.addWidget(split)
        self.stop_btn = _button("Stop", w.a_stop.trigger, "danger", "Esc")
        self.stop_btn.hide()
        h.addWidget(self.stop_btn)
        return head

    def _command_bar(self):
        w, px = self.w, style.px
        bar = self.command_bar = QWidget()
        rows = QVBoxLayout(bar)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(px(8))
        h = QHBoxLayout()  # which images; the second row below: how they are found and shown
        h.setSpacing(px(8))
        rows.addLayout(h)
        self.chips = QButtonGroup(bar)
        self.chips.setExclusive(True)
        self.chip = {}
        for i, (mode, label) in enumerate(CHIPS):
            b = QPushButton(label)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setAutoDefault(False)
            self.chips.addButton(b, i)
            self.chip[mode] = (b, label)
            h.addWidget(b)
        self.chips.idClicked.connect(w.filter_box.setCurrentIndex)
        w.filter_box.currentIndexChanged.connect(self._chip_from_filter)
        h.addSpacing(px(8))
        h.addWidget(w.reason_box)
        h.addStretch(1)
        h = QHBoxLayout()
        h.setSpacing(px(8))
        rows.addLayout(h)
        w.search.setPlaceholderText("Search captions and names")
        w.search.setMinimumWidth(px(180))
        h.addWidget(w.search, 1)
        self._taken.append(w.search)
        h.addSpacing(px(8))
        h.addWidget(_label("Sort", "hint"))
        h.addWidget(w.sort_box)
        h.addWidget(w.sort_again_btn)
        self._taken += [w.reason_box, w.sort_box, w.sort_again_btn]
        h.addSpacing(px(8))
        h.addWidget(_label("Thumbnails", "hint"))
        h.addWidget(w.thumb_slider)
        self._taken.append(w.thumb_slider)
        self.edit_btn = _menu_button("Edit", (w.a_replace, w.a_add_text, w.a_remove_banned, None, w.a_vision,
                                              w.a_checked, w.a_unchecked, None, w.a_review, w.a_restore, None, w.a_folders, w.a_compare, None, w.a_clear))
        h.addWidget(self.edit_btn)
        w.search.show()
        w.thumb_slider.show()
        w.sort_box.show()
        return bar

    def _selection_bar(self):
        w, px = self.w, style.px
        bar = self.sel_bar = QFrame()
        bar.setObjectName("selBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(px(14), px(6), px(6), px(6))
        h.setSpacing(px(8))
        self.sel_count = _label("", "selCount")
        h.addWidget(self.sel_count)
        h.addStretch(1)
        self.sel_buttons = {}
        for key, text, slot, kind in (
                ("caption", "Caption selected", w.a_cap_sel.trigger, None),
                ("compare", "Compare prompts", w.compare_prompts, None),
                ("export", "Export selected", lambda: w.export_dataset(True), None),
                ("checked", "Mark as checked", w.mark_checked, None),
                ("unchecked", "Remove checked mark", w.unmark_checked, None),
                ("clear", "Clear captions", w._clear_selected_captions, None),
                ("remove", "Remove", w.remove_selected, "danger")):
            b = _button(text, slot, kind)
            b.setProperty("size", "sm")
            self.sel_buttons[key] = b
            h.addWidget(b)
        self.sel_close = _icon_button("Clear the selection", w.grid.clearSelection)
        self.icons.append([self.sel_close, "x", "MUTED"])
        h.addWidget(self.sel_close)
        bar.hide()
        return bar

    def _prompt_panel(self):
        w, px = self.w, style.px
        holder = self.left = QFrame()
        holder.setObjectName("card")
        v = QVBoxLayout(holder)
        v.setSpacing(px(8))
        top = QHBoxLayout()
        self.left_title = _label("Prompt", "cardTitle")
        top.addWidget(self.left_title)
        top.addStretch(1)
        self.fold_btn = _icon_button("Fold the prompt panel", self.toggle_fold)
        self.icons.append([self.fold_btn, "panel-left-close", "MUTED"])
        top.addWidget(self.fold_btn)
        v.addLayout(top)
        scroll = self.left_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = w.prompt_widget
        inner.setObjectName("cardBody")
        self._prompt_margins = inner.layout().contentsMargins()
        inner.layout().setContentsMargins(0, 0, px(8), 0)
        inner.layout().setSpacing(px(8))
        w.skip.setObjectName("switch")
        w.skip.setText("Skip captioned images")
        w.skip.setToolTip("Images that already have a caption are left as they are")
        w.revise.setObjectName("switch")
        w.revise.setText("Revise captions")
        scroll.setWidget(inner)
        inner.show()
        self._taken.append(inner)
        v.addWidget(scroll, 1)
        self._apply_fold()
        return holder

    def _grid_area(self):
        w, px = self.w, style.px
        self.grid_stack = stack = QStackedWidget()
        stack.addWidget(w.grid)
        w.grid.quiet_empty = True
        self._taken.append(w.grid)
        empty = self.empty = QFrame()
        empty.setObjectName("card")
        v = QVBoxLayout(empty)
        v.addStretch(1)
        self.empty_mark = QLabel()
        self.empty_mark.setAlignment(Qt.AlignCenter)
        v.addWidget(self.empty_mark)
        t = _label("Drop images, video clips or folders here", "cardTitle")
        t.setAlignment(Qt.AlignCenter)
        v.addWidget(t)
        s = _label("Or add them. Each caption is saved as a .txt file next to its file.", "hint")
        s.setAlignment(Qt.AlignCenter)
        v.addWidget(s)
        row = QHBoxLayout()
        row.addStretch(1)
        self.empty_add = _button("Add images", w.a_add.trigger, None, "Ctrl+O")
        self.empty_folder = _button("Add folder", w.a_folder.trigger, None, "Ctrl+Shift+O")
        row.addWidget(self.empty_add)
        row.addWidget(self.empty_folder)
        row.addStretch(1)
        v.addSpacing(px(8))
        v.addLayout(row)
        v.addStretch(2)
        stack.addWidget(empty)
        w.grid.show()
        return stack

    def _rail(self):
        px = style.px
        rail = self.rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(px(RAIL_W))
        v = QVBoxLayout(rail)
        v.setContentsMargins(0, px(16), 0, px(16))
        v.setSpacing(px(8))
        self.mark = QLabel()
        self.mark.setAlignment(Qt.AlignCenter)
        self.mark.setToolTip("Rulz Training Captioner")
        v.addWidget(self.mark, 0, Qt.AlignHCenter)
        v.addSpacing(px(8))
        self.ring = RunRing(lambda: self.toggle_side("activity"))
        v.addWidget(self.ring, 0, Qt.AlignHCenter)
        v.addStretch(1)
        self.rail_btn = {"activity": self.ring}
        for key, icon, tip in (("tags", "tag", "Tags and words"), ("log", "scroll-text", "Log"),
                               ("help", "circle-help", "Help")):
            b = RailButton(tip, lambda k=key: self.toggle_side(k))
            self.rail_btn[key] = b
            self.icons.append([b, icon, "MUTED"])
            v.addWidget(b, 0, Qt.AlignHCenter)
        light = theme.current() == theme.LIGHT
        self.theme_btn = RailButton("Dark mode" if light else "Light mode", self.w.a_light.toggle)
        self.theme_btn.setCheckable(False)
        self.icons.append([self.theme_btn, "moon" if light else "sun", "MUTED"])
        v.addWidget(self.theme_btn, 0, Qt.AlignHCenter)
        b = RailButton("Settings (Ctrl+,)", lambda: self.toggle_side("settings"))
        self.rail_btn["settings"] = b
        self.icons.append([b, "settings", "MUTED"])
        v.addWidget(b, 0, Qt.AlignHCenter)
        return rail

    # ------------------------------------------------------------------ side panels
    def _side_panel(self, root):
        px = style.px
        side = self.side = QFrame(root)
        side.setObjectName("sidePanel")
        v = QVBoxLayout(side)
        v.setContentsMargins(px(20), px(16), px(12), px(16))
        v.setSpacing(px(12))
        top = QHBoxLayout()
        self.side_title = _label("", "sideTitle")
        top.addWidget(self.side_title, 1)
        self.side_close = _icon_button("Close (Esc)", self.close_side)
        self.icons.append([self.side_close, "x", "MUTED"])
        top.addWidget(self.side_close)
        v.addLayout(top)
        self.side_stack = QStackedWidget()
        v.addWidget(self.side_stack, 1)
        self.side_pages = {}
        for key in SIDES:
            page = QWidget()
            page.setObjectName("sideBody")
            QVBoxLayout(page).setContentsMargins(0, 0, 0, 0)
            self.side_pages[key] = page
            self.side_stack.addWidget(page)
        for key, c in (("tags", self.w.terms_panel), ("log", self.w.log_view)):
            self.side_pages[key].layout().addWidget(c)
            c.show()
            self._taken.append(c)
        self._build_activity()
        self._build_help()
        side.hide()

    def _scroll_page(self, key):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("sideBody")
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, style.px(8), 0)
        v.setSpacing(style.px(12))
        scroll.setWidget(body)
        self.side_pages[key].layout().addWidget(scroll)
        return v

    def _build_activity(self):
        w = self.w
        v = self._scroll_page("activity")
        v.addWidget(_label("Run", "cardTitle"))
        self.act_state = _label("", None, True)
        v.addWidget(self.act_state)
        self.act_bar = QProgressBar()
        self.act_bar.setTextVisible(False)
        self.act_bar.setAccessibleName("Run progress")
        v.addWidget(self.act_bar)
        self.act_now = _label("", "hint", True)
        self.act_now.setTextFormat(Qt.PlainText)
        v.addWidget(self.act_now)
        self.act_fail = _label("", None, True)
        v.addWidget(self.act_fail)
        row = QHBoxLayout()
        self.act_stop = _button("Stop", w.a_stop.trigger, "danger", "Esc")
        self.act_log = _button("Open the log", lambda: self.open_side("log"))
        row.addWidget(self.act_stop)
        row.addWidget(self.act_log)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.act_review = _button("", w.a_review.trigger)
        self.act_review.hide()
        row.addWidget(self.act_review)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(style.px(8))
        v.addWidget(_label("Local servers", "cardTitle"))
        self.act_servers = _label("", None, True)
        v.addWidget(self.act_servers)
        row = QHBoxLayout()
        self.act_start_srv = _button("Start servers", w.a_start_srv.trigger)
        self.act_stop_srv = _button("Stop servers", w.a_stop_srv.trigger)
        row.addWidget(self.act_start_srv)
        row.addWidget(self.act_stop_srv)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(style.px(8))
        v.addWidget(_label("vast.ai runs", "cardTitle"))
        self.act_vast = _label("", None, True)
        v.addWidget(self.act_vast)
        row = QHBoxLayout()
        self.act_vast_btn = _button("vast.ai runs…", w.a_vast_runs.trigger)
        row.addWidget(self.act_vast_btn)
        row.addStretch(1)
        v.addLayout(row)
        v.addStretch(1)

    def _build_help(self):
        v = self._scroll_page("help")
        for title, text in HELP:
            v.addWidget(_label(title, "cardTitle"))
            v.addWidget(_label(text, None, True))
        v.addWidget(_label("Keys", "cardTitle"))
        mono = f"font-family: \"{style.family('mono')}\"; font-size: {style.pt('kbd')}pt;"
        for key, what in KEYS:
            row = QHBoxLayout()
            k = _label(key)
            k.setStyleSheet(mono)
            k.setMinimumWidth(style.px(150))
            row.addWidget(k)
            row.addWidget(_label(what, None, True), 1)
            v.addLayout(row)
        more = _label(f'More on the <a href="{WIKI}">wiki</a>.', None, True)
        more.setOpenExternalLinks(True)
        v.addWidget(more)
        v.addStretch(1)

    def _build_settings(self):
        """Made again each time Settings opens, from the settings in use (or, when Light mode or Page size made the
        frame again, from the fields as they were): today's tabs as sections, Apply, then the Look section (applied
        at once)."""
        lay = self.side_pages["settings"].layout()
        while lay.count():
            item = lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        v = self._scroll_page("settings")
        self.settings_form = SettingsForm(getattr(self.w, "_settings_draft", None) or self.w.current_settings(),
                                          sections=True)
        v.addWidget(self.settings_form)
        row = QHBoxLayout()
        self.settings_apply = _button("Apply", self._apply_settings, "primary")
        row.addWidget(self.settings_apply)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(style.px(16))
        v.addWidget(_label("Look", "cardTitle"))
        v.addWidget(_label("Applied at once.", "hint"))
        light = self.light_switch = QCheckBox("Light mode")
        light.setObjectName("switch")
        light.setChecked(theme.current() == theme.LIGHT)
        light.toggled.connect(self.w.a_light.setChecked)
        v.addWidget(light)
        row = QHBoxLayout()
        row.addWidget(_label("Page size"))
        self.page_box = box = QComboBox()
        box.setAccessibleName("Page size")
        for p in range(config.PAGE_MIN, config.PAGE_MAX + 1, config.PAGE_STEP):
            box.addItem(f"{p}%" + (" (default)" if p == config.PAGE_DEFAULT else ""), p)
        box.setCurrentIndex(box.findData(self.w.s["page_size"]))
        box.currentIndexChanged.connect(lambda i: self._page_size(box.itemData(i)))
        row.addWidget(box)
        row.addStretch(1)
        v.addLayout(row)
        no_wheel = NoWheel(self.settings_form)
        for c in (*self.settings_form.findChildren(QAbstractSpinBox), *self.settings_form.findChildren(QComboBox), box):
            c.setFocusPolicy(Qt.StrongFocus)  # the wheel does not give it the focus either
            c.installEventFilter(no_wheel)
        self.old_btn = old = _button("Back to the old UI", self._back_to_old)
        old.setToolTip("The menus, toolbar and docks of 2.3.0. Its toolbar has Try the new UI to come back.")
        row = QHBoxLayout()
        row.addWidget(old)
        row.addStretch(1)
        v.addLayout(row)
        v.addStretch(1)

    def _apply_settings(self):
        self.settings_form.s = self.w.current_settings()  # what is not in the form may have changed since it opened
        self.w.apply_settings(self.settings_form.result_settings())
        self.show_note("Settings applied")

    def show_settings(self, values):
        """Settings that changed elsewhere (a prompt was picked): the open panel shows them, so Apply keeps them."""
        if self.side_name == "settings" and not self.side.isHidden():
            self.settings_form.set_values(values)

    def _page_size(self, percent):
        self.w._side_after = "settings"
        QTimer.singleShot(0, lambda: self.w.set_page_size(percent))

    def _back_to_old(self):
        QTimer.singleShot(0, lambda: self.w.switch_look(False))

    def open_side(self, key):
        """Show a side panel over the right of the page. Returns True (the old look's frame returns False)."""
        if key not in SIDES:
            return False
        if key == "settings" and not (self.side_name == "settings" and not self.side.isHidden()):
            self._build_settings()
        if key == "log":
            self.rail_btn["log"].set_dot(False)
        self.side_name = key
        if key == "activity":
            self._refresh_activity(full=True)
        self.side_title.setText(SIDE_TITLES[key])
        self.side_stack.setCurrentWidget(self.side_pages[key])
        for k, b in self.rail_btn.items():
            b.setChecked(k == key)
        self._place_side()
        self.side.show()
        self.side.raise_()
        self.side_close.setFocus(Qt.OtherFocusReason)
        return True

    def close_side(self):
        if not self.side_name:
            return
        self.side.hide()
        for b in self.rail_btn.values():
            b.setChecked(False)
        self.side_name = ""
        self.w.grid.setFocus(Qt.OtherFocusReason)

    def toggle_side(self, key):
        if self.side_name == key and not self.side.isHidden():
            self.close_side()
        else:
            self.open_side(key)

    def _place_side(self):
        r = self.root.rect()
        want = SIDE_W_SETTINGS if self.side_name == "settings" else SIDE_W
        width = min(style.px(want), max(style.px(320), r.width() - style.px(RAIL_W)))
        self.side.setGeometry(r.width() - width, 0, width, r.height())

    # ------------------------------------------------------------------ the prompt panel
    def toggle_fold(self):
        self.folded = not self.folded
        self.w.s["prompt_folded"] = self.folded
        self._apply_fold()
        self._paint_icons()

    def _apply_fold(self):
        px = style.px
        self.left_title.setVisible(not self.folded)
        self.left_scroll.setVisible(not self.folded)
        tip = "Unfold the prompt panel" if self.folded else "Fold the prompt panel"
        self.fold_btn.setToolTip(tip)
        self.fold_btn.setAccessibleName(tip)
        for entry in self.icons:
            if entry[0] is self.fold_btn:
                entry[1] = "panel-left-open" if self.folded else "panel-left-close"
        margins = (px(6), px(12), px(6), px(12)) if self.folded else (px(16), px(12), px(8), px(12))
        self.left.layout().setContentsMargins(*margins)
        self._fit()

    def _fit(self):
        self._fit_review()
        narrow = self.w.width() < NARROW_BELOW
        self.sub.setWordWrap(narrow)  # the totals go on two lines rather than push the window wider
        self.sub.setMinimumWidth(style.px(270) if narrow else 0)
        if self.folded:
            self.left.setFixedWidth(style.px(FOLDED_W))
        else:
            narrow = self.w.width() < NARROW_BELOW
            self.left.setFixedWidth(style.px(LEFT_W_NARROW if narrow else LEFT_W))

    # ------------------------------------------------------------------ what the window tells the frame
    def stats_changed(self):
        w = self.w
        n, c = len(w.model.items), w.model.captioned_count()
        counts = {"all": n, "missing": n - c, "captioned": c, "review": w.model.review,
                  "failed": w.model.failed_count(), "unchecked": c - w.model.checked_count()}
        for mode, (b, label) in self.chip.items():
            b.setText(f"{label}  {counts[mode]:,}")
            b.setAccessibleName(f"{label}, {counts[mode]}")
        self._chip_from_filter(w.filter_box.currentIndex())
        self.sub.setText(w.stats.text() if n else "No images yet")
        self.grid_stack.setCurrentWidget(self.empty if n == 0 else w.grid)

        if not w.a_stop.isEnabled():  # a run's end looks at it too (_poll), not each of its captions
            self._show_checked()

    def review_changed(self, count):
        """The run that just ended wrote `count` captions (0: none, or a run goes on now)."""
        self.review_count = count
        for b in (self.review_btn, self.act_review):
            b.setText(self.w.a_review.text())
        self.act_review.setVisible(count > 0)
        self._fit_review()

    def _fit_review(self):
        """In a narrow window the header has no room for the button, which would push the window wider when a run ends:
        Activity and the Edit menu have it then."""
        self.review_btn.setVisible(self.review_count > 0 and self.w.width() >= style.px(NARROW_BELOW))

    def _show_checked(self):
        w = self.w
        can_mark, can_unmark = w._mark_choices()
        # one of the two: both would push a narrow window wider (Edit, the right-click menu and the keys have both)
        self.sel_buttons["checked"].setVisible(can_mark)
        self.sel_buttons["unchecked"].setVisible(can_unmark and not can_mark)

    def _chip_from_filter(self, i):
        b = self.chips.button(i)
        if b is not None and not b.isChecked():
            b.setChecked(True)

    def _selection_moved(self, *_):
        if not self.sel_timer.isActive():
            self.sel_timer.start()

    def _selection_changed(self):
        w = self.w
        n = sum(g.height() for g in w.grid.selectionModel().selection())
        self.sel_bar.setVisible(n > 0)
        self.sel_count.setText(f"{n:,} selected")
        busy = w.a_stop.isEnabled()
        if n and (n <= CHECK_AT_ONCE or not busy):
            self._show_checked()
        elif n and not self.check_timer.isActive():  # each caption of a run may take its card out of the selection
            self.check_timer.start()
        for key in ("caption", "clear", "remove"):
            self.sel_buttons[key].setEnabled(not busy)

    def show_log(self):
        """A run or a server start wrote to the log: a dot on the Log button, unless the log is open."""
        if self.side_name != "log" or self.side.isHidden():
            self.rail_btn["log"].set_dot(True)

    def _status(self, text):
        self.note.setText(self._shortened(text))
        self.note_full = text
        self.note.setToolTip(f"<p>{html.escape(text)}</p>" if "<" in text else text)

    def _shortened(self, text):
        """A message too long for the header's height ends in "…" after a whole word (the tooltip and, for what
        matters, the log have all of it)."""
        label = self.note
        if not label.isVisible() or not text:
            return text

        def fits(shown):
            label.setText(shown)
            return label.heightForWidth(label.width()) <= label.height()
        if fits(text):
            return text
        words = text[:2000].split(" ")  # far more than there is room for
        low, high = 1, len(words)  # low words fit, or are all there is
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (mid, high) if fits(" ".join(words[:mid]) + "…") else (low, mid)
        return " ".join(words[:low]) + "…"

    def show_note(self, text, ms=2500):
        self.note.setText(text)
        self.note_full = text
        QTimer.singleShot(ms, lambda: self.w.frame is self and self.note_full == text and self.note.setText(""))

    def _servers_alive(self):
        """How many local servers run. ServerManager.running() is about all of them: one that died leaves the others
        and their graphics memory."""
        return sum(p.poll() is None for p, _ in list(self.w.servers.procs))

    def _poll(self):
        """The run, the servers and undo change in many places: the frame looks at them a few times a second."""
        w = self.w
        running = w.a_stop.isEnabled()
        servers = self._servers_alive() > 0
        self.ring.doing = "Checking" if w.check_run else "Captioning"
        self.ring.set_state(running, w.progress.value(), w.progress.maximum() if running else 0, servers)
        if self.stop_btn.isHidden() == running:
            self.caption_split.setVisible(not running)
            self.stop_btn.setVisible(running)
            self._selection_changed()
        self.undo.setEnabled(w.a_undo.isEnabled())
        self.redo.setEnabled(w.a_redo.isEnabled())
        self.undo.setToolTip(f"{w.a_undo.text()} (Ctrl+Z)".replace("&&", "&"))
        self.redo.setToolTip(f"{w.a_redo.text()} (Ctrl+Y)".replace("&&", "&"))
        if self.side_name == "activity" and not self.side.isHidden():
            self.polls += 1  # the vast.ai runs are read from their files: every few seconds is enough
            self._refresh_activity(full=self.polls % VAST_POLLS == 0)

    def _refresh_activity(self, full=False):
        w = self.w
        running = w.a_stop.isEnabled()
        value, maximum = w.progress.value(), w.progress.maximum()
        if running:
            left = w.eta_text()
            self.act_state.setText(f"{'Checking against the image' if w.check_run else 'Captioning'}: "
                                   f"{max(0, value):,} of {maximum:,} done"
                                   + (f", {left}" if left else "") if maximum > 0 else "Working…")
        else:
            self.act_state.setText("Nothing is running. Caption all starts a run.")
        self.act_bar.setVisible(running)
        self.act_bar.setRange(0, max(0, maximum))
        if maximum > 0:
            self.act_bar.setValue(max(0, value))
        note = self.note_full if self.note.text() else ""
        self.act_now.setText(note)
        self.act_now.setVisible(bool(note) and note != w.progress_line)  # the line above says that already
        fails = w.run_problems()
        self.act_fail.setText(", ".join(fails) + ". The log has the details." if fails else "")
        self.act_fail.setVisible(bool(fails))
        self.act_stop.setEnabled(running)
        on = self._servers_alive()
        self.act_servers.setText(f"{theme.plural(on, 'local server')} loaded." if on else
                                 "No local server is loaded. They start with the first run, or here.")
        self.act_start_srv.setEnabled(w.a_start_srv.isEnabled() and not w.servers.running())
        self.act_stop_srv.setEnabled(on > 0)
        if full:
            try:
                runs = vast.open_runs()  # the app's own run files: no call to vast.ai
            except Exception:  # noqa: BLE001
                runs = []
            self.act_vast.setText(f"{theme.plural(len(runs), 'open run')}: download the captions or destroy "
                                  f"{'its instance' if len(runs) == 1 else 'their instances'}."
                                  if runs else "No open Caption on vast.ai run.")
            self.act_vast_btn.setEnabled(bool(runs))

    def _paint_icons(self):
        c = dict(theme.colors())
        c["ACCENT_FG"] = style.colors(theme.current())["accent-fg"]
        side = style.size("icon-md")
        for b, name, colour in self.icons:
            b.setIcon(style.icon(name, c[colour], side))
            b.setIconSize(QSize(side, side))
        self.mark.setPixmap(theme.mark(style.px(36)))
        self.empty_mark.setPixmap(theme.mark(style.px(56)))

    def _cycle(self, step):
        """F6 and Shift+F6: the prompt panel, the command bar, the grid."""
        w = self.w
        stops = [self.fold_btn if self.folded else w.prompt_combo, w.search, w.grid]
        focus = QApplication.focusWidget()
        at = 2
        if focus is not None:
            if self.left.isAncestorOf(focus) or focus is self.left:
                at = 0
            elif self.command_bar.isAncestorOf(focus):
                at = 1
        stops[(at + step) % len(stops)].setFocus(Qt.ShortcutFocusReason)

    def eventFilter(self, obj, ev):
        if obj is self.root and ev.type() == QEvent.Resize:
            self._place_side()
            self._fit()
        elif obj is self.note and ev.type() == QEvent.Resize and self.note.text():
            self.note.setText(self._shortened(self.note_full))
        elif obj is self.root and ev.type() == QEvent.Show:
            QTimer.singleShot(0, self._start_focus)
        return False

    def _start_focus(self):
        """When the window comes up Qt focuses the first control it finds, the rail's ring: start on the grid."""
        focus = QApplication.focusWidget()
        if focus is None or self.rail.isAncestorOf(focus):
            # an empty list has no card to start on: the window itself takes the focus, or Qt gives it to the ring
            start = self.w.grid if self.grid_stack.currentWidget() is self.w.grid else self.w
            start.setFocus(Qt.OtherFocusReason)

    # ------------------------------------------------------------------ taking it down
    def teardown(self):
        w = self.w
        if self.side_name == "settings" and not self.side.isHidden():  # edits not applied yet: see build()
            w._settings_draft = self.settings_form.result_settings()
            w._side_after = "settings"  # two rebuilds in a row: the panel, and with it the draft, is taken up again
        for t in (self.poll, self.sel_timer, self.check_timer):
            t.stop()
        for a in w.all_actions():
            w.removeAction(a)
        QApplication.instance().removeEventFilter(self.keys)
        self.root.removeEventFilter(self)
        self.note.removeEventFilter(self)
        for sig, slot in ((w.filter_box.currentIndexChanged, self._chip_from_filter),
                          (self.sel_model.selectionChanged, self._selection_moved),
                          (w.proxy.modelReset, self._selection_moved),
                          (w.statusBar().messageChanged, self._status)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        w.grid.quiet_empty = False
        w.skip.setObjectName("")
        w.skip.setText("Skip images that already have a caption")
        w.skip.setToolTip("")
        w.revise.setObjectName("")
        w.revise.setText("Revise existing captions")
        w.search.setPlaceholderText("Search captions / names")
        w.search.setMinimumWidth(0)
        w.prompt_widget.setObjectName("")
        w.prompt_widget.layout().setContentsMargins(self._prompt_margins)
        self.left_scroll.takeWidget()  # else it goes on resizing the prompt panel, against the next frame's
        for c in self._taken:
            c.setParent(None)
        w.takeCentralWidget()
        self.root.deleteLater()
        w.setStatusBar(QStatusBar())
        self.deleteLater()
