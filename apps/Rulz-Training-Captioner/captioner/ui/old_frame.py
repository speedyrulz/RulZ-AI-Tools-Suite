"""The old look's frame (2.3.0 and before): the menu bar, the toolbar, the prompt, tags and log docks and the status bar.

It arranges the window's own actions and controls; switching to the new look takes them out again first, so nothing
they hold is lost. 3.1.0 deletes this file with the old look.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDockWidget, QHBoxLayout, QLabel, QMenuBar, QPushButton, QSizePolicy, QStatusBar,
                               QToolBar, QToolButton, QWidget)

from .. import theme


class OldFrame:
    new = False
    page = None

    def __init__(self, window):
        self.w = window
        self._holders = []  # widgets of this frame that hold one of the window's controls

    # ------------------------------------------------------------------ building
    def build(self):
        w = self.w
        w._side_after = ""  # a side panel the new look would open again: the old look has none
        w._settings_draft = None  # and its edits that were not applied: they go, as with closing the panel
        w.takeCentralWidget()  # the new look's root, or nothing (the grid is set again below)
        w.setCentralWidget(w.grid)
        w.grid.show()
        self._menus()
        self._toolbar()
        self._view_toolbar()
        self._docks()
        sb = QStatusBar()
        w.setStatusBar(sb)
        sb.addWidget(w.stats, 1)
        self.review_btn = QPushButton()  # after a run, what it wrote (see review_changed)
        self.review_btn.clicked.connect(lambda _=False: w.a_review.trigger())
        self.review_btn.hide()
        sb.addPermanentWidget(self.review_btn)
        sb.addPermanentWidget(w.progress)
        w.stats.show()

    def _menus(self):
        w = self.w
        m = QMenuBar()
        w.setMenuBar(m)
        f = m.addMenu("&File")
        for a in (w.a_add, w.a_folder, w.a_folder_r, None, w.a_export, w.a_send, None, w.a_remove,
                  w.a_clear, None, w.a_exit):
            f.addSeparator() if a is None else f.addAction(a)
        f.setToolTipsVisible(True)  # the entry says why it is off
        f.aboutToShow.connect(w._update_send_action)
        ed = m.addMenu("&Edit")
        for a in (w.a_undo, w.a_redo, None, w.a_replace, w.a_add_text, w.a_remove_banned, None, w.a_checked,
                  w.a_unchecked):
            ed.addSeparator() if a is None else ed.addAction(a)
        ed.aboutToShow.connect(w._update_undo)  # the count in "Undo captioning (12)" grows during a job
        c = m.addMenu("&Captions")
        for a in (w.a_cap_all, w.a_cap_sel, w.a_recap, w.a_stop, None, w.a_vision, w.a_review, w.a_restore, None,
                  w.a_compare, w.a_folders):
            c.addSeparator() if a is None else c.addAction(a)
        c.setToolTipsVisible(True)  # the entries say why they are off
        sv = m.addMenu("&Server")
        for a in (w.a_start_srv, w.a_stop_srv, w.a_settings, None, w.a_vast, w.a_vast_runs, w.a_vast_fav,
                  w.a_vast_ignore):
            sv.addSeparator() if a is None else sv.addAction(a)
        self.view_menu = m.addMenu("&View")

    def _toolbar(self):
        w = self.w
        tb = self.toolbar = QToolBar("Main")
        tb.setMovable(False)
        w.addToolBar(tb)
        self.brand = brand = QLabel()
        brand.setPixmap(theme.logo(26))
        brand.setContentsMargins(4, 0, 14, 0)
        brand.setToolTip("Rulz Training Captioner")
        tb.addWidget(brand)
        for a in (w.a_add, w.a_folder, w.a_remove):
            tb.addAction(a)
        tb.addSeparator()
        for a in (w.a_cap_all, w.a_cap_sel, w.a_stop):
            tb.addAction(a)
        tb.widgetForAction(w.a_cap_all).setObjectName("primary")
        tb.addSeparator()
        tb.addAction(w.a_settings)
        tb.addSeparator()
        # the window's controls sit in a holder of this toolbar: taking them out again leaves the toolbar's own
        # widget actions nothing of the window's to delete
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(QLabel(" Show: "))
        row.addWidget(w.filter_box)
        row.addWidget(w.search)
        row.addWidget(QLabel("  Thumbnails: "))
        row.addWidget(w.thumb_slider)
        for c in (w.filter_box, w.search, w.thumb_slider):
            c.show()
        tb.addWidget(holder)
        self._holders.append((holder, (w.filter_box, w.search, w.thumb_slider)))
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.try_new = QToolButton()
        self.try_new.setText("Try the new UI")
        self.try_new.setToolTip("A preview of the new RulZ look. Settings in the new look has Back to the old UI.")
        self.try_new.clicked.connect(lambda: w.switch_look(True))
        tb.addWidget(self.try_new)

    def _view_toolbar(self):
        """A second row: sort, and the problem to show under Needs review (the first row is full)."""
        w = self.w
        w.addToolBarBreak()
        tb = self.view_bar = QToolBar("Sort and filter")
        tb.setMovable(False)
        w.addToolBar(tb)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(QLabel(" Sort: "))
        controls = (w.sort_box, w.sort_again_btn, w.reason_box)
        for c in controls:
            row.addWidget(c)
            c.show()
        row.addStretch(1)
        holder.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(holder)
        self._holders.append((holder, controls))

    def _docks(self):
        w = self.w
        dock = self.prompt_dock = QDockWidget("Captioning Prompt", w)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setWidget(w.prompt_widget)
        w.prompt_widget.show()
        dock.setMinimumWidth(320)
        w.addDockWidget(Qt.LeftDockWidgetArea, dock)

        self.log_dock = QDockWidget("Log", w)
        self.log_dock.setWidget(w.log_view)
        w.log_view.show()
        w.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.terms_dock = QDockWidget("Tags and words", w)
        self.terms_dock.setObjectName("terms_dock")
        self.terms_dock.setWidget(w.terms_panel)
        w.terms_panel.show()
        w.addDockWidget(Qt.RightDockWidgetArea, self.terms_dock)
        self.terms_dock.hide()
        view = self.view_menu
        view.addAction(w.a_preview)
        view.addAction(self.terms_dock.toggleViewAction())
        view.addSeparator()
        view.addAction(self.log_dock.toggleViewAction())
        view.addSeparator()
        view.addAction(w.a_light)
        self.docks = (dock, self.log_dock, self.terms_dock)
        w.prompt_dock, w.log_dock, w.terms_dock = self.docks  # as 2.3.0 had them (3.1.0 drops them with this file)

    # ------------------------------------------------------------------ what the window tells the frame
    def open_side(self, key):
        """The new look's side panels; the old look opens its dialogs and docks instead."""
        return False

    def show_log(self):
        self.log_dock.show()

    def show_settings(self, values):
        pass  # Settings is a dialog here: it can't be open while a prompt is picked

    def stats_changed(self):
        pass

    def review_changed(self, count):
        """The run that just ended wrote `count` captions (0: none, or a run goes on now)."""
        self.review_btn.setText(self.w.a_review.text())
        self.review_btn.setVisible(count > 0)

    def retheme(self):
        self.brand.setPixmap(theme.logo(26))

    # ------------------------------------------------------------------ taking it down
    def teardown(self):
        """Take the window's controls out of this frame, then remove the frame."""
        w = self.w
        for holder, controls in self._holders:
            for c in controls:
                c.setParent(None)
        for dock in self.docks:
            inner = dock.widget()
            if inner is not None:
                inner.setParent(None)
            w.removeDockWidget(dock)
            dock.deleteLater()
        w.removeToolBarBreak(self.view_bar)
        for bar in (self.toolbar, self.view_bar):
            w.removeToolBar(bar)
            bar.deleteLater()
        sb = w.statusBar()
        for c in (w.stats, w.progress):
            sb.removeWidget(c)
            c.setParent(None)
        w.prompt_dock = w.log_dock = w.terms_dock = None
        menus = w.menuBar()
        w.setMenuBar(QMenuBar())  # deletes this frame's menu bar; the actions belong to the window
        w.menuBar().hide()
        del menus
        w.takeCentralWidget()  # the grid: the next frame places it
        w.grid.setParent(None)
