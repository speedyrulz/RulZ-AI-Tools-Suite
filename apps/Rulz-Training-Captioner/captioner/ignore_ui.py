"""Qt pieces for the shared ignored-machines list: the note prompt, the Ignore action and the Settings list."""
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import vast_ignore

SHARED_NOTE = ("These lists are shared by all RulZ apps: a machine ignored or starred in one applies in all of them. "
               "A machine is either a favorite or ignored.")
HIDDEN_TEXT = "Hidden: this machine is on your ignored list."


def ask_note(parent, what, title="Ignore this machine"):
    """The optional note (at most 200 characters). Returns the text, or None when cancelled."""
    dlg = QInputDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setLabelText(f"{what}\n\nNote (optional, for your own reference):")
    dlg.setTextValue("")
    edit = dlg.findChild(QLineEdit)
    if edit is not None:
        edit.setMaxLength(vast_ignore.NOTE_MAX)
    note = dlg.textValue().strip() if dlg.exec() else None
    dlg.deleteLater()
    return note


def ignore_machine(parent, machine_id, what, gpu="", host_id=None, note=None):
    """Ask for a note and add the machine. True when it is on the list afterwards. Never stops anything."""
    if vast_ignore.machine_key(machine_id) is None:
        QMessageBox.warning(parent, "Ignore this machine", "vast.ai did not say which machine this is, so it can't "
                            "be ignored.")
        return False
    if note is None:
        note = ask_note(parent, what)
        if note is None:
            return False
    try:
        vast_ignore.add(machine_id, note, gpu=gpu, host_id=host_id)
    except vast_ignore.IgnoreError as e:
        QMessageBox.warning(parent, "Ignore this machine", str(e))
        return False
    return True


def un_ignore_machine(parent, machine_id):
    try:
        vast_ignore.remove(machine_id)
    except vast_ignore.IgnoreError as e:
        QMessageBox.warning(parent, "Un-ignore", str(e))
        return False
    return True


def favorite_machine(parent, machine_id, what, gpu="", host_id=None, dph=None, note=None):
    """Ask for a note and star the machine (the GPU and $/hour are saved automatically). Never stops anything."""
    if vast_ignore.machine_key(machine_id) is None:
        QMessageBox.warning(parent, "Favorite", "vast.ai did not say which machine this is, so it can't be starred.")
        return False
    if note is None:
        note = ask_note(parent, what, "Favorite machine")
        if note is None:
            return False
    try:
        vast_ignore.add_favorite(machine_id, note, gpu=gpu, host_id=host_id, dph=dph)
    except vast_ignore.IgnoreError as e:
        QMessageBox.warning(parent, "Favorite", str(e))
        return False
    return True


def remove_favorite(parent, machine_id):
    try:
        vast_ignore.remove_favorite(machine_id)
    except vast_ignore.IgnoreError as e:
        QMessageBox.warning(parent, "Remove favorite", str(e))
        return False
    return True


def _table(columns):
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.NoSelection)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setSectionResizeMode(columns.index("Note"), QHeaderView.Stretch)
    return t


class IgnoredList(QWidget):
    """The 'vast.ai machines' section of Settings: Favorites and Ignored. Changes apply at once (shared file)."""
    FAV_COLUMNS = ["Machine", "GPU", "$/hour seen", "Note", "Added", "App", ""]
    COLUMNS = ["Machine", "GPU", "Note", "Added", "App", ""]

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        title = QLabel("vast.ai machines")
        title.setStyleSheet("font-weight: 600;")
        lay.addWidget(title)
        note = QLabel(SHARED_NOTE + " Machines stay on a list until you remove them.")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addWidget(QLabel("Favorites"))
        self.fav_table = _table(self.FAV_COLUMNS)
        lay.addWidget(self.fav_table, 1)
        lay.addWidget(QLabel("Ignored"))
        self.table = _table(self.COLUMNS)
        lay.addWidget(self.table, 1)
        self.refresh()

    def refresh(self):
        ignored, favorites, err = vast_ignore.read_all()
        self.status.setText(err)
        favs, items = vast_ignore.favorite_entries(), vast_ignore.entries()
        self.fav_table.setRowCount(len(favs))
        for i, (mid, e) in enumerate(favs):
            dph = e.get("dph")
            cells = [str(mid), str(e.get("gpu") or ""),
                     f"${dph:.3f}" if isinstance(dph, (int, float)) and not isinstance(dph, bool) else "",
                     str(e.get("note") or ""), str(e.get("added") or ""), str(e.get("app") or "")]
            for j, text in enumerate(cells):
                self.fav_table.setItem(i, j, QTableWidgetItem(text))
            b = QPushButton("Remove favorite")
            b.clicked.connect(lambda _=False, m=mid: self._remove_fav(m))
            self.fav_table.setCellWidget(i, 6, b)
        self.table.setRowCount(len(items))
        for i, (mid, e) in enumerate(items):
            cells = [str(mid), str(e.get("gpu") or ""), str(e.get("note") or ""), str(e.get("added") or ""),
                     str(e.get("app") or "")]
            for j, text in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(text))
            b = QPushButton("Un-ignore")
            b.clicked.connect(lambda _=False, m=mid: self._remove(m))
            self.table.setCellWidget(i, 5, b)

    def _remove(self, mid):
        if un_ignore_machine(self, mid):
            self.refresh()

    def _remove_fav(self, mid):
        if remove_favorite(self, mid):
            self.refresh()
