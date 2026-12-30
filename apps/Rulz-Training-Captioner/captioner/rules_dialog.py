"""Remove banned words from many captions at once, after a preview."""
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QRadioButton, QVBoxLayout)

from . import edits, theme

PREVIEW_MAX = 100  # captions listed in the preview (the count above it is for all of them)


class RemoveBannedDialog(QDialog):
    """`captions(scope)` gives [(row, caption)] for "selected" or "shown"; `apply(changes, label)` saves
    [(row, new caption)] and returns (captions changed, error messages, files skipped) or None when cancelled, the
    same as for BulkEditDialog. The dialog stays open after Remove, so what is left can be looked at."""

    LABEL = "remove banned words"

    def __init__(self, captions, apply, selected, shown, words, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Remove banned words")
        self.setMinimumSize(560, 480)
        self.captions, self.apply_changes, self.words = captions, apply, tuple(words)
        self.last = ""
        self.shown = None  # the changes the preview lists

        intro = QLabel("Takes these words out of the captions, whole words or phrases in any case: "
                       + ", ".join(self.words) + ". Nothing else is changed; the words go, and the commas "
                       "and spaces around them are tidied up.")
        intro.setWordWrap(True)
        self.r_selected = QRadioButton("The " + theme.plural(selected, "selected image"))
        self.r_shown = QRadioButton(f"All {theme.plural(shown, 'image')} shown in the grid")
        self.r_selected.setEnabled(selected > 0)
        (self.r_selected if selected > 1 else self.r_shown).setChecked(True)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.note.fontMetrics().lineSpacing() * 3)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QPlainTextEdit.WidgetWidth)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.remove_btn = self.buttons.addButton("Remove", QDialogButtonBox.ApplyRole)
        self.remove_btn.setObjectName("primary")
        self.remove_btn.setDefault(True)
        self.remove_btn.clicked.connect(self.run)
        # Close would take Enter from the default button and close the dialog with nothing done
        self.buttons.button(QDialogButtonBox.Close).setAutoDefault(False)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.r_selected)
        lay.addWidget(self.r_shown)
        lay.addWidget(self.note)
        lay.addWidget(self.preview, 1)
        lay.addWidget(self.buttons)
        for r in (self.r_selected, self.r_shown):
            r.toggled.connect(lambda _: self._scope_changed())
        self.count()

    def scope(self):
        return "selected" if self.r_selected.isChecked() else "shown"

    def _scope_changed(self):
        self.last = ""
        self.count()

    def plan(self):
        captions = self.captions(self.scope())
        return edits.plan_removal(captions, self.words) + (len(captions),)

    def count(self):
        """Say what Remove would do, list the first changes, and switch Remove off when that is nothing."""
        changes, preview, removed, empty, total = self.plan()
        self.shown = changes
        self.remove_btn.setEnabled(bool(changes))
        now = (f"{len(changes):,} of {theme.plural(total, 'caption')} would change ({theme.plural(removed, 'word')} removed)."
               if changes else f"No caption of the {total:,} looked at has a banned word.")
        if empty:
            now += f" {len(empty):,} would be empty, skipped."
        self.note.setText(f"{self.last}\n{now}" if self.last else now)
        lines = [f"{old}\n    \u2192 {new}" for _, old, new in preview[:PREVIEW_MAX]]
        if len(preview) > PREVIEW_MAX:
            lines.append(f"\u2026and {len(preview) - PREVIEW_MAX:,} more")
        self.preview.setPlainText("\n\n".join(lines))

    def run(self):
        changes = self.plan()[0]
        if changes != self.shown:  # captions changed since the preview: nobody has seen this list
            self.last = "Captions changed since this preview was made. Check the list again, then press Remove."
            return self.count()
        if not changes:
            return self.count()
        result = self.apply_changes(changes, self.LABEL)
        if result is None:
            self.last = "Cancelled: nothing was changed."
            return self.count()
        changed, errors, skipped = result
        self.last = f"Changed {theme.plural(changed, 'caption')}. Ctrl+Z in the main window takes it back."
        if errors:
            self.last += f" {len(errors):,} couldn't be saved (see {theme.where('View ▸ Log', 'the Log panel')})."
        if skipped:
            self.last += (f" {len(skipped):,} left as they are: another program changed the caption file since "
                          f"it was loaded (see {theme.where('View ▸ Log', 'the Log panel')}; the caption shown is the one on disk now).")
        self.count()
