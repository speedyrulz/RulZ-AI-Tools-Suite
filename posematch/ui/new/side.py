"""The new look's side panels: Settings and Help.

Settings holds the same fields as the old look's Settings dialog (it is that dialog, shown in the
panel): the engine, the card and the idle minutes still wait for **Apply** (a new engine or
card restarts the engine). **Look for new images** and the appearance choices (light mode, the page size
and **Back to the old UI**) apply at once.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QSpinBox, QVBoxLayout, QWidget

from .. import theme
from ..dialogs import SettingsDialog
from ..widgets import Button, Label, Stepper, Switch


class SettingsSection(SettingsDialog):
    """The Settings dialog as the body of the side panel: no title (the panel has one), no Cancel
    (the panel's close button), no theme box (Light mode below does that at once), and Apply keeps
    the panel open."""

    def __init__(self, window) -> None:
        running = {"engine": window.engine, "device": window.device,
                   "idle_minutes": window.idle_minutes, "theme": window.mode}
        super().__init__(window.settings, window._card_lister, None, running,
                         clear_enabled=not (window.library_panel.is_running()
                                            or window.library_panel.removing))
        self.setWindowFlags(Qt.WindowType.Widget)
        self.setModal(False)
        self.setMinimumWidth(0)
        self._window = window
        theme.set_margins(self.outer, 24, 4, 24, 24, 12)
        self.title_label.setVisible(False)
        self.cancel_button.setVisible(False)
        self._hide_theme_box()
        for combo in (self.engine_combo, self.card_combo):  # a long card name must not widen the panel
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        self.applied.connect(window._on_settings_applied)
        self.new_files_switch.toggled.connect(self._new_files_toggled)
        self.clear_results_requested.connect(window._confirm_clear_results)
        window.settings_dialog = self
        window._sync_clear_button()
        self._move_apply_up()
        self._add_appearance()
        self.outer.addStretch(1)  # the panel's content packs to the top

    def _move_apply_up(self) -> None:
        """Apply right under the fields it applies (engine, card, idle minutes), not at the foot."""
        self.outer.removeItem(self.footer)
        index = self.body.indexOf(self.idle_spin)
        self.footer.setContentsMargins(0, int(theme.SPACE["space-2"]), 0, int(theme.SPACE["space-3"]))
        self.body.insertLayout(index + 1, self.footer)
        QWidget.setTabOrder(self.idle_spin, self.apply_button)
        QWidget.setTabOrder(self.apply_button, self.new_files_switch)

    def _hide_theme_box(self) -> None:
        self.theme_combo.setVisible(False)
        for index in range(self.body.count()):
            label = self.body.itemAt(index).widget()
            if isinstance(label, Label) and label.text() == "Theme":
                label.setVisible(False)

    def _add_appearance(self) -> None:
        w = self._window
        box = QVBoxLayout()
        box.setSpacing(int(theme.SPACE["space-3"]))
        box.addSpacing(int(theme.SPACE["space-2"]))
        box.addWidget(Label("Appearance", "card-title"))
        box.addWidget(Label("These apply at once.", "caption", "muted"))
        box.addSpacing(int(theme.SPACE["space-1"]))

        light = QHBoxLayout()
        self.light_switch = Switch("Light mode", w.mode == theme.LIGHT)
        self.light_switch.toggled.connect(lambda on: w.set_theme(theme.LIGHT if on else theme.DARK))
        light.addWidget(Label("Light mode", "ui", "text"))
        light.addStretch(1)
        light.addWidget(self.light_switch)
        box.addLayout(light)

        size = QHBoxLayout()
        self.page_spin = QSpinBox()
        self.page_spin.setRange(theme.PAGE_MIN, theme.PAGE_MAX)
        self.page_spin.setSingleStep(theme.PAGE_STEP)
        self.page_spin.setSuffix("%")
        self.page_spin.setValue(w.settings.page_size)
        self.page_spin.setAccessibleName("Page size")
        self.page_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.page_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_spin.setFixedWidth(theme.px(96))
        self.page_spin.setKeyboardTracking(False)  # typed digits apply on Enter or leaving the box
        self.page_spin.valueChanged.connect(self._page_size_changed)
        self.page_stepper = Stepper(self.page_spin, "Page size")
        size.addWidget(Label("Page size", "ui", "text"))
        size.addStretch(1)
        size.addWidget(self.page_stepper)
        box.addLayout(size)
        box.addWidget(self._caption(f"{theme.PAGE_MIN}% to {theme.PAGE_MAX}%; {theme.PAGE_DEFAULT}% is the default."))

        back = QHBoxLayout()
        self.old_ui_button = Button("Back to the old UI", "secondary", "sm", icon="arrow-left")
        self.old_ui_button.clicked.connect(lambda _checked=False: w.switch_look(False))
        back.addWidget(self.old_ui_button)
        back.addStretch(1)
        box.addLayout(back)
        box.addWidget(self._caption("The new look is a preview: the old one stays until it becomes the default."))
        self.outer.addLayout(box)

    @staticmethod
    def _caption(text: str) -> Label:
        label = Label(text, "caption", "faint")
        label.setWordWrap(True)
        return label

    def retheme(self) -> None:
        """The theme was switched (here or from the rail): the switch shows it."""
        light = self._window.mode == theme.LIGHT
        if self.light_switch.isChecked() != light:
            self.light_switch.blockSignals(True)
            self.light_switch.setChecked(light)
            self.light_switch.blockSignals(False)
            self.light_switch.update()

    def _page_size_changed(self, value: int) -> None:
        snapped = theme.clean_page_size(value)
        if snapped != value:
            self.page_spin.setValue(snapped)  # comes back here with the snapped value
            return
        self._window.set_page_size(snapped)
        self.page_spin.setFixedWidth(theme.px(96))

    def _new_files_toggled(self, on: bool) -> None:
        """It applies at once, not with Apply (which is about the engine)."""
        self._initial["check_new_files"] = on
        self.applied.emit({"check_new_files": on})

    def apply(self) -> None:
        """Apply what changed and stay open: what the panel shows is now the starting point."""
        self.applied.emit(self.changed())
        self._initial = self.values()
        if self.cards:  # "was not found" is dealt with; a lookup that runs or failed still is so
            self.card_note.setVisible(False)

    def closing(self) -> None:
        """The panel is closing: stop listening for the card lookup."""
        self._on_finished()
        if self._window.settings_dialog is self:
            self._window.settings_dialog = None


_HELP = [
    ("How to match", [
        "Drop an image on the input (or paste it with Ctrl+V, or Browse). Its person is found and "
        "drawn as a skeleton.",
        "Pick a library: a set of your folders. New library makes one; Analyse finds the poses in "
        "its images once, and they are saved for every later search.",
        "The results are the library's images, best match first. Double-click one (or press Enter) "
        "to compare it with the input side by side.",
    ]),
    ("Pose and Facing", [
        "Pose: how alike the limbs are bent and placed, 0 to 100.",
        "Facing: how alike the way the body faces the camera is. The two sliders set how much each "
        "counts in the score.",
        "Mirrored: the match is better flipped left to right. Turn Match mirrored poses off to "
        "keep only matches the right way round.",
    ]),
    ("Minimum score and Show top", [
        "Results under the minimum score are hidden, and only the best ones up to Show top are shown.",
    ]),
    ("Search options", [
        "Facing wanted: look for references that face another way than the input does, for example "
        "in profile. The pose stays the same.",
        "Compare: turn arms, legs or head off to leave them out of the score. A part stays on when "
        "too little of the input would be left to compare.",
        "Check everyone in a photo: rank each picture by the best matching person in it, not only "
        "the main one. A result matched by someone else outlines that person.",
        "Show only: hide results by the way they face, by how many limbs were compared, or when "
        "their arms or legs are not in frame. In frame means inside the picture. With the NLF "
        "engine, a limb hidden behind something still counts.",
        "Reset options puts all of this back.",
    ]),
    ("Similar poses", [
        "Group similar poses, in Search options, shows nearly the same poses, facing the same way, "
        "as one tile: the best of them. Show top then counts tiles. Similar sets how alike they must "
        "be: higher means more alike. Only the first 500 results are grouped.",
        "A +4 badge marks a tile that stands for four more. Click the badge, press Space or choose "
        "Show similar to see them; Back or Esc returns to the list. Copy, save, drag, pin and hide "
        "act only on the tiles you selected: hide a group's tile and the next best takes its place. "
        "Select all similar opens a group with every one selected.",
    ]),
    ("Batch", [
        "Press Batch on the input, or drop several images, to match many images against the chosen "
        "library. Set the matches per image, then press Start. It uses the sliders and options as "
        "they are at that moment.",
        "Every match starts picked. Click one to leave it out (Space with the keyboard), double-click "
        "it to compare. Where an image has several people, Person 1 of 2 chooses who is matched.",
        "Save picks copies the picked matches into a folder, each named after its input, its number "
        "and the reference; mirrored ones are flipped unless you turn that off. Closing the Batch "
        "window does not stop the batch.",
    ]),
    ("Into ComfyUI", [
        "Right-click a result (or use the buttons in the compare window) to copy the image, copy its "
        "path, open its folder or save a copy, flipped when the match is mirrored. Drag a result "
        "into ComfyUI to drop the file there.",
    ]),
    ("Shortlist", [
        "Right-click a result to pin or hide it. A hidden picture leaves the matches. The Pinned and "
        "Hidden chips above the results show the marked pictures of this ranking, whatever the "
        "minimum score, Show top and Show only say; Show again brings a hidden one back.",
        "A pin badge marks a pinned picture, a check one you have copied, saved or dragged out. "
        "Clear used mark takes the check away, Clear all used marks every one.",
        "Select several results with Ctrl+click, Shift+click or Ctrl+A, then right-click one of them "
        "to save copies of all, or to pin or hide them. Save mirrored ones flipped chooses how the "
        "mirrored matches are saved; the Stop saving button ends a long save.",
        "Marks belong to the picture, in every library. They stay when you clear the saved results "
        "or remove a library. A moved or renamed picture has none.",
    ]),
    ("New images", [
        "The Library panel says how many images are new or changed since the last Analyse, when you "
        "choose a library or come back to the window. Nothing is analysed until you press Analyse. "
        "Look for new images in Settings turns this off.",
    ]),
    ("Pose skeleton", [
        "Right-click a result, or the input or reference in the compare window, to copy or save the "
        "pose skeleton: the OpenPose picture that ControlNet reads. A mirrored match also offers it "
        "flipped.",
        "It has no hands and no face, and where a hidden limb is drawn it is the model's guess.",
    ]),
    ("Keys", [
        "Ctrl+V pastes an image as the input. Enter opens the current result. P pins and H hides "
        "the selected results; when all of them already are, it takes the mark away. Ctrl+A selects "
        "every result shown. Space opens a tile's similar poses and Esc goes back. Esc closes a panel or "
        "dialog. Tab moves between the controls.",
    ]),
]


class HelpSection(QWidget):
    """What the app does and how, in short sections."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sideBody")
        col = QVBoxLayout(self)
        theme.set_margins(col, 24, 4, 24, 24, 8)
        for title, paragraphs in _HELP:
            heading = Label(title, "card-title")
            col.addSpacing(theme.px(8))
            col.addWidget(heading)
            for text in paragraphs:
                label = Label(text, "body", "muted")
                label.setWordWrap(True)
                label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                col.addWidget(label)
        col.addStretch(1)
