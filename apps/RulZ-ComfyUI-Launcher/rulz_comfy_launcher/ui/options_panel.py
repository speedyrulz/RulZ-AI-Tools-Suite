"""The list of ComfyUI command line options, with a tick box for each one."""
from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import (QApplication, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget)

from ..model import OptionState
from ..options import (CATEGORY_ORDER, MANAGED_OPTIONS, UNKNOWN_CATEGORY, Catalog, OptionSpec,
                       unknown_spec)
from . import theme
from .widgets import CollapsibleSection, NoWheelComboBox, chain_tab_order


def _placeholder(spec: OptionSpec, windows: bool = False) -> str:
    default = spec.default_text()
    if spec.kind == "optional":
        const = "" if spec.const is None else str(spec.const)
        return f"optional (uses {const} when empty)" if const else "optional"
    if spec.kind == "multi":
        if spec.choices:
            lead = "empty = all, or: " if spec.min_values == 0 else ""
            return lead + " ".join(spec.choices)
        if spec.metavar:
            return f"{spec.metavar}  (separate several with spaces)"
        return "separate several with spaces"
    if spec.kind == "value" and spec.repeat:
        return f"{spec.metavar or 'value'}  (separate several with spaces)"
    if default:
        return f"default: {default}"
    if spec.type == "path":
        return ("Windows path, for example D:\\output" if windows
                else "Linux path, for example /mnt/f/output")
    return spec.metavar or ""


class OptionRow(QWidget):
    changed = Signal(str)   # option name

    def __init__(self, spec: OptionSpec, parent=None, windows: bool = False):
        super().__init__(parent)
        self.spec = spec
        self._loading = False
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 3, 0, 3)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        grid.setColumnStretch(1, 1)

        self.check = QCheckBox(spec.name)
        self.check.setFont(theme.mono_font())
        self.check.setMinimumWidth(270)
        self.check.toggled.connect(self._on_toggled)
        grid.addWidget(self.check, 0, 0)

        self.combo: NoWheelComboBox | None = None
        self.edit: QLineEdit | None = None
        if spec.kind != "flag":
            if spec.choices and spec.kind in ("value", "optional") and not spec.repeat:
                self.combo = NoWheelComboBox()
                self.combo.addItems(list(spec.choices))
                self.combo.setMaximumWidth(260)
                self.combo.currentTextChanged.connect(self._on_edited)
                grid.addWidget(self.combo, 0, 1, Qt.AlignmentFlag.AlignLeft)
            else:
                self.edit = QLineEdit()
                self.edit.setPlaceholderText(_placeholder(spec, windows))
                if spec.kind in ("value", "optional") and not spec.repeat:
                    if spec.type == "int":
                        self.edit.setValidator(QIntValidator(self.edit))
                        self.edit.setMaximumWidth(260)
                    elif spec.type == "float":
                        validator = QDoubleValidator(self.edit)
                        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
                        validator.setLocale(QLocale.c())   # always "." as the decimal point
                        self.edit.setValidator(validator)
                        self.edit.setMaximumWidth(260)
                self.edit.textChanged.connect(self._on_edited)
                if self.edit.maximumWidth() < 1000:
                    self.edit.setMinimumWidth(200)
                    grid.addWidget(self.edit, 0, 1, Qt.AlignmentFlag.AlignLeft)
                else:
                    grid.addWidget(self.edit, 0, 1)

        for field in (self.combo, self.edit):
            if field is not None:
                field.setAccessibleName(f"Value for {spec.name}")

        help_text = spec.help
        self.help = QLabel(help_text)
        self.help.setObjectName("hint")
        self.help.setWordWrap(True)
        self.help.setContentsMargins(24, 0, 0, 2)
        # Added to the layout before it is shown: a widget that is made visible
        # while it has no parent opens as a window of its own for a moment.
        grid.addWidget(self.help, 1, 0, 1, 2)
        self.help.setVisible(bool(help_text))
        self._sync_editor()

    def set_exclusive_hint(self, names: list[str]):
        if names:
            self.check.setToolTip("Only one of these can be on at a time:\n" + "\n".join([self.spec.name, *names]))

    def is_on(self) -> bool:
        return self.check.isChecked()

    def state(self) -> OptionState:
        if self.combo is not None:
            value = self.combo.currentText()
        elif self.edit is not None:
            value = self.edit.text()
        else:
            value = ""
        return OptionState(enabled=self.check.isChecked(), value=value)

    def set_state(self, state: OptionState | None):
        self._loading = True
        state = state or OptionState()
        self.check.setChecked(state.enabled)
        if self.combo is not None:
            while self.combo.count() > len(self.spec.choices):
                self.combo.removeItem(self.combo.count() - 1)   # the unknown value of the last configuration
            index = self.combo.findText(state.value)
            if index < 0 and state.value:
                # Saved, but not a choice of this ComfyUI: shown as it is, because it is what would be used.
                self.combo.addItem(state.value)
                index = self.combo.count() - 1
            elif index < 0:
                default = self.spec.default_text()
                index = max(0, self.combo.findText(default))
            self.combo.setCurrentIndex(index)
        elif self.edit is not None:
            self.edit.setText(state.value)
        self._loading = False
        self._sync_editor()

    def set_checked_silently(self, checked: bool):
        self._loading = True
        self.check.setChecked(checked)
        self._loading = False
        self._sync_editor()

    def _sync_editor(self):
        on = self.check.isChecked()
        for editor in (self.combo, self.edit):
            if editor is not None:
                editor.setEnabled(on)

    def _on_toggled(self, _checked):
        self._sync_editor()
        if not self._loading:
            self.changed.emit(self.spec.name)
            if self.check.isChecked() and self.edit is not None and not self.edit.text():
                self.edit.setFocus()

    def _on_edited(self, _text):
        if not self._loading:
            self.changed.emit(self.spec.name)


def _same_options(a: Catalog | None, b: Catalog | None) -> bool:
    """Whether two option lists give the same rows (two installs of one ComfyUI version, for example)."""
    if a is None or b is None:
        return False
    return a is b or (a.options == b.options and a.groups == b.groups)


class OptionsPanel(QWidget):
    changed = Signal()
    refresh_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._catalog: Catalog | None = None
        self._built_catalog: Catalog | None = None   # the catalog the rows on screen were built from
        self._options: dict[str, OptionState] | None = None
        self._windows = False   # the paths typed here are Windows paths
        self._rows: dict[str, OptionRow] = {}              # only the rows built so far
        self._built_specs: list[OptionSpec] = []
        self._sections: dict[str, CollapsibleSection] = {}
        self._section_rows: dict[str, list[OptionRow]] = {}   # built rows of each section
        # Rows are built when their section is first opened (by the user, because an option in it
        # is on, or because the search shows it); until then the specs stand in for them.
        self._section_specs: dict[str, list[OptionSpec]] = {}
        self._built_sections: set[str] = set()
        self._spec_category: dict[str, str] = {}
        self._search_text: dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setAccessibleName("Search options")
        self.search.setPlaceholderText("Search options, for example vram, attention, preview ...")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        self.only_enabled = QCheckBox("Only show enabled")
        self.only_enabled.toggled.connect(self._apply_filter)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.only_enabled)
        layout.addLayout(bar)

        source = QHBoxLayout()
        self.source_label = QLabel()
        self.source_label.setObjectName("hint")
        self.refresh_button = QPushButton("Re-read from ComfyUI")
        self.refresh_button.setProperty("flat", True)
        self.refresh_button.setProperty("controlSize", "sm")
        self.refresh_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.refresh_button.setToolTip("Ask this ComfyUI install which options it supports. "
                                       "Use it after updating ComfyUI.")
        self.refresh_button.clicked.connect(self.refresh_requested)
        source.addWidget(self.source_label, 1)
        source.addWidget(self.refresh_button)
        layout.addLayout(source)

        self._host = QWidget()
        self._host_layout = QVBoxLayout(self._host)
        self._host_layout.setContentsMargins(0, 0, 0, 0)
        self._host_layout.setSpacing(0)
        layout.addWidget(self._host)

        self.empty_label = QLabel("No option matches.")
        self.empty_label.setObjectName("muted")
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)

    # -- data in ------------------------------------------------------------
    def set_busy(self, busy: bool):
        self.refresh_button.setEnabled(not busy)
        self.refresh_button.setText("Reading ..." if busy else "Re-read from ComfyUI")

    def set_windows(self, windows: bool):
        """Whether the configuration runs on Windows: the example in the empty path fields follows."""
        if windows == self._windows:
            return
        self._windows = windows
        for row in self._rows.values():
            if row.edit is not None:
                row.edit.setPlaceholderText(_placeholder(row.spec, windows))

    def set_catalog(self, catalog: Catalog):
        self._catalog = catalog
        self._build()

    def set_options(self, options: dict[str, OptionState] | None, catalog: Catalog | None = None):
        """Show a profile's options. The dictionary is edited in place. A catalog given here
        replaces the current one without building first: the rows are built once, for both."""
        self._options = options
        if catalog is not None:
            self._catalog = catalog
        if self._section_specs and _same_options(self._catalog, self._built_catalog) \
                and self._specs() == self._built_specs:
            # Same set of rows as before: only the ticks and values change.
            # Another install: the sections the user opened stay open, as after a build.
            keep = self._catalog is not self._built_catalog
            self._built_catalog = self._catalog
            self.source_label.setText(f"Option list: {self._catalog.label()}")
            for name, row in self._rows.items():
                row.set_state(options.get(name) if options else None)
                row.setEnabled(options is not None)
            for category, section in self._sections.items():
                section.set_expanded(self._count_on(category) > 0 or (keep and section.is_expanded()))
            self._update_badges()
            self._apply_filter()
            return
        self._build()

    def catalog(self) -> Catalog | None:
        return self._catalog

    # -- building -----------------------------------------------------------
    def _specs(self) -> list[OptionSpec]:
        catalog = self._catalog
        specs = list(catalog.visible()) if catalog else []
        if catalog and self._options:
            for name in sorted(self._options):
                state = self._options[name]
                if (state.enabled or state.value) and catalog.get(name) is None \
                        and name not in MANAGED_OPTIONS:
                    specs.append(unknown_spec(name, bool(state.value.strip())))
        return specs

    def _build(self):
        expanded = {name for name, section in self._sections.items() if section.is_expanded()}
        first_build = not self._sections
        while self._host_layout.count():
            item = self._host_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._rows.clear()
        self._sections.clear()
        self._section_rows.clear()
        self._section_specs.clear()
        self._built_sections.clear()
        self._spec_category.clear()
        self._search_text.clear()
        catalog = self._catalog
        self._built_catalog = catalog
        if catalog is None:
            return
        self.source_label.setText(f"Option list: {catalog.label()}")

        by_category: dict[str, list[OptionSpec]] = {}
        specs = self._specs()
        self._built_specs = specs   # not only the names: an unknown option has a value field or not
        for spec in specs:
            by_category.setdefault(spec.category, []).append(spec)
            self._spec_category[spec.name] = spec.category
            self._search_text[spec.name] = (spec.name + " " + spec.help).lower()
        order = [UNKNOWN_CATEGORY] + CATEGORY_ORDER
        for category in sorted(by_category, key=lambda c: order.index(c) if c in order else len(order)):
            section = CollapsibleSection(category)
            self._sections[category] = section
            self._section_rows[category] = []
            self._section_specs[category] = by_category[category]
            # Opening a section, whoever does it, builds its rows.
            section.button.toggled.connect(lambda checked, c=category: checked and self._ensure_built(c))
            self._host_layout.addWidget(section)

        # The headers first: the rows of a section are chained after its header when they are made.
        chain_tab_order(self.refresh_button, [section.button for section in self._sections.values()])
        for category, section in self._sections.items():
            has_enabled = self._count_on(category) > 0
            section.set_expanded(has_enabled or (category in expanded and not first_build))
        self._update_badges()
        self._apply_filter()

    def _ensure_built(self, category: str):
        """Make the rows of one section, once. They take their state from the profile's options."""
        section = self._sections.get(category)
        catalog = self._built_catalog
        if section is None or catalog is None or category in self._built_sections:
            return
        self._built_sections.add(category)
        needle, only_enabled = self._filter_state()
        rows = self._section_rows[category]
        # The section is open already: rows added to a visible page are styled and laid out one by one, so its
        # (still empty) content is hidden while they are made.
        shown = not section.content.isHidden()
        section.content.hide()
        for spec in self._section_specs[category]:
            row = OptionRow(spec, section.content, self._windows)
            row.set_exclusive_hint(catalog.exclusive_with(spec.name))
            row.set_state(self._options.get(spec.name) if self._options else None)
            row.setEnabled(self._options is not None)
            row.changed.connect(self._on_row_changed)
            section.content_layout.addWidget(row)
            if not self._shown(spec.name, needle, only_enabled):
                row.setVisible(False)
            self._rows[spec.name] = row
            rows.append(row)
        chain_tab_order(section.button, [w for row in rows for w in (row.check, row.combo, row.edit)
                                         if w is not None])
        section.content.setVisible(shown)

    def _is_on(self, name: str) -> bool:
        row = self._rows.get(name)
        if row is not None:
            return row.is_on()
        state = self._options.get(name) if self._options else None
        return bool(state and state.enabled)

    def _count_on(self, category: str) -> int:
        return sum(1 for spec in self._section_specs[category] if self._is_on(spec.name))

    def _filter_state(self) -> tuple[str, bool]:
        return self.search.text().strip().lower(), self.only_enabled.isChecked()

    def _shown(self, name: str, needle: str, only_enabled: bool) -> bool:
        return (not needle or needle in self._search_text[name]) and (not only_enabled or self._is_on(name))

    # -- edits --------------------------------------------------------------
    def _on_row_changed(self, name: str):
        if self._options is None or self._catalog is None:
            return
        row = self._rows[name]
        state = row.state()
        if state.enabled:
            # Options in one mutually exclusive group behave like radio buttons.
            for other in self._catalog.exclusive_with(name):
                if other in self._spec_category:
                    self._ensure_built(self._spec_category[other])
                other_row = self._rows.get(other)
                if other_row is not None and other_row.is_on():
                    other_row.set_checked_silently(False)
                    self._store(other, other_row.state())
        self._store(name, state)
        self._update_badges()
        if self.only_enabled.isChecked():
            self._apply_filter()
        self.changed.emit()

    def _store(self, name: str, state: OptionState):
        if self._options is None:
            return
        if state.enabled or state.value.strip():
            self._options[name] = state
        else:
            self._options.pop(name, None)

    def _update_badges(self):
        for category, section in self._sections.items():
            count = self._count_on(category)
            section.set_badge(f"{count} on" if count else "")

    def _apply_filter(self, *_):
        needle, only_enabled = self._filter_state()
        # Rows added to a visible page are styled and laid out one by one, which took most of a second for a
        # first search. So the page is hidden while rows are made, but not when a row has the keyboard focus:
        # hiding would move it.
        hide = ((needle or only_enabled) and self._host.isVisible()
                and not self._host.isAncestorOf(QApplication.focusWidget())
                and any(category not in self._built_sections
                        and any(self._shown(spec.name, needle, only_enabled) for spec in specs)
                        for category, specs in self._section_specs.items()))
        if hide:
            self._host.hide()
        try:
            self._filter_sections(needle, only_enabled)
        finally:
            if hide:
                self._host.show()

    def _filter_sections(self, needle: str, only_enabled: bool):
        any_visible = False
        for category, section in self._sections.items():
            # Decided from the specs, so a section that is not built yet can still match.
            visible_rows = sum(self._shown(spec.name, needle, only_enabled)
                               for spec in self._section_specs[category])
            if visible_rows and (needle or only_enabled):
                section.set_expanded(True)   # builds the rows
            for row in self._section_rows[category]:
                row.setVisible(self._shown(row.spec.name, needle, only_enabled))
            section.setVisible(visible_rows > 0)
            any_visible = any_visible or visible_rows > 0
        self.empty_label.setVisible(not any_visible and bool(self._sections))
