"""Settings tab: folders to scan, WSL distro, hashing & Civitai options, and theme."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .common import fmt_date, fmt_size, focus_element, in_slot, name_dialog, notify_error, notify_ok, page_slot
from .theme import PageLook


ROOT_KIND_LABELS = {'comfyui': 'ComfyUI', 'trainer': 'Trainer', 'llm': 'LLM', 'hf_cache': 'Hugging Face cache',
                    'custom': 'Custom'}
HOLDING_DAYS_MAX = 3650
AUTO_RESCAN_MIN = 5  # minutes; 0 = off
AUTO_RESCAN_MAX = 1440
VERIFY_DAYS_MAX = 365  # disk health re-check: 0 = never
VERIFY_BUDGET_MIN = 10  # GB read per run
VERIFY_BUDGET_MAX = 100000
VERIFY_BUDGET_DEFAULT = 200


class SettingsTab:
    """Manages Library settings through the Library service API."""

    def __init__(self, library: Any, look: PageLook, on_roots_changed: Callable[[], None] | None = None) -> None:
        self.library = library
        self.look = look
        self.on_roots_changed = on_roots_changed
        self.appearance_extra: Callable[[], None] | None = None  # set by the new look's frame (0.12.0)

        self._roots_box: Any = None
        self._side_select: Any = None
        self._path_input: Any = None
        self._label_input: Any = None
        self._add_button: Any = None
        self._detect_button: Any = None
        self._distro_select: Any = None
        self._distro_timer: Any = None
        self._distro_ticks = 0
        self._syncing_distro = False
        self._saving_distro = False  # a distro save is in flight: the poll must not reset the dropdown meanwhile
        self._distro_note: Any = None
        self._hash_auto_switch: Any = None
        self._civitai_auto_switch: Any = None
        self._civitai_previews_switch: Any = None
        self._civitai_updates_switch: Any = None
        self._updates_button: Any = None
        self._updates_status: Any = None
        self._remove_previews_button: Any = None
        self._root_wanted: dict[str, bool] = {}  # folder id -> the switch position to save (latest click)
        self._root_saving: set[str] = set()  # folder ids with a save running
        self._remove_dialog: Any = None
        self._remove_dialog_text: Any = None
        self._theme_toggle: Any = None
        self._holding_days_input: Any = None
        self._holding_state_row: Any = None  # "Not saved", Save and Undo: shown while the field differs from the saved number
        self._holding_shown: int | None = None  # the saved number the field was last brought in line with
        self._syncing_values = False  # values are being read from the Library: no control may save meanwhile
        self._auto_rescan_input: Any = None  # "Rescan automatically every N minutes (0 = never)": saved like the days
        self._auto_state_row: Any = None  # "Not saved", Save and Undo for that number
        self._auto_shown: int | None = None  # the saved number the field was last brought in line with
        self._rescan_buttons: dict[str, Any] = {}  # folder id -> its Rescan button
        self._remove_buttons: dict[str, Any] = {}  # folder id -> its Remove button
        self._wf_box: Any = None  # workflow folders (0.7.0): the list
        self._wf_side_select: Any = None
        self._wf_path_input: Any = None
        self._wf_label_input: Any = None
        self._wf_add_button: Any = None
        self._wf_find_button: Any = None
        self._wf_rescan_buttons: dict[str, Any] = {}  # workflow folder id -> its Rescan button
        self._wf_wanted: dict[str, bool] = {}  # workflow folder id -> the switch position to save (latest click)
        self._wf_saving: set[str] = set()
        self._verify_days_input: Any = None  # disk health re-check: "Re-check every N days (0 = never)"
        self._verify_budget_input: Any = None  # ... and "Read at most N GB in a run"
        self._verify_state_row: Any = None  # "Not saved", Save and Undo for the two numbers
        self._verify_now_button: Any = None
        self._verify_status_label: Any = None
        self._civitai_button: Any = None
        self._civitai_status: Any = None
        self._status_timers: list[Any] = []  # the three status lines' timers: they run only while the tab is open
        self._inbox_input: Any = None  # Downloads inbox (0.10.0): the folder
        self._inbox_downloads_button: Any = None
        self._inbox_save_button: Any = None
        self._inbox_off_button: Any = None
        self._inbox_target_select: Any = None
        self._inbox_why: Any = None
        self._inbox_shown = ''  # the saved folder the field was last brought in line with
        self._syncing_inbox = False
        self._target_wanted: str | None = None  # the latest "Put models into" selection not saved yet
        self._target_saving = False  # a save is running: later selections wait for it
        self._syncing_theme = False
        self._notes_box: Any = None  # info lines from the Library (a folder id that settings.json holds twice)
        self._notes_sig: tuple = ()
        self._index_box: Any = None  # "Rebuild index", or the pending line with "Cancel the rebuild"
        self._index_sig: tuple | None = None  # (pending, reason the button is off) as last drawn

    def _settings_problem(self) -> bool:
        """True while the settings file could not be read: then nothing here can be changed in this run."""
        get = getattr(self.library, 'settings_status', None)
        try:
            return bool(callable(get) and (get() or {}).get('problem'))
        except Exception:
            return False

    def build(self) -> None:
        settings = self.library.settings()
        distros = self.library.wsl_distros() or []
        locked = self._settings_problem()

        with ui.column().classes('w-full max-w-[920px] gap-4'):
            if locked:
                with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                    ui.icon('warning_amber')
                    ui.label('The settings cannot be changed until the problem with the settings file, shown at '
                             'the top of the page, is solved.').classes('text-sm')
            self._notes_box = ui.column().classes('w-full gap-2')
            # Folders (roots)
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('w-full items-center justify-between flex-wrap gap-2'):
                    with ui.row().classes('items-center gap-2'):
                        ui.icon('folder').classes('rz-sec-icon')
                        with ui.column().classes('gap-0'):
                            ui.label('Folders to scan').classes('rz-title')
                            ui.label('Removing or turning off a folder only updates the library index. Files on disk are never touched.') \
                                .classes('text-xs rulz-muted')
                    self._detect_button = ui.button('Detect folders', icon='radar', on_click=self._detect_folders) \
                        .props('outline dense no-caps color=primary')

                self._roots_box = ui.column().classes('w-full gap-2')

                ui.separator()
                ui.label('Add folder').classes('text-sm font-semibold')
                with ui.row().classes('w-full items-end flex-wrap gap-2'):
                    self._side_select = ui.select(
                        options={'win': 'Windows', 'wsl': 'WSL'},
                        value='win',
                        label='Side',
                    ).props('dense outlined options-dense').classes('w-32')
                    self._path_input = ui.input(
                        label='Folder path',
                        placeholder=r'C:\LLM or /home/user/ComfyUI/models',
                    ).props('dense outlined stack-label').classes('flex-1 min-w-[260px] rulz-mono')
                    self._label_input = ui.input(
                        label='Label (optional)',
                        placeholder='My models',
                    ).props('dense outlined stack-label').classes('w-48')
                    self._add_button = ui.button('Add folder', icon='add', on_click=self._add_folder) \
                        .props('outline dense no-caps color=primary')

            # Workflow folders (0.7.0)
            if callable(getattr(self.library, 'workflow_folders', None)):
                with ui.card().classes('w-full rulz-card p-4 gap-3'):
                    with ui.row().classes('w-full items-center justify-between flex-wrap gap-2'):
                        with ui.row().classes('items-center gap-2'):
                            ui.icon('account_tree').classes('rz-sec-icon')
                            with ui.column().classes('gap-0'):
                                ui.label('Workflow folders').classes('rz-title')
                                ui.label('ComfyUI workflow files in these folders are read to show which workflows use '
                                         'each model. They are only read, never changed, and nothing is sent anywhere.') \
                                    .classes('text-xs rulz-muted')
                        self._wf_find_button = ui.button('Find workflow folders', icon='radar',
                                                         on_click=self._find_workflow_folders, color=None) \
                            .props('outline dense no-caps')
                    self._wf_box = ui.column().classes('w-full gap-2')
                    ui.separator()
                    ui.label('Add a folder').classes('text-sm font-semibold')
                    with ui.row().classes('w-full items-end flex-wrap gap-2'):
                        self._wf_side_select = ui.select(
                            options={'win': 'Windows', 'wsl': 'WSL'}, value='win', label='Side',
                        ).props('dense outlined options-dense').classes('w-32')
                        self._wf_path_input = ui.input(
                            label='Folder path',
                            placeholder=r'C:\workflows or /home/user/ComfyUI/user/default/workflows',
                        ).props('dense outlined stack-label').classes('flex-1 min-w-[260px] rulz-mono')
                        self._wf_label_input = ui.input(label='Label (optional)', placeholder='My workflows') \
                            .props('dense outlined stack-label').classes('w-48')
                        self._wf_add_button = ui.button('Add a folder', icon='add', on_click=self._add_workflow_folder,
                                                        color=None).props('outline dense no-caps')

            # WSL distro
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('terminal').classes('rz-sec-icon')
                    with ui.column().classes('gap-0'):
                        ui.label('WSL distro').classes('rz-title')
                        ui.label('Distro used to scan and hash WSL folders. Auto-detect picks the distro holding ComfyUI, or the default distro. It is read once at start.') \
                            .classes('text-xs rulz-muted')
                distro_options = self._distro_options(settings, distros)
                self._distro_select = ui.select(
                    options=distro_options,
                    value=settings.wsl_distro if settings.wsl_distro in distro_options else '',
                    label='WSL distribution',
                    on_change=lambda e: self._on_distro_change(e.value or ''),
                ).props('dense outlined options-dense').classes('w-72')
                if not distros:
                    # the distro list is read in the background (wsl.exe -l can take seconds): fill the options
                    # in when it arrives
                    self._distro_ticks = 0
                    self._distro_timer = ui.timer(1.0, self._poll_distros)
                self._distro_note = ui.label('Restart RulZ Model Library to use this distro.') \
                    .classes('text-xs rz-accent')
                self._distro_note.set_visibility(False)
                self._show_distro_note()

            # Hashing & Civitai
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('fingerprint').classes('rz-sec-icon')
                    ui.label('Hashing and Civitai').classes('rz-title')

                self._hash_auto_switch = ui.switch(
                    'Hash new or changed files automatically after each scan',
                    value=bool(settings.hash_auto),
                    on_change=lambda e: None if self._syncing_values else
                    self._save_bool('hash_auto', bool(e.value), self._hash_auto_switch),
                )
                self._civitai_auto_switch = ui.switch(
                    'Look up hashed files on Civitai automatically',
                    value=bool(settings.civitai_auto),
                    on_change=lambda e: None if self._syncing_values else
                    self._save_bool('civitai_auto', bool(e.value), self._civitai_auto_switch),
                )
                ui.label("Only the file's SHA-256 is sent to civitai.com.").classes('text-xs rulz-muted')
                self._civitai_previews_switch = ui.switch(
                    'Download Civitai preview pictures',
                    value=bool(getattr(settings, 'civitai_previews', False)),
                    on_change=lambda e: None if self._syncing_values else
                    self._save_bool('civitai_previews', bool(e.value), self._civitai_previews_switch),
                )
                ui.label("Pictures are saved in the app's data folder, never next to your models.") \
                    .classes('text-xs rulz-muted')
                self._remove_previews_button = ui.button(
                    'Remove downloaded previews', icon='delete_outline', on_click=self._ask_remove_previews,
                    color=None,
                ).props('outline dense no-caps size=sm')
                self._civitai_updates_switch = ui.switch(
                    'Check Civitai for newer versions',
                    value=bool(getattr(settings, 'civitai_updates', False)),
                    on_change=lambda e: None if self._syncing_values else
                    self._save_bool('civitai_updates', bool(e.value), self._civitai_updates_switch),
                )
                ui.label('Sends the Civitai model number of files already found on Civitai to civitai.com, at most '
                         'once a day per model.').classes('text-xs rulz-muted')
                with ui.row().classes('items-center gap-2'):
                    self._updates_button = ui.button(
                        'Check for updates now', icon='system_update_alt', on_click=self._check_updates_now,
                        color=None,
                    ).props('outline dense no-caps size=sm')
                self._updates_status = ui.label('').classes('text-xs rulz-muted')
                self._updates_status.set_visibility(False)
                self._status_timers.append(ui.timer(1.0, self._poll_updates, active=False))

                self._auto_rescan_input = ui.number(
                    label='Rescan automatically every N minutes (0 = never)',
                    value=self._saved_auto_rescan(),
                    min=0, max=AUTO_RESCAN_MAX, step=5, precision=0,
                ).props('dense outlined stack-label').classes('w-full max-w-[420px]')
                ui.label(f'0 turns it off, otherwise {AUTO_RESCAN_MIN} to {AUTO_RESCAN_MAX:,} minutes. The folders that '
                         'are turned on are scanned again, only while nothing else is running.') \
                    .classes('text-xs rulz-muted')
                self._auto_shown = self._saved_auto_rescan()
                # saved like the days: Enter or Save, never while typing ("1" on the way to "15" must not count)
                self._auto_rescan_input.on_value_change(lambda _=None: self._show_auto_state())
                self._auto_rescan_input.on('keydown.enter', lambda _=None: self._save_auto_rescan())
                with ui.row().classes('items-center gap-2') as self._auto_state_row:
                    ui.label('Not saved').classes('text-sm font-semibold rz-warn')
                    ui.label('This number is not in use yet. Press Enter or Save.').classes('text-xs rulz-muted')
                    ui.button('Save', on_click=lambda _=None: self._save_auto_rescan(), color=None) \
                        .props('unelevated dense no-caps size=sm color=primary')
                    ui.button('Undo', on_click=lambda _=None: self._undo_auto_rescan(), color=None) \
                        .props('flat dense no-caps size=sm')
                self._auto_state_row.set_visibility(False)

                with ui.row().classes('items-center gap-2 pt-1'):
                    self._civitai_button = ui.button(
                        'Look up all hashed files on Civitai',
                        icon='travel_explore',
                        on_click=self._civitai_lookup_all,
                    ).props('outline dense no-caps color=primary')
                # the count while a run goes, the reason after a run that stopped (the page's own timer refreshes it)
                self._civitai_status = ui.label('').classes('text-xs rulz-muted')
                self._civitai_status.set_visibility(False)
                self._status_timers.append(ui.timer(1.0, self._poll_civitai, active=False))

            # Downloads inbox (0.10.0)
            if callable(getattr(self.library, 'inbox_settings', None)):
                self._build_inbox_card()

            # Deleted files
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('delete_outline').classes('rz-sec-icon')
                    with ui.column().classes('gap-0'):
                        ui.label('Deleted files').classes('rz-title')
                        ui.label('Deleted files wait in a holding folder on their own drive. Nothing is removed '
                                 'for good until this many days have passed or you empty them on the Holding tab.') \
                            .classes('text-xs rulz-muted')
                self._holding_days_input = ui.number(
                    label='Keep deleted files for N days (0 = until I empty them)',
                    value=int(getattr(settings, 'holding_days', 30)),
                    min=0, max=HOLDING_DAYS_MAX, step=1, precision=0,
                ).props('dense outlined stack-label').classes('w-full max-w-[420px]')
                self._holding_shown = int(getattr(settings, 'holding_days', 30))
                # This number gates permanent removal: it is never saved while typing, or on leaving the field (a
                # half-typed "1" on the way to "14" would remove everything held for more than a day). Enter or Save
                # saves it, and the page says plainly while the field differs from what is saved.
                self._holding_days_input.on_value_change(lambda _=None: self._show_holding_state())
                self._holding_days_input.on('keydown.enter', lambda _=None: self._save_holding_days())
                with ui.row().classes('items-center gap-2') as self._holding_state_row:
                    ui.label('Not saved').classes('text-sm font-semibold rz-warn')
                    ui.label('This number is not in use yet. Press Enter or Save.').classes('text-xs rulz-muted')
                    ui.button('Save', on_click=lambda _=None: self._save_holding_days(), color=None) \
                        .props('unelevated dense no-caps size=sm color=primary')
                    ui.button('Undo', on_click=lambda _=None: self._undo_holding_days(), color=None) \
                        .props('flat dense no-caps size=sm')
                self._holding_state_row.set_visibility(False)

            # Disk health re-check
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('health_and_safety').classes('rz-sec-icon')
                    with ui.column().classes('gap-0'):
                        ui.label('Disk health re-check').classes('rz-title')
                        ui.label('Reads files again from the disk (not from the cache) and compares them with their '
                                 'stored hash, to find files whose contents changed while their size and date did '
                                 'not. A re-check never changes, moves or deletes a file.') \
                            .classes('text-xs rulz-muted')
                days0, gb0 = self._saved_verify()
                self._verify_days_input = ui.number(
                    label='Re-check every N days (0 = never)', value=days0,
                    min=0, max=VERIFY_DAYS_MAX, step=1, precision=0,
                ).props('dense outlined stack-label').classes('w-full max-w-[420px]')
                self._verify_budget_input = ui.number(
                    label='Read at most N GB in one run', value=gb0,
                    min=VERIFY_BUDGET_MIN, max=VERIFY_BUDGET_MAX, step=10, precision=0,
                ).props('dense outlined stack-label').classes('w-full max-w-[420px]')
                ui.label(f'0 days turns the schedule off, otherwise 1 to {VERIFY_DAYS_MAX}. The oldest-checked files '
                         f'go first, smallest first; the rest wait for the next run. The budget is '
                         f'{VERIFY_BUDGET_MIN} to {VERIFY_BUDGET_MAX:,} GB.').classes('text-xs rulz-muted')
                for inp in (self._verify_days_input, self._verify_budget_input):
                    inp.on_value_change(lambda _=None: self._show_verify_state())
                    inp.on('keydown.enter', lambda _=None: self._save_verify())
                with ui.row().classes('items-center gap-2') as self._verify_state_row:
                    ui.label('Not saved').classes('text-sm font-semibold rz-warn')
                    ui.label('These numbers are not in use yet. Press Enter or Save.').classes('text-xs rulz-muted')
                    ui.button('Save', on_click=lambda _=None: self._save_verify(), color=None) \
                        .props('unelevated dense no-caps size=sm color=primary')
                    ui.button('Undo', on_click=lambda _=None: self._undo_verify(), color=None) \
                        .props('flat dense no-caps size=sm')
                self._verify_state_row.set_visibility(False)
                with ui.row().classes('items-center gap-2'):
                    self._verify_now_button = ui.button('Re-check now', icon='health_and_safety',
                                                        on_click=lambda _=None: self._verify_now(), color=None) \
                        .props('outline dense no-caps color=primary')
                    if not callable(getattr(self.library, 'start_verify', None)):
                        self._verify_now_button.disable()
                self._verify_status_label = ui.label('').classes('text-xs rulz-muted')
                self._verify_status_label.set_visibility(False)
                self._status_timers.append(ui.timer(1.0, self._poll_verify, active=False))

            # Index
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('storage').classes('rz-sec-icon')
                    with ui.column().classes('gap-0'):
                        ui.label('Index').classes('rz-title')
                        ui.label('The index is the list of your files with their hashes and Civitai details. '
                                 'Rebuilding makes a new, empty one when you restart the app and scans again; the '
                                 'current one is kept next to it. Files on disk are never touched.') \
                            .classes('text-xs rulz-muted')
                self._index_box = ui.column().classes('w-full gap-2')

            # Appearance
            with ui.card().classes('w-full rulz-card p-4 gap-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('palette').classes('rz-sec-icon')
                    ui.label('Appearance').classes('rz-title')

                self._theme_toggle = ui.toggle(
                    {'dark': 'Dark', 'light': 'Light'},
                    value='dark' if self.look.dark else 'light',
                    on_change=lambda e: self._on_theme_toggle(e.value),
                ).props('unelevated no-caps').classes('rz-theme-toggle')
                self.look.on_change(self._on_look_changed)
                if self.appearance_extra is not None:  # 0.12.0: the new look adds the page size and the way back
                    self.appearance_extra()

        if locked:
            for control in (self._detect_button, self._side_select, self._path_input, self._label_input,
                            self._add_button, self._distro_select, self._hash_auto_switch, self._civitai_auto_switch,
                            self._civitai_previews_switch, self._remove_previews_button, self._civitai_button,
                            self._civitai_updates_switch, self._updates_button,
                            self._holding_days_input, self._auto_rescan_input, self._theme_toggle,
                            self._verify_days_input, self._verify_budget_input, self._verify_now_button,
                            self._inbox_input, self._inbox_downloads_button, self._inbox_save_button,
                            self._inbox_off_button, self._inbox_target_select):
                if control is not None:
                    control.disable()
        self._show_notes()
        self.refresh()

    # ---- info lines from the Library

    def _notes(self) -> list[str]:
        get = getattr(self.library, 'settings_notes', None)
        try:
            return [str(n) for n in (get() or [])] if callable(get) else []
        except Exception:
            return []

    def _show_notes(self) -> None:
        if self._notes_box is None:
            return
        notes = self._notes()
        if tuple(notes) == self._notes_sig:
            return
        self._notes_sig = tuple(notes)
        self._notes_box.clear()
        with self._notes_box:
            for text in notes:
                with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                    ui.icon('info')
                    ui.label(text).classes('text-sm flex-1 min-w-0')
                    ui.button(icon='close', color=None, on_click=lambda _=None: self._close_note('duplicate-roots')) \
                        .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn') \
                        .tooltip('Close')

    def _close_note(self, notice_id: str) -> None:
        dismiss = getattr(self.library, 'dismiss_notice', None)
        if callable(dismiss):
            try:
                dismiss(notice_id)
            except Exception:
                pass
        self._show_notes()

    # ---- Rebuild index: asked for here, done when the app starts again

    def _blocker(self) -> str:
        """Why the index section's button is off ('' = on): the settings problem, a Library without the request, or
        what the Library says (rebuild_blocker)."""
        if self._settings_problem():
            return 'The settings cannot be changed until the problem with the settings file is solved.'
        if not callable(getattr(self.library, 'request_index_rebuild', None)):
            return 'The index cannot be rebuilt here.'
        get = getattr(self.library, 'rebuild_blocker', None)
        if not callable(get):
            return ''
        try:
            return str(get() or '')
        except Exception as exc:
            return str(exc)

    def _rebuild_pending(self) -> bool:
        get = getattr(self.library, 'index_rebuild_pending', None)
        try:
            return bool(get()) if callable(get) else False
        except Exception:
            return False

    def _show_index_state(self) -> None:
        """Shows the Rebuild index button, or (while a request waits for the next start) the pending line with the
        Cancel the rebuild button. A button is off, with the reason as its tooltip, while the settings have a
        problem or a repair is not finished."""
        box = self._index_box
        if box is None:
            return
        sig = (self._rebuild_pending(), self._blocker())
        if sig == self._index_sig:
            return
        self._index_sig = sig
        pending, why = sig
        box.clear()
        with box:
            if pending:
                # same look as the distro's "Restart RulZ Model Library to use this distro." note
                ui.label('The index will be rebuilt when you restart the app.').classes('text-xs rz-accent')
                btn = ui.button('Cancel the rebuild', icon='undo', on_click=self._cancel_rebuild, color=None) \
                    .props('outline dense no-caps')
            else:
                btn = ui.button('Rebuild index', icon='build', on_click=self._ask_rebuild, color=None) \
                    .props('outline dense no-caps')
            if why:
                btn.disable()
                btn.tooltip(why)

    async def _ask_rebuild(self) -> None:
        """Ask first, saying what it costs; nothing is asked for before the user confirms."""
        self._show_index_state()
        if self._index_sig is None or self._index_sig[0] or self._index_sig[1]:
            return  # already asked for, or off
        try:
            totals = await run.io_bound(self.library.totals)
        except Exception:
            totals = {}
        files = int((totals or {}).get('files') or 0)
        size = fmt_size(int((totals or {}).get('bytes') or 0))
        civ_auto = bool(getattr(self.library.settings(), 'civitai_auto', False))
        lines = [
            f'Every file is hashed again: that reads all {size} of your library ({files} file'
            f'{"" if files == 1 else "s"}) from disk, which can take a long time.',
            'The details stored from Civitai are fetched again' +
            (' (the automatic lookup is on).' if civ_auto else ' when you look them up again.'),
            'The current index is not deleted: it is kept next to the new one as '
            'index.sqlite.before-rebuild-<date>.',
            'It happens when you restart the app; until then nothing changes. Your files on disk are never touched.',
        ]
        page = page_slot()
        with page, ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
            name_dialog(dialog, 'Rebuild the index when the app starts again?')
            ui.label('Rebuild the index when the app starts again?').classes('rz-title')
            for line in lines:
                ui.label(line).classes('text-sm')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                async def go(_=None) -> None:
                    dialog.close()
                    with page:  # the dialog is deleted once it has closed, and a slow write ends after that
                        await self._request_rebuild()

                ui.button('Rebuild at the next start', color=None, on_click=go) \
                    .props('unelevated dense no-caps color=primary')
        dialog.on('hide', lambda _=None: dialog.delete())  # made on each click: removed when it closes
        dialog.open()

    async def _request_rebuild(self) -> None:
        try:
            await run.io_bound(self.library.request_index_rebuild)
        except ValueError as exc:  # a plain reason: nothing was asked for
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not ask for the rebuild: {exc}')
        else:
            notify_ok('The index will be rebuilt when you restart the app.')
        self._show_index_state()

    async def _cancel_rebuild(self) -> None:
        try:
            await run.io_bound(self.library.cancel_index_rebuild)
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not cancel the rebuild: {exc}')
        else:
            notify_ok('The rebuild was cancelled.')
        self._show_index_state()

    @staticmethod
    def _distro_options(settings: Any, distros: list[str]) -> dict[str, str]:
        options = {'': 'Auto-detect'}
        for d in distros:
            options[d] = d
        if settings.wsl_distro and settings.wsl_distro not in options:
            options[settings.wsl_distro] = settings.wsl_distro  # a saved choice that is not in the list (yet)
        return options

    def _refresh_distro_options(self) -> bool:
        """Bring the dropdown's options up to date with the library's distro list. True when the list is not empty."""
        if self._distro_select is None or self._saving_distro:
            return False
        settings = self.library.settings()
        distros = self.library.wsl_distros() or []
        options = self._distro_options(settings, distros)
        if options != self._distro_select.options:
            self._syncing_distro = True
            try:
                self._distro_select.set_options(
                    options, value=settings.wsl_distro if settings.wsl_distro in options else '')
            finally:
                self._syncing_distro = False
        return bool(distros)

    def _poll_distros(self) -> None:
        self._distro_ticks += 1
        if self._refresh_distro_options() or self._distro_ticks >= 120:  # no WSL: give up after two minutes
            if self._distro_timer is not None:
                self._distro_timer.cancel()
                self._distro_timer = None

    def set_active(self, active: bool) -> None:
        """The Settings tab was opened or left."""
        for timer in self._status_timers:
            timer.active = active

    def refresh(self) -> None:
        self._poll_updates()
        self._poll_civitai()
        self._poll_verify()
        self._show_notes()
        self._show_index_state()
        self._sync_values()
        self._sync_inbox()
        self._refresh_distro_options()
        self._refresh_workflow_folders()
        if self._roots_box is None:
            return
        roots = self.library.roots() or []
        locked = self._settings_problem()
        self._roots_box.clear()
        self._rescan_buttons = {}
        self._remove_buttons = {}
        with self._roots_box:
            if not roots:
                ui.label('No folders are listed while the settings file cannot be read.' if locked else
                         'No folders configured yet. Click Detect folders or add one below.') \
                    .classes('text-sm rulz-muted py-2')
                return

            for root in roots:
                with ui.card().classes('w-full rulz-card rz-subcard p-3'):
                    with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                        with ui.row().classes('items-center gap-3 min-w-[220px] flex-1'):
                            switch = ui.switch(
                                value=bool(root.enabled),
                                on_change=lambda e, rid=root.id: self._toggle_root(rid, bool(e.value)),
                            ).props('dense')
                            switch.props['aria-label'] = f'Scan {root.label}'
                            if locked:
                                switch.disable()
                            with ui.column().classes('gap-0 min-w-0 flex-1'):
                                with ui.row().classes('items-center gap-2 flex-wrap'):
                                    ui.label(root.label).classes('text-sm font-medium')
                                    ui.label('WSL' if root.side == 'wsl' else 'Windows').classes('rz-badge rz-muted')
                                    ui.label(ROOT_KIND_LABELS.get(root.kind, root.kind)).classes('rz-badge rz-muted')
                                    if not root.detected:
                                        ui.label('Added').classes('rz-badge rz-accent')
                                ui.label(root.path).classes('text-xs rulz-mono rulz-muted break-all')

                        with ui.row().classes('items-center gap-1 no-wrap'):
                            rescan = ui.button(
                                'Rescan',
                                icon='refresh',
                                on_click=lambda _=None, rid=root.id: self._rescan_root(rid),
                                color=None,
                            ).props('outline dense no-caps size=sm')
                            rescan.tooltip('Scan only this folder. Off while the folder is turned off, or a scan or '
                                           'file action is running.')
                            self._rescan_buttons[root.id] = rescan
                            remove = ui.button(
                                'Remove',
                                icon='delete_outline',
                                on_click=lambda _=None, r=root: self._confirm_remove_root(r),
                                color=None,
                            ).props('flat dense no-caps size=sm').classes('rz-icon-btn')
                            remove.props['aria-label'] = f'Remove, {root.label}'
                            self._remove_buttons[root.id] = remove
                            if locked:
                                remove.disable()
        self._update_rescan_buttons()

    # ---- Workflow folders (0.7.0)

    def _workflow_folders(self) -> list[Any]:
        get = getattr(self.library, 'workflow_folders', None)
        try:
            return list(get() or []) if callable(get) else []
        except Exception:
            return []

    def _refresh_workflow_folders(self) -> None:
        if self._wf_box is None:
            return
        folders = self._workflow_folders()
        locked = self._settings_problem()
        self._wf_box.clear()
        self._wf_rescan_buttons = {}
        with self._wf_box:
            if not folders:
                ui.label('No workflow folders are listed while the settings file cannot be read.' if locked else
                         'No workflow folders yet. Click Find workflow folders or add one below.') \
                    .classes('text-sm rulz-muted py-2')
                return
            for f in folders:
                with ui.card().classes('w-full rulz-card rz-subcard p-3'):
                    with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                        with ui.row().classes('items-center gap-3 min-w-[220px] flex-1'):
                            switch = ui.switch(
                                value=bool(f.enabled),
                                on_change=lambda e, fid=f.id: self._toggle_workflow_folder(fid, bool(e.value)),
                            ).props('dense')
                            switch.props['aria-label'] = f'Read workflows in {f.label}'
                            if locked:
                                switch.disable()
                            with ui.column().classes('gap-0 min-w-0 flex-1'):
                                with ui.row().classes('items-center gap-2 flex-wrap'):
                                    ui.label(f.label).classes('text-sm font-medium')
                                    ui.label('WSL' if f.side == 'wsl' else 'Windows').classes('rz-badge rz-muted')
                                    if not f.detected:
                                        ui.label('Added').classes('rz-badge rz-accent')
                                ui.label(f.path).classes('text-xs rulz-mono rulz-muted break-all')
                        with ui.row().classes('items-center gap-1 no-wrap'):
                            rescan = ui.button('Rescan', icon='refresh', color=None,
                                               on_click=lambda _=None, fid=f.id: self._rescan_workflow_folder(fid)) \
                                .props('outline dense no-caps size=sm')
                            rescan.tooltip('Read only this folder. Off while the folder is turned off, or a scan or '
                                           'file action is running.')
                            self._wf_rescan_buttons[f.id] = rescan
                            remove = ui.button('Remove', icon='delete_outline', color=None,
                                               on_click=lambda _=None, fid=f.id: self._remove_workflow_folder(fid)) \
                                .props('flat dense no-caps size=sm').classes('rz-icon-btn')
                            remove.tooltip('Forget this folder. The workflow files are not touched.')
                            if locked:
                                remove.disable()
        self._update_workflow_rescan_buttons()

    def _update_workflow_rescan_buttons(self) -> None:
        if not self._wf_rescan_buttons:
            return
        off = self._settings_problem() or self._scan_or_action_running()
        enabled = {f.id: bool(f.enabled) for f in self._workflow_folders()}
        for fid, btn in self._wf_rescan_buttons.items():
            if off or not enabled.get(fid, False):
                btn.disable()
            else:
                btn.enable()

    def _rescan_workflow_folder(self, folder_id: str) -> None:
        try:
            self.library.rescan_workflow_folder(folder_id)
            notify_ok('Reading the workflow folder.')
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start the scan: {exc}')
        self._update_rescan_buttons()

    def _read_workflows(self, ids: list[str]) -> None:
        """Start reading these workflow folders (a new or turned-on folder). A refusal only means "later"."""
        if not ids:
            return
        try:
            self.library.rescan(workflow_ids=ids)
        except Exception:
            notify_ok('Saved. Use Rescan on the folder when the running scan or action has finished.')
        self._update_rescan_buttons()

    async def _toggle_workflow_folder(self, folder_id: str, enabled: bool) -> None:
        # saved off the event loop, one save per folder at a time (see _toggle_root)
        self._wf_wanted[folder_id] = enabled
        if folder_id in self._wf_saving:
            return
        self._wf_saving.add(folder_id)
        try:
            while True:
                value = self._wf_wanted[folder_id]
                try:
                    await run.io_bound(self.library.set_workflow_folder_enabled, folder_id, value)
                except Exception as exc:
                    notify_error(f'Could not save: {exc}')
                    self._refresh_workflow_folders()
                    return
                if self._wf_wanted[folder_id] == value:
                    break
        finally:
            self._wf_saving.discard(folder_id)
            wanted = self._wf_wanted.pop(folder_id, None)
        if wanted:
            self._read_workflows([folder_id])
        self._update_workflow_rescan_buttons()

    async def _add_workflow_folder(self) -> None:
        side = self._wf_side_select.value if self._wf_side_select is not None else 'win'
        path = (self._wf_path_input.value or '').strip() if self._wf_path_input is not None else ''
        label = (self._wf_label_input.value or '').strip() if self._wf_label_input is not None else ''
        if not path:
            notify_error('Enter a folder path to add.')
            return
        if self._wf_add_button is not None:
            self._wf_add_button.disable()
        try:
            added = await run.io_bound(self.library.add_workflow_folder, side, path, label)
            if self._wf_path_input is not None:
                self._wf_path_input.value = ''
            if self._wf_label_input is not None:
                self._wf_label_input.value = ''
            notify_ok(f'Added workflow folder: {added.label}')
            self._refresh_workflow_folders()
            self._read_workflows([added.id])
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not add the folder: {exc}')
        finally:
            if self._wf_add_button is not None:
                self._wf_add_button.enable()

    async def _remove_workflow_folder(self, folder_id: str) -> None:
        try:
            await run.io_bound(self.library.remove_workflow_folder, folder_id)
            notify_ok('Workflow folder removed from the list. The files were not touched.')
            self._refresh_workflow_folders()
        except Exception as exc:
            notify_error(f'Could not remove the folder: {exc}')

    async def _find_workflow_folders(self) -> None:
        if self._wf_find_button is not None:
            self._wf_find_button.disable()
        try:
            found = await run.io_bound(self.library.detect_workflow_folders) or []
            before = {f.id for f in self._workflow_folders()}
            added = await run.io_bound(self.library.add_detected_workflow_folders, found) if found else 0
            if not added:
                notify_ok('No new workflow folders found.')
                return
            notify_ok(f'Added {added} workflow folder{"" if added == 1 else "s"}.')
            self._refresh_workflow_folders()
            self._read_workflows([f.id for f in self._workflow_folders() if f.id not in before])
        except Exception as exc:
            notify_error(f'Workflow folder detection failed: {exc}')
        finally:
            if self._wf_find_button is not None:
                self._wf_find_button.enable()

    # ---- Rescan one folder

    def _scan_or_action_running(self) -> bool:
        """A scan of anything or a file action is running (the page's top Rescan button is off then too)."""
        try:
            scan = getattr(self.library, 'scan_status', None)
            act = getattr(self.library, 'action_status', None)
            return bool((callable(scan) and (scan() or {}).get('running'))
                        or (callable(act) and (act() or {}).get('running')))
        except Exception:
            return False

    def _update_rescan_buttons(self) -> None:
        """Each folder's Rescan button: on only for a folder that is turned on, with the settings readable and no scan
        or file action running."""
        if not self._rescan_buttons and not self._wf_rescan_buttons:
            return
        off = self._settings_problem() or self._scan_or_action_running()
        enabled = {r.id: bool(r.enabled) for r in (self.library.roots() or [])}
        for rid, btn in self._rescan_buttons.items():
            if off or not enabled.get(rid, False):
                btn.disable()
            else:
                btn.enable()
        self._update_workflow_rescan_buttons()

    def set_busy(self, busy: bool) -> None:
        """The page's poll says a scan or file action started or ended: the Rescan buttons follow, and Rebuild index
        (off while a repair is open, 0.17.0)."""
        self._update_rescan_buttons()
        self._show_index_state()

    def _rescan_root(self, root_id: str) -> None:
        """Scan this one folder in the background. Same messages as the page's own Rescan."""
        try:
            self.library.rescan([root_id])
            notify_ok('Scan started.')
        except ValueError as exc:  # e.g. a file action is running
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start scan: {exc}')
        self._update_rescan_buttons()

    async def _toggle_root(self, root_id: str, enabled: bool) -> None:
        # saved off the event loop (a locked settings.json can take a second); on failure the switch goes back.
        # One save per folder at a time: a click while one runs only sets the wanted value, which is saved after it, so
        # the file always ends as the last click left the switch.
        self._root_wanted[root_id] = enabled
        if root_id in self._root_saving:
            return
        self._root_saving.add(root_id)
        try:
            while True:
                value = self._root_wanted[root_id]
                try:
                    await run.io_bound(self.library.set_root_enabled, root_id, value)
                except Exception as exc:
                    notify_error(f'Could not save: {exc}')
                    self.refresh()  # redraws the switches from the saved settings
                    return
                if self._root_wanted[root_id] == value:
                    break
        finally:
            self._root_saving.discard(root_id)
            self._root_wanted.pop(root_id, None)
        self._update_rescan_buttons()  # a folder that is turned off cannot be rescanned
        self._show_notes()  # a save rewrites the whole file: a note about a repeated folder id goes at once
        if self.on_roots_changed:
            self.on_roots_changed()

    async def _add_folder(self) -> None:
        side = self._side_select.value if self._side_select is not None else 'win'
        path = (self._path_input.value or '').strip() if self._path_input is not None else ''
        label = (self._label_input.value or '').strip() if self._label_input is not None else ''
        if not path:
            notify_error('Enter a folder path to add.')
            return
        if self._add_button is not None:
            self._add_button.disable()
        try:
            # add_root checks the folder on disk (a WSL folder through a UNC path can take seconds)
            added = await run.io_bound(self.library.add_root, side, path, label)
            if self._path_input is not None:
                self._path_input.value = ''
            if self._label_input is not None:
                self._label_input.value = ''
            notify_ok(f'Added folder: {added.label}')
            self.refresh()
            if self.on_roots_changed:
                self.on_roots_changed()
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not add folder: {exc}')
        finally:
            if self._add_button is not None:
                self._add_button.enable()

    def _confirm_remove_root(self, root: Any) -> None:
        """Removing forgets the folder's hashes, which take long to work out again: asked once."""
        page = page_slot()
        with page, ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
            name_dialog(dialog, 'Remove this folder?')
            ui.label('Remove this folder?').classes('rz-title')
            ui.label(f'{root.label}: {root.path}').classes('text-xs rulz-mono rulz-muted break-all')
            ui.label('The files stay on disk. The library forgets this folder, including the file hashes. If you add '
                     'it again, its files have to be hashed again before duplicates, notes and Civitai matches show.') \
                .classes('text-sm')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Keep folder', color=None, on_click=dialog.close).props('flat dense no-caps data-autofocus')

                async def go(_=None) -> None:
                    dialog.close()
                    with page:  # the dialog is deleted once it has closed
                        await self._remove_root(root.id)

                ui.button('Remove folder', color=None, on_click=go).props('unelevated dense no-caps') \
                    .classes('rz-danger-btn')
        dialog.on('hide', lambda _=None: dialog.delete())
        dialog.open()

    async def _remove_root(self, root_id: str) -> None:
        ids = list(self._remove_buttons)
        place = ids.index(root_id) if root_id in ids else 0
        try:
            # off the event loop like the other slow calls: the Library can wait for a lock or a locked file
            await run.io_bound(self.library.remove_root, root_id)
            notify_ok('Folder removed from the library index.')
            self.refresh()
            left = list(self._remove_buttons.values())
            focus_element(*left[place:], *left[:place][::-1], self._path_input)
            if self.on_roots_changed:
                self.on_roots_changed()
        except Exception as exc:
            notify_error(f'Could not remove folder: {exc}')

    async def _detect_folders(self) -> None:
        if self._detect_button is not None:
            self._detect_button.disable()
        try:
            detected = await run.io_bound(self.library.detect_roots) or []
            existing = self.library.roots() or []
            existing_keys = {self._path_key(r) for r in existing}
            new_roots = [r for r in detected if self._path_key(r) not in existing_keys]
            if not new_roots:
                notify_ok('No new folders found.')
                return
            added = await run.io_bound(self.library.add_detected_roots, new_roots)
            if not added:
                notify_ok('No new folders found.')
                return
            notify_ok(f'Added {added} detected folder{"" if added == 1 else "s"}.')
            self.refresh()
            if self.on_roots_changed:
                self.on_roots_changed()
        except Exception as exc:
            notify_error(f'Folder detection failed: {exc}')
        finally:
            if self._detect_button is not None:
                self._detect_button.enable()

    @staticmethod
    def _path_key(root: Any) -> tuple[str, str]:
        """Windows paths are compared without case; WSL (Linux) paths are case-sensitive: /Models and /models are two
        folders there."""
        path = str(root.path)
        return (root.side, path if root.side == 'wsl' else path.lower())

    async def _on_distro_change(self, distro: str) -> None:
        if self._syncing_distro:
            return
        await self._save_wsl_distro(distro)

    async def _save_wsl_distro(self, distro: str) -> None:
        s = self.library.settings()
        if distro == (s.wsl_distro or ''):
            return
        self._saving_distro = True
        try:
            # The distro in use never changes while the app runs: the choice is only saved, and takes effect on the
            # next start. set_wsl_distro changes that one field on the current settings, under the library's lock.
            await run.io_bound(self.library.set_wsl_distro, distro)
        except Exception as exc:
            self._saving_distro = False
            notify_error(f'Could not save the WSL distro: {exc}')
            self._show_saved_distro()
            return
        finally:
            self._saving_distro = False
        notify_ok('WSL distro saved.')
        self._show_distro_note()
        self._show_notes()  # a save rewrites the whole file: a note about a repeated folder id goes at once

    def _show_distro_note(self) -> None:
        """Show the restart note while the saved distro is not the one this process was started with."""
        if self._distro_note is None:
            return
        needed = getattr(self.library, 'distro_restart_needed', None)
        self._distro_note.set_visibility(bool(needed()) if callable(needed) else False)

    def _show_saved_distro(self) -> None:
        if self._distro_select is None:
            return
        saved = self.library.settings().wsl_distro or ''
        if (self._distro_select.value or '') != saved:
            self._syncing_distro = True
            try:
                self._distro_select.set_value(saved)
            finally:
                self._syncing_distro = False

    async def _save_holding_days(self) -> None:
        """Save the holding period (whole days, 0-3650); anything else is refused and the field goes back."""
        inp = self._holding_days_input
        if inp is None:
            return
        saved = int(getattr(self.library.settings(), 'holding_days', 30))
        raw = inp.value
        try:
            days = int(raw)
            valid = raw is not None and float(raw) == days and 0 <= days <= HOLDING_DAYS_MAX
        except (TypeError, ValueError):
            valid = False
        if not valid:
            notify_error(f'Enter a whole number of days from 0 to {HOLDING_DAYS_MAX}.')
            inp.set_value(saved)
            return
        # The file's holding_days could not be read (it is 0 in memory): saving the same number is the user's
        # confirmation, and rewrites the file cleanly. Only until the first save of this run (on any page); after
        # that only real changes are saved.
        if days != saved or self._holding_days_invalid():
            await self._save_fields({'holding_days': days}, revert=lambda: inp.set_value(saved))
        self._holding_shown = int(getattr(self.library.settings(), 'holding_days', saved))
        self._show_holding_state()

    def _saved_holding_days(self) -> int:
        try:
            return int(getattr(self.library.settings(), 'holding_days', 30))
        except (TypeError, ValueError):
            return 0

    def _show_holding_state(self) -> None:
        """Show "Not saved" (with Save and Undo) while the field is not the saved number."""
        if self._holding_state_row is None or self._holding_days_input is None:
            return
        raw = self._holding_days_input.value
        try:
            differs = raw is None or float(raw) != self._saved_holding_days()
        except (TypeError, ValueError):
            differs = True
        self._holding_state_row.set_visibility(bool(differs))

    def _undo_holding_days(self) -> None:
        if self._holding_days_input is not None:
            self._holding_days_input.set_value(self._saved_holding_days())
        self._show_holding_state()

    # ---- Disk health re-check (0.6.0)

    def _saved_verify(self) -> tuple[int, int]:
        s = self.library.settings()
        try:
            days = int(getattr(s, 'verify_days', 0))
        except (TypeError, ValueError):
            days = 0
        try:
            gb = int(getattr(s, 'verify_budget_gb', VERIFY_BUDGET_DEFAULT))
        except (TypeError, ValueError):
            gb = VERIFY_BUDGET_DEFAULT
        return days, gb

    def _show_verify_state(self) -> None:
        """Show "Not saved" (with Save and Undo) while a field is not the saved number."""
        if self._verify_state_row is None or self._verify_days_input is None or self._verify_budget_input is None:
            return
        days, gb = self._saved_verify()
        try:
            differs = (self._verify_days_input.value is None or float(self._verify_days_input.value) != days
                       or self._verify_budget_input.value is None or float(self._verify_budget_input.value) != gb)
        except (TypeError, ValueError):
            differs = True
        self._verify_state_row.set_visibility(bool(differs))

    def _undo_verify(self) -> None:
        days, gb = self._saved_verify()
        if self._verify_days_input is not None:
            self._verify_days_input.set_value(days)
        if self._verify_budget_input is not None:
            self._verify_budget_input.set_value(gb)
        self._show_verify_state()

    async def _save_verify(self) -> None:
        """Save both numbers (days: 0 or 1 to 365, budget: 10 to 100,000 GB, whole numbers); anything else is refused
        and the fields go back."""
        d_in, b_in = self._verify_days_input, self._verify_budget_input
        if d_in is None or b_in is None:
            return
        saved_days, saved_gb = self._saved_verify()
        try:
            days, gb = int(d_in.value), int(b_in.value)
            valid = (float(d_in.value) == days and float(b_in.value) == gb and 0 <= days <= VERIFY_DAYS_MAX
                     and VERIFY_BUDGET_MIN <= gb <= VERIFY_BUDGET_MAX)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            notify_error(f'Enter 0 (never) or a whole number of days from 1 to {VERIFY_DAYS_MAX}, and a budget of '
                         f'{VERIFY_BUDGET_MIN} to {VERIFY_BUDGET_MAX:,} GB.')
            self._undo_verify()
            return
        changes: dict[str, Any] = {}
        if days != saved_days:
            changes['verify_days'] = days
        if gb != saved_gb:
            changes['verify_budget_gb'] = gb
        if changes:
            await self._save_fields(changes, revert=self._undo_verify)
        self._show_verify_state()

    def _verify_status(self) -> dict[str, Any] | None:
        get = getattr(self.library, 'verify_status', None)
        try:
            return (get() or {}) if callable(get) else None
        except Exception:
            return None

    def _poll_verify(self) -> None:
        """The status line under the re-check controls: the run in progress, else the last run and the next due date."""
        label = self._verify_status_label
        if label is None:
            return
        st = self._verify_status()
        if st is None:
            label.set_visibility(False)
            return
        warn = False
        if st.get('running'):
            text = (f"Re-checking: {int(st.get('done') or 0):,} of {int(st.get('total') or 0):,} files, "
                    f"{fmt_size(st.get('bytes_done'))} of {fmt_size(st.get('bytes_total'))} read.")
        else:
            last = st.get('last')
            if isinstance(last, dict):
                text = (f"Last run: {fmt_date(last.get('started'))}, {int(last.get('files') or 0):,} files checked, "
                        f"{fmt_size(last.get('bytes') or 0)} read, {int(last.get('changed') or 0):,} changed.")
                if last.get('errors'):
                    text += f" {int(last['errors']):,} could not be read."
                warn = bool(last.get('changed'))
                if warn:
                    text += ' See the Problems tab.'
            else:
                text = 'Never run.'
            nd = st.get('next_due')
            text += f' Next due: {fmt_date(nd)}.' if nd else ' Scheduled re-checks are off.'
        label.set_text(text)
        label.classes(add='rz-warn' if warn else 'rulz-muted', remove='rulz-muted' if warn else 'rz-warn')
        label.set_visibility(True)

    async def _verify_now(self) -> None:
        start = getattr(self.library, 'start_verify', None)
        if not callable(start):
            return
        try:
            n = await run.io_bound(start)
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not start the re-check: {exc}')
            return
        if n:
            notify_ok(f'Re-check started: {int(n):,} file{"" if n == 1 else "s"}.')
        else:
            notify_ok('No file is due: only files with a current hash can be re-checked. Hash all first.')
        self._poll_verify()

    # ---- Rescan automatically every N minutes

    def _saved_auto_rescan(self) -> int:
        try:
            return int(getattr(self.library.settings(), 'auto_rescan_minutes', 0))
        except (TypeError, ValueError):
            return 0

    def _show_auto_state(self) -> None:
        """Show "Not saved" (with Save and Undo) while the field is not the saved number."""
        if self._auto_state_row is None or self._auto_rescan_input is None:
            return
        raw = self._auto_rescan_input.value
        try:
            differs = raw is None or float(raw) != self._saved_auto_rescan()
        except (TypeError, ValueError):
            differs = True
        self._auto_state_row.set_visibility(bool(differs))

    def _undo_auto_rescan(self) -> None:
        if self._auto_rescan_input is not None:
            self._auto_rescan_input.set_value(self._saved_auto_rescan())
        self._show_auto_state()

    async def _save_auto_rescan(self) -> None:
        """Save the number of minutes (0, or a whole number from 5 to 1440); anything else is refused and the field
        goes back."""
        inp = self._auto_rescan_input
        if inp is None:
            return
        saved = self._saved_auto_rescan()
        raw = inp.value
        try:
            minutes = int(raw)
            valid = raw is not None and float(raw) == minutes and (minutes == 0 or AUTO_RESCAN_MIN <= minutes <= AUTO_RESCAN_MAX)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            notify_error(f'Enter 0 (never) or a whole number of minutes from {AUTO_RESCAN_MIN} to {AUTO_RESCAN_MAX}.')
            inp.set_value(saved)
            self._show_auto_state()
            return
        if minutes != saved:
            await self._save_fields({'auto_rescan_minutes': minutes}, revert=lambda: inp.set_value(saved))
        self._auto_shown = self._saved_auto_rescan()
        self._show_auto_state()

    # ---- Downloads inbox (0.10.0)

    def _build_inbox_card(self) -> None:
        info = self._inbox_info()
        with ui.card().classes('w-full rulz-card p-4 gap-3 inbox-card'):
            with ui.row().classes('items-center gap-2'):
                ui.icon('download').classes('rz-sec-icon')
                with ui.column().classes('gap-0'):
                    ui.label('Downloads inbox').classes('rz-title')
                    ui.label('Finished model downloads in this folder show on the Inbox tab, with a suggested '
                             'ComfyUI folder for each. Files are only moved when you confirm; a download that is '
                             'still being written is ignored until it has been unchanged for 60 seconds.') \
                        .classes('text-xs rulz-muted')
            self._inbox_shown = str(info.get('path') or '')
            self._inbox_input = ui.input(label='Downloads folder', value=self._inbox_shown,
                                         placeholder=r'C:\Users\you\Downloads') \
                .props('dense outlined stack-label').classes('w-full rulz-mono inbox-folder-input')
            self._inbox_input.on('keydown.enter', lambda _=None: self._save_inbox())
            with ui.row().classes('items-center gap-2 flex-wrap'):
                self._inbox_save_button = ui.button('Save folder', icon='check', on_click=self._save_inbox,
                                                    color=None).props('outline dense no-caps color=primary')
                self._inbox_downloads_button = ui.button('Use my Downloads folder', icon='download',
                                                         on_click=self._use_downloads_folder, color=None) \
                    .props('outline dense no-caps')
                self._inbox_off_button = ui.button('Turn off', icon='power_settings_new', on_click=self._turn_off_inbox,
                                                   color=None).props('outline dense no-caps')
            self._inbox_target_select = ui.select(options=self._inbox_target_options(info),
                                                  value=str(info.get('target_root') or ''), label='Put models into') \
                .props('dense outlined stack-label options-dense').classes('w-full max-w-[420px] inbox-target')
            self._inbox_target_select.on_value_change(lambda e: self._on_inbox_target(str(e.value or '')))
            self._inbox_why = ui.label('').classes('text-xs rz-warn inbox-target-why')
            self._inbox_why.set_visibility(False)
        self._show_inbox_state(info)

    def _inbox_info(self) -> dict[str, Any]:
        try:
            return dict(self.library.inbox_settings() or {})
        except Exception:
            return {}

    @staticmethod
    def _inbox_target_options(info: dict[str, Any]) -> dict[str, str]:
        options = {'': 'Automatic (the only ComfyUI folder)'}
        for c in info.get('target_choices') or []:
            options[str(c.get('id'))] = str(c.get('label') or c.get('id'))
        saved = str(info.get('target_root') or '')
        if saved and saved not in options:  # turned off or removed: shown as such (a select refuses unknown values)
            options[saved] = 'No longer available: choose another'
        return options

    def _show_inbox_state(self, info: dict[str, Any]) -> None:
        if self._inbox_off_button is not None and not self._settings_problem():
            if info.get('on'):
                self._inbox_off_button.enable()
            else:
                self._inbox_off_button.disable()
        why = self._inbox_why
        if why is not None:
            text = str(info.get('target_why') or '') if not info.get('target_root_effective') else ''
            why.set_text(text)
            why.set_visibility(bool(text))

    def _sync_inbox(self) -> None:
        """Show what the Library has now. A folder being typed is left alone; showing writes nothing."""
        if self._inbox_input is None:
            return
        info = self._inbox_info()
        saved = str(info.get('path') or '')
        self._syncing_inbox = True
        try:
            if (self._inbox_input.value or '') == self._inbox_shown and self._inbox_input.value != saved:
                self._inbox_input.set_value(saved)
            self._inbox_shown = saved
            sel = self._inbox_target_select
            if sel is not None and not self._target_saving and self._target_wanted is None:
                options = self._inbox_target_options(info)
                if sel.options != options:
                    sel.set_options(options)
                want = str(info.get('target_root') or '')
                if want not in options:
                    want = ''
                if sel.value != want:
                    sel.set_value(want)
        finally:
            self._syncing_inbox = False
        self._show_inbox_state(info)

    async def _use_downloads_folder(self) -> None:
        try:
            folder = await run.io_bound(self.library.downloads_folder)
        except Exception as exc:
            notify_error(f'Could not find the Downloads folder: {exc}')
            return
        if not folder:
            notify_error('This PC has no Downloads folder that could be found: type the folder instead.')
            return
        if self._inbox_input is not None:
            self._inbox_input.set_value(str(folder))  # filled in only: Save folder turns the inbox on

    async def _save_inbox(self) -> None:
        path = (self._inbox_input.value or '').strip() if self._inbox_input is not None else ''
        if not path:
            notify_error('Enter the Downloads folder, or press Use my Downloads folder.')
            return
        await self._set_inbox(path, 'The Downloads inbox is on.')

    async def _turn_off_inbox(self) -> None:
        if await self._set_inbox('', 'The Downloads inbox is off.') and self._inbox_input is not None:
            self._inbox_input.set_value('')

    async def _set_inbox(self, path: str, done: str) -> bool:
        try:
            await run.io_bound(self.library.set_inbox, path)  # checks the folder on disk
        except ValueError as exc:
            notify_error(str(exc))
            return False
        except Exception as exc:
            notify_error(f'Could not save: {exc}')
            return False
        notify_ok(done)
        self._sync_inbox()
        if self.on_roots_changed:
            self.on_roots_changed()
        return True

    def _on_inbox_target(self, root_id: str) -> None:
        if self._syncing_inbox:  # a value the page is only showing is not a choice (an async handler runs later)
            return
        self._target_wanted = root_id  # the latest selection wins
        if not self._target_saving:
            self._target_saving = True  # set now, so a second selection before the task starts does not start another
            background_tasks.create(self._target_loop(), name='inbox-target')

    async def _target_loop(self) -> None:
        """One save at a time: when the selection changed while one ran, save the newest, then stop."""
        try:
            while self._target_wanted is not None:
                wanted, self._target_wanted = self._target_wanted, None
                try:
                    await run.io_bound(self.library.set_inbox_target, wanted)
                except ValueError as exc:
                    with in_slot(self._inbox_input):
                        notify_error(str(exc))
                except Exception as exc:
                    with in_slot(self._inbox_input):
                        notify_error(f'Could not save: {exc}')
        finally:
            self._target_saving = False
        self._sync_inbox()  # shows what is saved (a refused choice goes back)
        if self.on_roots_changed:
            self.on_roots_changed()

    def _sync_values(self) -> None:
        """Show what the Library has now (another browser tab may have saved something since this one was built).
        Showing writes nothing. A number being typed is left alone."""
        settings = self.library.settings()
        self._syncing_values = True
        try:
            for switch, field in ((self._hash_auto_switch, 'hash_auto'), (self._civitai_auto_switch, 'civitai_auto'),
                                  (self._civitai_previews_switch, 'civitai_previews'),
                                  (self._civitai_updates_switch, 'civitai_updates')):
                if switch is not None and bool(switch.value) != bool(getattr(settings, field, False)):
                    switch.set_value(bool(getattr(settings, field, False)))
            inp = self._holding_days_input
            if inp is not None:
                saved = self._saved_holding_days()
                try:
                    untouched = inp.value is not None and float(inp.value) == float(self._holding_shown)
                except (TypeError, ValueError):
                    untouched = False
                if untouched and inp.value != saved:
                    inp.set_value(saved)
                self._holding_shown = saved
            auto = self._auto_rescan_input
            if auto is not None:
                saved_auto = self._saved_auto_rescan()
                try:
                    untouched = auto.value is not None and float(auto.value) == float(self._auto_shown)
                except (TypeError, ValueError):
                    untouched = False
                if untouched and auto.value != saved_auto:
                    auto.set_value(saved_auto)
                self._auto_shown = saved_auto
            days, gb = self._saved_verify()
            for inp, saved, attr in ((self._verify_days_input, days, '_verify_days_shown'),
                                     (self._verify_budget_input, gb, '_verify_budget_shown')):
                if inp is None:
                    continue
                shown = getattr(self, attr, None)
                try:
                    untouched = inp.value is not None and (shown is None or float(inp.value) == float(shown))
                except (TypeError, ValueError):
                    untouched = False
                if untouched and inp.value != saved:
                    inp.set_value(saved)
                setattr(self, attr, saved)
        finally:
            self._syncing_values = False
        self._show_holding_state()
        self._show_auto_state()
        self._show_verify_state()

    def _holding_days_invalid(self) -> bool:
        get = getattr(self.library, 'settings_status', None)
        try:
            st = (get() or {}) if callable(get) else {}
        except Exception:
            return False
        return st.get('state') == 'invalid' and 'holding_days' in (st.get('invalid_fields') or []) \
            and not st.get('problem') and not st.get('rewritten')

    async def _save_fields(self, fields: dict[str, Any], revert: Callable[[], None] | None = None) -> bool:
        """Save settings fields off the event loop; on failure say so and put the control back."""
        try:
            await run.io_bound(self.library.update_settings, **fields)
        except Exception as exc:
            notify_error(f'Could not save: {exc}')
            if revert is not None:
                revert()
            return False
        if 'holding_days' in fields or 'auto_rescan_minutes' in fields or 'verify_days' in fields \
                or 'verify_budget_gb' in fields:
            notify_ok('Saved.')
        self._sync_values()  # the controls show what is saved now
        self._show_notes()  # a save rewrites the whole file: a note about a repeated folder id goes at once
        return True

    async def _save_bool(self, field: str, value: bool, switch: Any = None) -> None:
        if not await self._save_fields({field: value}) and switch is not None:
            switch.set_value(bool(getattr(self.library.settings(), field, not value)))

    def _poll_civitai(self) -> None:
        label = self._civitai_status
        status_fn = getattr(self.library, 'civitai_status', None)
        if label is None or status_fn is None:
            return
        try:
            st = status_fn() or {}
        except Exception:
            return
        stopped = str(st.get('stopped') or '')
        if st.get('running'):
            text = 'Looked up %d of %d' % (int(st.get('done') or 0), int(st.get('total') or 0))
            if st.get('errors'):
                text += ', %d failed' % int(st['errors'])
        else:
            text = stopped
        warn = bool(stopped) and not st.get('running')
        label.set_text(text)
        label.classes(add='rz-warn' if warn else 'rulz-muted', remove='rulz-muted' if warn else 'rz-warn')
        label.set_visibility(bool(text))

    def _poll_updates(self) -> None:
        """The progress of the update check while it runs, else when and how the last one ended."""
        label = self._updates_status
        status_fn = getattr(self.library, 'updates_status', None)
        if label is None or status_fn is None:
            return
        try:
            st = status_fn() or {}
        except Exception:
            return
        last = st.get('last_run') if isinstance(st.get('last_run'), dict) else None
        stopped = str(st.get('stopped') or '')
        if st.get('running'):
            text = 'Checked %d of %d models' % (int(st.get('done') or 0), int(st.get('total') or 0))
            if st.get('errors'):
                text += ', %d failed' % int(st['errors'])
            warn = False
        elif last:
            stopped = str(last.get('stopped') or '')
            text = 'Last check: %s, %d model%s checked' % (fmt_date(last.get('at')), int(last.get('checked') or 0),
                                                          '' if int(last.get('checked') or 0) == 1 else 's')
            if last.get('errors'):
                text += ', %d failed' % int(last['errors'])
            if stopped:
                text += '. ' + stopped
            warn = bool(stopped)
        else:
            text, warn = '', False
        label.set_text(text)
        label.classes(add='rz-warn' if warn else 'rulz-muted', remove='rulz-muted' if warn else 'rz-warn')
        label.set_visibility(bool(text))

    def _check_updates_now(self) -> None:
        try:
            self.library.check_updates()
            notify_ok('Started the check for newer versions in the background.')
        except Exception as exc:
            notify_error(f'Could not start the check: {exc}')

    async def _ask_remove_previews(self) -> None:
        """Say how many pictures and how much space, and ask before deleting. Only the pictures downloaded from Civitai
        into the app's own data folder are removed."""
        try:
            info = await run.io_bound(self.library.preview_cache_info) or {}
        except Exception as exc:
            notify_error(f'Could not look at the downloaded previews: {exc}')
            return
        count, size = int(info.get('count') or 0), int(info.get('bytes') or 0)
        if count == 0:
            notify_ok('There are no downloaded previews.')
            return
        text = (f'{count:,} picture{"" if count == 1 else "s"} ({fmt_size(size)}) from Civitai will be deleted '
                "from the app's data folder. Your model files and the pictures next to them are not touched.")
        if self._remove_dialog is None:  # made once and reused: a new dialog on every click would pile up on the page
            with page_slot(), ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
                name_dialog(dialog, 'Remove the downloaded previews?')
                ui.label('Remove the downloaded previews?').classes('rz-title')
                self._remove_dialog_text = ui.label(text).classes('text-sm')
                with ui.row().classes('w-full justify-end gap-2'):
                    ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                    async def go(_=None) -> None:
                        dialog.close()
                        await self._remove_previews()

                    ui.button('Remove', color=None, on_click=go).props('unelevated dense no-caps') \
                        .classes('rz-danger-btn')
            self._remove_dialog = dialog
        else:
            self._remove_dialog_text.set_text(text)
        self._remove_dialog.open()

    async def _remove_previews(self) -> None:
        try:
            res = await run.io_bound(self.library.remove_downloaded_previews) or {}
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not remove the previews: {exc}')
            return
        removed, failed = int(res.get('removed') or 0), int(res.get('failed') or 0)
        if failed:
            notify_error(f'Removed {removed:,} picture{"" if removed == 1 else "s"}; {failed:,} could not be removed.')
        else:
            notify_ok(f'Removed {removed:,} picture{"" if removed == 1 else "s"}.')

    def _civitai_lookup_all(self) -> None:
        try:
            self.library.civitai_lookup_all()
            notify_ok('Started Civitai lookup in the background.')
        except Exception as exc:
            notify_error(f'Could not start Civitai lookup: {exc}')

    def _on_theme_toggle(self, value: str | None) -> Any:
        if self._syncing_theme:  # checked now, not when the coroutine runs: the flag is only set while syncing
            return None
        return self.look.set_dark(value != 'light')  # a coroutine: the page runs it

    def _on_look_changed(self, dark: bool) -> None:
        # PageLook.set_dark has saved the theme (a save rewrites the whole file): a note about a repeated folder id
        # goes at once, also after the header's theme button
        self._show_notes()
        if self._theme_toggle is None:
            return
        self._syncing_theme = True
        try:
            self._theme_toggle.set_value('dark' if dark else 'light')
        finally:
            self._syncing_theme = False
