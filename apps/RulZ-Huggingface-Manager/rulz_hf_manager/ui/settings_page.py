"""Settings: Hugging Face token, download folder, appearance and server options."""

from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from .. import __version__, alerts, config, hub, vast
from ..platform_utils import IS_WINDOWS, open_folder, platform_label, typed_local_path
from .common import confirm, frame, masked_hint, notify_error, notify_ok, save_settings, switch_look
from .pickers import LatestOnly, pick_local

TOKEN_SOURCES = {
    'app': ('key', 'positive', 'Using the token saved in this app.'),
    'env': ('terminal', 'grey-6', 'Using the HF_TOKEN environment variable (no token saved in this app).'),
    'cli': ('terminal', 'grey-6', 'Using the token from your "hf auth login" (no token saved in this app).'),
    'none': ('key_off', 'warning', 'No token yet: you can only browse public repos.'),
}


async def dir_exists_off_loop(path: Path) -> bool:
    """``path.exists()`` in a worker thread: an offline network drive can take a minute to answer."""
    try:
        return await run.io_bound(path.exists)
    except OSError:
        return False


async def make_dir_off_loop(path: Path) -> None:
    await run.io_bound(lambda: path.mkdir(parents=True, exist_ok=True))


@ui.page('/settings')
async def settings_page() -> None:
    s = config.get()

    with frame('settings') as look:
        if look.new:
            look.frame.head('Settings', 'Your Hugging Face token, the download folder, the look and the server')
        else:
            ui.label('Settings').classes('rz-page-title')

        # ------------------------------------------------------------------ token
        with ui.card().classes('rulz-card w-full p-5 gap-3'):
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('key').classes('rz-sec-icon')
                ui.label('Hugging Face access token').classes('rz-title')
            ui.markdown('Create one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). '
                        'Choose **Write** access (or a fine-grained token with write permissions on your repos) '
                        'so you can upload, move and delete files. The token is stored only on this computer '
                        f'in `{config.settings_path()}`.').classes('text-sm rz-breaks')
            source_row = ui.row().classes('items-center gap-2 text-sm')
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                # The saved token itself never goes to the browser (with "Whole network" anyone on the LAN could
                # read it from the page): the box shows a masked hint and takes a new token only.
                token_input = ui.input('Token', password=True, password_toggle_button=True) \
                    .props('outlined stack-label').classes('flex-1 rulz-mono')
                ui.button('Save & test', icon='save', on_click=lambda: save_token())
            with ui.row().classes('gap-2'):
                ui.button('Test current token', icon='verified_user', on_click=lambda: test_token()) \
                    .props('flat no-caps')
                import_btn = ui.button('Import from "hf auth login" / HF_TOKEN', icon='download',
                                       on_click=lambda: import_token()).props('flat no-caps')
                ui.button('Remove saved token', icon='delete', on_click=lambda: clear_token()) \
                    .props('flat no-caps color=negative')
            result = ui.column().classes('w-full gap-1')

        def render_source() -> None:
            token_input.props['placeholder'] = masked_hint(s.token, 'hf_...')
            token_input.update()
            src = hub.token_source()
            icon, color, text = TOKEN_SOURCES[src]
            source_row.clear()
            with source_row:
                ui.icon(icon, color=color)
                ui.label(text)
            import_btn.set_visibility(src in {'env', 'cli'} or (bool(hub.external_token()) and not s.token))

        testing = LatestOnly()  # the page's first test can end after the one of a token saved meanwhile

        async def test_token() -> None:
            ticket = testing.start()
            result.clear()
            with result:
                ui.spinner()
            hub.forget_identity()
            try:
                ident = await run.io_bound(hub.whoami, True)
            except Exception as e:  # noqa: BLE001
                if not testing.is_current(ticket):
                    return
                result.clear()
                with result, ui.row().classes('items-center gap-2 rz-err'):
                    ui.icon('error')
                    ui.label(hub.friendly_error(e))
                return
            if not testing.is_current(ticket):
                return
            result.clear()
            with result:
                if not ident:
                    ui.label('No token configured.').classes('rz-warn')
                    return
                with ui.row().classes('items-center gap-3'):
                    if ident.avatar:
                        ui.image(ident.avatar).classes('w-10 h-10 rounded-full')
                    with ui.column().classes('gap-0'):
                        ui.label(f'Signed in as {ident.fullname or ident.name} (@{ident.name})') \
                            .classes('font-semibold rz-ok')
                        if ident.is_oauth:
                            until = f', valid until {ident.expires:%d %b %Y}' if ident.expires else ''
                            ui.label(f'Temporary login token from "hf auth login" (OAuth){until}') \
                                .classes('text-sm rulz-muted')
                        else:
                            ui.label(f'Token "{ident.token_name or "unnamed"}", '
                                     f'permission: {ident.token_role or "?"}').classes('text-sm rulz-muted')
                        if ident.orgs:
                            ui.label('Organizations: ' + ', '.join(ident.orgs)).classes('text-sm rulz-muted')
                if ident.is_oauth:
                    with ui.row().classes('items-center gap-2 rz-warn no-wrap'):
                        ui.icon('schedule')
                        ui.label('This login token expires on its own. For a token that keeps working, create an '
                                 'access token with Write permission at huggingface.co/settings/tokens and save it '
                                 'here.')
                if ident.token_role == 'read':
                    with ui.row().classes('items-center gap-2 rz-warn'):
                        ui.icon('warning')
                        ui.label('This is a read-only token: browsing and downloading work, but uploads, moves, '
                                 'renames and deletes will fail.')

        async def store_token(value: str, note: str) -> None:
            if not save_settings(token=value):
                return  # what was typed stays in the box
            hub.forget_identity()
            token_input.value = ''
            render_source()
            notify_ok(note)
            await test_token()

        async def save_token() -> None:
            value = (token_input.value or '').strip()
            if not value:
                if s.token:  # an empty box keeps the saved token ("Remove saved token" removes it)
                    await test_token()
                else:
                    notify_error('Paste a token first.')
                return
            if not value.startswith('hf_'):
                ui.notify('Hugging Face tokens usually start with "hf_". Check it if the test fails.', type='warning')
            await store_token(value, 'Token saved')

        async def clear_token() -> None:
            if s.token and not await confirm(
                    'Remove the saved token?', 'The app forgets the token. Hugging Face shows a token only once, so you '
                    'may have to create a new one to add it again.', ok_label='Remove token', ok_color='negative',
                    focus_cancel=True):
                return
            await store_token('', 'Token removed')

        async def import_token() -> None:
            tok = hub.external_token()
            if not tok:
                notify_error('No token found from "hf auth login" or HF_TOKEN.')
                return
            await store_token(tok, 'Token imported')

        # ------------------------------------------------------------------ upload token for vast.ai
        with ui.card().classes('rulz-card w-full p-5 gap-3'):
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('vpn_key').classes('rz-sec-icon')
                ui.label('Upload token for vast.ai (optional)').classes('rz-title')
            ui.markdown('**Save from the instance** sends a token to the rented machine, and whoever controls that '
                        'machine could use it. With a token here, that one goes instead of your normal one above. '
                        'Create a **fine-grained** token at '
                        '[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) that can only write '
                        'to the repo or bucket you save to.').classes('text-sm')
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                # Like the token above: the saved one never goes to the browser.
                upload_input = ui.input('Upload token', password=True, password_toggle_button=True) \
                    .props('outlined stack-label').classes('flex-1 rulz-mono')
                ui.button('Save & test', icon='save', on_click=lambda: save_upload_token()) \
                    .props('outline no-caps')
            with ui.row().classes('gap-2'):
                remove_upload_btn = ui.button('Remove upload token', icon='delete',
                                              on_click=lambda: remove_upload_token()) \
                    .props('flat no-caps color=negative')
            upload_result = ui.column().classes('w-full gap-1')

        def render_upload_token() -> None:
            upload_input.props['placeholder'] = masked_hint(s.vast_upload_token,
                                                            'empty: your normal token goes to the instance')
            upload_input.update()
            remove_upload_btn.set_visibility(bool(s.vast_upload_token))

        testing_upload = LatestOnly()

        async def test_upload_token() -> None:
            ticket, token = testing_upload.start(), s.vast_upload_token
            upload_result.clear()
            with upload_result:
                ui.spinner()
            try:
                name, role = await run.io_bound(vast.token_role, token, True)
                error = ''
            except Exception as e:  # noqa: BLE001
                name, role, error = '', '', f'Saved, but not tested: {hub.friendly_error(e)}'
            if not testing_upload.is_current(ticket):
                return
            warning = {'read': 'This token can only read: nothing can be saved with it.',
                       'write': 'This token can write to everything of yours. A fine-grained one for a single repo or '
                                'bucket is safer on a rented machine.'}.get(role, '')
            upload_result.clear()
            with upload_result:
                if error:
                    ui.label(error).classes('rz-err')
                    return
                ui.label(f'Token "{name or "unnamed"}", permission: {role or "?"}').classes('text-sm rz-ok')
                if warning:
                    with ui.row().classes('items-center gap-2 rz-warn no-wrap'):
                        ui.icon('warning')
                        ui.label(warning)

        async def save_upload_token() -> None:
            value = (upload_input.value or '').strip()
            if not value:
                if s.vast_upload_token:  # an empty box keeps the saved token
                    await test_upload_token()
                else:
                    notify_error('Paste a token first.')
                return
            if value == vast.hf_token():
                notify_error('This is your normal token. Create another one that can only write to the repo or bucket '
                             'you save to.')
                return
            if not value.startswith('hf_'):
                ui.notify('Hugging Face tokens usually start with "hf_". Saved anyway.', type='warning')
            if not save_settings(vast_upload_token=value):
                return
            upload_input.value = ''
            render_upload_token()
            notify_ok('Upload token saved')
            await test_upload_token()

        def remove_upload_token() -> None:
            if not save_settings(vast_upload_token=''):
                return
            testing_upload.start()  # a test still running is about the token that is gone
            upload_result.clear()
            render_upload_token()
            notify_ok('Upload token removed: your normal token goes to the instance again')

        # ------------------------------------------------------------------ downloads
        with ui.card().classes('rulz-card w-full p-5 gap-3'):
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('download').classes('rz-sec-icon')
                ui.label('Downloads').classes('rz-title')
            ui.label('"Download to my download folder" saves files here, keeping the repo folder structure '
                     '(<folder>/<type>s/<owner>/<name>/...).').classes('text-sm rulz-muted')
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                dl_input = ui.input('Download folder', value=s.download_dir,
                                    placeholder=str(s.effective_download_dir())) \
                    .props('outlined stack-label').classes('flex-1 rulz-mono')

                async def browse() -> None:
                    current = s.effective_download_dir()
                    picked = await pick_local('folder', 'Choose the download folder',
                                              current if await dir_exists_off_loop(current) else None)
                    if picked:
                        dl_input.value = picked[0]
                        save_dl()
                ui.button(icon='folder_open', on_click=browse).props('flat round aria-label="Browse"').tooltip('Browse')
                ui.button(icon='launch', on_click=lambda: open_dl()).props('flat round aria-label="Open folder"').tooltip('Open folder')

            def save_dl() -> None:
                typed = (dl_input.value or '').strip().strip('"').strip("'").strip()
                if typed == s.download_dir:
                    return
                try:  # empty: the default folder. "models" or "D:" would mean a folder inside the app's own
                    new_value = typed_local_path(typed) if typed else ''
                except ValueError as e:
                    dl_input.value = s.download_dir  # not left there: every later click elsewhere would complain again
                    notify_error(e)
                    return
                if new_value != s.download_dir and not save_settings(download_dir=new_value):
                    return
                dl_input.value = s.download_dir
                notify_ok(f'Downloads go to {s.effective_download_dir()}')
            dl_input.on('blur', save_dl)
            dl_input.on('keydown.enter', save_dl)

            async def open_dl() -> None:
                d = s.effective_download_dir()
                try:
                    await make_dir_off_loop(d)
                except OSError as e:
                    notify_error(e)
                    return
                if not await run.io_bound(open_folder, d):
                    ui.notify(f'Folder: {d}')

        # ------------------------------------------------------------------ appearance & behaviour
        with ui.card().classes('rulz-card w-full p-5 gap-3'):
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('tune').classes('rz-sec-icon')
                ui.label('Appearance & behaviour').classes('rz-title')
            with ui.row().classes('items-center gap-3'):
                ui.label('Look')
                look_toggle = ui.toggle({'dark': 'Dark', 'light': 'Light'}, value='light' if look.light else 'dark',
                                        on_change=lambda e: e.value and look.set(e.value == 'light')) \
                    .props('no-caps unelevated toggle-color=primary')
                ui.label('Also with the sun / moon button at the bottom of the rail.' if look.new else
                         'Also with the sun / moon button at the top right.').classes('text-xs rulz-muted')
            look.on_change(lambda light: look_toggle.set_value('light' if light else 'dark'))

            def set_flag(name: str, value) -> None:
                save_settings(undo=False, **{name: value})  # the switch keeps showing what is in use
            ui.switch('Show hidden files (names starting with ".")', value=s.show_hidden,
                      on_change=lambda e: set_flag('show_hidden', e.value))
            ui.switch('Show when repo files were last updated (filled in after the list; a few seconds for big '
                      'folders)', value=s.repo_dates, on_change=lambda e: set_flag('repo_dates', e.value))

            def windows_switch(text: str, name: str, unavailable: str) -> None:
                switch = ui.switch(text, value=getattr(s, name), on_change=lambda e: set_flag(name, e.value))
                if unavailable:  # disabled with the reason, rather than a switch that does nothing
                    switch.disable()
                    ui.label(unavailable).classes('text-xs rulz-muted')

            no_tray = '' if alerts.started_by_tray() else (
                'Needs the tray icon: start the app with start-windows.bat, without --console.' if IS_WINDOWS
                else 'Windows only, with the tray icon.')
            windows_switch('Windows notification when a transfer finishes or fails', 'alerts', no_tray)
            ui.label('Quick successes (under 30 seconds) give none.').classes('text-xs rulz-muted')
            windows_switch('Keep this PC awake while files transfer (the screen may still turn off)', 'keep_awake',
                           '' if IS_WINDOWS else 'Windows only.')
            with ui.row().classes('items-center gap-3'):
                ui.label('Rows per page')
                ui.select([50, 100, 250, 0], value=s.page_size if s.page_size in (50, 100, 250, 0) else 100,
                          on_change=lambda e: set_flag('page_size', e.value)).props('outlined dense') \
                    .classes('w-28').tooltip('0 = all')
            if look.new:  # the page size and the way back to the old look
                look.frame.appearance_extra(switch_look)

        # ------------------------------------------------------------------ server
        with ui.card().classes('rulz-card w-full p-5 gap-3'):
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('dns').classes('rz-sec-icon')
                ui.label('Server').classes('rz-title')
            ui.label('Changes here apply the next time you start the app.').classes('text-sm rulz-muted')
            with ui.row().classes('w-full items-center gap-3'):   # w-full: a box in it can be no wider than the card
                port = ui.number('Port', value=s.port, min=1024, max=65535, precision=0) \
                    .props('outlined dense').classes('w-32')
                hosts = {'127.0.0.1': 'This computer only (recommended)',
                         '0.0.0.0': 'Whole network (anyone on your LAN can use your token!)'}
                if s.host and s.host not in hosts:  # set in the file: shown as it is, and kept when only the port changes
                    hosts[s.host] = f'{s.host} (from the settings file)'
                host = ui.select(hosts, value=s.host or '127.0.0.1',
                                 label='Listen on').props('outlined dense').classes('w-96 max-w-full')

                def save_server() -> None:
                    if save_settings(port=int(port.value or 8765), host=host.value):
                        notify_ok('Saved. Restart the app to apply.')
                ui.button('Save', icon='save', on_click=save_server).props('flat no-caps')
            with ui.column().classes('gap-0 text-sm rulz-muted'):
                ui.label(f'RulZ Huggingface Manager {__version__}  /  running on {platform_label()}')
                ui.label(f'Settings file: {config.settings_path()}').classes('rulz-mono rz-breaks')
                try:
                    import huggingface_hub
                    import nicegui
                    ui.label(f'huggingface_hub {huggingface_hub.__version__}  /  NiceGUI {nicegui.__version__}')
                except Exception:  # noqa: BLE001
                    pass

    render_source()
    render_upload_token()
    if hub.token_source() != 'none':
        ui.timer(0.05, test_token, once=True)
