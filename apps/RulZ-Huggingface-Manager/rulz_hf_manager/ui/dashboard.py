"""'My Hub' page: every model, dataset, space and bucket in a namespace at a glance."""

from __future__ import annotations

from nicegui import run, ui

from .. import bulk, config, hub, storage, vast
from .bulk import BulkActions, hidden_by_filter
from .common import SIZE_FORMAT_JS, KeySelectTable, browse_url, fmt_ago, fmt_date, frame, notify_error, on_switch, \
    replace_rows, start_early, storage_url
from .repo_actions import create_dialog, delete_dialog, duplicate_dialog, rename_dialog, visibility_dialog
from .vast_page import add_to_basket, send_dialog

_last_namespace: str | None = None
_carry: dict = {}  # the type and the filter, kept over the reload that switches the look (once)


@ui.page('/')
async def dashboard_page() -> None:
    settings = config.get()
    state: dict = {'rows': [], 'namespaces': []}
    state['early'] = start_early(hub.whoami)  # init() below asks for it once the page is open, and shares this answer

    with frame('hub') as look:
        new = look.new
        welcome = ui.column().classes('w-full')
        with ui.card().classes('rulz-card w-full p-4 gap-3') as hub_card:
            with ui.row().classes('w-full items-center gap-3'):
                ns_select = ui.select([], label='Namespace', with_input=True, new_value_mode='add-unique') \
                    .props('outlined dense').classes('w-64')
                ns_select.tooltip('Your account and organizations. Type any username to browse their public repos.')
                kind_toggle = ui.toggle({'all': 'All', **{k: hub.KIND_LABEL[k] + 's' for k in hub.KINDS}},
                                        value='all').props('no-caps rounded unelevated toggle-color=primary') \
                    .classes('rz-kind-toggle')
                search = ui.input(placeholder='Filter by name...').props('outlined dense clearable') \
                    .classes('w-60').style('flex: 999 1 150px; max-width: 240px')  # it gives way to Actions beside it
                with search.add_slot('prepend'):
                    ui.icon('filter_list')
                actions_btn = BulkActions(ticked=lambda: ticked_repos(), why_not=lambda: why_not(),
                                          listed_at=lambda: getattr(state['rows'], 'read_at', None),
                                          reload=lambda: reload_after_change())
                ui.space()
                refresh_btn = ui.button(icon='refresh', on_click=lambda: load()).props('flat round aria-label="Refresh"') \
                    .tooltip('Refresh')
                with ui.button('To vast.ai', icon='cloud_upload').props('flat no-caps') as vast_btn:
                    with ui.menu().props('auto-close'):
                        ui.menu_item('Send the ticked repos to my vast.ai instance...',
                                     on_click=lambda: send_dialog(selected_sources()))
                        ui.menu_item('Add them to the vast.ai transfer list',
                                     on_click=lambda: add_to_basket(selected_sources()))
                vast_btn.tooltip('Tick repos in the table, then send them whole to your vast.ai instance')
                new_btn = ui.button('New', icon='add', on_click=lambda: create_dialog(
                    state['namespaces'], ns_select.value or '', kind_toggle.value if kind_toggle.value != 'all' else 'model'))
            stats = ui.row().classes('w-full gap-3')

        shortcuts = ui.row().classes('w-full gap-2 items-center')
        if new:  # the new look: a page header with the namespace, the totals and the actions; the types as chips
            head, head_line, totals, actions = look.frame.head_parts('My Hub')
            head.move(target_index=0)
            ns_select.move(head_line, target_index=0)
            ns_select.props(remove='dense')  # a dense select you can type in crowds its label at 48px
            vast_btn.move(actions)
            new_btn.move(actions)
            with actions:
                with ui.button(color=None).props('flat aria-label="More"').classes('rz-icon-btn'):
                    ui.icon('more_horiz')
                    ui.tooltip('More')
                    with ui.menu().props('auto-close'):
                        ui.menu_item('Refresh', on_click=lambda: load())
            refresh_btn.delete()
            filter_row = ui.element('div').classes('rz-filter-row')
            filter_row.move(target_index=1)
            kind_toggle.move(filter_row)
            kind_toggle.classes('rz-type-chips').props(remove='rounded unelevated')
            search.move(filter_row)
            actions_btn.button.move(filter_row)
            welcome.move(target_index=1)
            hub_card.delete()
            shortcuts.classes('rz-phone-only')

        columns = [
            {'name': 'name', 'label': 'Name', 'field': 'id', 'align': 'left', 'sortable': True},
            {'name': 'kind', 'label': 'Type', 'field': 'kind_label', 'align': 'left', 'sortable': True},
            {'name': 'visibility', 'label': 'Visibility', 'field': 'visibility', 'align': 'left', 'sortable': True},
            {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
             ':format': SIZE_FORMAT_JS},
            {'name': 'updated', 'label': 'Updated', 'field': 'updated', 'align': 'left', 'sortable': True},
            {'name': 'stats', 'label': '', 'field': 'stats', 'align': 'left'},
            {'name': 'actions', 'label': '', 'field': 'id', 'align': 'right'},
        ]
        table = KeySelectTable(columns=columns, rows=[], row_key='key', selection='multiple',
                               pagination={'rowsPerPage': 50, 'sortBy': 'updated', 'descending': True}) \
            .props('flat bordered binary-state-sort :rows-per-page-options="[25,50,100,0]" '
                   'no-data-label="Nothing here yet." loading-label="Loading..." no-results-label="No match."') \
            .classes('w-full rulz-table')
        table.bind_filter_from(search, 'value')
        table.add_slot('body-cell-name', r'''
            <q-td :props="props">
              <div class="row items-center no-wrap q-gutter-x-sm cursor-pointer rulz-name"
                   @click="$parent.$emit('browse', props.row)">
                <q-icon :name="props.row.icon" class="rz-kind-icon" size="22px"/>
                <span class="text-weight-medium rz-repo-name">{{ props.row.id }}</span>
                <q-icon v-if="props.row.favorite" name="star" class="rz-kind-icon" size="16px"/>
              </div>
            </q-td>''')
        table.add_slot('body-cell-visibility', r'''
            <q-td :props="props">
              <span class="rz-vis" :class="props.row.visibility">
                <q-icon :name="props.row.visibility === 'public' ? 'public' : 'lock'"/>{{ props.row.visibility }}
              </span>
            </q-td>''')
        table.add_slot('body-cell-updated', r'''
            <q-td :props="props"><span :title="props.row.updated">{{ props.row.updated_ago }}</span></q-td>''')
        table.add_slot('body-cell-actions', r'''
            <q-td :props="props" auto-width>
              <q-btn flat dense round size="sm" icon="folder_open" :aria-label="'Browse files of ' + props.row.id"
                     @click.stop="$parent.$emit('browse', props.row)">
                <q-tooltip>Browse files</q-tooltip></q-btn>
              <q-btn flat dense round size="sm" icon="open_in_new" :aria-label="'Open ' + props.row.id + ' on huggingface.co'"
                     @click.stop="$parent.$emit('web', props.row)">
                <q-tooltip>Open on huggingface.co</q-tooltip></q-btn>
              <q-btn flat dense round size="sm" icon="more_vert" :aria-label="'More actions for ' + props.row.id" @click.stop>
                <q-tooltip>More actions</q-tooltip>
                <q-menu auto-close>
                  <q-list dense style="min-width: 210px">
                    <q-item clickable @click="$parent.$emit('act', {action: 'favorite', row: props.row})">
                      <q-item-section avatar><q-icon :name="props.row.favorite ? 'star' : 'star_outline'"/></q-item-section>
                      <q-item-section>{{ props.row.favorite ? 'Remove from favorites' : 'Add to favorites' }}</q-item-section></q-item>
                    <q-item clickable @click="$parent.$emit('act', {action: 'vast', row: props.row})">
                      <q-item-section avatar><q-icon name="cloud_upload"/></q-item-section>
                      <q-item-section>Send to vast.ai...</q-item-section></q-item>
                    <q-item clickable @click="$parent.$emit('act', {action: 'basket', row: props.row})">
                      <q-item-section avatar><q-icon name="playlist_add"/></q-item-section>
                      <q-item-section>Add to vast.ai transfer list</q-item-section></q-item>
                    <q-separator/>
                    <q-item clickable @click="$parent.$emit('act', {action: 'rename', row: props.row})">
                      <q-item-section avatar><q-icon name="drive_file_rename_outline"/></q-item-section>
                      <q-item-section>Rename / transfer</q-item-section></q-item>
                    <q-item clickable @click="$parent.$emit('act', {action: 'visibility', row: props.row})">
                      <q-item-section avatar><q-icon :name="props.row.visibility === 'public' ? 'lock' : 'public'"/></q-item-section>
                      <q-item-section>{{ props.row.visibility === 'public' ? 'Make private' : 'Make public' }}</q-item-section></q-item>
                    <q-item v-if="props.row.kind !== 'bucket'" clickable @click="$parent.$emit('act', {action: 'duplicate', row: props.row})">
                      <q-item-section avatar><q-icon name="content_copy"/></q-item-section>
                      <q-item-section>Duplicate</q-item-section></q-item>
                    <q-item v-if="props.row.report" clickable @click="$parent.$emit('act', {action: 'storage', row: props.row})">
                      <q-item-section avatar><q-icon name="data_usage"/></q-item-section>
                      <q-item-section>Storage report</q-item-section></q-item>
                    <q-separator/>
                    <q-item clickable class="text-negative" @click="$parent.$emit('act', {action: 'delete', row: props.row})">
                      <q-item-section avatar><q-icon name="delete_forever" color="negative"/></q-item-section>
                      <q-item-section>Delete...</q-item-section></q-item>
                  </q-list>
                </q-menu>
              </q-btn>
            </q-td>''')

    def to_row(r: hub.RepoRow) -> dict:
        bits = []
        if r.downloads is not None:
            bits.append(hub.plural(r.downloads, 'download'))
        if r.likes:
            bits.append(hub.plural(r.likes, 'like'))
        if r.files is not None:
            bits.append(hub.plural(r.files, 'file'))
        return {
            'key': f'{r.kind}:{r.id}', 'id': r.id, 'kind': r.kind, 'kind_label': hub.KIND_LABEL[r.kind],
            'icon': hub.KIND_ICON[r.kind], 'visibility': r.visibility,
            'size': r.size, 'updated': fmt_date(r.updated), 'updated_ago': fmt_ago(r.updated),
            'stats': ' / '.join(bits), 'favorite': settings.is_favorite(r.kind, r.id),
            'report': r.kind in storage.KINDS and not storage.why_not(r.id.split('/')[0], state['namespaces']),
        }

    def selected_sources() -> list[vast.Source]:
        return [vast.Source(r['kind'], r['id']) for r in table.selected]

    def ticked_repos() -> list[bulk.Item]:
        return [bulk.Item(r['kind'], r['id'], r['visibility'], r['size'],
                          hidden_by_filter(table.columns, r, search.value or '')) for r in table.selected]

    def why_not() -> str:
        return bulk.why_not(state.get('rows_ns'), state['namespaces'], state.get('role', ''))

    def update_vast_btn() -> None:
        n = len(table.selected)
        actions_btn.update(n)
        vast_btn.set_text(f'To vast.ai ({n})' if n else 'To vast.ai')
        vast_btn.set_enabled(n > 0)

    table.on_select(lambda _: update_vast_btn())
    update_vast_btn()

    def apply_filter(keep_selection: bool = False) -> None:
        kind = kind_toggle.value
        rows = [to_row(r) for r in state['rows'] if kind == 'all' or r.kind == kind]
        replace_rows(table, rows, keep_selection=keep_selection)  # a favorite toggled must not untick the repos
        update_vast_btn()
        if new:
            show_counts()
            return
        stats.clear()
        with stats:
            for k in hub.KINDS:
                items = [r for r in state['rows'] if r.kind == k]
                total = sum(r.size or 0 for r in items)
                # Click a tile to show only that type, click it again to show everything.
                with ui.row().classes('rulz-stat items-center gap-3 no-wrap' + (' rz-on' if kind == k else '')) \
                        .on('click', lambda k=k: kind_toggle.set_value('all' if kind_toggle.value == k else k)):
                    ui.icon(hub.KIND_ICON[k]).classes('rz-sec-icon')
                    with ui.column().classes('gap-0'):
                        ui.label(f'{len(items)} {hub.KIND_LABEL[k]}{"s" if len(items) != 1 else ""}') \
                            .classes('rz-stat-value')
                        ui.label(hub.human_size(total) if total else '-').classes('rz-stat-sub')

    kind_toggle.on_value_change(apply_filter)

    def show_counts() -> None:
        """The new look: the totals under the title and a count on each type chip."""
        counts = {k: sum(1 for r in state['rows'] if r.kind == k) for k in hub.KINDS}
        size = sum(r.size or 0 for r in state['rows'])
        bits = [f'{n} {hub.KIND_LABEL[k].lower()}{"s" if n != 1 else ""}' for k, n in counts.items() if n]
        totals.set_text(' · '.join(bits + ([hub.human_size(size)] if size else [])) if bits else 'Nothing here yet')
        totals.set_visibility(True)
        options = {'all': f'All {len(state["rows"])}'}
        options.update({k: f'{hub.KIND_LABEL[k]}s {counts[k]}' for k in hub.KINDS})
        kind_toggle.set_options(options, value=kind_toggle.value)

    def keep_view() -> None:
        _carry.clear()
        _carry.update(kind=kind_toggle.value, filter=search.value or '')
    on_switch(keep_view)

    def render_shortcuts() -> None:
        shortcuts.clear()
        favs, recent = settings.favorites, [r for r in settings.recent if r not in settings.favorites][:8]
        if not favs and not recent:
            return
        with shortcuts:
            for label, icon, items in (('Favorites', 'star', favs), ('Recent', 'history', recent)):
                if not items:
                    continue
                ui.icon(icon).classes('ml-1 ' + ('rz-kind-icon' if icon == 'star' else 'rz-ic-muted'))
                ui.label(label).classes('text-xs uppercase rulz-muted mr-1')
                for it in items:
                    if it.get('kind') not in hub.KIND_ICON:
                        continue
                    ui.chip(it['id'], icon=hub.KIND_ICON[it['kind']],
                            on_click=lambda it=it: ui.navigate.to(browse_url(it['kind'], it['id']))) \
                        .props('clickable outline dense').classes('text-sm rz-shortcut')

    async def load() -> None:
        global _last_namespace
        ns = (ns_select.value or '').strip()
        if not ns:
            return
        _last_namespace = ns
        state['loading'] = ticket = state.get('loading', 0) + 1
        key = hub.listing_key(ns)
        before = hub.seen_rows(key) if state.get('rows_ns') != ns else None
        if before is not None:  # shown a moment ago: at once, while the Hub is asked again
            state['rows'], state['rows_ns'] = before, ns
            apply_filter()
        table.set_loading(True)
        failed = False
        try:
            rows = await run.io_bound(hub.list_namespace, ns)
        except Exception as e:  # noqa: BLE001
            if state['loading'] != ticket:
                return
            notify_error(e)
            failed = True
        if state['loading'] != ticket:
            return  # a newer load was started meanwhile (another namespace, a refresh): it shows its own rows
        table.set_loading(False)
        if failed:
            # A failed refresh of the namespace on show keeps its rows. Another namespace's rows are not kept: the
            # picker would name one namespace and the table list (and act on) another.
            if state.get('rows_ns') != ns:
                state['rows'], state['rows_ns'] = [], None
                apply_filter()
            elif not state['rows']:
                apply_filter()  # nothing was loaded yet: draw the empty tiles as before
            return
        hub.remember_rows(key, rows)
        if before is not None and rows == before:
            state['rows'] = rows  # (read later than the ones on show)
            return  # what is on show is right, and may have been ticked meanwhile
        state['rows'], state['rows_ns'] = rows, ns
        apply_filter(keep_selection=before is not None)

    ns_select.on_value_change(lambda: load())

    async def reload_after_change(_new_id: str | None = None) -> None:
        render_shortcuts()  # a renamed or deleted repo changed the favorites and the recent ones
        await load()

    async def on_act(e) -> None:
        action, row = e.args['action'], e.args['row']
        kind, repo_id = row['kind'], row['id']
        if action == 'favorite':
            added = settings.toggle_favorite(kind, repo_id)
            ui.notify(f'{"Added to" if added else "Removed from"} favorites')
            render_shortcuts()
            apply_filter(keep_selection=True)
        elif action == 'rename':
            await rename_dialog(kind, repo_id, on_done=reload_after_change)
        elif action == 'visibility':
            await visibility_dialog(kind, repo_id, row['visibility'] != 'public', on_done=lambda _: load())
        elif action == 'duplicate':
            await duplicate_dialog(kind, repo_id)
        elif action == 'storage':
            ui.navigate.to(storage_url(kind, repo_id))
        elif action == 'vast':
            await send_dialog([vast.Source(kind, repo_id)])
        elif action == 'basket':
            add_to_basket([vast.Source(kind, repo_id)])
        elif action == 'delete':
            await delete_dialog(kind, repo_id, on_done=reload_after_change)

    table.on('browse', lambda e: ui.navigate.to(browse_url(e.args['kind'], e.args['id'])))
    table.on('web', lambda e: ui.navigate.to(hub.web_url(e.args['kind'], e.args['id']), new_tab=True))
    table.on('act', on_act)

    async def init() -> None:
        render_shortcuts()
        if _carry:  # the page was reloaded to switch the look: the same type and filter
            kept = dict(_carry)
            _carry.clear()
            if kept.get('kind') in kind_toggle.options:
                kind_toggle.set_value(kept['kind'])
            search.set_value(kept.get('filter') or None)
        try:
            ident = await run.io_bound(hub.whoami)
        except Exception as e:  # noqa: BLE001
            ident = None
            notify_error(e, prefix='Could not verify your token: ')
        if ident:
            state['namespaces'], state['role'] = ident.namespaces, ident.token_role
            ns_select.set_options(ident.namespaces)
        else:
            new_btn.disable()
            with welcome:
                with ui.card().classes('rulz-card rz-welcome w-full p-6 gap-2'):
                    with ui.row().classes('items-center gap-3 no-wrap'):
                        ui.icon('waving_hand').classes('rz-sec-icon')
                        ui.label('Welcome to RulZ Huggingface Manager').classes('rz-page-title')
                    ui.label('Add your Hugging Face access token to see and manage your own models, datasets, '
                             'spaces and buckets. Without a token you can still browse public repos: type a '
                             'username in "Namespace" or paste any repo link in '
                             + ('"Open a repo or URL" in the rail.' if new else 'the search box at the top.'))
                    with ui.row().classes('gap-2 mt-2'):
                        ui.button('Add my token', icon='key', on_click=lambda: ui.navigate.to('/settings'))
                        ui.button('Get a token on huggingface.co', icon='open_in_new',
                                  on_click=lambda: ui.navigate.to('https://huggingface.co/settings/tokens',
                                                                  new_tab=True)).props('flat')
        default_ns = _last_namespace if _last_namespace else (ident.name if ident else '')
        if default_ns:
            if default_ns not in ns_select.options:
                ns_select.set_options([*ns_select.options, default_ns])
            ns_select.set_value(default_ns)  # triggers load()
        else:
            apply_filter()

    ui.timer(0.01, init, once=True)
