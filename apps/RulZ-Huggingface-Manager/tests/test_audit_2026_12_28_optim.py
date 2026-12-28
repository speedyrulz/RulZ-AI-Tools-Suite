"""Optimization audit of 28 December 2026."""

from __future__ import annotations

import asyncio

from nicegui import Client, ui

from test_audit_1213_ui import Page, fresh_settings, fresh_warnings  # noqa: F401
from test_open_items_191 import make_files, open_picker

from rulz_hf_manager.ui import pickers


def test_a_click_on_a_file_name_does_not_send_the_rows_again(monkeypatch, tmp_path):
    """Ticking a file by its name sent every row of the folder (1 MB for 5,000 files), the checkbox only the ticks."""
    make_files(tmp_path, 40)
    real = pickers._scan
    page = Page(monkeypatch, '/t-optim-picker')
    monkeypatch.setattr(Client, 'has_socket_connection', property(lambda client: True))

    async def main():
        task, dialog, table, _ = await open_picker(page, monkeypatch, lambda p, f, h: real(tmp_path, f, h))
        updates = page.client.outbox.updates
        rows = list(table.rows)
        assert len(rows) == 40

        async def click(row: dict) -> dict:
            """Click on the name of a row: what goes to the browser for the table."""
            updates.clear()  # the browser has everything by now
            await page.send(table, 'enter', dict(row))
            message = updates[table.id]._to_dict()
            assert 'rows' not in message['props'] and 'rows' in message['preserved_props']  # the browser keeps its own
            return message['props']

        def shown() -> str:
            return next(e.text for e in dialog.descendants() if isinstance(e, ui.label) and 'elected' in e.text)

        assert (await click(rows[2]))['selected'] == [{'path': rows[2]['path']}]
        assert [r['path'] for r in (await click(rows[5]))['selected']] == [rows[2]['path'], rows[5]['path']]
        assert [r['path'] for r in table.selected] == [rows[2]['path'], rows[5]['path']] and shown().startswith('2 sel')
        assert (await click(rows[2]))['selected'] == [{'path': rows[5]['path']}]  # a second click unticks
        assert (await click(rows[5]))['selected'] == [] and shown() == 'Nothing selected'
        assert table.rows == rows
        table.update()  # any other change still sends them
        assert len(table._to_dict()['props']['rows']) == 40
        dialog.submit(None)
        await task
    asyncio.run(main())
