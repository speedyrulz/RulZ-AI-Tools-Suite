"""The look points of 30 December 2026: headings in sentence case, and on the Inbox tab an outline Rescan, so that
Move ticked is the only solid red button."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from nicegui.testing import user_simulation

from rulz_model_library.ui import theme
from test_060_ui import find_button
from test_0100_ui import Lib100
from test_ui_actions import _page

UI = Path(theme.__file__).parent


def test_no_heading_or_table_head_is_drawn_in_capitals() -> None:
    for path in UI.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        classes = re.findall(r"\.classes\('([^']*)'", text)
        assert not [c for c in classes if 'uppercase' in c.split()], path.name
    head = re.search(r'\.q-table thead tr th \{([^}]*)\}', theme.CSS).group(1)
    assert 'uppercase' not in head and 'letter-spacing' not in head
    assert theme.CSS.count('text-transform: uppercase') == 1  # .rz-wordmark, the brand label


def solid(button: Any) -> bool:
    return bool(button.props.get('unelevated')) and button.props.get('color') == 'primary' \
        and not button.props.get('outline')


def outline_like_check_now(button: Any, check_now: Any) -> bool:
    return bool(button.props.get('outline')) and button.props.get('color') == check_now.props.get('color') \
        and not button.props.get('unelevated')


def test_rescan_is_an_outline_button_on_the_inbox_tab_only() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib100())
            page = h['page']
            rescan = page._rescan_btn
            check_now = find_button(page.inbox_tab._status_label.parent_slot.parent, 'Check now')
            size = {k: rescan.props.get(k) for k in ('dense', 'no-caps', 'size', 'icon')}
            assert page.tabs.value == 'library' and solid(rescan)

            names = [t.props.get('name') for t in page.tabs.default_slot.children]
            for name in [*names, 'inbox', 'inbox', 'library']:
                page._switch_tab(name)
                if name == 'inbox':
                    assert outline_like_check_now(rescan, check_now), name
                else:
                    assert solid(rescan), name
                assert {k: rescan.props.get(k) for k in size} == size, name  # nothing moves

            # busy (a scan or a file action) and back keeps the look of the tab
            page._switch_tab('inbox')
            page.library.scan_status = lambda: {'running': True}
            page.poll_status()
            assert not rescan.enabled and outline_like_check_now(rescan, check_now)
            page.library.scan_status = lambda: {'running': False}
            page.poll_status()
            assert rescan.enabled and outline_like_check_now(rescan, check_now)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_rescan_is_outlined_when_the_page_comes_back_on_the_inbox_tab() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib100())
            page = h['page']
            page._apply_carry({'look': 'old', 'place': 'inbox'})  # the tab a redraw opens with
            assert page.tabs.value == 'inbox' and page._rescan_btn.props.get('outline')
            assert not page._rescan_btn.props.get('unelevated')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
