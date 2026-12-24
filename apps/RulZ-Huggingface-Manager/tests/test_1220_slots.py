"""1.22.0: buttons of the vast.ai page in a card or list that is drawn anew, by the button itself or by something else
meanwhile. NiceGUI runs a handler in the button's own slot, and nothing can be shown in one that is gone."""

from __future__ import annotations

import asyncio
import threading

import pytest
from nicegui import ui
from test_audit_1213_ui import fresh_settings, fresh_warnings, vast_harness  # noqa: F401 (fixtures)
from test_vast_183 import HOST_KEY_CHANGED, A, B

from rulz_hf_manager import vast


@pytest.fixture
def said(monkeypatch):
    texts: list[str] = []
    real = ui.notify
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: (real(text, **kw), texts.append(str(text))))
    return texts


def test_test_says_that_the_instance_answers(monkeypatch, said):
    page = vast_harness(monkeypatch)

    async def main():
        vast.save_attached(A)
        await page.open('/t-1220-test')
        page.calls.clear()
        said.clear()  # the page tests the connection when it opens
        await page.press(page.button('Test'))
        assert said == ['The instance answers'] and page.button('Test')
        assert [c for c in page.calls if c[0] == 'jobs'], 'the list of transfers is read again after that'
    asyncio.run(main())


@pytest.mark.parametrize('button', ['Browse files', "Forget this host's key"])
def test_a_question_asked_in_the_attached_card_survives_a_new_card(monkeypatch, said, button):
    """The card is drawn anew when the list of transfers, read every few seconds, finds a changed host key."""
    page = vast_harness(monkeypatch)
    from rulz_hf_manager.ui import common, vast_page
    monkeypatch.setattr(vast_page, 'confirm', common.confirm)  # the real one: a dialog
    changed = [button != 'Browse files']

    def hook(cmd, conn, args):
        if changed[0] and cmd in ('info', 'jobs'):
            raise vast.HostKeyChanged(HOST_KEY_CHANGED.decode(), conn)
    page.hook = hook

    async def main():
        vast.save_attached(A)
        await page.open('/t-1220-question')
        if changed[0]:
            await page.press(page.button('Test'))
        pressed = asyncio.ensure_future(page.press(page.button(button)))
        await asyncio.sleep(0.05)
        dialog = page.dialogs()[-1]
        assert dialog.value
        changed[0] = True
        card = page.button('Test')
        await page.press(card)
        assert card.is_deleted and dialog.value and not dialog.is_deleted
        dialog.submit(None)
        await asyncio.wait_for(pressed, 5)
    asyncio.run(main())


@pytest.mark.parametrize('works', [True, False])
def test_attach_goes_on_when_the_list_of_instances_is_read_meanwhile(monkeypatch, said, works):
    page = vast_harness(monkeypatch)
    gate, asked = threading.Event(), threading.Event()
    monkeypatch.setattr(vast, 'api_key', lambda: 'key')
    monkeypatch.setattr(vast, 'list_instances', lambda: [vast.Instance(id=222, label='mine', status='running')])

    def attach(inst):
        asked.set()
        gate.wait(5)
        if not works:
            raise vast.VastError('It does not answer.')
        vast.save_attached(B)
        return B, {}
    monkeypatch.setattr(vast, 'attach_instance', attach)

    async def main():
        await page.open('/t-1220-attach')
        pressed = asyncio.ensure_future(page.press(page.button('Attach')))
        assert await asyncio.to_thread(asked.wait, 5)
        await page.press(page.find(ui.button, lambda b: b.props.get('icon') == 'refresh')[0])
        gate.set()
        await asyncio.wait_for(pressed, 5)
        if works:
            assert said[0].startswith('Attached ') and any(t.startswith('Attached: ') for t in page.texts())
        else:
            assert page.errors == ['It does not answer.']
    asyncio.run(main())
