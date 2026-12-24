"""HF Manager 1.8.5: leftovers from the review of 1.8.4.

R1/R2: where the page shows a changed host key without a "Forget this host's key" button (the key changed at another
address than the card's, or on an instance that is not attached), the text no longer tells you to press that button:
it says what works (Detach and Attach, or Attach; Attach offers "Forget key and connect").
R3: reconnect saves the new address in one compare-and-save step under the settings lock.

No network, no ssh: the ssh fake and fixtures of test_vast_184.py (``vast.subprocess.run`` per address)."""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulz_hf_manager import config, vast  # noqa: E402
from rulz_hf_manager.jobs import Job, JobInterrupted  # noqa: E402
from rulz_hf_manager.ui import follows, vast_page  # noqa: E402
from test_vast_184 import (  # noqa: E402,F401  (fixtures are used by name)
    DIRECT, DIRECT_R, HOST_KEY_CHANGED, MOVED, MOVED_R, OTHER, PROXY, PROXY_R, SENTENCE, _card_icons, _card_shows,
    _page, addr, fresh_settings, instance, lookup, ssh)

HINT_WORDS = ('Detach', 'Attach', 'Forget key and connect')


def _key_texts(page) -> list[str]:
    return [t for t in page.texts() if SENTENCE in t]


def _open_other_route_case(monkeypatch, ssh, known: Path):
    """The 1.8.4 round-3 sequence through the page, with the real Remote / reconnect / reachable: the attached direct
    route refuses, vast.ai still lists it and the proxy, and the proxy answers with a changed key (until the instance's
    saved keys are forgotten)."""
    real_remote = vast.Remote
    page = _page(monkeypatch)
    monkeypatch.setattr(vast, 'Remote', real_remote)
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(DIRECT_R, PROXY_R)])
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')  # so the page lists the instance (with an Attach button)
    known.parent.mkdir(parents=True, exist_ok=True)
    known.write_text('saved keys of instance 111')
    ssh.answers.update({addr(DIRECT): 'refused',
                        addr(PROXY): lambda: 'key-changed' if known.exists() else 'ok'})
    return page


# ---------------------------------------------------------------- R1: the card

def test_the_card_names_the_way_that_works_when_it_has_no_forget_button(monkeypatch, ssh):
    known = vast.known_hosts_file(DIRECT)
    page = _open_other_route_case(monkeypatch, ssh, known)

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-other-route-hint-185')
        assert _card_shows(page, 'root@1.1.1.1:40001') and _card_icons(page) == ['error']
        assert not page.button("Forget this host's key")
        texts = _key_texts(page)  # the card, and the transfer list
        assert texts and all('(ssh4.vast.ai:10111)' in t for t in texts)
        assert all('press' not in t and all(w in t for w in HINT_WORDS) for t in texts)

    asyncio.run(main())


def test_the_hint_works_detach_then_attach_forgets_the_proxy_key_and_connects(monkeypatch, ssh):
    known = vast.known_hosts_file(DIRECT)
    page = _open_other_route_case(monkeypatch, ssh, known)

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-other-route-hint-works-185')
        await page.press(page.button('Detach'))
        assert vast.attached() is None
        await page.press(page.button('Attach'))
        assert [(t, ok) for t, _, ok in page.asked] == [("Forget this host's key?", 'Forget key and connect')]
        assert 'ssh4.vast.ai:10111' in page.asked[0][1]
        assert not known.exists()
        assert vast.attached() == PROXY  # the direct route still refuses; the proxy, its key forgotten, answers
        assert _card_shows(page, 'root@ssh4.vast.ai:10111') and _card_icons(page) == ['check_circle']

    asyncio.run(main())


def test_the_hint_works_when_the_other_route_is_healthy_again(monkeypatch, ssh):
    """The hint's first outcome: the proxy's key changed, but the direct route answers again by the time Detach and
    Attach are pressed. Attach stops at the first route that answers: connected via direct, nothing asked."""
    known = vast.known_hosts_file(DIRECT)
    page = _open_other_route_case(monkeypatch, ssh, known)

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-other-route-healthy-185')
        assert any('connects on a route that works' in t for t in _key_texts(page))
        ssh.answers[addr(DIRECT)] = 'ok'
        await page.press(page.button('Detach'))
        await page.press(page.button('Attach'))
        assert page.asked == []
        assert known.exists()  # nothing forgotten
        assert vast.attached() == DIRECT
        assert _card_shows(page, 'root@1.1.1.1:40001') and _card_icons(page) == ['check_circle']

    asyncio.run(main())


def test_the_transfer_list_names_the_way_that_works_too(monkeypatch):
    page = _page(monkeypatch)

    def hook(cmd, conn, args):  # the jobs refresh meets a changed key at the proxy, the direct route is attached
        if cmd == 'jobs':
            raise vast.ssh_failure(HOST_KEY_CHANGED, PROXY)

    page.hook = hook

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-jobs-other-route-185')
        texts = _key_texts(page)
        assert len(texts) == 2 and all('press' not in t and 'Detach' in t for t in texts)
        assert not page.button("Forget this host's key")

    asyncio.run(main())


def test_a_changed_key_at_the_cards_own_address_keeps_the_button_and_its_text(monkeypatch):
    page = _page(monkeypatch)
    page.hook = lambda cmd, conn, args: (_ for _ in ()).throw(vast.ssh_failure(HOST_KEY_CHANGED, conn)) \
        if cmd == 'info' else None

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-own-address-185')
        assert page.button("Forget this host's key")
        assert any('press Test on the attached instance on the vast.ai page, then "Forget this host\'s key"' in t
                   for t in _key_texts(page))

    asyncio.run(main())


# ---------------------------------------------------------------- R2: the texts without a card

def test_host_key_text():
    own = vast.ssh_failure(HOST_KEY_CHANGED, DIRECT)
    assert vast_page.host_key_text(own, DIRECT) == str(own)  # the card shows the button: today's text is right
    other_route = vast.ssh_failure(HOST_KEY_CHANGED, PROXY)
    t = vast_page.host_key_text(other_route, DIRECT)
    assert t.startswith(other_route.why) and 'press' not in t and all(w in t for w in HINT_WORDS)
    assert vast_page.host_key_text(own, OTHER) != str(own)  # another instance attached: Attach this one
    t = vast_page.host_key_text(own, None)  # nothing attached
    assert 'press' not in t and 'Attach' in t and 'Forget key and connect' in t and 'Detach' not in t
    manual = vast.ssh_failure(HOST_KEY_CHANGED, vast.Conn(host='1.1.1.1', port=40001))
    t = vast_page.host_key_text(manual, None)
    assert 'press' not in t and 'Connect' in t and 'Forget key and connect' in t
    assert vast_page.error_text(vast.VastError('plain')) == 'plain'


@pytest.mark.parametrize('attached_now, keeps_text', [(DIRECT, True), (OTHER, False), (None, False)])
def test_a_followed_transfer_names_the_way_that_works(monkeypatch, attached_now, keeps_text):
    err = vast.ssh_failure(HOST_KEY_CHANGED, DIRECT)

    def follow(job_id, job=None, conn=None):
        raise err

    monkeypatch.setattr(vast, 'follow', follow)
    vast.save_attached(attached_now)
    works = []
    follows.start('j1', 'To vast.ai: x', DIRECT, False, lambda work: works.append(work) or Job(1, 'x'))
    with pytest.raises(JobInterrupted) as caught:
        works[0](Job(1, 'x'))
    text = caught.value.detail
    if keeps_text:
        assert text == str(err)
    else:
        assert 'press' not in text and 'Attach' in text
        assert text.startswith(err.why)


def test_a_card_action_names_the_way_that_works(monkeypatch):
    job = {'id': 't1', 'title': 'u/r', 'state': 'running', 'files_done': 0, 'files_total': 1, 'dest': '/w'}
    page = _page(monkeypatch)
    page.jobs = [job]

    def hook(cmd, conn, args):
        if cmd == 'cancel':
            raise vast.ssh_failure(HOST_KEY_CHANGED, PROXY)

    page.hook = hook

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-cancel-other-route-185')
        await page.press(page.button('Cancel'))
        assert len(page.errors) == 1 and 'press' not in page.errors[0] and 'Detach' in page.errors[0]

    asyncio.run(main())


# ---------------------------------------------------------------- R3: one compare-and-save step

def test_save_attached_if_refuses_a_changed_or_cleared_record():
    vast.save_attached(DIRECT)
    assert vast.save_attached_if(DIRECT, MOVED) is True and vast.attached() == MOVED
    assert vast.save_attached_if(DIRECT, PROXY) is False and vast.attached() == MOVED  # moved on meanwhile
    vast.save_attached(OTHER)
    assert vast.save_attached_if(OTHER, MOVED) is False and vast.attached() == OTHER  # another instance
    vast.save_attached(None)  # Detach wins over a late reconnect
    assert vast.save_attached_if(DIRECT, MOVED) is False and vast.attached() is None


@pytest.mark.parametrize('probe_answer', ['ok', 'key-changed'])
def test_reconnect_saves_through_the_compare_and_save(monkeypatch, ssh, lookup, probe_answer):
    used = []
    real = vast.save_attached_if
    monkeypatch.setattr(vast, 'save_attached_if', lambda expected, new: used.append((expected, new)) or
                        real(expected, new))
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): {'probe': probe_answer, 'helper': 'ok'}})
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    vast.save_attached(DIRECT)
    try:
        vast.Remote(DIRECT).call('info')
    except vast.HostKeyChanged:
        assert probe_answer == 'key-changed'
    assert used == [(DIRECT, MOVED)] and vast.attached() == MOVED


def test_a_detach_during_the_compare_and_save_waits_and_wins(monkeypatch):
    """Deterministic: while save_attached_if holds the lock (at its re-read of the record), another thread detaches.
    The detach waits for the lock, then clears the record: it is not lost between a check and a write."""
    vast.save_attached(DIRECT)
    real_attached = vast.attached
    detach = threading.Thread(target=vast.save_attached, args=(None,))
    seen = {}

    def attached_while_locked():
        if not detach.is_alive() and 'started' not in seen:
            seen['started'] = True
            detach.start()
            detach.join(0.3)
            seen['blocked'] = detach.is_alive()  # still waiting for the lock
        return real_attached()

    monkeypatch.setattr(vast, 'attached', attached_while_locked)
    assert vast.save_attached_if(DIRECT, MOVED) is True
    detach.join(5)
    assert seen == {'started': True, 'blocked': True}
    assert not detach.is_alive() and real_attached() is None
    assert config.get().vast_conn == {}
