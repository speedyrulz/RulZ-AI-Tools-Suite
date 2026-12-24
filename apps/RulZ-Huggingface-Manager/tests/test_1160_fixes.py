"""Renamed and deleted repos in the favorites and recent lists, and the date of a bucket."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
from huggingface_hub._buckets import BucketInfo
from nicegui import ui
from test_audit_1213_ui import Page, fresh_settings, fresh_warnings  # noqa: F401

from rulz_hf_manager import config, hub
from rulz_hf_manager.ui import dashboard, repo_actions
from rulz_hf_manager.ui.new import frame


def starred(*ids):
    s = config.get()
    s.favorites = [{'kind': 'model', 'id': i} for i in ids]
    s.recent = [{'kind': 'model', 'id': i} for i in ids]
    return s


def fake_api(monkeypatch):
    nothing = lambda *a, **k: None  # noqa: E731
    monkeypatch.setattr(hub, 'api', lambda: NS(move_repo=nothing, move_bucket=nothing, delete_repo=nothing,
                                               delete_bucket=nothing))


def ids(items):
    return [i['id'] for i in items]


def test_a_rename_and_a_delete_follow_in_the_favorites_and_recent(monkeypatch, fresh_settings):  # noqa: F811
    fake_api(monkeypatch)
    s = starred('u/a', 'u/b')
    hub.rename_repo('model', 'u/a', 'u/c')
    assert ids(s.favorites) == ids(s.recent) == ['u/c', 'u/b']
    hub.delete_repo('model', 'u/b')
    assert ids(s.favorites) == ids(s.recent) == ['u/c']


def test_a_locked_settings_file_does_not_fail_a_finished_rename_or_delete(monkeypatch, fresh_settings):  # noqa: F811
    fake_api(monkeypatch)
    starred('u/a')

    def locked():
        raise PermissionError('in use')
    monkeypatch.setattr(config, 'save', locked)
    hub.rename_repo('model', 'u/a', 'u/c')
    hub.delete_repo('model', 'u/c')


def test_a_failed_delete_keeps_the_favorite(monkeypatch, fresh_settings):  # noqa: F811
    def refuse(*a, **k):
        raise RuntimeError('403')
    monkeypatch.setattr(hub, 'api', lambda: NS(delete_repo=refuse))
    s = starred('u/a')
    with pytest.raises(RuntimeError):
        hub.delete_repo('model', 'u/a')
    assert ids(s.favorites) == ['u/a']


@pytest.mark.parametrize('action, left', [('rename', ['u/new']), ('delete', [])])
def test_my_hub_redraws_its_chips(monkeypatch, fresh_settings, action, left):  # noqa: F811
    fake_api(monkeypatch)
    starred('u/a')
    page = Page(monkeypatch, '/t-1160-chips')
    monkeypatch.setattr(hub, 'list_namespace', lambda ns: [])

    async def yes(*a, **k):
        return True

    async def new_name(*a, **k):
        return 'u/new'
    monkeypatch.setattr(repo_actions, 'confirm', yes)
    monkeypatch.setattr(repo_actions, 'prompt', new_name)

    async def main():
        await page.open(dashboard.dashboard_page)
        chips = lambda: [c.text for c in page.find(ui.chip)]  # noqa: E731
        assert chips() == ['u/a']
        table = page.find(ui.table)[0]
        await page.send(table, 'act', {'action': action, 'row': {'kind': 'model', 'id': 'u/a'}})
        assert chips() == left
    asyncio.run(main())


def test_the_new_looks_rail_sees_the_change(fresh_settings):  # noqa: F811
    s = starred('u/a')
    before = frame.pinned_items(s)
    s.rename_ref('model', 'u/a', 'u/c')
    assert frame.pinned_items(s) != before  # NewFrame.tick redraws the pins when this differs


@pytest.mark.parametrize('raw, expected', [
    ('2026-05-02T10:00:00.000Z', datetime(2026, 5, 2, 10, tzinfo=timezone.utc)), (None, None), ('soon', None),
    (12, None)])
def test_a_bucket_shows_when_it_changed_not_when_it_was_made(monkeypatch, raw, expected):
    extra = {} if raw is None else {'updatedAt': raw}
    bucket = BucketInfo(id='u/b', private=False, createdAt='2020-01-01T00:00:00.000Z', size=1, totalFiles=1, **extra)
    monkeypatch.setattr(hub, 'whoami', lambda force=False: None)
    monkeypatch.setattr(hub, 'api', lambda: NS(list_buckets=lambda namespace: [bucket]))
    assert [r.updated for r in hub.list_namespace('u', ('bucket',))] == [expected]
