"""Setup kits: storing saved Send dialogs in the settings file."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rulz_hf_manager import config, hub, kits, vast


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(config, '_settings', None)
    monkeypatch.setattr(config, '_unread', False)


def on_disk() -> list:
    return json.loads(config.settings_path().read_text(encoding='utf-8'))['vast_kits']


def reload() -> None:
    config._settings = None


def kit(name='Comfy', **kwargs) -> kits.Kit:
    kwargs.setdefault('sources', [vast.Source('model', 'u/a', 'dev', ['unet/x.safetensors', 'vae'], ['vae']),
                                  vast.Source('bucket', 'u/b')])
    return kits.Kit(name, **kwargs)


def broken_save(monkeypatch) -> None:
    def fail():
        raise OSError('disk full')

    monkeypatch.setattr(config, 'save', fail)


def test_a_kit_round_trips_through_the_settings_file():
    original = kit(layout='flat', include='*.safetensors, *.json', exclude='onnx/*', dest='/workspace/models')
    assert kits.save(original) == original
    reload()
    assert kits.list_kits() == [original]
    assert kits.get('  COMFY ') == original
    assert kits.get('other') is None
    assert on_disk()[0]['v'] == 1
    assert on_disk()[0]['sources'][0]['revision'] == 'dev'


def test_the_stored_kit_does_not_share_lists_with_the_dialog():
    source = vast.Source('model', 'u/a', None, ['f'])
    kits.save(kit(sources=[source]))
    source.paths.append('g')
    assert kits.get('Comfy').sources[0].paths == ['f']
    kits.get('Comfy').sources[0].paths.append('h')
    assert kits.get('Comfy').sources[0].paths == ['f']


def test_saving_the_same_name_replaces_in_place():
    for name in ('one', 'Two', 'three'):
        kits.save(kit(name))
    assert kits.save(kit('  two ', dest='/new')).name == 'two'
    reload()
    assert [(k.name, k.dest) for k in kits.list_kits()] == [('one', ''), ('two', '/new'), ('three', '')]


def test_delete():
    kits.save(kit('one'))
    kits.save(kit('two'))
    assert kits.delete(' ONE ') is True
    assert kits.delete('one') is False
    reload()
    assert [k.name for k in kits.list_kits()] == ['two']


def test_cleared_filter_boxes_give_empty_text():
    assert kits.save(kit(include=None, exclude=None)).include == ''


@pytest.mark.parametrize('bad', [
    kit(''), kit('   '), kit('x' * 81), kit('a\nb'), kit('a\u2028b'), kit(sources=[]), kit(layout='nope'),
    kit(sources=[vast.Source('model', '')]), kit(sources=[vast.Source('film', 'u/a')]), kit(v=2),
])
def test_a_kit_that_will_not_do_is_refused_and_nothing_is_written(bad):
    with pytest.raises(ValueError):
        kits.save(bad)
    assert kits.list_kits() == []
    assert not config.settings_path().exists()


def test_eighty_characters_are_allowed():
    assert kits.save(kit('x' * 80)).name == 'x' * 80


UNREADABLE = [
    {'v': 2, 'name': 'future', 'sources': [{'kind': 'model', 'repo_id': 'u/a'}], 'new_thing': 1},
    {'v': 1, 'name': 'empty', 'sources': []},
    {'v': 1, 'name': 'half', 'sources': [{'kind': 'model', 'repo_id': 'u/a'}, {'kind': ['model'], 'repo_id': 'u/b'}]},
    {'v': 1, 'name': 'odd', 'sources': [{'kind': 'model', 'repo_id': 'u/a'}], 'layout': 'sideways'},
    'not even a dict',
]


def test_unreadable_kits_are_skipped_but_stay_in_the_file():
    config.get().vast_kits = list(UNREADABLE)
    config.save()
    reload()
    assert kits.list_kits() == []
    kits.save(kit('mine'))
    # The name of the newer version's kit: that one is not replaced, and there are never two of one name.
    with pytest.raises(ValueError, match='cannot read'):
        kits.save(kit(' Future '))
    with pytest.raises(ValueError, match='cannot read'):
        kits.rename('mine', 'FUTURE')
    assert kits.delete('mine') and not kits.delete('future') and not kits.delete('half')
    kits.rename_ref('model', 'u/a', 'u/z')
    assert on_disk() == UNREADABLE


def test_a_missing_optional_entry_gets_its_default():
    config.get().vast_kits = [{'name': 'bare', 'sources': [{'kind': 'model', 'repo_id': 'u/a'}]}]
    assert kits.list_kits() == [kits.Kit('bare', [vast.Source('model', 'u/a')])]


@pytest.mark.parametrize('change', [
    lambda: kits.save(kit('two')),
    lambda: kits.save(kit('one', dest='/x')),
    lambda: kits.delete('one'),
    lambda: kits.rename_ref('model', 'u/a', 'u/z'),
])
def test_a_failed_save_raises_and_leaves_the_list(monkeypatch, change):
    kits.save(kit('one'))
    items = config.get().vast_kits
    broken_save(monkeypatch)
    with pytest.raises(OSError):
        change()
    assert config.get().vast_kits is items
    assert kits.list_kits() == [kit('one')]


def test_rename_ref_changes_only_that_kind_and_id():
    kits.save(kit(sources=[vast.Source('model', 'u/a'), vast.Source('dataset', 'u/a'), vast.Source('model', 'u/ab')]))
    before = config.get().vast_kits
    kits.rename_ref('model', 'u/a', 'u/new')
    assert before[0]['sources'][0]['repo_id'] == 'u/a'  # replaced as new dicts
    reload()
    loaded = kits.get('Comfy')
    assert [s.repo_id for s in loaded.sources] == ['u/new', 'u/a', 'u/ab']


def test_rename_ref_writes_nothing_when_no_kit_has_the_repo(monkeypatch):
    kits.save(kit())
    broken_save(monkeypatch)
    kits.rename_ref('model', 'u/none', 'u/z')


class Api:
    def move_repo(self, *args, **kwargs):
        pass

    def move_bucket(self, *args):
        pass

    def delete_repo(self, *args, **kwargs):
        pass


def test_a_rename_in_the_app_follows_in_the_kits_and_a_delete_does_not(monkeypatch):
    monkeypatch.setattr(hub, 'api', lambda: Api())
    kits.save(kit())
    hub.rename_repo('model', 'u/a', 'u/c')
    hub.rename_repo('bucket', 'u/b', 'u/d')
    hub.delete_repo('model', 'u/c')
    reload()
    assert [s.repo_id for s in kits.get('Comfy').sources] == ['u/c', 'u/d']


def test_a_locked_settings_file_does_not_fail_a_finished_rename(monkeypatch):
    monkeypatch.setattr(hub, 'api', lambda: Api())
    kits.save(kit())
    broken_save(monkeypatch)
    hub.rename_repo('model', 'u/a', 'u/c')


@pytest.mark.parametrize('module', ['kits', 'hub', 'vast'])
def test_each_module_imports_on_its_own(module):
    subprocess.run([sys.executable, '-B', '-c', f'import rulz_hf_manager.{module}'],
                   cwd=Path(__file__).resolve().parents[1], check=True)
