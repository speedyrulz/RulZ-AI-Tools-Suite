"""Upload safety (1.8.1): tests stay out of the user's profile, Push needs a real folder, the model card's helper files
(card.json, civitai.txt) never leave this computer, and the upload dialog's warnings fail safe. No network, no UI."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub.utils import filter_repo_objects  # noqa: E402

from rulz_hf_manager import config, hub, platform_utils, vast  # noqa: E402
from rulz_hf_manager.ui import browser  # noqa: E402

LORA = 'my_run_002000.safetensors'
CARD_FILES = ['README.md', 'my_lora.safetensors', 'images/sample_01.png']
MANIFEST = {'format': 'rulz-model-card', 'version': 1, 'source_lora': LORA, 'upload': CARD_FILES}


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


@pytest.fixture(autouse=True)
def mirror_head_unchanged(monkeypatch):
    # The mirror's last look at the Hub (tested in test_audit_1213_core): here every planned file is still there.
    monkeypatch.setattr(hub.RepoFS, '_look_at_head', lambda self, paths: (None, {p: (None, None, None) for p in paths}))


class FakeApi:
    def __init__(self, **overrides) -> None:
        self.calls: list[tuple] = []
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return types.SimpleNamespace(pr_revision=None, operations=[])
        return record


def write_card(folder: Path, manifest: dict | None = None) -> Path:
    """A trainer card in ``folder`` (any name): card.json, civitai.txt and the listed files."""
    (folder / 'images').mkdir(parents=True)
    for rel in CARD_FILES:
        (folder / rel).write_bytes(b'x')
    (folder / 'civitai.txt').write_text('fields', encoding='utf-8')
    (folder / 'card.json').write_text(json.dumps(manifest or MANIFEST), encoding='utf-8')
    return folder


def make_job(tmp_path: Path) -> Path:
    job = tmp_path / 'job'
    job.mkdir(parents=True)
    (job / LORA).write_bytes(b'lora')
    write_card(job / 'card')
    return job


def dests(pairs) -> list[str]:
    return sorted(d for _, d in pairs)


# ---------------------------------------------------------------- B29: tests stay out of the user's profile

def test_config_dir_is_inside_the_test_folder(tmp_path):
    assert platform_utils.config_dir().resolve().is_relative_to(tmp_path.resolve())


def test_ssh_command_writes_inside_the_test_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(vast, 'ssh_exe', lambda: 'ssh')
    vast.ssh_command(vast.Conn(host='1.2.3.4'))
    ssh_dir = platform_utils.config_dir() / 'ssh'
    assert ssh_dir.is_dir() and ssh_dir.resolve().is_relative_to(tmp_path.resolve())


def test_no_real_token_or_hf_home():
    from huggingface_hub import constants
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'VAST_API_KEY'):
        assert name not in os.environ
    assert 'rulz-hf-tests-' in constants.HF_HOME and 'rulz-hf-tests-' in constants.HF_TOKEN_PATH


# ---------------------------------------------------------------- B1: Push needs a real, absolute folder

@pytest.mark.parametrize('text', ['', '   ', '""', "''", ' " " '])
def test_push_folder_refuses_an_empty_box(text):
    with pytest.raises(ValueError, match='Choose a local folder first'):
        browser.resolve_push_folder(text)


RELATIVE = ['some/folder', '.', '..', *(['C:'] if os.name == 'nt' else [])]  # "C:" alone is the drive's cwd


@pytest.mark.parametrize('text', RELATIVE)
def test_push_folder_refuses_a_relative_path(text):
    with pytest.raises(ValueError, match='full path'):
        browser.resolve_push_folder(text)


@pytest.mark.parametrize('text', ['C:', 'C:foo', ' "c:foo\\bar" '])
def test_drive_relative_paths_refused_before_wsl_conversion(monkeypatch, text):
    # Under WSL to_local_path turns "C:" into /mnt/c and "C:foo" into /mnt/c/foo: the whole drive.
    monkeypatch.setattr(platform_utils, 'IS_WINDOWS', False)
    monkeypatch.setattr(platform_utils, 'is_wsl', lambda: True)
    assert platform_utils.to_local_path('C:').startswith('/mnt/c')  # the conversion the check must come before
    # Refused on the typed text, before conversion (on a Windows test machine "/mnt/c" is not absolute either, so
    # the message is what tells the two apart).
    with pytest.raises(ValueError, match='full path, not "[cC]:') as e:
        browser.resolve_push_folder(text)
    assert '/mnt/' not in str(e.value)
    for direction in ('up', 'down'):
        with pytest.raises(ValueError, match='full path, not "[cC]:') as e:
            browser.resolve_sync_folder(text, direction)
        assert '/mnt/' not in str(e.value)


def test_folder_paths_are_normalised(tmp_path):
    (tmp_path / 'a' / 'b').mkdir(parents=True)
    got = browser.resolve_push_folder(str(tmp_path / 'a' / 'b' / '..'))
    assert got == tmp_path / 'a' and got.name == 'a' and '..' not in str(got)
    assert browser.resolve_sync_folder(str(tmp_path / 'a' / 'b' / '..'), 'up') == str(tmp_path / 'a')
    assert browser.resolve_sync_folder(str(tmp_path / 'new' / '.' / 'x' / '..'), 'down') == str(tmp_path / 'new')


def test_full_path_resolves_dot_dot_on_disk_only_off_windows(monkeypatch):
    seen = []
    monkeypatch.setattr(hub.os.path, 'realpath', lambda p, *a, **k: seen.append(p) or p)
    monkeypatch.setattr(platform_utils, 'IS_WINDOWS', False)
    hub.full_path('/work/./link//models')
    assert seen == []  # no "..": collapsing the text changes nothing
    hub.full_path('/work/link/../models')
    assert seen == ['/work/link/../models']
    monkeypatch.setattr(platform_utils, 'IS_WINDOWS', True)
    seen.clear()
    hub.full_path('/work/link/../models')
    hub.full_path('C:\\work\\link\\..\\models')
    assert seen == []  # Windows opens "link\..\x" by its text, like abspath


@pytest.mark.skipif(os.name == 'nt', reason='Windows reads ".." by the text; the link case is Linux / WSL')
def test_push_folder_follows_a_link_before_dot_dot(tmp_path):
    (tmp_path / 'real' / 'sub').mkdir(parents=True)
    (tmp_path / 'real' / 'models').mkdir()
    (tmp_path / 'models').mkdir()
    try:
        (tmp_path / 'link').symlink_to(tmp_path / 'real' / 'sub', target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks are not available here')
    got = browser.resolve_push_folder(f'{tmp_path}/link/../models')
    assert got == (tmp_path / 'real' / 'models').resolve() and got != tmp_path / 'models'


@pytest.mark.skipif(os.name == 'nt', reason='Windows reads ".." by the text; realpath is only used off Windows')
def test_missing_folder_before_dot_dot_is_refused(tmp_path):
    (tmp_path / 'models').mkdir()
    typed = f'{tmp_path}/missing/../models'
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_push_folder(typed)
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_sync_folder(typed, 'up')
    assert browser.resolve_sync_folder(typed, 'down') == os.path.realpath(tmp_path / 'models')


def test_existence_is_checked_before_normalising(monkeypatch, tmp_path):
    normalised = []
    monkeypatch.setattr(hub, 'full_path', lambda p: normalised.append(p) or str(p))
    monkeypatch.setattr(Path, 'is_dir', lambda self: False)
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_push_folder(str(tmp_path / 'x' / '..' / 'y'))
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    with pytest.raises(ValueError, match='Local folder not found'):
        hub.BucketFS('bucket', 'u/b').sync(str(tmp_path / 'x' / '..' / 'y'), '', 'up', False, None, None, 'p.jsonl')
    assert normalised == [] and api.calls == []


def test_check_result_only_counts_while_nothing_changed():
    assert browser.check_still_current('C:/a', 'C:/a', True)
    assert not browser.check_still_current('C:/a', 'C:/b', True)  # the box was edited meanwhile
    assert not browser.check_still_current('C:/a', 'C:/a', False)  # cancelled or closed meanwhile
    assert browser.check_still_current(3, 3, True) and not browser.check_still_current(3, 4, True)  # Sync's ticket


def test_folder_check_error_becomes_a_plain_message(monkeypatch, tmp_path):
    def boom(self):
        raise PermissionError('denied')
    monkeypatch.setattr(Path, 'is_dir', boom)
    with pytest.raises(ValueError, match='Could not open the local folder'):
        browser.resolve_push_folder(str(tmp_path))
    with pytest.raises(ValueError, match='Could not open the local folder'):
        browser.resolve_sync_folder(str(tmp_path), 'up')


def test_nothing_to_push_text(tmp_path):
    plain = browser.nothing_to_push_text(tmp_path, False)
    assert plain == f'Nothing to push: {tmp_path} has no files to upload.'
    mirrored = browser.nothing_to_push_text(tmp_path, True)
    assert mirrored.startswith(plain) and 'Mirror was not run' in mirrored and 'nothing was deleted' in mirrored
    assert 'Delete' in mirrored


@pytest.mark.parametrize('direction', ['up', 'down'])
@pytest.mark.parametrize('text', ['', '   ', '""'])
def test_sync_folder_refuses_an_empty_box(text, direction):
    with pytest.raises(ValueError, match='Choose a local folder first'):
        browser.resolve_sync_folder(text, direction)


@pytest.mark.parametrize('direction', ['up', 'down'])
@pytest.mark.parametrize('text', RELATIVE)
def test_sync_folder_refuses_a_relative_path(text, direction):
    with pytest.raises(ValueError, match='full path'):
        browser.resolve_sync_folder(text, direction)


def test_sync_folder_up_needs_an_existing_folder_down_does_not(tmp_path):
    missing = str(tmp_path / 'new')
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_sync_folder(missing, 'up')
    assert browser.resolve_sync_folder(missing, 'down') == missing
    for direction in ('up', 'down'):
        assert browser.resolve_sync_folder(f'"{tmp_path}"', direction) == str(tmp_path)


def test_push_folder_refuses_a_missing_folder(tmp_path):
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_push_folder(str(tmp_path / 'nope'))
    (tmp_path / 'file.txt').write_text('x')
    with pytest.raises(ValueError, match='Local folder not found'):
        browser.resolve_push_folder(str(tmp_path / 'file.txt'))


def test_push_folder_accepts_a_real_folder(tmp_path):
    got = browser.resolve_push_folder(f'"{tmp_path}"')
    assert got.is_absolute() and got == tmp_path


@pytest.mark.parametrize('bad', [Path(''), Path('relative/folder'), Path('.')])
def test_upload_folder_refuses_relative_paths_before_any_call(monkeypatch, bad):
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    listed = []
    monkeypatch.setattr(hub.RepoFS, 'list_files', lambda self, folder='': listed.append(folder) or [])
    with pytest.raises(ValueError):
        hub.RepoFS('model', 'a/m').upload_folder(bad, '', 'msg', mirror=True)
    assert api.calls == [] and listed == []


def test_upload_folder_refuses_a_missing_folder(monkeypatch, tmp_path):
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    with pytest.raises(ValueError):
        hub.RepoFS('model', 'a/m').upload_folder(tmp_path / 'gone', '', 'msg', mirror=False)
    assert api.calls == []


def test_push_summary_counts_what_the_push_sends(tmp_path):
    job = make_job(tmp_path)
    (job / '.git').mkdir()
    (job / '.git' / 'HEAD').write_text('ref')
    files, size, _digest = hub.push_state(job)
    # the LoRA, README.md, my_lora.safetensors, images/sample_01.png: not card.json, civitai.txt or .git
    assert len(files) == 4 and size == len(b'lora') + 3


def test_push_confirm_text_names_folder_count_and_destination(tmp_path):
    title, message, ok_label, ok_color, warning = browser.push_confirm_text(tmp_path, 3, 2048, 'u/m', '', False)
    assert str(tmp_path) in message and '3 file(s)' in message and '2.0 KB' in message
    assert 'u/m / (root)' in message and ok_label == 'Push' and not warning
    title, message, ok_label, ok_color, warning = browser.push_confirm_text(tmp_path, 1, 1, 'u/m', 'sub', True)
    assert 'u/m / sub' in message and ok_label == 'Mirror' and ok_color == 'warning'
    assert 'will be deleted' in warning


# ---------------------------------------------------------------- B2: helper files on uploads from this computer

def test_mixed_pick_leaves_out_card_helpers(tmp_path):
    job = make_job(tmp_path)
    other = tmp_path / 'other.txt'
    other.write_text('x')
    pairs = hub.local_items_to_uploads([job / 'card', other], 'up')
    kept, dropped = hub.drop_card_helpers(pairs)
    assert dests(kept) == ['up/card/README.md', 'up/card/images/sample_01.png', 'up/card/my_lora.safetensors',
                           'up/other.txt']
    assert sorted(dropped) == ['up/card/card.json', 'up/card/civitai.txt']


def test_job_folder_pick_leaves_out_card_helpers(tmp_path):
    job = make_job(tmp_path)
    kept, dropped = hub.drop_card_helpers(hub.local_items_to_uploads([job], ''))
    assert dests(kept) == ['job/card/README.md', 'job/card/images/sample_01.png', 'job/card/my_lora.safetensors',
                           f'job/{LORA}']
    assert len(dropped) == 2


def test_copied_card_folder_is_caught_by_its_content(tmp_path):
    copy = write_card(tmp_path / 'card - Copy')
    kept, dropped = hub.drop_card_helpers(hub.local_items_to_uploads([copy], ''))
    assert sorted(dropped) == ['card - Copy/card.json', 'card - Copy/civitai.txt']
    assert 'card - Copy/README.md' in dests(kept)


def test_card_folder_name_is_matched_case_insensitively(tmp_path):
    folder = tmp_path / 'Card'
    folder.mkdir()
    (folder / 'CARD.JSON').write_text('not even json')
    (folder / 'CivitAI.txt').write_text('x')
    (folder / 'README.md').write_text('x')
    kept, dropped = hub.drop_card_helpers(hub.local_items_to_uploads([folder], ''))
    assert dests(kept) == ['Card/README.md'] and len(dropped) == 2


def test_other_card_json_and_lone_civitai_stay(tmp_path):
    folder = tmp_path / 'configs'
    folder.mkdir()
    (folder / 'card.json').write_text(json.dumps({'format': 'something-else'}))
    (folder / 'civitai.txt').write_text('x')
    lone = tmp_path / 'notes'
    lone.mkdir()
    (lone / 'civitai.txt').write_text('x')
    pairs = hub.local_items_to_uploads([folder, lone], '')
    kept, dropped = hub.drop_card_helpers(pairs)
    assert kept == pairs and dropped == []


def test_oversized_card_json_outside_a_card_folder_is_not_parsed(tmp_path):
    folder = tmp_path / 'big'
    folder.mkdir()
    big = dict(MANIFEST, padding='x' * (2 * 1024 * 1024))
    (folder / 'card.json').write_text(json.dumps(big))
    pairs = hub.local_items_to_uploads([folder], '')
    assert hub.drop_card_helpers(pairs) == (pairs, [])
    # inside a folder named "card" the name alone counts, whatever the size
    card = tmp_path / 'card'
    card.mkdir()
    (card / 'card.json').write_text(json.dumps(big))
    assert hub.drop_card_helpers(hub.local_items_to_uploads([card], ''))[1] == ['card/card.json']


def test_lone_civitai_pick_with_its_card_next_to_it_is_left_out(tmp_path):
    job = make_job(tmp_path)
    pairs = hub.local_items_to_uploads([job / 'card' / 'civitai.txt', job / 'card' / 'README.md'], '')
    kept, dropped = hub.drop_card_helpers(pairs)
    assert dests(kept) == ['README.md'] and dropped == ['civitai.txt']


# ---------------------------------------------------------------- B2: Push a whole folder

def pushed(folder: Path) -> set[str]:
    rel = [p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()]
    return set(filter_repo_objects(rel, ignore_patterns=hub.push_ignore_patterns(folder)))


def test_push_patterns_leave_out_helpers_of_a_job_folder(tmp_path):
    job = make_job(tmp_path)
    assert pushed(job) == {LORA, 'card/README.md', 'card/my_lora.safetensors', 'card/images/sample_01.png'}


def test_push_patterns_when_the_card_folder_itself_is_pushed(tmp_path):
    job = make_job(tmp_path)
    patterns = hub.push_ignore_patterns(job / 'card')
    assert 'card.json' in patterns and 'civitai.txt' in patterns
    assert pushed(job / 'card') == {'README.md', 'my_lora.safetensors', 'images/sample_01.png'}


def test_push_patterns_escape_brackets(tmp_path):
    root = tmp_path / 'root'
    write_card(root / 'run [v2]' / 'card')
    (root / 'run [v2]' / 'card.json').write_text('{}')  # not a card: stays
    assert pushed(root) == {'run [v2]/card/README.md', 'run [v2]/card/my_lora.safetensors',
                            'run [v2]/card/images/sample_01.png', 'run [v2]/card.json'}


def test_damaged_card_json_reached_through_dot_dot_is_left_out(tmp_path):
    card = make_job(tmp_path) / 'card'
    (card / 'card.json').write_text('{damaged')  # only the folder name can tell
    via = card / 'images' / '..'
    assert hub.is_card_manifest_file(via / 'card.json')
    patterns = hub.push_ignore_patterns(via)
    assert 'card.json' in patterns and 'civitai.txt' in patterns
    assert pushed(card) == {'README.md', 'my_lora.safetensors', 'images/sample_01.png'}
    rel = [p.relative_to(card).as_posix() for p in card.rglob('*') if p.is_file()]
    assert set(filter_repo_objects(rel, ignore_patterns=patterns)) == pushed(card)


def test_cards_in_git_and_hf_cache_folders_are_never_pushed(tmp_path):
    # card_helper_patterns does not look into these folders: the push's own default ignore list keeps them out
    root = tmp_path / 'root'
    for sub in ('.git/card', 'sub/deep/.git/card', '.cache/huggingface/card', 'sub/.cache/huggingface/card', 'ok/card'):
        folder = root / Path(*sub.split('/'))
        folder.mkdir(parents=True)
        (folder / 'card.json').write_text(json.dumps(MANIFEST))
        (folder / 'civitai.txt').write_text('x')
        (folder / 'README.md').write_text('x')
    assert hub.local_relative_files(root, hub.push_ignore_patterns(root)) == {'ok/card/README.md'}


def test_push_sends_the_patterns_and_mirror_removes_old_helpers(monkeypatch, tmp_path):
    job = make_job(tmp_path)
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    remote = ['dst/card/card.json', 'dst/card/README.md', f'dst/{LORA}']
    monkeypatch.setattr(hub.RepoFS, 'list_files', lambda self, folder='': [hub.Entry(p, False) for p in remote])
    commits = []
    monkeypatch.setattr(hub.RepoFS, '_commit', lambda self, ops, message, create_pr, parent_commit=None: commits.append(ops))
    hub.RepoFS('model', 'a/m').upload_folder(job, 'dst', 'msg', mirror=True)
    name, _, kw = api.calls[0]
    assert name == 'upload_folder'
    assert {'card/card.json', 'card/civitai.txt', '.git/*'} <= set(kw['ignore_patterns'])
    # an earlier push put card/card.json in the repo: it should never have been there, so the mirror removes it
    assert [op.path_in_repo for op in commits[0]] == ['dst/card/card.json']


# ---------------------------------------------------------------- B2: bucket Sync

def test_bucket_sync_up_excludes_card_helpers(monkeypatch, tmp_path):
    job = make_job(tmp_path)
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    fs = hub.BucketFS('bucket', 'u/b')
    fs.sync(str(job), 'x', 'up', True, ['*.png'], ['*.tmp'], 'plan.jsonl')
    kw = api.calls[-1][2]
    assert kw['exclude'][0] == '*.tmp'
    assert set(kw['exclude'][1:]) == {hub.PART_FILES, 'card/card.json', 'card/civitai.txt'}
    assert kw['include'] == ['*.png'] and kw['delete'] is True
    fs.sync(str(job), 'x', 'down', True, None, ['*.tmp'], 'plan.jsonl')
    assert api.calls[-1][2]['exclude'] == ['*.tmp', hub.PART_FILES]
    fs.sync(str(job), 'x', 'down', False, None, None, 'plan.jsonl')
    assert api.calls[-1][2]['exclude'] == [hub.PART_FILES]


def test_bucket_sync_up_excludes_a_card_inside_git(monkeypatch, tmp_path):
    root = tmp_path / 'root'
    write_card(root / '.git' / 'card')
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    hub.BucketFS('bucket', 'u/b').sync(str(root), '', 'up', False, None, None, 'plan.jsonl')
    assert {'.git/card/card.json', '.git/card/civitai.txt'} <= set(api.calls[-1][2]['exclude'])


@pytest.mark.parametrize('direction', ['up', 'down'])
@pytest.mark.parametrize('bad', ['', '.', '..', 'relative/dir'])
def test_bucket_sync_refuses_a_relative_folder(monkeypatch, bad, direction):
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    with pytest.raises(ValueError):
        hub.BucketFS('bucket', 'u/b').sync(bad, 'x', direction, True, None, None, 'plan.jsonl')
    assert api.calls == []


def test_bucket_sync_up_refuses_a_missing_folder(monkeypatch, tmp_path):
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)
    fs = hub.BucketFS('bucket', 'u/b')
    with pytest.raises(ValueError, match='not found'):
        fs.sync(str(tmp_path / 'gone'), 'x', 'up', False, None, None, 'plan.jsonl')
    assert api.calls == []
    fs.sync(str(tmp_path / 'new' / 'x' / '..'), 'x', 'down', False, None, None, 'plan.jsonl')  # down may create it
    assert api.calls[-1][1][1] == str(tmp_path / 'new')


def test_bucket_sync_apply_does_not_walk(monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(hub, 'api', lambda: api)

    def no_walk(*a, **k):
        raise AssertionError('applying a plan must not walk any folder')
    monkeypatch.setattr(hub, 'card_helper_patterns', no_walk)
    hub.BucketFS('bucket', 'u/b').sync('', '', 'up', False, None, None, apply_file='p.jsonl')
    assert api.calls == [('sync_bucket', (), {'apply': 'p.jsonl', 'quiet': True})]


# ---------------------------------------------------------------- B2: upload through the browser

def test_browser_batch_leaves_out_a_rulz_card_json_and_its_civitai(tmp_path):
    (tmp_path / 'card.json').write_text(json.dumps(MANIFEST))
    (tmp_path / 'civitai.txt').write_text('x')
    (tmp_path / 'README.md').write_text('x')
    files = [tmp_path / n for n in ('card.json', 'civitai.txt', 'README.md')]
    assert hub.staged_card_helpers(files) == {tmp_path / 'card.json', tmp_path / 'civitai.txt'}


def test_browser_batch_keeps_other_json_and_lone_civitai(tmp_path):
    (tmp_path / 'card.json').write_text(json.dumps({'format': 'other'}))
    (tmp_path / 'civitai.txt').write_text('x')
    assert hub.staged_card_helpers([tmp_path / 'card.json', tmp_path / 'civitai.txt']) == set()
    assert hub.staged_card_helpers([tmp_path / 'civitai.txt']) == set()


# ---------------------------------------------------------------- B13: model cards in model repos only

def test_card_upload_only_offered_in_model_repos(tmp_path):
    job = make_job(tmp_path)
    assert browser.model_card_pick('model', [job / 'card']) == (job / 'card').resolve()
    for kind in ('dataset', 'space', 'bucket'):
        assert browser.model_card_pick(kind, [job / 'card']) is None


def test_damaged_card_outside_model_repos_is_not_a_card_pick(tmp_path):
    job = make_job(tmp_path)
    (job / 'card' / 'card.json').write_text('{damaged')
    assert browser.model_card_pick('dataset', [job / 'card']) is None


# ---------------------------------------------------------------- B12 / B11: warnings that fail safe

def test_public_warning_has_three_states():
    assert browser.repo_privacy({}) is None and browser.repo_privacy({'private': None}) is None
    assert browser.repo_privacy({'private': True}) is True and browser.repo_privacy({'private': False}) is False
    assert browser.public_warning(True) is None
    assert browser.public_warning(False) == 'This repo is public: anyone can see these files.'
    assert browser.public_warning(None) == ('Could not check whether this repo is public. If it is, anyone can '
                                            'see these files.')


def test_overwrite_check_warning():
    assert browser.overwrite_check_warning(False, False) is None
    assert browser.overwrite_check_warning(False, True) is None
    text = browser.overwrite_check_warning(True, False)
    assert text == 'Could not check which files already exist. Files with the same name will be overwritten.'
    assert browser.overwrite_check_warning(True, True) == text + ' A bucket keeps no earlier version.'
