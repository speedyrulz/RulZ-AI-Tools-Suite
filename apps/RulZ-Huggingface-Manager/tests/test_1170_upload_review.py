"""HF Manager 1.17.0, "Save from vast.ai": what two reviews of it found. Files that came after the list, a bucket file
or the target's privacy that changes while the save runs, logins in more places, an older app, plain words for the
Hub's errors, and guards that no test covered. Same stand-ins as test_1170_upload_core.py."""

from __future__ import annotations

import ast
import json
import os
import time
import types
from pathlib import Path

import pytest

from rulz_hf_manager import alerts, config, remote_agent, vast
from rulz_hf_manager.jobs import Job
from test_1170_upload_core import (CONN, LISTED, REPO, ROWS, TOKEN, HubError, Save, app, box, bucket,  # noqa: F401
                                   fails, looks, posix, quick, repo, save, scan, why, xet)


def send_name(s: Save) -> str:
    return 'batch' if s.kind == 'bucket' else 'commit'


# ---------------------------------------------------------------- files that came after the list

def test_a_checkpoint_made_during_the_upload_is_said_not_to_be_saved(save):
    save.put('ckpt-1', b'\0one')
    save.api.on[send_name(save)] = [lambda: save.put('sub/ckpt-2-final', b'\0two')]
    st = save.start('ckpt-1', paths=[str(save.src)])
    assert st['state'] == 'done' and vast.upload_proven(st)  # for what was listed
    assert st['newer'] == {'count': 1, 'names': ['out/sub/ckpt-2-final']} and 'sub/ckpt-2-final' not in save.api.files
    listed = time.strftime('%Y-%m-%d %H:%M', time.localtime(LISTED))
    line = (f'NOT saved: 1 newer file, made or finished after the list was made ({listed}): out/sub/ckpt-2-final. '
            'Start a new save for them.')
    assert vast.not_saved(st) == line and vast.describe_outcome(st).splitlines()[1:] == [line]
    assert f'All 1 files listed at {listed}' in vast.verified_note(st)
    (save.src / 'sub/ckpt-2-final').unlink()
    save.put('later', b'')
    assert remote_agent.cmd_retry({'id': 'j1', 'token': TOKEN, 'token_kind': 'normal', 'source': ''})['newer'] is None
    assert save.run()['newer'] == {'count': 1, 'names': ['out/later']}  # looked at anew by each run


@pytest.mark.parametrize('half', ['a.part', 'a.aria2'])
def test_a_download_that_was_unfinished_at_the_list_and_is_whole_now(save, half):
    save.put('ok', b'\0ok')
    save.put('a', b'\0a')
    (save.src / half).write_text('x')
    if half == 'a.part':
        (save.src / 'a').unlink()
    listed = remote_agent.cmd_scan({'paths': [str(save.src)]})
    assert [f['rel'] for f in listed['files']] == ['out/ok'] and listed['left_out']['half']['count'] >= 1

    def finished():
        (save.src / half).unlink()
        save.put('a', b'\0whole')
    save.api.on[send_name(save)] = [finished]
    st = save.start('ok', paths=[str(save.src)], left_out=listed['left_out'])
    assert st['state'] == 'done' and st['newer']['names'] == ['out/a'] and st['left_out'] == {}


def test_what_else_came_is_said_too_and_what_was_left_out_on_purpose_is_not_newer(save):
    save.put('a', b'\0a')

    def more():
        save.put('.hidden', b'x')
        save.put('next.part', b'x')
        save.put('cfg.json', f'{{"token": "{TOKEN}"}}'.encode())
    save.api.on[send_name(save)] = [more]
    st = save.start('a', paths=[str(save.src)], hidden=False)
    assert st['newer']['count'] == 0
    assert {k: v['names'] for k, v in st['left_out'].items()} == {
        'hidden': ['out/.hidden'], 'half': ['out/next.part'], 'secret': ['out/cfg.json']}
    assert 'written in them (take it out, then save again): out/cfg.json' in vast.not_saved(st)
    st = save.retry()
    assert st['state'] == 'done' and st['newer']['count'] == 0
    job = json.loads((save.folder / 'job.json').read_text())
    (save.folder / 'job.json').write_text(json.dumps({**job, 'hidden': True}))
    assert save.retry()['newer']['names'] == ['out/.hidden']  # hidden files were wanted, and this one is new


def test_only_the_names_of_many_newer_files_are_cut(save):
    save.put('a', b'\0a')
    save.api.on[send_name(save)] = [lambda: [save.put(f'n{i:02}', b'') for i in range(25)]]
    st = save.start('a', paths=[str(save.src)])
    assert st['newer']['count'] == 25 and len(st['newer']['names']) == 20
    assert '25 newer files' in vast.not_saved(st) and 'out/n19, .... Start' in vast.not_saved(st)


def test_a_ticked_file_does_not_report_its_neighbours(save):
    save.put('a', b'\0a')
    save.put('b', b'\0b')
    assert save.start('a')['newer'] == {'count': 0, 'names': []}


@pytest.mark.parametrize('broken', ['scan', 'no paths'])
def test_when_nobody_could_look_for_new_files_that_is_said(save, monkeypatch, broken):
    save.put('a', b'\0a')
    if broken == 'scan':
        def fails_(*a, **k):
            raise MemoryError
        monkeypatch.setattr(remote_agent, 'scan_ticked', fails_)
    st = save.start('a', **({} if broken == 'scan' else {'paths': []}))
    assert st['state'] == 'done' and st['newer'] == {'error': 'New files could not be checked.'}
    assert vast.not_saved(st).startswith('New files could not be checked: any file made after the list was made (')
    assert vast.not_saved({**st, 'newer': None}).startswith('New files could not be checked')  # said nothing at all
    assert vast.not_saved({**st, 'newer': None, 'state': 'error'}) == ''  # nobody calls that one saved anyway


def test_the_time_shown_is_from_before_the_last_look(save, monkeypatch):
    """A file made between the look for new files and the time on the card would be in neither."""
    a = save.put('a', b'\0a')
    real, at, touched = remote_agent.Uploader.look_for_newer, [], []

    def look(self):
        at.append(time.time())
        time.sleep(0.02)
        real(self)
        if not touched:  # the first round finds a change: the last look is the second one
            touched.append(a.write_bytes(b'\0a'))
    monkeypatch.setattr(remote_agent.Uploader, 'look_for_newer', look)
    st = save.start('a')
    assert st['state'] == 'done' and len(at) == 2 and at[0] < st['verified_at'] <= at[1]


def test_a_file_that_never_stands_still_at_the_end(save, monkeypatch):
    a = save.put('a', b'\0a')
    save.put('b', b'\0b')
    real = remote_agent.Uploader.check_changed

    def check(self, dests):
        real(self, dests)
        os.utime(a, ns=(1, time.time_ns()))  # the same content, touched again after every look
    monkeypatch.setattr(remote_agent.Uploader, 'check_changed', check)
    looks(save, None)
    save.api.after[send_name(save)] = [None]
    real_prove = remote_agent.Uploader.prove

    def prove(self, *args):
        real_prove(self, *args)
        os.utime(a, ns=(1, 1))
    monkeypatch.setattr(remote_agent.Uploader, 'prove', prove)
    st = save.start('a', 'b')
    assert st['state'] == 'error' and 'keeps changing' in why(st, 'a') and st['files_done'] == 1


def test_the_app_hands_over_what_was_scanned(app):  # noqa: F811
    items = vast.upload_items(ROWS, 'bucket')
    vast.start_upload(items, 'bucket', REPO, 't', CONN, paths=['/w/out', '/w/b'], hidden=True, listed_at=5.5)
    job = app.calls[0][1]['job']
    assert job['paths'] == ['/w/out', '/w/b'] and job['hidden'] is True and job['listed_at'] == 5.5
    before = time.time()
    at = remote_agent.cmd_scan({'paths': []})['at']
    assert before <= at <= time.time()


# ---------------------------------------------------------------- the Hub changes while the save runs

def test_a_bucket_name_taken_while_the_batch_was_compared(bucket):
    bucket.put('lora', b'\0mine')
    bucket.put('other', b'\0other')
    bucket.api.on['ask'] = [None, lambda: bucket.api.commit({'lora': b'\0theirs'})]  # after the first look
    st = bucket.start('lora', 'other')
    assert bucket.api.files == {'lora': b'\0theirs', 'other': b'\0other'} and bucket.api.sent() == [['other']]
    assert st['state'] == 'error' and 'Something else was saved under this name' in why(st, 'lora')
    assert st['replaced'] == 0 and st['files_done'] == 1


def test_replace_does_not_cover_what_came_while_the_batch_was_compared(bucket):
    bucket.api.commit({'lora': b'\0old'})
    bucket.put('lora', b'\0mine')
    bucket.api.on['ask'] = [None, lambda: bucket.api.commit({'lora': b'\0a colleague'})]
    st = bucket.start('lora', replace=True)
    assert st['state'] == 'error' and bucket.api.files['lora'] == b'\0a colleague' and bucket.api.sent() == []


def test_a_bucket_name_that_became_free_or_is_our_own_is_still_sent(bucket):
    bucket.api.commit({'gone': b'\0old'})
    bucket.put('gone', b'\0mine')
    bucket.api.on['ask'] = [None, lambda: bucket.api.commit({'gone': None})]
    assert bucket.start('gone', replace=True)['state'] == 'done' and bucket.api.files['gone'] == b'\0mine'
    a = bucket.src / 'gone'
    a.write_bytes(b'\0newer')
    old = dict(bucket.api.files)
    bucket.api.versions[-1][1].pop('gone')  # the listing lags behind: our own first upload shows up late
    bucket.api.on['ask'] = [None, lambda: bucket.api.versions[-1][1].update(old)]
    assert bucket.retry()['state'] == 'done' and bucket.api.files['gone'] == b'\0newer'


def test_public_while_the_files_were_compared(save):
    save.put('a', b'\0a')
    save.api.on['ask'] = [lambda: setattr(save.api, 'private', False)]
    st = save.start('a')
    assert st['state'] == 'error' and save.api.files == {} and save.api.sent() == []
    assert ('preupload',) not in save.api.calls
    assert st['error'].startswith('me/saves is public now, and you did not agree to that.')


def test_a_file_that_changes_while_its_contents_are_sent_is_not_committed(repo):
    for n in ('a', 'b'):
        repo.put(n, b'\0' + n.encode())
    repo.api.on['preupload'] = [lambda: repo.put('a', b'\0half')]
    st = repo.start('a', 'b')
    assert st['state'] == 'error' and [f['file'] for f in st['failed']] == ['a']
    assert repo.api.sent() == [['b']] and set(repo.api.files) == {'b'}


def test_public_while_the_contents_of_a_commit_were_sent(repo):
    repo.put('a', b'\0a')
    repo.api.on['preupload'] = [lambda: setattr(repo.api, 'private', False)]
    st = repo.start('a')
    assert st['state'] == 'error' and repo.api.sent() == [] and 'Nothing more was sent' in st['error']


@pytest.mark.parametrize('private, text', [(False, 'is public now'),
                                           (None, 'does not say whether me/saves is private')])
def test_public_at_the_last_look(save, private, text):
    save.put('a', b'\0a')
    looks(save, lambda: setattr(save.api, 'private', private))
    st = save.start('a')
    assert st['state'] == 'error' and text in st['error'] and st['verified'] == 0 and not vast.upload_proven(st)
    st = save.retry(public_ok=True)
    assert st['state'] == 'done'


# ---------------------------------------------------------------- logins

@posix
def test_logins_in_a_config_folder(box, tmp_path, monkeypatch):  # noqa: F811
    home, xdg = tmp_path / 'home', tmp_path / 'xdg'
    monkeypatch.setenv('XDG_CONFIG_HOME', str(xdg))
    here = ['.config/git/credentials', '.config/rclone/other.txt', '.config/hub', '.config/gh/hosts.yml',
            '.config/wandb/settings', '.config/gcloud/x', '.config/vastai/x', '.kaggle/kaggle.json',
            '.docker/config.json', '.netrc', '_netrc', '.pgpass', '.npmrc', '.aws/credentials', '.ssh/config']
    for name in here:
        path = home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('login')
    (home / '.config' / 'app').mkdir()
    (home / '.config' / 'app' / 'theme.ini').write_text('dark')
    (xdg / 'gh').mkdir(parents=True)
    (xdg / 'gh' / 'x').write_text('login')
    for hidden in (True, False):
        r, rels, _ = scan(home / '.config', *(home / n for n in here), xdg, hidden=hidden)
        assert rels == ['.config/app/theme.ini']
    assert len(r['blocked']) == len(here)


@posix
@pytest.mark.parametrize('name', ['rclone.conf', 'kaggle.json', '.pypirc', 'putty.ppk', '.ssh/config', '.aws/x',
                                  '.docker/config.json', 'gh/hosts.yml', '_netrc', 'id_dsa', '.gnupg/ring'])
def test_logins_in_a_copy_of_a_home_folder(box, name):  # noqa: F811
    path = box / 'out' / 'backup' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('login')
    _, rels, left = scan(box / 'out', hidden=True)
    assert rels == ['out/sub/s.txt', 'out/w.safetensors'] and left['protected'][0] == 1


BIG = b'{"cell": "print(1)"}\n' * 20_000  # 420 KB
PIECE = 8192 + (1 << 20)  # where the second piece ends


@posix
@pytest.mark.parametrize('data', [
    BIG + f'"HF_TOKEN={TOKEN}"'.encode(), BIG + b'x hf_oauth_eyJhbGciOiJFZERTQSJ9.abc',
    b'a' * (PIECE - 10) + b' ' + TOKEN.encode() + b'\n',  # across the border of two pieces
    b'a' * 8180 + b' ' + TOKEN.encode() + b'\n' * 99_999,
    b'\xff\xfe' + (BIG[:80_000].decode() + ' ' + TOKEN).encode('utf-16-le'),
    b'\xef\xbb\xbf-----BEGIN RSA PRIVATE KEY-----\nMII', b'# my key\n\n-----BEGIN PRIVATE KEY-----\nMII',
    b'-----BEGIN PGP PRIVATE KEY BLOCK-----\n\nlQ', b'-----BEGIN EC PRIVATE KEY-----',
    b'---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----', b'PuTTY-User-Key-File-3: ssh-ed25519',
    json.dumps({'type': 'service_account', 'private_key': '-----BEGIN PRIVATE KEY-----\nMII'}).encode(),
    b'\0binary ' + TOKEN.encode()], ids=range(13))
def test_a_secret_written_in_a_file_is_found(box, data):  # noqa: F811
    (box / 'out' / 'notebook.ipynb').write_bytes(data)
    _, rels, left = scan(box / 'out')
    assert left == {'secret': (1, ['out/notebook.ipynb'])} and 'out/notebook.ipynb' not in rels


@posix
def test_files_without_a_secret_are_saved(box):  # noqa: F811
    out = box / 'out'
    (out / 'log').write_bytes(BIG + b'hf_model hf_transfer=1 -----BEGIN PUBLIC KEY----- -----BEGIN CERTIFICATE-----')
    (out / 'code.py').write_text('from hf_xet import hash_files  # hf_' + 'a' * 20)
    (out / 'big.bin').write_bytes(b'\0' + BIG)
    assert scan(out)[1] == ['out/big.bin', 'out/code.py', 'out/log', 'out/sub/s.txt', 'out/w.safetensors']


def test_a_login_folder_that_moved_during_the_save(save, monkeypatch, tmp_path):
    """The protected places are looked up again for each batch."""
    save.put('keys/a', b'\0a')
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    save.api.on['bucket_info' if save.kind == 'bucket' else 'repo_info'] = [
        lambda: (home / '.aws').symlink_to(save.src / 'keys')]
    st = save.start('keys/a')
    assert 'never uploaded' in why(st, 'keys/a') and save.api.sent() == []


# ---------------------------------------------------------------- an older app, and Retry

def test_an_older_apps_retry_sends_no_token(save):
    """It goes by token_sent (vast.token_was_sent), and would send the normal token without asking."""
    save.put('a', b'\0a')
    for st in (save.start('a'), save.retry()):
        job = json.loads((save.folder / 'job.json').read_text())
        assert job['token_sent'] is False and st['token_sent'] is False and not vast.token_was_sent(st)
        assert remote_agent.job_status('j1')['token_sent'] is False and st['token_kind'] == 'normal'
        assert not vast.offers_token_retry({**st, 'state': 'error'})


def test_retry_starts_with_nothing_proven(save):
    save.put('a', b'\0a')
    done = save.start('a', paths=[str(save.src)])
    assert vast.upload_proven(done) and done['newer'] is not None
    st = remote_agent.cmd_retry({'id': 'j1', 'token': TOKEN, 'token_kind': 'limited', 'source': '', 'public_ok': True})
    assert st['verified'] == 0 and st['verified_at'] is None and st['newer'] is None and st['failed_count'] == 0
    assert st['token_kind'] == 'limited' and not vast.upload_proven({**st, 'state': 'done'})


@pytest.mark.parametrize('gone_from', ['job.json', 'status.json'])
def test_a_save_stays_a_save_when_one_file_does_not_say_so(save, gone_from):
    save.put('a', b'\0a')
    save.start('a')
    path = save.folder / gone_from
    data = json.loads(path.read_text())
    del data['direction']
    path.write_text(json.dumps(data))
    answer = remote_agent.cmd_retry({'id': 'j1', 'token': TOKEN, 'source': ''})  # as the Retry of a download
    assert 'Use the Retry of this save' in answer['error']
    st = save.retry()
    assert st['state'] == 'done' and save.spawned[-1][1] == {'upload': True}
    assert json.loads((save.folder / 'job.json').read_text())['direction'] == 'up'  # main() picks the runner by it


def test_a_save_without_a_status_is_shown_and_retried_as_a_save(save):
    """The disk was full at Start: job.json was written, status.json was not."""
    save.put('a', b'\0a')
    save.start('a')
    (save.folder / 'status.json').unlink()
    st = remote_agent.job_status('j1')
    assert st['state'] == 'stopped' and vast.is_upload(st) and st['target'] == {'kind': save.kind, 'repo': REPO}
    assert st['files_total'] == 1 and st['bytes_total'] == 2 and st['listed_at'] == LISTED
    assert save.retry()['state'] == 'done'


@pytest.mark.parametrize('data', [b'\0one', b'text'])
def test_a_commit_whose_answer_was_lost_is_still_this_jobs_own(repo, data):
    a = repo.put('a', data)
    repo.api.after['commit'] = [fails(403)]
    st = repo.start('a')
    assert st['state'] == 'error' and repo.api.files['a'] == data
    a.write_bytes(data + b' and more')
    st = repo.retry()
    assert st['state'] == 'done' and repo.api.files['a'] == data + b' and more', st


def test_the_same_content_as_tried_but_a_foreign_file_stays(repo):
    a = repo.put('a', b'\0one')
    repo.api.on['commit'] = [fails(403)]
    repo.start('a')
    repo.api.commit({'a': b'\0a colleague'})
    a.write_bytes(b'\0two')
    assert 'A different file' in why(repo.retry(), 'a') and repo.api.files['a'] == b'\0a colleague'


# ---------------------------------------------------------------- what the Hub refuses

def test_the_same_refusal_for_every_file_stops_soon(repo):
    names = [f'f{i:02}' for i in range(64)]
    for n in names:
        repo.put(n, b'\0' + n.encode())
    repo.api.on['commit'] = [fails(400, 'no more commits in this repo')] * 999
    st = repo.start(*names)
    assert st['state'] == 'error' and len(repo.api.sent()) <= 12 and st['failed_count'] == 3
    assert '3 files in a row were refused for the same reason' in st['error']
    assert 'no more commits in this repo' in st['error'] and '64 of 64 file(s) are not saved.' in st['error']
    repo.api.on['commit'] = []
    assert repo.retry()['state'] == 'done'


def test_three_bad_files_do_not_keep_the_others_from_being_saved_for_good(repo):
    names = ['a?', 'b?', 'c?', 'good1', 'good2', 'README.md', '.gitignore']  # those two always go last
    for n in names:
        repo.put(n, b'\0' + n.encode())

    def refuse():
        if bad := [n for n in repo.api.calls[-1][1] if '?' in n]:
            raise HubError(400, f'invalid name: {bad[0]}')
    repo.api.on['commit'] = [refuse] * 99
    st = repo.start(*names)
    assert st['state'] == 'error' and [f['file'] for f in st['failed']] == names[:3]
    st = repo.retry()  # these three come last now
    assert st['state'] == 'error' and st['files_done'] == 4 and set(names[3:]) <= set(repo.api.files)
    assert st['error'].startswith('3 of 7 file(s)')  # nothing was left to stop for


def test_more_than_fifty_failures_are_counted(bucket):
    names = [f'f{i:02}' for i in range(64)]
    for n in names:
        bucket.put(n, b'\0mine' + n.encode())
    bucket.api.commit({n: b'\0theirs' for n in names})
    st = bucket.start(*names)
    assert len(st['failed']) == 50 and st['failed_count'] == 64


def real_error(status: int, message: str = '', headers: dict | None = None):
    import httpx2
    from huggingface_hub.utils import hf_raise_for_status
    answer = httpx2.Response(
        status, request=httpx2.Request('POST', 'https://huggingface.co/api/models/me/saves/preupload/main'),
        headers={'X-Request-Id': 'Root=1-abc', **(headers or {})}, **({'json': {'error': message}} if message else {}))
    with pytest.raises(Exception) as e:
        hf_raise_for_status(answer)
    return e.value


@pytest.mark.parametrize('error, text', [
    (real_error(403), 'The token may not write to me/saves. Set one in Settings that can.'),
    (real_error(403, 'Private storage limit reached'),
     'Hugging Face does not allow this save to write to me/saves: Private storage limit reached'),
    (real_error(401, 'Invalid credentials in Authorization header'), 'does not accept the token'),
    (real_error(404, 'Repository not found', {'X-Error-Code': 'RepoNotFound'}),
     'me/saves was not found on Hugging Face, or the token has no access to it.'),
    (real_error(429), 'asks to wait (429)'), (real_error(503), 'has a problem at the moment (503)'),
    (real_error(400, 'Invalid file name'), 'Hugging Face did not take it (400): Invalid file name'),
    (real_error(412, 'A commit has happened since'), 'Something else keeps changing me/saves'),
    (ConnectionError('no route to https://huggingface.co/x'), 'could not reach Hugging Face (ConnectionError)')],
    ids=range(9))
def test_the_hubs_errors_in_plain_words(error, text, app, monkeypatch):  # noqa: F811
    said = remote_agent.plain_error(error, 'me/saves')
    assert text in said
    for noise in ('http', 'Request ID', 'Root=', '\n', 'Error:', 'None'):
        assert noise not in said, said

    def refuse(*a, **k):
        raise error
    monkeypatch.setattr(vast.hub, 'api', lambda: types.SimpleNamespace(get_paths_info=refuse))
    with pytest.raises(vast.VastError) as e:
        vast.existing_files('model', REPO, ['a'])
    assert str(e.value).startswith('Could not look up which files me/saves has already. ')
    assert 'Request ID' not in str(e.value) and 'HfHubHTTPError' not in str(e.value)


# ---------------------------------------------------------------- the Windows alert

def test_the_alert_of_a_save_with_files_missing_says_so(monkeypatch):
    monkeypatch.setattr(alerts, '_alerts', type(alerts._alerts)(maxlen=5))
    monkeypatch.setattr(config, '_settings', config.Settings())
    job = Job(1, 'From vast.ai: out', status='done', started=100.0, finished=102.0)
    alerts.job_finished(job)
    assert alerts.recent() == []  # quick, and nothing is missing
    job.warning = 'NOT saved: 1 newer file, made or finished after the list was made: out/ckpt-2.'
    alerts.job_finished(job)
    (alert,) = alerts.recent()
    assert alert['title'] == 'Some files were NOT saved' and alert['kind'] == 'warning'
    assert alert['text'].startswith('From vast.ai: out: finished, but NOT saved: 1 newer file')
    assert 'ckpt-2' in alert['text']


# ---------------------------------------------------------------- Python 3.8

def test_the_helper_calls_nothing_newer_than_python_38():
    """test_the_helper_runs_on_python_38 reads the syntax only. The names here are the ones a file like this could use
    without thinking; the scan was also run on a real 3.8."""
    newer = {'removeprefix', 'removesuffix', 'is_relative_to', 'readlink_', 'with_stem', 'hardlink_to', 'pairwise',
             'to_thread', 'file_digest', 'lcm', 'nextafter', 'randbytes', 'cancel_futures', 'waitstatus_to_exitcode',
             'bit_count', 'batched', 'UTC', 'add_note', 'TaskGroup', 'ignore_cleanup_errors', 'root_dir', 'zoneinfo',
             'tomllib', 'graphlib', 'NoneType', 'aclosing', 'chdir', 'strict', 'delete_on_close', 'onexc', 'unshare'}
    tree = ast.parse(Path(remote_agent.__file__).read_text(encoding='utf-8'))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {k.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords}
    used |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not used & newer
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.AnnAssign) and n.simple == 0 and
                isinstance(n.annotation, ast.Subscript)]  # self.x: list[str] = ... is evaluated on 3.8
