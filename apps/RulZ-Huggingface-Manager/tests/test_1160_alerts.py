"""1.16.0: Windows alerts when a job ends (alerts.py, the tray) and keeping the PC awake (power.py)."""
import asyncio
import http.server
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rulz_tray  # noqa: E402
from rulz_hf_manager import alerts, config, jobs, main, power, vast  # noqa: E402
from rulz_hf_manager.jobs import Job, JobManager  # noqa: E402
from rulz_hf_manager.ui import settings_page  # noqa: E402
from test_audit_1213_ui import Page, fresh_settings, fresh_warnings  # noqa: E402, F401 (fixtures)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    saved_jobs, jobs.manager.jobs = jobs.manager.jobs, []
    monkeypatch.setattr(alerts, '_alerts', type(alerts._alerts)(maxlen=alerts.KEEP))
    monkeypatch.setattr(alerts, '_next_id', 1)
    monkeypatch.setattr(config.get(), 'alerts', True)
    monkeypatch.setattr(config.get(), 'keep_awake', True)
    monkeypatch.delenv('RULZ_BACKGROUND', raising=False)
    yield
    jobs.manager.jobs = saved_jobs


def ended(status='done', seconds=60.0, title='Download x', error='', limited=True) -> Job:
    return Job(id=1, title=title, status=status, started=1000.0, finished=1000.0 + seconds, error=error,
               limited=limited)


# ---------------------------------------------------------------- which jobs get an alert

def test_a_long_success_and_every_failure_get_one():
    alerts.job_finished(ended())
    alerts.job_finished(ended('error', 1, error='Permission denied (403).'), RuntimeError())
    ok, failed = alerts.recent()
    assert ok == {'id': 1, 'kind': 'ok', 'title': 'Transfer finished', 'text': 'Download x'}
    assert failed == {'id': 2, 'kind': 'error', 'title': 'Transfer failed',
                      'text': 'Download x: Permission denied (403).'}


@pytest.mark.parametrize('seconds,count', [(29.9, 0), (30, 1)])
def test_quick_successes_get_none(seconds, count):
    alerts.job_finished(ended(seconds=seconds))
    assert len(alerts.recent()) == count


def test_a_cancel_gets_none():
    alerts.job_finished(ended('error', error='Cancelled on the instance.'), vast.TransferCancelled('x'))
    alerts.job_finished(ended('running'))
    assert alerts.recent() == []


def test_describe_outcome_raises_the_cancel_class():
    with pytest.raises(vast.TransferCancelled, match='Cancelled on the instance.'):
        vast.describe_outcome({'state': 'cancelled'})
    with pytest.raises(vast.VastError) as e:
        vast.describe_outcome({'state': 'stopped'})
    assert not isinstance(e.value, vast.TransferCancelled)


def test_switched_off_gives_none(monkeypatch):
    monkeypatch.setattr(config.get(), 'alerts', False)
    alerts.job_finished(ended('error'), RuntimeError())
    assert alerts.recent() == []


def test_text_is_one_short_line_without_tokens():
    token = 'hf_' + 'A1b2' * 8
    alerts.job_finished(ended('error', title='Upload\nto me/x', error=f'bad {token}\r\n\tmore \udcff ' + 'y' * 999),
                        RuntimeError())
    text = alerts.recent()[0]['text']
    assert text.startswith('Upload to me/x: bad hf_... more ? yyy') and len(text) == 255 and token not in text
    json.dumps(alerts.recent(), ensure_ascii=False).encode('utf-8')


def test_only_the_last_20_with_rising_ids():
    for n in range(25):
        alerts.add('ok', 't', str(n))
    assert [a['id'] for a in alerts.recent()] == list(range(6, 26))


def test_a_broken_job_never_raises():
    alerts.job_finished(object())


@pytest.mark.parametrize('limited', [True, False])
def test_the_job_runner_reports_without_any_page(monkeypatch, limited):
    monkeypatch.setattr(alerts, 'QUICK_SECONDS', 0)

    async def scenario():
        m = JobManager()

        async def io_bound(fn, *args):
            return fn(*args)
        monkeypatch.setattr(jobs.run, 'io_bound', io_bound)

        def fail(job):
            raise RuntimeError('boom')

        def cancel(job):
            raise vast.TransferCancelled('Cancelled on the instance.')

        for n, fn in enumerate((lambda job: None, fail, cancel)):
            await m._run(Job(id=n, title=f'job {n}', limited=limited), fn, None, None, limited)

    asyncio.run(scenario())
    assert [(a['kind'], a['text']) for a in alerts.recent()] == [('ok', 'job 0'), ('error', 'job 1: boom')]


# ---------------------------------------------------------------- the token gate on /_rulz/status

TOKEN = 't0ken-for-tests'


def test_alerts_go_to_the_tray_alone(monkeypatch):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    mini = FastAPI()

    @mini.get('/_rulz/status')
    def status(request: Request):
        return main.rulz_status_answer(request)

    def get(client_ip='127.0.0.1', **headers):
        client = TestClient(mini, base_url='http://127.0.0.1:8765', client=(client_ip, 50000))
        return client.get('/_rulz/status', headers=headers).json()

    alerts.add('ok', 'Transfer finished', 'Download me/secret')
    monkeypatch.setenv('RULZ_TRAY_TOKEN', TOKEN)
    plain = {'busy': False, 'what': '', 'urls': []}
    assert get() == plain
    assert get(**{'X-RulZ-Tray-Token': 'wrong'}) == plain
    assert get('192.168.1.5', **{'X-RulZ-Tray-Token': TOKEN}) == plain
    assert get(**{'X-RulZ-Tray-Token': TOKEN, 'X-Forwarded-For': '10.0.0.2'}) == plain
    assert get(**{'X-RulZ-Tray-Token': TOKEN}) == {**plain, 'alerts': alerts.recent()}
    monkeypatch.setattr(alerts, 'recent', lambda: 1 / 0)
    assert get(**{'X-RulZ-Tray-Token': TOKEN}) == plain


# ---------------------------------------------------------------- the tray

def alert(n, kind='ok', title='Transfer finished', text='x'):
    return {'id': n, 'kind': kind, 'title': title, 'text': text}


def test_parsing_is_strict():
    bad = [alert(True), alert('2'), alert(3, title=None), alert(4, text=5), 'x', None, {'id': 5}]
    st = rulz_tray.parse_status(json.dumps({'busy': False, 'alerts': [*bad, alert(9, 'odd')]}))
    assert st['alerts'] == [alert(9, 'ok')]
    for body in ('{"busy": false}', '{"alerts": {"id": 1}}', 'nonsense'):
        assert rulz_tray.parse_status(body)['alerts'] == []
    assert rulz_tray.busy_state(200, json.dumps({'busy': False, 'alerts': [alert(1)]})) == {'state': 'idle', 'what': ''}


def test_the_last_id_and_a_restarted_server():
    new, last = rulz_tray.new_alerts([alert(1), alert(2)], 0)
    assert [a['id'] for a in new] == [1, 2] and last == 2
    assert rulz_tray.new_alerts([alert(1), alert(2)], last) == ([], 2)
    assert rulz_tray.new_alerts([alert(2), alert(3)], last) == ([alert(3)], 3)
    assert rulz_tray.new_alerts([], 3) == ([], 3)
    assert rulz_tray.new_alerts([alert(1)], 3) == ([alert(1)], 1)


def test_windows_field_limits_count_utf16_units():
    emoji = '\U0001F600'
    (text, title), = rulz_tray.notifications([alert(1, title=emoji * 100, text='a' + emoji * 300)], 'App')
    assert len(text.encode('utf-16-le')) // 2 <= 255 and len(title.encode('utf-16-le')) // 2 <= 63
    assert text.endswith(emoji + '...') and title.endswith(emoji + '...')
    assert rulz_tray.clip('a' * 255, 255) == 'a' * 255


@pytest.mark.parametrize('kinds,expected', [
    (['ok'] * 5 + ['error'], '5 transfers finished, 1 failed'),
    (['ok'] * 4, '4 transfers finished'),
    (['error'] * 4, '4 transfers failed'),
    (['ok'] + ['error'] * 3, '1 transfer finished, 3 failed'),
])
def test_more_than_three_become_one_summary(kinds, expected):
    new = [alert(n, k) for n, k in enumerate(kinds, 1)]
    assert rulz_tray.notifications(new, 'App') == [(expected, 'App')]
    assert len(rulz_tray.notifications(new[:3], 'App')) == 3


def test_a_warning_is_never_lost_in_the_summary():
    """After a restart many transfers can end at once: "NOT saved" must still say what is missing."""
    warning = alert(5, 'warning', 'Some files were NOT saved', 'out: finished, but NOT saved: ckpt-2')
    st = rulz_tray.parse_status(json.dumps({'alerts': [*(alert(n) for n in range(1, 5)), warning, alert(6, 'error')]}))
    assert rulz_tray.notifications(st['alerts'], 'App') == [('4 transfers finished, 1 failed', 'App'),
                                                            (warning['text'], warning['title'])]
    many = [{**warning, 'id': n} for n in range(1, 6)]
    assert rulz_tray.notifications([*many, alert(6)], 'App') == [(warning['text'], warning['title'])] * 5 + [
        ('x', 'Transfer finished')]


def a_tray(visible=True, notify=None):
    tray = rulz_tray.Tray(SimpleNamespace(name='App', port=1, log='unused.log'))
    shown, logged = [], []
    tray.icon = SimpleNamespace(visible=visible, notify=notify or (lambda text, title: shown.append((text, title))),
                                update_menu=lambda: None)
    tray.log = logged.append
    return tray, shown, logged


def test_each_alert_is_shown_once():
    tray, shown, _ = a_tray()
    tray.show_alerts([alert(1, text='a')])
    tray.show_alerts([alert(1, text='a'), alert(2, text='b')])
    assert shown == [('a', 'Transfer finished'), ('b', 'Transfer finished')]


def test_alerts_wait_for_the_icon():
    tray, shown, _ = a_tray(visible=False)
    tray.show_alerts([alert(1)])
    assert shown == [] and tray.last_alert == 0
    tray.icon.visible = True
    tray.show_alerts([alert(1)])
    assert len(shown) == 1


def test_nothing_is_shown_in_background_mode(monkeypatch):
    monkeypatch.setenv('RULZ_BACKGROUND', '1')
    tray, shown, _ = a_tray()
    tray.show_alerts([alert(1)])
    assert shown == [] and tray.last_alert == 1


def test_a_failing_notification_is_only_logged():
    def refuse(text, title):
        raise OSError('no notifications')
    tray, _, logged = a_tray(notify=refuse)
    tray.show_alerts([alert(1)])
    assert 'no notifications' in logged[0]


def test_the_status_ask_sends_the_token_and_follows_no_redirect():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get('X-RulZ-Tray-Token')))
            if self.server.redirect:
                self.send_response(302)
                self.send_header('Location', '/elsewhere')
                body = b''
            else:
                self.send_response(200)
                body = json.dumps({'busy': False, 'alerts': [alert(1)]}).encode()
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.redirect = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tray, shown, _ = a_tray()
        tray.port, tray.token = server.server_address[1], TOKEN
        tray.refresh_urls()
        server.redirect = True
        assert rulz_tray.fetch_status(tray.port, token=TOKEN)['alerts'] == []
    finally:
        server.shutdown()
        server.server_close()
    assert seen == [('/_rulz/status', TOKEN)] * 2 and len(shown) == 1
    assert rulz_tray.STATUS_EVERY == 5


# ---------------------------------------------------------------- keep awake

ON, OFF = power.ES_CONTINUOUS | power.ES_SYSTEM_REQUIRED, power.ES_CONTINUOUS


def test_wanted_only_for_the_apps_own_transfers(monkeypatch):
    jobs.manager.jobs = [Job(id=1, title='follow', status='running', limited=False), ended()]
    assert power.wanted() is False
    jobs.manager.jobs.append(Job(id=2, title='upload', status='queued'))
    assert power.wanted() is True
    monkeypatch.setattr(config.get(), 'keep_awake', False)
    assert power.wanted() is False


def test_set_once_on_each_change_and_released():
    calls, want = [], [False]
    k = power.KeepAwake(lambda flags: calls.append(flags) or 1, lambda: want[0])
    for value in (False, True, True, False, False, True):
        want[0] = value
        k.tick()
    k.release()
    k.release()
    assert calls == [ON, OFF, ON, OFF]


def test_a_refusal_is_logged_once(caplog):
    k = power.KeepAwake(lambda flags: 0, lambda: True)
    for _ in range(3):
        k.tick()
    assert k.held is False and len([r for r in caplog.records if 'sleep' in r.getMessage()]) == 1
    k = power.KeepAwake(lambda flags: 1 / 0, lambda: True)
    k.tick()


def test_one_thread_holds_and_releases(monkeypatch):
    calls = []
    jobs.manager.jobs = [Job(id=1, title='upload', status='running')]

    def set_state(flags):
        calls.append((flags, threading.get_ident()))
        return 1

    power.start(set_state, every=0.01)
    first = power._thread
    power.start(set_state, every=0.01)
    assert power._thread is first
    deadline = time.monotonic() + 3
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    power.stop()
    assert not first.is_alive() and [c[0] for c in calls] == [ON, OFF]
    assert calls[0][1] == calls[1][1] != threading.get_ident()


def test_off_windows_no_thread_starts(monkeypatch):
    monkeypatch.setattr(power, 'IS_WINDOWS', False)
    monkeypatch.setattr(power, '_thread', None)
    power.start()
    assert power._thread is None


# ---------------------------------------------------------------- the two switches in Settings

@pytest.mark.parametrize('look', ['old', 'new'])
@pytest.mark.parametrize('windows,tray,notify_on,awake_on', [
    (True, True, True, True), (True, False, False, True), (False, False, False, False),
])
def test_settings_switches(monkeypatch, look, windows, tray, notify_on, awake_on):
    from nicegui import ui

    monkeypatch.setattr(config.get(), 'ui', look)
    monkeypatch.setattr(settings_page, 'IS_WINDOWS', windows)
    monkeypatch.setattr(alerts, '_started_by_tray', tray)
    page = Page(monkeypatch, '/t-settings-1160')

    async def scenario():
        await page.open(settings_page.settings_page)
        found = {e.text.split()[0]: e for e in page.find(ui.switch)}
        assert (found['Windows'].enabled, found['Keep'].enabled) == (notify_on, awake_on)
        reasons = [e.text for e in page.find(ui.label) if e.text.startswith(('Needs the tray', 'Windows only'))]
        assert len(reasons) == [notify_on, awake_on].count(False)

    asyncio.run(scenario())


# ---------------------------------------------------------------- the real server

def test_the_running_app_answers_the_tray_with_alerts(tmp_path):
    """main.py's own route and start: nothing above notices when they are not wired up."""
    import os
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    from pathlib import Path

    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(('NICEGUI', 'PYTEST'))},
           'RULZ_TRAY_TOKEN': TOKEN, 'RULZ_HF_CONFIG_DIR': str(tmp_path), 'RULZ_BACKGROUND': '1',
           'HF_HUB_OFFLINE': '1', 'RULZ_STRICT_PORT': '1'}
    log = open(tmp_path / 'log.txt', 'wb')
    app = subprocess.Popen([sys.executable, '-m', 'rulz_hf_manager', '--no-browser', '--port', str(port)],
                           cwd=Path(__file__).parents[1], env=env, stdout=log, stderr=log)

    def ask(headers):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/_rulz/status', headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=2) as r:
            return json.loads(r.read())
    try:
        for _ in range(120):
            try:
                plain = ask({})
                break
            except OSError:
                assert app.poll() is None, (tmp_path / 'log.txt').read_text()
                time.sleep(0.25)
        assert 'alerts' not in plain
        assert ask({'X-RulZ-Tray-Token': TOKEN})['alerts'] == []
    finally:
        app.terminate()
        app.wait(10)
        log.close()


def test_the_start_wires_up_keep_awake_and_the_tray_mark():
    import inspect

    source = inspect.getsource(main)
    for line in ('app.on_startup(power.start)', 'app.on_shutdown(power.stop)', 'alerts.mark_started_by_tray()'):
        assert line in source
