"""Audit 2026-12, third round: what an AI is sent, folders and files that cannot be read, the run picker, blank addresses.

No trainer, network, GPU or real AI CLI is used."""
import json
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui

from rulz_optimizer import _proc, advisor, bridge, dataset_scan, diagnose, knowledge, main, marks, runs, settings
from rulz_optimizer.export import build_config
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.ui import common
from test_audit_2026_12_r2_recommend import new_warnings, with_base  # noqa: F401
from test_audit_2026_12_r2_shell import LinuxStart, posix
from test_audit_2026_12_ui import env, find_runs, make_run, settle, wait_for  # noqa: F401
from test_ui_new_look import all_els, new_look, press, texts, use_page_buttons

not_utf8 = pytest.mark.skipif(sys.platform != 'linux', reason='only Linux has file names that are not UTF-8')


# ---------------------------------------------------------------- what an AI is sent

@pytest.mark.parametrize('text, left', [
    (r'\\nas\Jane Doe\set\a b.png: cannot identify', 'a b.png: cannot identify'),
    (r'\\wsl.localhost\Ubuntu\home\jane\a.png: bad', 'a.png: bad'),
    ("bad '\\\\\\\\nas\\\\jane\\\\a.png'", "bad 'a.png'"),  # as Python's repr writes it
    ('/data/jane/a.png: bad', 'a.png: bad'),
    ('/run/media/jane/usb/a.png: bad', 'a.png: bad'),
    ("[Errno 13] Permission denied: '/srv/jane/a.png'", "[Errno 13] Permission denied: 'a.png'"),
    (r"C:\Users\Jane O'Brien\photos\a.png: bad", 'a.png: bad'),
    ("not used: 'C:\\x\\a.png', 'D:\\y\\b.png'", "not used: 'a.png', 'b.png'"),
    ('/srv/sets/Jane Doe: Permission denied', '(local folder): Permission denied'),
    ('file:///home/bob/Jane Doe/x.png', 'file://x.png'),
    ('dir:/home/bob/Jane Doe', 'dir:(local folder)'),
])
def test_every_kind_of_path_is_cut_to_the_file_name(text, left):
    assert advisor.scrub_paths(text) == left


@pytest.mark.parametrize('text', [
    'face / body is 3/4 and/or 1 / 16', 'krea/Krea-2-Raw at 1e-4', 'see https://huggingface.co/a/b for it',
    "the trainer's own rate, don't change it", 'ratio 16:9 / 4:3'])
def test_text_without_a_path_stays(text):
    assert advisor.scrub_paths(text) == text


def test_the_home_folder_is_hidden_however_it_is_written(monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: PureWindowsPath(r'C:\Users\Jane'))
    for text in (r'x C:\Users\Jane\a', r"['c:\\Users\\jane\\a']", 'C:/Users/Jane/a'):
        assert 'jane' not in advisor.scrub_home(text).lower()
    assert advisor.scrub_home(r'C:\Users\Janet\a') == r'C:\Users\Janet\a'  # another user's folder is not ours


@pytest.mark.parametrize('folder', [r'C:\Users\Jane\Jane Doe', r'\\nas\Jane Doe', '/data/Jane Doe', 'sets/Jane Doe'])
def test_the_recommendation_an_ai_gets_has_no_folder(folder):
    k = knowledge.load()
    scan = dataset_scan.DatasetScan([Path(folder)], [], [], 0, 0.0, 0, {}, [], [], None, [])
    rec = recommend(k, 'krea2', scan, Goals())
    assert 'Jane Doe' in str({key: c.value for key, c in rec.choices.items()})  # the config itself keeps the folder
    rec.choices['model_path'].value = r'D:\Jane Doe\models\krea2.safetensors'
    text = advisor.build_context(k, 'krea2', scan=scan, rec=rec)
    assert 'Jane' not in text and '(local folder)' in text and '| model_path | krea2.safetensors |' in text


def test_model_ids_are_still_sent():
    k = knowledge.load()
    rec = recommend(k, 'krea2', None, Goals())
    assert f"| model_path | {rec.choices['model_path'].value} |" in advisor.build_context(k, 'krea2', rec=rec)


def test_what_is_sent_is_what_the_preview_showed(monkeypatch):
    sent = []
    monkeypatch.setattr(advisor.shutil, 'which', lambda name: name)
    monkeypatch.setattr(advisor._proc, 'run_capture', lambda cmd, cwd, **k: (
        sent.append((Path(cwd) / advisor.CONTEXT_FILE).read_text('utf-8')), _proc.RunResult(0, 'ok', '', False))[1])
    question = f'What about {Path.home()}/photos?'
    context = advisor.build_context(None, 'krea2', question=question)
    assert advisor.ask('claude', context, question).ok
    assert sent == [context] and str(Path.home()) + '/photos' not in sent[0]


# ---------------------------------------------------------------- folders and files that cannot be read

@pytest.mark.parametrize('error', [PermissionError(13, 'no'), OSError(36, 'File name too long'), ValueError('null byte')])
def test_a_trainer_folder_that_cannot_be_read_is_not_found(monkeypatch, tmp_path, error):
    def refuse(self, *a, **k):
        raise error
    monkeypatch.setattr(Path, 'is_file', refuse)
    assert bridge.install_from(tmp_path) is None


def test_the_page_opens_with_a_trainer_folder_that_cannot_be_read(env, monkeypatch):
    real = Path.is_file

    def refuse(self, *a, **k):
        if 'refused' in str(self):
            raise PermissionError(13, 'Permission denied')
        return real(self, *a, **k)
    monkeypatch.setattr(Path, 'is_file', refuse)
    settings.get().trainer_dir = str(env.tmp / 'refused')

    async def scenario(h):
        assert h.state.tabs is not None
    env(scenario)


@pytest.mark.parametrize('status', [{'skipped_steps': '2'}, {'skipped_steps': [2]}, {'race': {'winner': ['a'], 'last': {}}}])
def test_a_wrong_type_in_the_status_does_not_block_the_run(tmp_path, status):
    make_run(tmp_path, 'runA')
    (tmp_path / 'runA' / 'status.json').write_text(json.dumps(status), encoding='utf-8')
    (tmp_path / 'runA' / 'likeness.jsonl').write_text(json.dumps({'step': 10, 'combined': 0.4, 'racer': 'a'}), encoding='utf-8')
    run = runs.load_run(tmp_path / 'runA')
    diagnose.detect(run)
    assert runs.main_probes(run)


def test_nesting_without_end_counts_as_damaged(tmp_path):
    deep = '[' * 200_000
    make_run(tmp_path, 'runA')
    for name in ('status.json', 'config.yaml', 'likeness.jsonl'):
        (tmp_path / 'runA' / name).write_text(deep, encoding='utf-8')
    assert runs.load_run(tmp_path / 'runA').status == {}
    path = tmp_path / 'marks.json'
    path.write_text(deep, encoding='utf-8')
    assert marks.load_marks(path) == {}
    assert marks.jsonstore.read_for_write(path, marks._parse) == {} and list(tmp_path.glob('marks.unreadable-*'))


def test_a_folder_in_a_scan_warning_keeps_its_name_to_itself(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'Jane').mkdir()
    (tmp_path / 'Jane' / 'x.png').write_bytes(b'no picture')
    scanned = dataset_scan.scan([Path('Jane'), tmp_path / 'Jane Doe', Path('Janet')])  # relative, and two that are missing
    text = advisor.build_context(knowledge.load(), 'krea2', scan=scanned, question='Why?')
    assert 'x.png: cannot identify' in text and text.count('- warning: (local folder): ') == 2
    assert 'Jane' not in text


@pytest.mark.parametrize('text', ['[' * 200_000, '- ' * 100_000 + 'a', '{a: ' * 100_000], ids=['lists', 'items', 'maps'])
def test_yaml_nested_without_end_is_an_error_and_not_a_crash(text):
    """libyaml's loader overflowed the stack on such a file and ended the whole process, so this runs in one of its own."""
    code = ("import sys, yaml\nfrom rulz_optimizer.knowledge import load_yaml\ntry:\n    load_yaml(sys.stdin.read())\n"
            "except yaml.YAMLError:\n    print('refused')\n")
    done = subprocess.run([sys.executable, '-c', code], input=text, capture_output=True, text=True, timeout=120,
                          cwd=Path(__file__).resolve().parents[1])
    assert (done.returncode, done.stdout.strip()) == (0, 'refused'), done.stderr[-500:]


def test_yaml_of_a_real_depth_still_loads():
    deep = load = {}
    for _ in range(50):
        load['a'] = [{}]
        load = load['a'][0]
    assert knowledge.load_yaml(json.dumps(deep)) == deep


def test_a_model_name_that_is_no_text_is_no_model(tmp_path):
    make_run(tmp_path, 'runA')
    (tmp_path / 'runA' / 'config.yaml').write_text('job_name: a\nmodel_arch: [krea2]\n', encoding='utf-8')
    run = runs.load_run(tmp_path / 'runA')
    assert run.arch is None and 'model_arch' not in run.config and run.job == 'a'


@not_utf8
def test_a_name_that_is_not_utf8_costs_only_itself(env):
    import nicegui.json as page_json
    make_run(env.tmp, 'good')
    make_run(env.tmp, 'bad')
    os.rename(env.tmp / 'bad', os.fsencode(env.tmp) + b'/caf\xe9')
    samples = env.tmp / 'good' / 'samples'
    samples.mkdir(exist_ok=True)
    with open(os.fsencode(samples) + b'/caf\xe9_step000100_0.png', 'wb') as fh:
        fh.write(b'no picture')
    broken = env.tmp / 'photos'
    broken.mkdir()
    with open(os.fsencode(broken) + b'/caf\xe9.png', 'wb') as fh:
        fh.write(b'no picture')
    page_json.dumps(dataset_scan.scan([broken]).warnings)  # what the page sends

    async def scenario(h):
        select = await find_runs(h, env.tmp)
        page_json.dumps(select.options)
        assert str(env.tmp / 'good') in select.options and len(select.options) == 1
        select.set_value(str(env.tmp / 'good'))
        await wait_for(lambda: h.state.run is not None, what='the run')
    env(scenario)


def test_a_leftover_zimage_setting_does_not_hide_anothers_variant(with_base):  # noqa: F811
    rec, cfg = with_base('anima', {'model_arch': 'anima', 'model_path': 'Gazingstars123/Anima-2.9B',
                                   'sample_model_path': '', 'zimage_variant': 'base'})
    assert new_warnings(rec, 'anima')
    assert cfg['sample_model_path'] == '' and cfg['sample_steps'] == 20


# ---------------------------------------------------------------- the run picker

def test_the_picker_follows_a_recent_run(env):
    new_look()
    for name in ('runA', 'runB', "Bob's R&D"):
        make_run(env.tmp, name)

    async def scenario(h):
        use_page_buttons(h)
        select = await find_runs(h, env.tmp)
        for name in ("Bob's R&D", 'runB', 'runA'):
            select.set_value(str(env.tmp / name))
            await wait_for(lambda: h.state.run is not None and h.state.run.path.name == name, what=name)
        h.state.frame.render_recent()
        pins = {texts(r)[0]: r for r in all_els(h, marker='rz-pin')}
        assert pins["Bob's R&D"].props['aria-label'] == "Open run Bob's R&D"
        press(pins['runB'])
        await wait_for(lambda: h.state.run is not None and h.state.run.path.name == 'runB', what='the recent run')
        assert select.value == str(env.tmp / 'runB')
        select.set_value(str(env.tmp / 'runA'))
        await wait_for(lambda: h.state.run is not None and h.state.run.path.name == 'runA', what='runA again')
        select.set_options({}, value=None)
        await settle(0.1)
        await h.state.open_run(str(env.tmp / 'runB'))  # not in the list: it opens, and the picker is empty
        assert h.state.run.path.name == 'runB' and select.value is None
    env(scenario)


def test_a_run_that_could_not_be_opened_can_be_tried_again(env):
    make_run(env.tmp, 'runA')

    async def scenario(h):
        select = await find_runs(h, env.tmp)
        (env.tmp / 'runA').rename(env.tmp / 'away')
        select.set_value(str(env.tmp / 'runA'))
        await wait_for(lambda: any(b.text == 'Try again' for b in all_els(h, ui.button)), what='Try again')
        (env.tmp / 'away').rename(env.tmp / 'runA')
        h.click(h.button('Try again'))
        await wait_for(lambda: h.state.run is not None, what='the run')
    env(scenario)


# ---------------------------------------------------------------- the start

@pytest.mark.parametrize('blank', [' ', '[]', ''])
def test_a_blank_address_is_this_pc_only(monkeypatch, blank):
    asked = []
    settings.get().host = blank

    class Stop(Exception):
        pass

    def bind(host, port):
        asked.append(host)
        raise Stop
    monkeypatch.setattr(main, '_bind_error', bind)
    try:
        with pytest.raises(Stop):
            main.main(['--host', blank])
    finally:
        settings.reset()
    assert asked == ['127.0.0.1']


@posix
def test_a_venv_left_without_pip_is_repaired(tmp_path):
    """A first start stopped while the environment was being made: its Python is there, its pip is not."""
    start = LinuxStart(tmp_path)
    start.installed_nicegui('3.0.0')
    start.python(start.venv / 'bin' / 'python', '3.12.1')
    (start.libs / 'no-pip').write_text('')
    done, lines = start.run(start.python(tmp_path / 'system', '3.12.1'))
    assert 'venv: -m ensurepip --upgrade' in lines and 'venv: -m pip install -r requirements.txt' in lines, done


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no executable bit")
def test_the_linux_start_file_can_be_started_as_the_readme_says():
    assert os.access(Path(__file__).resolve().parents[1] / "start-linux.sh", os.X_OK)
