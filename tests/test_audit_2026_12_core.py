"""Regression tests for the 2026-12 audit of the core modules (B1-B7, B12, P1, P2)."""
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml
from PIL import Image

from rulz_optimizer import advisor, dataset_scan, export, knowledge, runs, settings

APP = Path(__file__).resolve().parents[1]
IS_WINDOWS = sys.platform.startswith('win')


# ---------------------------------------------------------------- B1: a timeout kills the whole process tree

def _pid_alive(pid: int) -> bool:
    if IS_WINDOWS:  # os.kill(pid, 0) on Windows sends CTRL_C_EVENT: ask tasklist instead
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # dead, but not collected yet by the init process (a container without a real one never does): not running
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):  # no /proc on this system
        return True


def _kill_pid(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _fake_cli(tmp_path: Path) -> tuple[Path, Path]:
    """A fake `claude` on PATH that, like the npm shims, starts a child process (sleeping 30 s) and waits for it."""
    pidfile = tmp_path / 'child.pid'
    child = tmp_path / 'child.py'
    child.write_text('import os, sys, time\n'
                     f'open(r"{pidfile}", "w").write(str(os.getpid()))\n'
                     'print("partial", flush=True)\n'
                     'time.sleep(30)\n', encoding='utf-8')
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    if IS_WINDOWS:
        (bindir / 'claude.cmd').write_text(f'@echo off\r\n"{sys.executable}" "{child}"\r\n', encoding='ascii')
    else:
        shim = bindir / 'claude'
        shim.write_text(f'#!/bin/sh\n"{sys.executable}" "{child}"\n', encoding='utf-8')
        shim.chmod(0o755)
    return bindir, pidfile


def test_ask_timeout_kills_the_grandchild_and_returns_in_time(tmp_path, monkeypatch):
    bindir, pidfile = _fake_cli(tmp_path)
    monkeypatch.setenv('PATH', str(bindir) + os.pathsep + os.environ['PATH'])
    started = time.time()
    try:
        res = advisor.ask('claude', 'ctx', 'q', timeout=3)
        elapsed = time.time() - started
        assert pidfile.exists(), 'the fake CLI never started its child'
        pid = int(pidfile.read_text())
        time.sleep(0.5)
        alive = _pid_alive(pid)
    finally:
        if pidfile.exists():
            _kill_pid(int(pidfile.read_text()))
    assert not res.ok and 'did not finish' in res.text
    assert elapsed < 15, f'ask() took {elapsed:.1f} s for a 3 s timeout'
    assert not alive, 'the CLI\'s child process is still running after the timeout'
    assert 'partial' in res.text  # what the CLI had printed is still shown


def test_run_capture_normal_run_and_start_failure(tmp_path):
    from rulz_optimizer import _proc
    done = _proc.run_capture([sys.executable, '-c', 'import sys; print("out"); print("err", file=sys.stderr); sys.exit(3)'],
                             cwd=tmp_path, timeout=30)
    assert (done.returncode, done.stdout.strip(), done.stderr.strip(), done.timed_out) == (3, 'out', 'err', False)
    with pytest.raises(OSError):
        _proc.run_capture([str(tmp_path / 'no-such-program')], cwd=tmp_path, timeout=5)


# ---------------------------------------------------------------- B2 / B6: settings.json is never lost

@pytest.fixture
def cfg_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    monkeypatch.setattr(settings.time, 'sleep', lambda s: None)
    settings.reset()
    yield tmp_path / 'cfg'
    settings.reset()


def _block_aside(monkeypatch, copy_too=True):
    """Renaming settings.json to a .broken-/.unread- name fails (a file locked by another program)."""
    real = Path.replace

    def replace(self, target):
        if '.broken-' in str(target) or '.unread-' in str(target):
            raise PermissionError('locked')
        return real(self, target)

    monkeypatch.setattr(Path, 'replace', replace)
    if copy_too:
        def no_copy(*a, **k):
            raise PermissionError('locked')
        monkeypatch.setattr(shutil, 'copy2', no_copy)


def test_damaged_file_that_cannot_be_renamed_is_copied_aside(cfg_dir, monkeypatch):
    cfg_dir.mkdir(parents=True)
    original = b'{"trainer_dir": "D:/trainer", broken'
    (cfg_dir / 'settings.json').write_bytes(original)
    _block_aside(monkeypatch, copy_too=False)
    assert settings.get().trainer_dir == ''
    assert settings.save() is True
    kept = list(cfg_dir.glob('settings.json.broken-*'))
    assert kept and kept[0].read_bytes() == original
    assert json.loads((cfg_dir / 'settings.json').read_text(encoding='utf-8'))['port'] == 8775


def test_damaged_file_that_cannot_be_set_aside_is_not_overwritten(cfg_dir, monkeypatch):
    cfg_dir.mkdir(parents=True)
    original = b'{"trainer_dir": "D:/trainer", broken'
    path = cfg_dir / 'settings.json'
    path.write_bytes(original)
    _block_aside(monkeypatch)
    settings.get()
    settings.remember('model', 'krea2')  # called unguarded while pages build: must not raise
    result = settings.save()
    assert path.read_bytes() == original, 'the damaged settings.json was overwritten'
    assert result is False and settings.is_protected()
    monkeypatch.undo()  # the lock is gone: the next save keeps the old file aside and writes
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(cfg_dir))
    assert settings.save() is True and not settings.is_protected()
    assert [p.read_bytes() for p in cfg_dir.glob('settings.json.broken-*')] == [original]
    assert json.loads(path.read_text(encoding='utf-8'))['last'] == {'model': 'krea2'}


def test_unreadable_file_that_cannot_be_set_aside_is_not_overwritten(cfg_dir, monkeypatch):
    cfg_dir.mkdir(parents=True)
    original = b'{"trainer_dir": "D:/trainer"}'
    path = cfg_dir / 'settings.json'
    path.write_bytes(original)
    real_read = Path.read_text

    def read_text(self, *a, **k):
        if self.name == 'settings.json':
            raise PermissionError('locked')
        return real_read(self, *a, **k)

    monkeypatch.setattr(Path, 'read_text', read_text)
    _block_aside(monkeypatch)
    assert settings.get().trainer_dir == ''
    result = settings.save()
    assert path.read_bytes() == original, 'the unreadable settings.json was overwritten'
    assert result is False


def test_save_survives_a_leftover_settings_tmp(cfg_dir):
    cfg_dir.mkdir(parents=True)
    (cfg_dir / 'settings.tmp').mkdir()  # the old fixed temp name: a leftover (or a locked file) broke every save
    settings.get().trainer_dir = 'T'
    assert settings.save() is True
    assert json.loads((cfg_dir / 'settings.json').read_text(encoding='utf-8'))['trainer_dir'] == 'T'


def test_failed_save_leaves_no_temp_file(cfg_dir, monkeypatch):
    settings.get()

    def boom(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(settings.os, 'replace', boom)
    with pytest.raises(OSError):
        settings.save()
    assert not list(cfg_dir.glob('*.tmp'))


# ---------------------------------------------------------------- B3 / P1: dataset scan

def test_missing_dataset_folder_gets_a_warning(tmp_path):
    scan = dataset_scan.scan([tmp_path / 'no_such_folder'])
    assert any('no_such_folder' in w for w in scan.warnings)


def _noise(path: Path, seed: int, size=(640, 600)) -> None:
    rnd = random.Random(seed)
    im = Image.new('RGB', size)
    im.putdata([(rnd.randrange(256),) * 3 for _ in range(size[0] * size[1])])
    im.save(path)


def _reference_scan(folders, caption_ext='.txt'):
    """The scan of one image at a time, as the code did before the thread pool (images, duplicates, small, warnings)."""
    images, duplicates, small, warnings, hashes, seen = [], [], [], [], {}, set()
    for folder in folders:
        paths = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'excluded_by_look']
            paths.extend(Path(root) / n for n in files if not n.startswith('.'))
        for path in sorted(paths):
            if path in seen:
                continue
            seen.add(path)
            if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}:
                continue
            try:
                with Image.open(path) as im:
                    width, height = im.size
                    pixels = list(im.convert('L').resize((8, 8)).tobytes())
                    avg = sum(pixels) / len(pixels)
                    ahash = sum((p >= avg) << i for i, p in enumerate(pixels))
                cap = path.with_suffix(caption_ext)
                caption = (cap.read_text(encoding='utf-8', errors='replace').strip() or None) if cap.is_file() else None
            except Exception as exc:  # noqa: BLE001
                warnings.append(f'{path}: {exc}')
                continue
            images.append((path, width, height, caption))
            if max(pixels) - min(pixels) > 2:
                for other, value in hashes.values():
                    if (ahash ^ value).bit_count() <= 4:
                        duplicates.append((other, path))
                hashes[len(hashes)] = (path, ahash)
            if min(width, height) < 512:
                small.append(path)
    return images, duplicates, small, warnings


def test_threaded_scan_equals_one_image_at_a_time(tmp_path):
    one, two = tmp_path / 'one', tmp_path / 'two'
    (one / 'sub').mkdir(parents=True)
    two.mkdir()
    for i in range(9):
        _noise(one / f'img{i}.png', seed=i)
    _noise(one / 'sub' / 'copy_of_3.png', seed=3)  # a duplicate pair across folders (one/img3.png)
    _noise(two / 'zz_small.png', seed=50, size=(100, 80))
    (one / 'broken.png').write_bytes(b'this is not a png')
    (one / 'img1.txt').write_text('ohwx woman, portrait', encoding='utf-8')
    (one / 'clip.mp4').write_bytes(b'x')
    (one / '.hidden.png').write_bytes(b'x')
    folders = [one, two, one]  # the repeated folder must not be read twice

    scan = dataset_scan.scan(folders)
    images, duplicates, small, warnings = _reference_scan(folders)
    assert [(i.path, i.width, i.height, i.caption) for i in scan.images] == images
    assert scan.duplicates == duplicates and duplicates  # the pair is really there
    assert scan.small == small and len(small) == 1
    assert scan.warnings[:len(warnings)] == warnings and any('broken.png' in w for w in warnings)
    assert scan.videos == [one / 'clip.mp4']


# ---------------------------------------------------------------- B4 / B5: runs

def _write_run(path: Path, rows, status=None, probe_files=()):
    path.mkdir(parents=True)
    (path / 'config.yaml').write_text(yaml.safe_dump({'job_name': 'job', 'model_arch': 'krea2'}), encoding='utf-8')
    (path / 'status.json').write_text(json.dumps(status or {}), encoding='utf-8')
    (path / 'likeness.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    (path / 'probes').mkdir()
    for name in probe_files:
        (path / 'probes' / name).write_bytes(b'x')
    return runs.load_run(path)


def _race_row(name, step, face, comb=None):
    """The shape of a likeness.jsonl row in a race (RulzTrainer tests/test_history.py, test_a_race_keeps_each_
    configuration_s_probes_apart): scores in *_norm_ema / combined_ema, the racer named by its image prefix."""
    prefix = f'{name}_' if name else ''
    return {'step': step, 'face_norm_ema': face, 'body_norm_ema': face - 10, 'combined_ema': comb if comb is not None else face - 5,
            'images': [f'out/probes/{prefix}step{step:06d}_face_0.png']}


def test_best_points_name_the_winning_racer_not_the_best_scoring_row(tmp_path):
    rows = [_race_row('a', 50, 30), _race_row('b', 50, 70), _race_row('a', 100, 40), _race_row('b', 100, 90)]
    status = {'race': {'names': ['a', 'b'], 'winner': 'a', 'last': 'a', 'best_step': {'a': 100}}}
    run = _write_run(tmp_path / 'race', rows, status)
    best = runs.best_points(run)
    assert {k: (p.racer, p.step) for k, p in best.items()} == {k: ('a', 100) for k in ('face', 'body', 'combined')}
    assert [(p.racer, p.step) for p in runs.main_probes(run)] == [('a', 50), ('a', 100)]
    assert runs.recorded_best_point(run).racer == 'a'  # unchanged behaviour


def test_main_probes_include_the_winner_after_the_race(tmp_path):
    rows = [_race_row('a', 50, 30), _race_row('b', 50, 70), _race_row('', 150, 50), _race_row('', 200, 55)]
    status = {'race': {'names': ['a', 'b'], 'winner': 'a', 'last': 'a'}}
    run = _write_run(tmp_path / 'race', rows, status)
    assert [(p.racer, p.step) for p in runs.main_probes(run)] == [('a', 50), ('', 150), ('', 200)]


def test_main_probes_prefer_normalised_rows(tmp_path):
    rows = [{'step': 10, 'face_ema': 99.0, 'combined_ema': 99.0}, {'step': 20, 'face_norm_ema': 40.0, 'combined_norm_ema': 40.0}]
    run = _write_run(tmp_path / 'mixed', rows)
    assert [p.step for p in runs.main_probes(run)] == [20]
    assert runs.best_points(run)['face'].step == 20


def test_run_without_racers_is_unchanged(tmp_path):
    rows = [_race_row('', 50, 30), _race_row('', 100, 60), _race_row('', 150, 45)]
    run = _write_run(tmp_path / 'plain', rows, probe_files=['step000100_face_0.png', 'step000100_body_0.png'])
    assert runs.main_probes(run) == run.probes
    best = runs.best_points(run)
    assert all(p.step == 100 for p in best.values())
    assert sorted(runs.probe_images_of(run, '')) == [100]


def test_probe_images_are_kept_apart_per_racer(tmp_path):
    files = ['a_step000050_face_0.png', 'b_step000050_face_0.png', 'b_step000050_face_1.png', 'step000150_face_0.png']
    run = _write_run(tmp_path / 'race', [_race_row('a', 50, 30)], probe_files=files)
    assert [p.name for p in runs.probe_images_of(run, 'a')[50]] == ['a_step000050_face_0.png']
    assert len(runs.probe_images_of(run, 'b')[50]) == 2 and list(runs.probe_images_of(run, '')) == [150]
    assert runs.probe_images_of(run, 'nobody') == {}


def test_damaged_images_field_does_not_break_load_run(tmp_path):
    rows = [{'step': 10, 'face_norm_ema': 30.0, 'images': [None]},
            {'step': 20, 'face_norm_ema': 40.0, 'images': 'a_step000020_face_0.png'},
            {'step': 30, 'face_norm_ema': 50.0, 'images': [3, None, 'x_step000030_face_0.png']},
            {'step': 40, 'face_norm_ema': 60.0, 'images': {'a': 1}}]
    run = _write_run(tmp_path / 'damaged', rows)
    assert [p.step for p in run.probes] == [10, 20, 30, 40]
    assert run.probes[2].racer == 'x'


# ---------------------------------------------------------------- B12: export never replaces silently when asked

def test_write_without_overwrite_keeps_an_existing_file(tmp_path):
    target = tmp_path / 'job.yaml'
    target.write_text('hand: made\n', encoding='utf-8')
    with pytest.raises(FileExistsError, match='job.yaml'):
        export.write({'job_name': 'job'}, target, 'header', overwrite=False)
    assert target.read_text(encoding='utf-8') == 'hand: made\n'
    assert not list(tmp_path.glob('*.tmp'))
    export.write({'job_name': 'job'}, target, 'header')  # the default still replaces
    assert 'job_name: job' in target.read_text(encoding='utf-8')
    new = export.write({'job_name': 'x'}, tmp_path / 'new.yaml', 'h', overwrite=False)
    assert new.is_file()


# ---------------------------------------------------------------- P2: the faster YAML loader reads the same data

def test_fast_yaml_loader_reads_the_real_knowledge_identically(monkeypatch):
    assert issubclass(knowledge._YAML_LOADER, getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    fast = repr(knowledge.load())
    monkeypatch.setattr(knowledge, '_YAML_LOADER', yaml.SafeLoader)
    assert fast == repr(knowledge.load())


# ---------------------------------------------------------------- B7: shell scripts keep LF

def test_shell_scripts_are_checked_out_with_lf():
    text = (APP / '.gitattributes').read_text(encoding='utf-8')
    assert '*.sh text eol=lf' in text.splitlines()


# ---------------------------------------------------------------- B20: the trainer's normalised rows count as 'norm'

def _trainer_row(step, combined, **extra):
    row = {'step': step, 'face': 0.4, 'body': 0.3, 'combined': combined, 'face_ema': 0.4, 'body_ema': 0.3,
           'combined_ema': combined, 'face_norm': combined, 'body_norm': combined, 'face_norm_ema': combined,
           'body_norm_ema': combined, 'scale': {'face': [0.1, 0.7], 'body': [0.1, 0.6]}}
    row.update(extra)
    return row


def test_trainer_shaped_normalised_rows_are_norm_scale():
    assert runs._point(_trainer_row(10, 5.0)).scale == 'norm'
    assert runs._point({'step': 1, 'combined': 5.0, 'body_norm': 3.0}).scale == 'norm'
    assert runs._point({'step': 1, 'combined': 5.0, 'scale': {'face': [0.1, 0.7]}}).scale == 'norm'
    assert runs._point({'step': 1, 'combined_norm': 5.0}).scale == 'norm'  # the older format
    raw = runs._point({'step': 1, 'face': 0.4, 'combined': 0.35, 'scale': {}})
    assert raw.scale == 'raw' and raw.combined == 0.35
    assert runs._point({'step': 1}).scale == 'missing'


def test_detect_reports_no_likeness_on_trainer_shaped_normalised_run():
    from rulz_optimizer.diagnose import detect
    run = runs.load_run(APP / 'tests' / 'fixtures' / 'run')
    run.probes = [p for p in (runs._point(_trainer_row(s, c)) for s, c in ((10, 4.0), (20, 6.0), (30, 8.0))) if p]
    symptoms = {f.symptom for f in detect(run)}
    assert 'no_likeness' in symptoms and 'raw_score_scale' not in symptoms
    run.probes = [runs._point({'step': s, 'face': 0.4, 'combined': c / 100}) for s, c in ((10, 4.0), (20, 6.0), (30, 8.0))]
    symptoms = {f.symptom for f in detect(run)}
    assert 'raw_score_scale' in symptoms and 'no_likeness' not in symptoms


# ---------------------------------------------------------------- B21: output of a grandchild that outlives its parent

def test_run_capture_waits_for_a_grandchild_that_still_writes(tmp_path):
    from rulz_optimizer import _proc
    child = "import time; time.sleep(11); print('late line', flush=True)"
    parent = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r]); print('parent done', flush=True)"
              % child)
    done = _proc.run_capture([sys.executable, '-c', parent], cwd=tmp_path, timeout=30)  # later than the old grace (5 s per reader)
    assert not done.timed_out and done.returncode == 0
    assert 'parent done' in done.stdout and 'late line' in done.stdout


def test_run_capture_reports_a_timeout_when_a_grandchild_keeps_the_pipe(tmp_path):
    from rulz_optimizer import _proc
    child = "import time; time.sleep(20)"
    parent = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r]); print('hi', flush=True)" % child
    start = time.time()
    done = _proc.run_capture([sys.executable, '-c', parent], cwd=tmp_path, timeout=3)
    assert done.timed_out and done.returncode is None and 'hi' in done.stdout
    assert time.time() - start < 15


# ---------------------------------------------------------------- B22: a timeout keeps the partial output

def test_bridge_run_keeps_partial_output_on_timeout(monkeypatch, tmp_path):
    from rulz_optimizer import _proc, bridge
    monkeypatch.setattr(_proc, 'run_capture', lambda *a, **k: _proc.RunResult(None, 'half done\n', 'warn\n', True))
    code, text = bridge._run(['x'], tmp_path, 7)
    assert code == -1 and text.startswith('Timed out after 7 s.') and 'half done' in text and 'warn' in text


# ---------------------------------------------------------------- B23: overwrite=False never clobbers a late file

def test_write_without_overwrite_does_not_replace_a_file_created_in_between(monkeypatch, tmp_path):
    target = tmp_path / 'job.yaml'
    real_to_yaml = export.to_yaml

    def appear(cfg, header):  # runs after the early exists() check, before the file is published
        target.write_text('hand: made\n', encoding='utf-8')
        return real_to_yaml(cfg, header)
    monkeypatch.setattr(export, 'to_yaml', appear)
    with pytest.raises(FileExistsError, match='already exists; it was not replaced'):
        export.write({'job_name': 'job'}, target, 'header', overwrite=False)
    assert target.read_text(encoding='utf-8') == 'hand: made\n'
    assert not list(tmp_path.glob('*.tmp'))


# ---------------------------------------------------------------- R2: the POSIX fallback reserves the name atomically

def test_r2_posix_fallback_never_replaces_a_file_that_appears_in_between(tmp_path, monkeypatch):
    target = tmp_path / 'job.yaml'
    real_open = os.open

    def appear_then_open(path, flags, mode=0o777, **kw):  # another program creates the file just before the reserve
        if Path(path) == target and not target.exists():
            target.write_text('theirs', encoding='utf-8')
        return real_open(path, flags, mode, **kw)

    monkeypatch.setattr(os, 'link', lambda *a, **k: (_ for _ in ()).throw(OSError('no hard links')))
    monkeypatch.setattr(export.sys, 'platform', 'linux')
    monkeypatch.setattr(os, 'open', appear_then_open)
    with pytest.raises(FileExistsError):
        export.write({'job_name': 'job'}, target, 'header', overwrite=False)
    assert target.read_text(encoding='utf-8') == 'theirs', 'a file created in between was replaced'
    assert not list(tmp_path.glob('*.tmp'))


def test_r2_posix_fallback_writes_a_new_file_and_removes_the_placeholder_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'link', lambda *a, **k: (_ for _ in ()).throw(OSError('no hard links')))
    monkeypatch.setattr(export.sys, 'platform', 'linux')
    new = export.write({'job_name': 'job'}, tmp_path / 'new.yaml', 'h', overwrite=False)
    assert 'job_name: job' in new.read_text(encoding='utf-8')

    def broken_replace(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'replace', broken_replace)
    with pytest.raises(OSError):
        export.write({'job_name': 'x'}, tmp_path / 'other.yaml', 'h', overwrite=False)
    assert not (tmp_path / 'other.yaml').exists(), 'the empty placeholder was left behind'


# ---------------------------------------------------------------- R5: the no-timeout cap counts from the exit

def test_r5_a_long_command_without_a_timeout_is_not_reported_as_timed_out(monkeypatch):
    from rulz_optimizer import _proc
    monkeypatch.setattr(_proc, '_NO_TIMEOUT_CAP', 1)
    # runs 2 s (longer than the cap), then leaves a grandchild that holds the pipes for 0.3 s more and prints
    script = ("import subprocess, sys, time\n"
              "time.sleep(2)\n"
              "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.3); print(\"done\")'])\n")
    result = _proc.run_capture([sys.executable, '-c', script])
    assert result.timed_out is False
    assert result.returncode == 0
    assert result.stdout.strip() == 'done'
