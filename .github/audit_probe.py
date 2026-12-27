"""Temporary: runs on a real Windows runner what the audit could only imitate on Linux. Removed before the merge."""
import os, subprocess, sys, tempfile, time, socket, shutil
from pathlib import Path
what, root = sys.argv[1], Path(sys.argv[2]).resolve()
sys.stdout.reconfigure(encoding='utf-8')

def longpath():
    app = root / 'apps/RulZ-Huggingface-Manager'
    sys.path[:0] = [str(app), str(app / 'tests')]
    os.environ.pop('HF_HUB_OFFLINE', None)
    from fake_hub import FakeHub
    deep = '/'.join('a_rather_long_folder_name_%02d' % i for i in range(9)) + '/sample_0001.txt'
    fake = FakeHub({'me/m': {deep: b'hello world', 'README.md': b'hi'}})
    os.environ['HF_ENDPOINT'] = fake.url
    from rulz_hf_manager import hub
    base = Path(tempfile.mkdtemp())
    plain = base / 'x' / deep
    print('plain path length', len(str(plain)))
    try:
        plain.parent.mkdir(parents=True); print('LONG PATHS ARE ALLOWED HERE: this proves nothing'); return
    except OSError as e:
        print('Windows refuses the long plain path:', e.__class__.__name__, getattr(e, 'winerror', None))
    fs = hub.open_fs('model', 'me/m'); entries = fs.list_dir('')
    target = base / 'dl'
    try:
        fs.download(entries, target); print('RESULT folder download: ok')
    except Exception as e:
        print('RESULT folder download failed:', type(e).__name__, str(e)[:200])
    print('  on disk:', os.path.exists('\\\\?\\' + str(target / Path(deep))))
    import zipfile
    try:
        got = fs.download_to_temp(entries, None)
        with zipfile.ZipFile(got[0]) as z: print('RESULT zip holds', len(z.namelist()), 'of 2 files')
        hub.cleanup_temp(Path(got[0]))
        print('RESULT temp folder removed:', not Path(got[0]).parent.exists())
    except Exception as e:
        print('RESULT zip failed:', type(e).__name__, str(e)[:300])

def tray():
    app = root / 'apps/RulZ-Model-Library'
    sys.path.insert(0, str(app))
    import rulz_tray as t
    times = []
    for _ in range(5):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
        a = time.perf_counter()
        if hasattr(t, 'port_listens'):
            taken = t.port_listens(port); taken and t.is_our_app(port) or taken and t.http_answers(t.local_url(port, t.STATUS_PATH), 1.5)
        else:
            t.is_our_app(port) or t.http_answers(t.local_url(port, t.STATUS_PATH), 1.5)
        times.append(time.perf_counter() - a)
    print('RESULT checks of a free port, seconds:', ' '.join('%.2f' % x for x in times))

def setup():
    app = Path(tempfile.mkdtemp()) / 'app'
    shutil.copytree(root / 'apps/RulZ-Workflow-to-Bucket-Helper', app)
    venv = app / '.venv'
    for kind in ('no pip', 'pip cannot be repaired', 'whole'):
        if kind != 'whole':
            shutil.rmtree(venv, ignore_errors=True)
            subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(venv)], check=True)
            if kind.startswith('pip'):   # an interpreter that starts no module: its config names a home that is gone
                (venv / 'pyvenv.cfg').write_text('home = C:\\gone\\python\nversion = 3.12.0\n')
        r = subprocess.run(['cmd', '/c', 'setup.bat'], cwd=app, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        ok = subprocess.run([str(venv / 'Scripts/python.exe'), '-c', 'import fastapi, huggingface_hub'], capture_output=True)
        print(f'RESULT setup.bat, environment "{kind}": exit {r.returncode}, app can start: {ok.returncode == 0}')
        print('   ', ' | '.join(l for l in r.stdout.splitlines() if l and not l.startswith(('Collecting', 'Downloading', '  ', 'Using', 'Requirement', 'Installing coll', 'Successfully')))[-400:])

globals()[what]()
