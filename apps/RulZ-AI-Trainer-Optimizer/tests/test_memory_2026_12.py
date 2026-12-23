"""Memory fixes: no spare full-size copies of a picture, large pictures not all decoded at once, a run's log values
kept once, only the read parts of the trainer's run records kept, closed pages let go, and freed picture memory given
back on Linux. The results stay what they were: each is compared with the plain way it was made before."""
import asyncio
import io
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from rulz_optimizer import _trainer_helper, dataset_scan, flawspot, main, runs, thumbs
from test_history_helper import REAL, make_trainer, record, run_helper, trainer_home, write_history  # noqa: F401  trainer_home: autouse, hides this PC's real history

ORIENTATION = 0x0112


def picture(mode='RGB', size=(900, 610)):
    grey = Image.linear_gradient('L').resize(size)
    side = grey.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    image = Image.merge('RGBA', (grey, side, Image.radial_gradient('L').resize(size), grey))
    return image.convert('RGB').quantize(64) if mode == 'P' else image.convert(mode)


def save(path, mode='RGB', turned=None, **options):
    if turned:
        exif = Image.Exif()
        exif[ORIENTATION] = turned
        options['exif'] = exif
    picture(mode).save(path, **options)
    return path


CASES = [('RGB', 'png', None), ('RGB', 'jpg', None), ('RGB', 'webp', None), ('RGBA', 'png', None), ('L', 'png', None),
         ('LA', 'png', None), ('P', 'png', None), ('RGB', 'png', 6), ('RGB', 'jpg', 6), ('RGB', 'jpg', 3),
         ('RGBA', 'png', 8), ('L', 'png', 5)]


@pytest.fixture(params=CASES, ids=lambda c: '-'.join(map(str, c)))
def image_file(request, tmp_path):
    mode, ext, turned = request.param
    return save(tmp_path / f'one.{ext}', mode, turned)


# ------------------------------------------------------------------------------------------------- the same pictures

def test_a_thumbnail_is_the_picture_it_was(image_file):
    with Image.open(image_file) as im:
        small = ImageOps.exif_transpose(im)
        small = small.convert('RGBA' if small.mode in ('RGBA', 'LA') or 'transparency' in small.info else 'RGB')
        small.thumbnail((thumbs.MAX_WIDTH, thumbs.HEIGHT), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        small.save(out, 'WEBP', quality=85)
    assert thumbs._make(image_file) == out.getvalue()


def test_a_see_through_colour_stays_see_through(tmp_path):
    path = save(tmp_path / 'one.png', transparency=picture().getpixel((0, 0)))
    with Image.open(io.BytesIO(thumbs._make(path))) as im:
        assert im.mode == 'RGBA' and im.getpixel((0, 0))[3] == 0


def test_an_image_for_the_ai_is_the_picture_it_was(image_file, tmp_path, monkeypatch):
    monkeypatch.setattr(flawspot, 'MAX_SIDE', 300)
    with Image.open(image_file) as im:
        want = ImageOps.exif_transpose(im).convert('RGB')
        want.thumbnail((300, 300), Image.LANCZOS)
    [made] = flawspot.prepare_images([image_file], tmp_path / 'out')
    with Image.open(made) as got:
        assert (got.mode, got.size, got.tobytes()) == ('RGB', want.size, want.tobytes())
        assert not got.getexif() and 'icc_profile' not in got.info


def old_measure(path):
    with Image.open(path) as im:
        full = im.size
        im.draft('L', (dataset_scan.HASH_SIDE, dataset_scan.HASH_SIDE))
        small = im.size != full
        turned = im.getexif().get(ORIENTATION, 1)
        im = ImageOps.exif_transpose(im)
        width, height = im.size
        if small:
            width, height = full[::-1] if turned in (5, 6, 7, 8) else full
        pixels = im.convert('L').resize((8, 8)).tobytes()
    avg = sum(pixels) / len(pixels)
    return width, height, max(pixels) - min(pixels) > 2, sum((pixel >= avg) << i for i, pixel in enumerate(pixels))


def test_the_scan_measures_what_it_measured(image_file):
    assert dataset_scan._measure(image_file) == old_measure(image_file)


def test_a_turned_tiff_with_another_name_is_measured_upright(tmp_path):
    """Its grey copy has no EXIF data (a TIFF keeps it in its own tags)."""
    exif = Image.Exif()
    exif[ORIENTATION] = 6
    picture().save(tmp_path / 'one.png', 'TIFF', exif=exif)
    assert dataset_scan._measure(tmp_path / 'one.png') == old_measure(tmp_path / 'one.png')
    assert dataset_scan._measure(tmp_path / 'one.png')[:2] == (610, 900)


# ------------------------------------------------------------------------------------------------- without the copies

@pytest.fixture
def big_copies(monkeypatch):
    """Every copy() and convert() of a full-size picture, by name."""
    made = []
    for name in ('copy', 'convert'):
        real = getattr(Image.Image, name)

        def counting(self, *args, _name=name, _real=real, **kwargs):
            if self.width * self.height >= 900 * 610:
                made.append(_name)
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(Image.Image, name, counting)
    return made


@pytest.mark.parametrize('ext', ['png', 'jpg', 'webp'])
def test_an_upright_rgb_picture_is_not_copied(tmp_path, big_copies, ext):
    path = save(tmp_path / f'one.{ext}')
    big_copies.clear()
    assert thumbs._make(path)
    flawspot.prepare_images([path], tmp_path / 'out')
    assert [c for c in big_copies if c == 'convert'] == []
    assert 'copy' not in big_copies


def test_a_grey_picture_is_not_copied_by_the_scan(tmp_path, big_copies):
    path = save(tmp_path / 'one.png', 'L')
    big_copies.clear()
    dataset_scan._measure(path)
    assert big_copies == []


# ------------------------------------------------------------------------------------------------- the pixel gate

def most_open_together(gate, sizes):
    now, most, lock = [], [0], threading.Lock()

    def work(pixels):
        with gate.room_for(pixels):
            with lock:
                now.append(pixels)
                most[0] = max(most[0], sum(now))
            time.sleep(0.02)
            with lock:
                now.remove(pixels)
    threads = [threading.Thread(target=work, args=(n,)) for n in sizes]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads) and gate._open == 0
    return most[0]


def test_large_pictures_wait_for_each_other_and_small_ones_do_not():
    assert most_open_together(dataset_scan._PixelGate(100), [60] * 6) == 60
    assert most_open_together(dataset_scan._PixelGate(100), [10] * 6) <= 60
    assert most_open_together(dataset_scan._PixelGate(100), [500, 500, 10]) == 500  # above the limit: alone


def test_a_failed_picture_leaves_the_gate():
    gate = dataset_scan._PixelGate(100)
    with pytest.raises(ValueError), gate.room_for(80):
        raise ValueError
    assert most_open_together(gate, [80]) == 80


# ------------------------------------------------------------------------------------------------- runs

def run_folder(tmp_path, log='', likeness=None, status='{}'):
    (tmp_path / 'config.yaml').write_text('job_name: j\n', encoding='utf-8')
    (tmp_path / 'status.json').write_text(status, encoding='utf-8')
    (tmp_path / 'train.log').write_text(log, encoding='utf-8')
    if likeness is not None:
        (tmp_path / 'likeness.jsonl').write_bytes(likeness.encode('utf-8'))
    return tmp_path


def test_a_logged_step_is_kept_once(tmp_path):
    run = runs.load_run(run_folder(tmp_path, 'step 10/40 loss 0.5 avg 0.5 lr 1e-4\n[a] step 20/40 loss nan avg 1 lr x\n'
                                             '[a] step 30/40 loss bad avg 1 lr 2e-4\n'))
    assert run.loss_series[0] == (10, 0.5) and run.loss_series[1][0] == 20 and len(run.loss_series) == 2
    assert run.lr_series == [(10, 1e-4), (30, 2e-4)]
    for series, by_racer in ((run.loss_series, run.loss_by_racer), (run.lr_series, run.lr_by_racer)):
        assert series[0] is by_racer[''][0] and series[1] is by_racer['a'][0]
        assert series is not by_racer['']


def test_likeness_rows_are_still_cut_at_every_line_break(tmp_path):
    rows = '{"step": 1, "face": 5}\u2028{"step": 2, "face": 6}\r\n{bad\n\n[3]\n{"step": 3, "face": 7}'
    assert [p.step for p in runs.load_run(run_folder(tmp_path, likeness=rows)).probes] == [1, 2, 3]


@pytest.mark.parametrize('likeness, steps', [(None, [9]), ('', [9]), ('{bad\n[1]\n', [9]), ('{"note": 1}\n', [])])
def test_the_status_probes_are_used_only_without_a_likeness_row(tmp_path, likeness, steps):
    status = json.dumps({'probes': [{'step': 9, 'face': 1}, None, 4]})
    assert [p.step for p in runs.load_run(run_folder(tmp_path, likeness=likeness, status=status)).probes] == steps


# ------------------------------------------------------------------------------------------------- the history helper

HEAVY = {'probe_images': [{'step': 1, 'file': 'x.jpg'}], 'sweeps': [{'step': 1}], 'clock': {'v': 1}, 'clock_racers': {}}


def test_the_records_are_listed_without_the_unread_parts(tmp_path, monkeypatch):
    seen = {}

    class History:
        json = json

        @classmethod
        def list_runs(cls, folder):
            seen['during'] = cls.json
            return [cls.json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*.json')]
    write_history(tmp_path / 'h', [dict(record('r1'), **HEAVY)])
    [slim] = _trainer_helper._list_runs(History, tmp_path / 'h')
    assert not set(HEAVY) & set(slim) and slim['probe_raw'] and 'identity' in slim and 'probes' in slim
    assert 'steps' not in slim['config_all'] and slim['config_all']['trigger_word'] == 'elena'
    assert seen['during'].dumps is json.dumps and History.json is json  # the module's own again

    def fails(folder):
        raise OSError('gone')
    monkeypatch.setattr(History, 'list_runs', fails)
    with pytest.raises(OSError):
        _trainer_helper._list_runs(History, tmp_path)
    assert History.json is json


def test_a_trainer_that_reads_its_files_in_another_way_is_left_alone(tmp_path):
    class History:
        @staticmethod
        def list_runs(folder):
            return [{'id': 'a', **HEAVY}]
    assert _trainer_helper._list_runs(History, tmp_path) == [{'id': 'a', **HEAVY}]


@pytest.mark.skipif(not REAL.is_dir(), reason='no RulzTrainer folder next to this app')
def test_the_helpers_answer_is_the_same_as_with_whole_records(tmp_path, monkeypatch, capsys):
    """Through the trainer's own list_runs and rescore, with odd records among them."""
    inst = make_trainer(tmp_path)
    race = dict(record('x')['config_all'], race=[{'name': 'a'}])
    odd = [dict(record('r1'), **HEAVY), record('r2', config_all=race), record('r3', config_all={}),
           record('r4', config_all=[1]), record('r5', config_all={'steps': 5}),
           record('r6', config_all={'dataset_dir': '/d/anna', 'steps': 5}), dict(record('r7'), probe_raw=None),
           record('r8', config_all={'datasets': [{'path': 'a/b', 'trigger': 'ohwx'}]}, config={'body_score': 'anchored'})]
    write_history(inst.root / 'output' / '_history', odd)
    code, slim = run_helper(inst)
    assert code == 0 and len(slim['runs']) == len(odd)
    script = Path(_trainer_helper.__file__).read_text(encoding='utf-8')
    whole = tmp_path / 'whole_helper.py'
    changed = script.replace('records = _list_runs(history, folder)', 'records = history.list_runs(folder)')
    assert changed != script
    whole.write_text(changed, encoding='utf-8')
    from rulz_optimizer import bridge
    monkeypatch.setattr(bridge, 'HELPER', whole)
    assert run_helper(inst) == (0, slim)


# ------------------------------------------------------------------------------------------------- pages

def test_a_closed_page_is_let_go(monkeypatch):
    """Each page kept its state, with the run it had open, until the app was closed: a refresh added one more."""
    pytest.importorskip('nicegui.testing.user_simulation')
    from nicegui.testing.user_simulation import user_simulation
    from rulz_optimizer.ui import common
    monkeypatch.setattr(common, '_pages', {})
    monkeypatch.setattr(common, 'get_trainer', lambda: None)
    monkeypatch.setattr(runs, 'default_roots', lambda trainer: [])

    async def visit():
        async with user_simulation(root=common.build_main_page) as user:
            for _ in range(2):
                await user.open('/')
                client = user.client
                assert list(common._pages) == [client.id]
                client.delete()
                assert common._pages == {}
            user.client = None
    asyncio.run(visit())


@pytest.mark.parametrize('new_look', [False, True])
def test_a_long_timer_does_not_keep_a_closed_page_or_a_replaced_run(tmp_path, monkeypatch, new_look):
    """The timers of the Live check (60 s) and of the trainer card (30 s) sleep on after their page or section is gone."""
    pytest.importorskip('nicegui.testing.user_simulation')
    import gc
    import weakref

    from nicegui.testing.user_simulation import user_simulation
    from rulz_optimizer import settings
    from rulz_optimizer.ui import common
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'config'))
    settings.reset()
    monkeypatch.setattr(settings.get(), 'ui', 'new' if new_look else 'old')
    monkeypatch.setattr(settings.get(), 'look_chosen', True)
    monkeypatch.setattr(common, '_pages', {})
    monkeypatch.setattr(common, 'get_trainer', lambda: None)
    monkeypatch.setattr(runs, 'default_roots', lambda trainer: [])
    states, loaded, load = [], [], runs.load_run

    class State(common.AppState):
        def __init__(self):
            super().__init__()
            states.append(weakref.ref(self))

    def load_run(path):
        run = load(path)
        loaded.append(weakref.ref(run))
        return run
    monkeypatch.setattr(common, 'AppState', State)
    monkeypatch.setattr(runs, 'load_run', load_run)
    folder = tmp_path / 'live'
    folder.mkdir()
    (folder / 'config.yaml').write_text('job_name: live\nmodel_arch: flux\nsteps: 500\n', encoding='utf-8')
    (folder / 'status.json').write_text('{"done": false}', encoding='utf-8')
    (folder / 'train.log').write_text(''.join(f'step {n}/500 loss 0.3 avg 0.4 lr 0.0001\n' for n in range(1, 200)),
                                      encoding='utf-8')

    async def left(refs, wanted):
        for _ in range(40):  # the short timers of the page end within about a second
            gc.collect()
            if sum(ref() is not None for ref in refs) <= wanted:
                break
            await asyncio.sleep(0.1)
        return sum(ref() is not None for ref in refs)

    async def visit():
        async with user_simulation(root=common.build_main_page) as user:
            await user.open('/')
            for _ in range(3):
                await states[0]().open_run(str(folder))
            assert states[0]().live_check is not None and (states[0]().frame is not None) is new_look
            assert await left(loaded, 1) == 1
            user.client.delete()
            user.client = None
            assert await left(states, 0) == 0
            assert await left(loaded, 0) == 0
    try:
        asyncio.run(visit())
    finally:
        settings.reset()


# ------------------------------------------------------------------------------------------------- Linux

def test_large_blocks_are_given_back_on_linux_only(monkeypatch):
    if sys.platform.startswith('linux'):
        import ctypes
        assert main._give_back_large_blocks() is hasattr(ctypes.CDLL(None), 'mallopt')
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert main._give_back_large_blocks() is False
