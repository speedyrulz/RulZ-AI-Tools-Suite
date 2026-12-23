"""Speed and leak fixes in the Runs and Recommend tabs: what stays in memory after opening runs, how often a caption
check or a status.json read happens."""
import gc
import json
import sys
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from nicegui import ui
from PIL import Image

from rulz_optimizer import caption_check, dataset_scan, marks, runs
from rulz_optimizer.ui import runs_page
from test_audit_2026_12_r2_ui_runs import row, write_run
from test_audit_2026_12_ui import env, find_runs, settle, wait_for  # noqa: F401


# ---------------------------------------------------------------------------------------------------------------------
# a run that was opened is not kept alive by the page's look
# ---------------------------------------------------------------------------------------------------------------------

def chart_options_of(h):
    (chart,) = h.els(ui.echart)
    return json.dumps(chart.options, sort_keys=True, default=str)


def test_opened_runs_are_not_kept_alive_and_the_look_keeps_one_listener(env):
    base = env.tmp / 'runs'
    base.mkdir()
    names = [f'r{i}' for i in range(5)]
    for name in names:
        write_run(base, name, [row(100 * k, 40 + k) for k in range(1, 10)])
    refs = []
    real = runs.load_run

    def load(path):
        run = real(path)
        refs.append(weakref.ref(run))
        return run

    env.monkeypatch.setattr(runs, 'load_run', load)

    async def open_one(h, select, name):
        select.set_value(str(base / name))
        await wait_for(lambda: h.state.run is not None and h.state.run.path.name == name, what=f'run {name}')
        await settle(0.1)

    async def scenario(h):
        look = h.state.look
        before = len(look._listeners)
        select = await find_runs(h, base)
        for name in names + [names[-1]]:  # the last one twice: the same run opened again
            await open_one(h, select, name)
            assert len(look._listeners) == before + 1
        gc.collect()
        gc.collect()
        assert sum(r() is not None for r in refs) <= 1
        # a look change still recolours the chart that is shown
        shown_before = chart_options_of(h)
        look.set(not look.light, save=False)
        assert chart_options_of(h) != shown_before
        # no run shown: the listener is gone, and a look change touches nothing
        await open_one_none(h, select)
        assert len(look._listeners) == before
        look.set(not look.light, save=False)

    async def open_one_none(h, select):
        select.set_value(None)
        await wait_for(lambda: h.state.run is None and not h.els(ui.echart), what='no run')

    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# the first scan checks the captions once
# ---------------------------------------------------------------------------------------------------------------------

def test_the_first_scan_checks_the_captions_once_and_shows_the_issues(env):
    calls = []
    real = caption_check.check_captions

    def counted(scan, trigger=None):
        calls.append(trigger)
        return real(scan, trigger)

    env.monkeypatch.setattr(caption_check, 'check_captions', counted)
    ds = env.tmp / 'myphotos'
    ds.mkdir()
    Image.new('RGB', (32, 40), 'red').save(ds / 'one.png')
    (ds / 'one.txt').write_text('portrait', encoding='utf-8')

    async def scenario(h):
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.scan is not None, what='the scan')
        await wait_for(lambda: any('too short' in text for text in h.labels('recommend')), what='the caption issues')
        await settle(0.3)
        assert len(calls) == 1

    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# a status that was parsed already is not read again for the mark key
# ---------------------------------------------------------------------------------------------------------------------

def test_load_mark_info_does_not_read_status_json_when_it_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    folder = write_run(tmp_path, 'a', status={'run_id': 'abc-1', 'started': 5.0})
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    reads = []
    real = marks.run_id_of

    def counted(path):
        reads.append(path)
        return real(path)

    monkeypatch.setattr(marks, 'run_id_of', counted)
    key, mark, started, legacy = runs_page.load_mark_info(folder, status)
    assert (key, started, legacy) == ('abc-1', 5.0, None)
    assert reads == []
    assert key == real(folder)


@pytest.mark.parametrize('status', [None, {}])
def test_load_mark_info_reads_the_file_when_there_is_no_status(tmp_path, monkeypatch, status):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    folder = write_run(tmp_path, 'a', status={'run_id': 'abc-1'})
    assert runs_page.load_mark_info(folder, status)[0] == 'abc-1'


@pytest.mark.parametrize('run_id', [True, '  ', None])
def test_load_mark_info_uses_the_folder_key_without_a_usable_run_id(tmp_path, monkeypatch, run_id):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    folder = write_run(tmp_path, 'a', status={'run_id': run_id, 'done': True})
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    key = runs_page.load_mark_info(folder, status)[0]
    assert key == runs_page.load_mark_info(folder, None)[0]
    assert key.startswith(marks.FOLDER_PREFIX)


# ---------------------------------------------------------------------------------------------------------------------
# dataset_scan.scan: no trigger argument any more
# ---------------------------------------------------------------------------------------------------------------------

def test_scan_takes_the_caption_extension_by_keyword_only(tmp_path):
    Image.new('RGB', (32, 40), 'red').save(tmp_path / 'one.png')
    (tmp_path / 'one.cap').write_text('a portrait of a woman', encoding='utf-8')
    assert dataset_scan.scan([tmp_path], caption_ext='.cap').images[0].caption == 'a portrait of a woman'
    with pytest.raises(TypeError):
        dataset_scan.scan([tmp_path], 'ohwx')


def test_a_run_whose_page_fails_half_way_leaves_no_listener(env):
    base = env.tmp / 'runs'
    base.mkdir()
    write_run(base, 'bad', [row(100 * k, 40 + k) for k in range(1, 5)])

    def boom(run):
        raise RuntimeError('half-way')

    async def scenario(h):
        before = len(h.state.look._listeners)
        select = await find_runs(h, base)
        added = []
        real = h.state.look.on_change
        env.monkeypatch.setattr(h.state.look, 'on_change', lambda fn: added.append(1) or real(fn))
        env.monkeypatch.setattr(runs, 'best_points', boom)
        select.set_value(str(base / 'bad'))
        await wait_for(lambda: any('Could not read this run' in t for t in h.labels('runs')), what='the error')
        assert added and len(h.state.look._listeners) == before

    env(scenario)
