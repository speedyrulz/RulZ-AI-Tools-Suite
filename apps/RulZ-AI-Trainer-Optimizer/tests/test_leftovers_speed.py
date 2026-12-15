"""The faster pages of 0.33.2: the AI helper lookup is remembered, the Knowledge tab is built when it is first opened,
and the image grids get small copies while the full-size file stays one click away."""
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from nicegui import ui
from PIL import Image

from rulz_optimizer import advisor, thumbs
from rulz_optimizer.ui import common, knowledge_page, runs_page
from test_audit_2026_12_ui import env, settle  # noqa: F401 (env is a fixture)


# ---------------------------------------------------------------------------------------------------------------------
# advisor.available()
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def lookups(monkeypatch):
    seen = []

    def which(name):
        seen.append(name)
        return f'C:/bin/{name}.cmd' if name in which.installed else None
    which.installed = {'claude'}
    monkeypatch.setattr(advisor.shutil, 'which', which)
    seen_by = type('Lookups', (), {'calls': seen, 'which': which})
    return seen_by


def test_available_is_remembered(lookups):
    first = advisor.available()
    first['claude'] = None  # a caller's change must not reach the next caller
    assert advisor.available()['claude'] == Path('C:/bin/claude.cmd')
    assert len(lookups.calls) == len(advisor.PROVIDERS)


def test_available_looks_again_after_a_while(lookups, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(advisor.time, 'monotonic', lambda: now[0])
    assert advisor.available()['codex'] is None
    lookups.which.installed.add('codex')
    now[0] += advisor.AVAILABLE_SECONDS - 1
    assert advisor.available()['codex'] is None
    now[0] += 2
    assert advisor.available()['codex'] == Path('C:/bin/codex.cmd')


def test_available_looks_again_when_path_changes(lookups, monkeypatch, tmp_path):
    advisor.available()
    lookups.which.installed.add('codex')
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ.get('PATH', ''))
    assert advisor.available()['codex'] is not None


# ---------------------------------------------------------------------------------------------------------------------
# The Knowledge tab
# ---------------------------------------------------------------------------------------------------------------------

def test_knowledge_tab_is_built_once_when_first_opened(env):
    built = []
    real = knowledge_page.build
    env.monkeypatch.setattr(knowledge_page, 'build', lambda state: (built.append(1), real(state)))

    async def scenario(h):
        assert built == [] and h.labels('knowledge') == []
        h.state.goto('runs')
        assert built == []
        h.state.goto('knowledge')  # the same value change as a click on the tab
        assert built == [1]
        assert 'Knowledge base' in h.labels('knowledge')
        assert 'Knowledge base' not in h.labels('runs')
        h.state.goto('settings')
        h.state.goto('knowledge')
        assert built == [1]
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def no_old_thumbs():
    thumbs._made.clear()
    yield
    thumbs._made.clear()


def noise(path, size=(800, 1200), mode='RGB', **save):
    im = Image.effect_noise(size, 80).convert(mode)
    im.save(path, **save)
    return path


def opened(data):
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def test_thumbnail_is_small_and_remembered(tmp_path, monkeypatch):
    path = noise(tmp_path / 'a.png')
    data = thumbs.thumbnail(path)
    assert opened(data).size == (200, 300) and len(data) < path.stat().st_size / 10
    monkeypatch.setattr(thumbs, '_make', lambda p: pytest.fail('made twice'))
    assert thumbs.thumbnail(path) is data
    assert [p.name for p in tmp_path.iterdir()] == ['a.png']  # nothing written next to the image


def test_thumbnail_follows_a_changed_file(tmp_path):
    path = tmp_path / 'a.bmp'  # unpacked: the same size in any colour
    Image.new('RGB', (800, 1200), 'red').save(path)
    assert opened(thumbs.thumbnail(path)).convert('RGB').getpixel((50, 50))[0] > 200
    red = path.stat()
    Image.new('RGB', (800, 1200), 'blue').save(path)
    assert path.stat().st_size == red.st_size  # only the time tells them apart
    os.utime(path, ns=(red.st_mtime_ns + 10**9, red.st_mtime_ns + 10**9))
    blue = path.stat()
    assert opened(thumbs.thumbnail(path)).convert('RGB').getpixel((50, 50))[2] > 200
    Image.new('RGB', (900, 1200), 'lime').save(path)
    os.utime(path, ns=(blue.st_mtime_ns, blue.st_mtime_ns))  # only the size tells them apart
    assert opened(thumbs.thumbnail(path)).convert('RGB').getpixel((50, 50))[1] > 200


def test_file_replaced_while_it_is_read_is_not_remembered(tmp_path, monkeypatch):
    path = noise(tmp_path / 'a.png')
    real = thumbs._make

    def replaced(p):
        data = real(p)
        os.utime(p, (5, 5))
        return data
    monkeypatch.setattr(thumbs, '_make', replaced)
    assert thumbs.thumbnail(path) is not None and not thumbs._made


def test_thumbnail_keeps_transparency_and_rotation(tmp_path):
    clear = tmp_path / 'clear.png'
    Image.new('RGBA', (800, 1200), (255, 0, 0, 0)).save(clear)
    assert opened(thumbs.thumbnail(clear)).convert('RGBA').getpixel((10, 10))[3] == 0
    keyed = tmp_path / 'keyed.png'  # one see-through colour, no alpha channel
    Image.new('RGB', (800, 1200), (255, 0, 0)).save(keyed, transparency=(255, 0, 0))
    assert opened(thumbs.thumbnail(keyed)).convert('RGBA').getpixel((10, 10))[3] == 0
    turned = tmp_path / 'turned.jpg'
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned by a quarter
    Image.new('RGB', (1200, 800), 'red').save(turned, exif=exif)
    assert opened(thumbs.thumbnail(turned)).size == (200, 300)


def test_original_is_used_when_no_thumbnail_fits(tmp_path):
    small = noise(tmp_path / 'small.png', (100, 150))
    deep = tmp_path / 'deep.png'
    Image.new('I;16', (800, 1200), 40000).save(deep)
    moving = tmp_path / 'moving.gif'
    Image.new('RGB', (400, 400), 'red').save(moving, save_all=True, append_images=[Image.new('RGB', (400, 400), 'blue')])
    grey = noise(tmp_path / 'grey.png', mode='L', icc_profile=b'g' * 500)
    heavy = noise(tmp_path / 'heavy.png', icc_profile=b'h' * (thumbs.MAX_PROFILE + 1))
    for path in (small, deep, moving, grey, heavy, tmp_path / 'gone.png'):
        assert thumbs.thumbnail(path) is None, path.name


def test_half_written_image_is_tried_again(tmp_path):
    whole = noise(tmp_path / 'whole.png').read_bytes()
    path = tmp_path / 'a.png'
    path.write_bytes(whole[:len(whole) // 2])
    assert thumbs.thumbnail(path) is None and not thumbs._made
    path.write_bytes(whole)
    assert thumbs.thumbnail(path) is not None


def test_thumbnails_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(thumbs, 'KEEP', 3)
    paths = [noise(tmp_path / f'{i}.png', (400, 400)) for i in range(5)]
    for path in paths:
        thumbs.thumbnail(path)
    assert [Path(k[0]).name for k in thumbs._made] == ['2.png', '3.png', '4.png']


def test_route_serves_both_sizes_and_stays_inside_the_run(tmp_path, monkeypatch):
    app = FastAPI()  # its own server: NiceGUI's app keeps its routes for the other tests
    monkeypatch.setattr(common, 'app', app)
    monkeypatch.setattr(common, '_routes_done', False)
    common.register_routes()
    run = tmp_path / 'run'
    run.mkdir()
    path = noise(run / 'a #1.png')
    noise(tmp_path / 'secret.png')
    broken = run / 'broken.png'
    broken.write_bytes(b'not an image')
    url = common.probe_url(run, path)
    client = TestClient(app)
    full, small = client.get(url), client.get(common.thumb_url(url))
    assert full.content == path.read_bytes() and full.headers['content-type'] == 'image/png'
    assert small.headers['content-type'] == 'image/webp' and opened(small.content).size == (200, 300)
    assert client.get(common.thumb_url(common.probe_url(run, broken))).content == b'not an image'
    token = common.run_token(run)
    assert client.get(f'/run-file/{token}/..%2Fsecret.png?thumb=1').status_code == 404
    assert client.get('/run-file/nope/a.png?thumb=1').status_code == 404


def test_grid_shows_the_small_copy_and_enlarges_the_original(env, tmp_path):
    class Run:
        path = tmp_path / 'run'
    Run.path.mkdir()
    img = noise(Run.path / 'a.png')
    full = common.probe_url(Run.path, img)
    zoomed = []
    env.monkeypatch.setattr(runs_page, '_zoom', lambda url, name='': zoomed.append(url))

    def page():
        runs_page.probe_images(Run, [img])

    async def scenario(h):
        [el] = [e for e in h.els(ui.element) if e.tag == 'img']
        assert el.props['src'] == full + '?thumb=1'
        h.click(el)
        await settle(0.1)
        assert zoomed == [full]
    env(scenario, root=page)
