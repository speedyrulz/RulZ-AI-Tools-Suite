"""Second speed audit 2026-12: run folders found and train.log read faster with the same result, JPEGs decoded small and
unchanged images not decoded again by a dataset scan, the knowledge read before the first page asks for it."""
import re
import threading
from pathlib import Path

import pytest
from PIL import Image

from rulz_optimizer import advisor, dataset_scan, main, runs
from rulz_optimizer.ui import common

TRAINER = Path(__file__).resolve().parents[2] / 'RulzTrainer'


def make_run(folder, second='status.json'):
    folder.mkdir(parents=True)
    (folder / 'config.yaml').write_text('job_name: x\n', encoding='utf-8')
    (folder / second).write_text('{}', encoding='utf-8')
    return folder


def picture(path, size=(1200, 900), flip=False, **save):
    im = Image.linear_gradient('L').resize(size).convert('RGB')
    im.paste((250, 20, 20), (0, 0, size[0] // 3, size[1] // 2))
    if flip:
        im = im.rotate(180)
    im.save(path, **save)
    return path


@pytest.fixture(autouse=True)
def forget_images():
    dataset_scan._measured.clear()
    yield
    dataset_scan._measured.clear()


# --------------------------------------------------------------------------------------------------- run folders

def test_find_runs_lists_each_run_once_the_root_itself_first(tmp_path):
    a, b = make_run(tmp_path / 'a'), make_run(tmp_path / 'b', 'likeness.jsonl')
    (tmp_path / 'c').mkdir()
    (tmp_path / 'c' / 'config.yaml').write_text('', encoding='utf-8')  # no status and no probes: not a run
    make_run(tmp_path / 'c' / 'deep')  # two levels down
    found = runs.find_runs([a, str(tmp_path), tmp_path, tmp_path / 'missing'])
    assert found[0] == a and sorted(found) == [a, b] and all(isinstance(p, Path) for p in found)


def test_a_link_that_cannot_be_followed_does_not_hide_the_runs(tmp_path):
    run = make_run(tmp_path / 'a')
    try:
        (tmp_path / 'loop').symlink_to(tmp_path / 'loop')
    except OSError:
        pytest.skip('links cannot be made here')
    assert runs.find_runs([tmp_path]) == [run]


# ----------------------------------------------------------------------------------------------------- train.log

def test_train_log_lines_are_still_told_apart(tmp_path):
    run = make_run(tmp_path / 'r')
    (run / 'train.log').write_text('\n'.join([
        'INFO step 10/100 loss 0.5 avg 0.5 lr 1e-4',
        '2026 [row_b] step 20/100 loss nan avg 0.5 lr 1e-4',
        'WARNING Step 5 is odd', 'WARNINGS are not one', 'xERROR no', 'a loss of ERROR words',
        'torch.OutOfMemoryError: x', 'CUDA Out Of Memory', 'memory is fine',
        'Resumed training state from C:/a b/state at step 10', 'WARNING Step 40 later',
        'INFO step 40/100 loss 0.3 avg 0.5 lr 2e-4', 'WARNING Step 40 later']) + '\n', encoding='utf-8')
    got = runs.load_run(run)
    assert got.errors == ['WARNING Step 5 is odd', 'a loss of ERROR words', 'torch.OutOfMemoryError: x',
                          'CUDA Out Of Memory', 'WARNING Step 40 later']
    assert got.loss_series == [(10, 0.5), (40, 0.3)]  # the resume at step 10 dropped the row at 20


# ---------------------------------------------------------------------------------------------------- dataset scan

def test_an_unchanged_image_is_not_decoded_again_but_its_caption_is_read(tmp_path, monkeypatch):
    a, b = picture(tmp_path / 'a.jpg'), picture(tmp_path / 'b.png', flip=True)
    decoded = []
    real = dataset_scan._measure
    monkeypatch.setattr(dataset_scan, '_measure', lambda p: decoded.append(p.name) or real(p))
    first = dataset_scan.scan([tmp_path])
    assert sorted(decoded) == ['a.jpg', 'b.png'] and first.captioned == 0
    (tmp_path / 'a.txt').write_text('anna, a photo', encoding='utf-8')
    second = dataset_scan.scan([tmp_path])
    assert len(decoded) == 2 and second.captioned == 1 and second.images[0].caption == 'anna, a photo'
    picture(b, size=(640, 700))
    third = dataset_scan.scan([tmp_path])
    assert decoded[2:] == ['b.png'] and (third.images[1].width, third.images[1].height) == (640, 700)
    a.unlink()
    assert [i.path.name for i in dataset_scan.scan([tmp_path]).images] == ['b.png']


def test_a_broken_image_is_not_remembered(tmp_path):
    whole = picture(tmp_path / 'a.jpg').read_bytes()
    (tmp_path / 'a.jpg').write_bytes(whole[:len(whole) // 2])
    assert not dataset_scan.scan([tmp_path]).images and not dataset_scan._measured


def test_the_remembered_images_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_scan, 'KEEP_MEASURED', 2)
    for i in range(4):
        picture(tmp_path / f'{i}.png', size=(64 + i, 64))
    assert len(dataset_scan.scan([tmp_path]).images) == 4 and len(dataset_scan._measured) == 2


@pytest.mark.parametrize('orientation', [1, 3, 6, 8])
def test_a_jpeg_keeps_its_full_upright_size(tmp_path, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    path = picture(tmp_path / 'a.jpg', size=(3001, 2003), exif=exif)
    width, height, contrast, _hash = dataset_scan._measure(path)
    assert (width, height) == ((2003, 3001) if orientation in (6, 8) else (3001, 2003)) and contrast


@pytest.mark.parametrize('kind', ['TIFF', 'PNG', 'JPEG'])
def test_a_sideways_image_has_its_upright_size_whatever_the_format(tmp_path, kind):
    exif = Image.Exif()
    exif[0x0112] = 6
    path = picture(tmp_path / 'a.jpg', size=(1600, 1200), format=kind, exif=exif)
    assert dataset_scan._measure(path)[:2] == (1200, 1600)


def test_a_jpeg_copy_of_a_png_is_still_a_duplicate(tmp_path):
    a, b = picture(tmp_path / 'a.png', size=(2400, 1800)), picture(tmp_path / 'b.jpg', size=(2400, 1800), quality=80)
    picture(tmp_path / 'c.jpg', size=(2400, 1800), flip=True)
    assert dataset_scan.scan([tmp_path]).duplicates == [(a, b)]


# -------------------------------------------------------------------------------------------------------- start-up

def test_the_knowledge_and_the_ai_programs_are_read_ahead_in_a_thread(monkeypatch):
    done, seen = threading.Event(), []
    monkeypatch.setattr(main, 'READ_AHEAD_SECONDS', 0)
    monkeypatch.setattr(common, 'get_knowledge', lambda: seen.append(threading.current_thread()))
    monkeypatch.setattr(advisor, 'available', lambda: (seen.append(threading.current_thread()), done.set()))
    main._read_ahead()
    assert done.wait(5) and len(seen) == 2 and threading.main_thread() not in seen


# ----------------------------------------------------------------------------------- the trainer's saved dataset check

@pytest.mark.skipif(not (TRAINER / 'rulztrainer' / 'datacheck.py').is_file(), reason='no RulZ AI Trainer beside the app')
def test_reading_the_saved_dataset_check_needs_no_torch():
    """PyTorch alone takes seconds to load: nothing load_report imports may name it at its top."""
    todo, seen = ['datacheck'], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        text = (TRAINER / 'rulztrainer' / f'{name}.py').read_text(encoding='utf-8')
        assert not re.search(r'^(?:import|from) (?:torch|safetensors)', text, re.M), name
        todo += re.findall(r'^from \.(\w+) import', text, re.M)
    text = (TRAINER / 'rulztrainer' / 'datacheck.py').read_text(encoding='utf-8')
    body = text.split('def list_images(', 1)[1].split('\ndef ', 1)[0]
    assert ' import ' not in body and 'pictures' in seen
