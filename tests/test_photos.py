"""The photos behind the "memorized" finding (photos.py, ui/photos_section.py). Made-up runs in the shape RulZ AI
Trainer writes: likeness.jsonl rows with copy / copy_of (the photo's path) / copy_baseline, status.json
near_duplicates (file names, the first few and a count) and per_image_loss.json keyed "path" or "path#crop"."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui
from PIL import Image

from rulz_optimizer import advisor, diagnose, people, photos, runs, settings
from rulz_optimizer.ui import photos_section
from test_audit_2026_12_ui import env, wait_for  # noqa: F401 (env is a fixture)


@pytest.fixture(autouse=True)
def own_config(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    settings.reset()
    yield
    settings.reset()


def picture(path: Path, size=(40, 30), colour='red') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, colour).save(path)
    return path


def row(step, copy, photo, racer=None, baseline=0.3):
    out = {'step': step, 'combined_norm_ema': 50.0, 'face_norm': 50.0, 'body_norm': 50.0, 'copy': copy,
           'copy_of': str(photo), 'copy_baseline': baseline}
    if racer:
        out['racer'] = racer
    return out


def write_run(base: Path, datasets, rows, *, name='runA', status=None, loss=None, race=None) -> Path:
    path = base / name
    path.mkdir(parents=True)
    paths = ''.join(f'- path: {json.dumps(str(d))}\n' for d in datasets)
    (path / 'config.yaml').write_text(f'job_name: {name}\nmodel_arch: krea2\ndatasets:\n{paths}', encoding='utf-8')
    (path / 'status.json').write_text(json.dumps({'done': True, **(status or {})}), encoding='utf-8')
    (path / 'likeness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    if loss is not None:
        (path / 'per_image_loss.json').write_text(json.dumps({'epoch': 3, 'images': loss}), encoding='utf-8')
    if race is not None:
        (path / 'race.json').write_text(json.dumps(race), encoding='utf-8')
    return path


def report_of(path):
    return photos.build(runs.load_run(path))


def look(path, known=(), picked=None):
    report = report_of(path)
    return report, photos.locate(report, list(known), picked or {})


def test_counts_probes_above_the_limit_never_step_0(tmp_path):
    ds = tmp_path / 'anna'
    a, b = ds / 'a.jpg', ds / 'b.jpg'
    path = write_run(tmp_path, [ds], [row(0, 0.99, a), row(100, 0.7, a), row(200, 0.5, a), row(300, 0.8, b),
                                      row(400, 0.75, a), row(500, 0.9, '')])
    report = report_of(path)
    assert [(p.name, p.steps, p.dataset) for p in report.photos] == [('a.jpg', [100, 400], 'anna'),
                                                                    ('b.jpg', [300], 'anna')]
    assert (report.over, report.unnamed, report.measured, report.pairs, report.loss) == (4, 1, True, 'absent', 'absent')


def test_a_race_names_the_winners_rows_only(tmp_path):
    a, b = tmp_path / 'd' / 'a.jpg', tmp_path / 'd' / 'b.jpg'
    rows = [row(100, 0.8, a, 'x'), row(100, 0.8, b, 'y'), row(200, 0.8, b, 'y')]
    path = write_run(tmp_path, [a.parent], rows, race={'winner': 'y', 'names': ['x', 'y']}, loss={})
    report = report_of(path)
    assert [(p.racer, p.name, p.steps) for p in report.photos] == [('y', 'b.jpg', [100, 200])]
    assert report.loss == 'race'
    path = write_run(tmp_path, [a.parent], rows, name='open', race={'names': ['x', 'y']})
    assert [(p.racer, p.name) for p in report_of(path).photos] == [('x', 'a.jpg'), ('y', 'b.jpg')]


def test_near_duplicates_and_loss_results(tmp_path):
    ds = tmp_path / 'anna'
    a = ds / 'a.jpg'
    status = {'near_duplicates': {'limit': 0.6, 'count': 5, 'pairs': [['c.jpg', 'a.jpg', 0.83], 'junk']}}
    loss = {str(a): {'key': str(a), 'verdict': 'easy', 'history': [1.0, 0.82]},
            f'{a}#face_crop': {'verdict': 'new', 'history': []},
            str(ds / 'other.jpg'): {'verdict': 'stuck', 'history': [2.0]}, 'bad': 3}
    report = report_of(write_run(tmp_path, [ds], [row(100, 0.8, a)], status=status, loss=loss))
    (photo,) = report.photos
    assert photo.partners == [('c.jpg', 0.83)]
    assert (report.pairs, report.listed, report.count, report.loss) == ('partial', 1, 5, 'ok')
    assert photo.loss == [
        'Loss watch: low loss and still going down (recent loss 0.82 times what is usual at the same noise level).',
        'Loss watch, face crop: not judged yet.']


@pytest.mark.parametrize('text', ['\\\\nas\\share\\anna', '//nas/share/anna', '\\\\.\\C:\\anna', '\\\\?\\C:\\anna',
                                  '\\??\\C:\\anna', 'datasets/anna', 'anna', '', '/data/../etc', 'C:anna', 'a\0b'])
def test_unsafe_paths_are_refused_by_their_text(text):
    assert photos.unsafe(text, windows=False) and photos.unsafe(text, windows=True)


def test_full_paths_are_allowed_and_mapped_drives_are_not(monkeypatch):
    assert not photos.unsafe('/data/anna', windows=False)
    assert photos.unsafe('C:\\sets\\anna', windows=False)
    monkeypatch.setattr(photos, '_drive_is_remote', lambda letter: letter == 'Z')
    assert not photos.unsafe('C:\\sets\\anna', windows=True)
    assert photos.unsafe('Z:\\sets\\anna', windows=True) == photos.REFUSED_NETWORK
    assert photos.unsafe('\\sets\\anna', windows=True)


def test_an_unsafe_folder_is_never_touched(tmp_path, monkeypatch):
    path = write_run(tmp_path, ['\\\\nas\\share\\anna', '//nas/share/anna'],
                     [row(100, 0.8, '//nas/share/anna/a.jpg')])
    run = runs.load_run(path)

    def touched(self, *a, **k):
        raise AssertionError(f'touched {self}')

    report = photos.build(run)
    monkeypatch.setattr(Path, 'resolve', touched)
    monkeypatch.setattr(Path, 'is_dir', touched)
    monkeypatch.setattr(os, 'walk', touched)
    assert [f.state for f in photos.locate(report, ['//nas/x/anna'], {'anna': '\\\\nas\\anna'})] == ['no_folder']


def test_found_in_the_runs_own_folder_also_in_a_subfolder(tmp_path):
    ds = tmp_path / 'anna'
    a = picture(ds / 'pose' / 'a.jpg')
    report, (found,) = look(write_run(tmp_path, [ds], [row(100, 0.8, a)]), [str(tmp_path)])
    assert report.photos[0].dataset == 'anna'
    assert (found.state, found.path, found.folder) == ('found', a.resolve(), ds.resolve())


@pytest.mark.parametrize('remote', ['/workspace/rulz/datasets/anna_1a2b3c4d', 'datasets/anna_1a2b3c4d',
                                    'D:\\rented\\datasets\\anna'])
def test_a_vast_run_is_found_in_a_known_folder_of_the_same_name(tmp_path, remote):
    local = tmp_path / 'sets' / 'anna'
    picture(local / 'a.jpg')
    other = tmp_path / 'sets' / 'bob'
    picture(other / 'a.jpg')
    path = write_run(tmp_path, [remote], [row(100, 0.8, remote + '/a.jpg')])
    report, (found,) = look(path, [str(other), str(local)])
    assert report.photos[0].dataset == 'anna'
    assert (found.state, found.folder) == ('found', local.resolve())
    assert [f.state for f in look(path, [str(other)])[1]] == ['no_folder']  # never another dataset's same file name
    assert [f.state for f in look(path, [], {'anna': str(other)})[1]] == ['found']  # the user's own pick
    second = tmp_path / 'more' / 'anna'
    picture(second / 'a.jpg')
    assert [f.state for f in look(path, [str(local), str(second)])[1]] == ['twice']


def test_twice_missing_and_two_datasets_of_one_name(tmp_path):
    ds = tmp_path / 'anna'
    a = picture(ds / 'a.jpg')
    picture(ds / 'sub' / 'a.jpg')
    assert [f.state for f in look(write_run(tmp_path, [ds], [row(100, 0.8, a)]), [str(ds)])[1]] == ['twice']
    saved = tmp_path / 'copy' / 'anna'
    picture(saved / 'gone.jpg')
    path = write_run(tmp_path, [ds], [row(100, 0.8, ds / 'gone.jpg')], name='gone')
    assert [f.state for f in look(path, [str(ds), str(saved)])[1]] == ['not_found']  # the run's own folder is here
    path = write_run(tmp_path, ['datasets/anna', 'datasets/anna_1a2b3c4d'],
                     [row(100, 0.8, 'datasets/anna/a.jpg')], name='two')
    assert [f.state for f in look(path, [str(saved.parent / 'anna')], {'anna': str(ds)})[1]] == ['no_folder']


def test_a_date_suffix_is_part_of_the_name(tmp_path):
    other = tmp_path / 'sets' / 'shoot_20240101'
    picture(other / 'a.jpg')
    remote = '/workspace/datasets/shoot_20250505'
    path = write_run(tmp_path, [remote], [row(100, 0.8, remote + '/a.jpg')])
    report, (found,) = look(path, [str(other)], {'shoot_20240101': str(other)})
    assert (report.photos[0].dataset, found.state) == ('shoot_20250505', 'no_folder')
    assert photos.dataset_name(str(tmp_path / 'sets' / 'anna_1a2b3c4d')) == 'anna_1a2b3c4d'  # not a pushed folder


def test_the_runs_own_folder_needs_to_be_scanned_saved_or_given(tmp_path, monkeypatch):
    ds = tmp_path / 'private' / 'anna'
    a = picture(ds / 'a.jpg')
    named = tmp_path / 'sets' / 'anna'
    picture(named / 'a.jpg')
    path = write_run(tmp_path, [tmp_path / 'private'], [row(100, 0.8, a)])
    walked = []
    real = os.walk
    monkeypatch.setattr(os, 'walk', lambda top, **k: walked.append(Path(top)) or real(top, **k))
    assert [f.state for f in look(path, [str(named)])[1]] == ['unlisted']
    assert walked == []
    assert [f.state for f in look(path, [str(tmp_path / 'private')])[1]] == ['found']
    assert [f.state for f in look(path, [], {'private': str(ds)})[1]] == ['found']


@pytest.mark.parametrize('name', ['dataset', '10_images', 'img'])
def test_a_common_folder_name_never_matches_another_persons_folder(tmp_path, name):
    local = tmp_path / 'people' / 'bob' / name
    picture(local / '1.jpg')
    remote = f'datasets/{name}'
    first = write_run(tmp_path, [remote], [row(100, 0.8, remote + '/1.jpg')])
    report, (found,) = look(first, [str(local)])
    assert found.state == 'common'
    key = report.photos[0].key
    assert [f.state for f in look(first, [], {key: str(local)})[1]] == ['found']
    second = write_run(tmp_path, [remote], [row(100, 0.8, remote + '/1.jpg')], name='runB')
    assert [f.state for f in look(second, [str(local)], {key: str(local), name: str(local)})[1]] == ['common']


@pytest.mark.parametrize('name', ['woman', 'man', '10_woman', '1_person woman', 'dataset1', 'images (2)', 'dataset_2',
                                  'girl', 'boy', 'person', 'people', '[img]-03', 'New folder (3)', '10_ohwx woman',
                                  'dataset_v2', '2024-05-01', '10_portraits', 'closeups', 'woman_portraits', 'selfies', 'close-ups',
                                  'half body', 'bodyshots', 'outfits'])
def test_class_style_and_numbered_names_are_common(name):
    assert photos.common_name(name)


@pytest.mark.parametrize('name', ['anna', 'anna_v2', '10_anna woman', 'anna (2)', 'dataset_anna', 'anna2'])
def test_a_real_name_is_not_common(name):
    assert not photos.common_name(name)


def test_a_class_name_never_matches_another_persons_folder(tmp_path):
    local = tmp_path / 'bob' / '10_woman'
    picture(local / '1.jpg')
    path = write_run(tmp_path, ['datasets/10_woman'], [row(100, 0.8, 'datasets/10_woman/1.jpg')])
    assert [f.state for f in look(path, [str(local)])[1]] == ['common']


def test_two_datasets_of_one_name_give_the_true_reason_when_the_path_says_which(tmp_path):
    first, second = tmp_path / 'p' / 'anna', tmp_path / 'q' / 'anna'
    a = picture(first / 'a.jpg')
    picture(second / 'a.jpg')
    path = write_run(tmp_path, [first, second], [row(100, 0.8, a)])
    assert [f.state for f in look(path, [])[1]] == ['unlisted']
    assert [f.state for f in look(path, [str(second)])[1]] == ['unlisted']  # never the other dataset's folder
    a.unlink()
    assert [f.state for f in look(path, [str(first), str(second)])[1]] == ['not_found']
    first.rmdir()  # deleted or moved: the path still says which one it was
    assert [f.state for f in look(path, [str(second)])[1]] == ['no_folder']


def test_two_datasets_of_one_name_stay_shared_when_the_path_names_neither(tmp_path):
    first, second = tmp_path / 'p' / 'anna', tmp_path / 'q' / 'anna'
    picture(first / 'a.jpg')
    picture(second / 'b.jpg')
    path = write_run(tmp_path, [first, second], [row(100, 0.8, '/workspace/datasets/anna/a.jpg')])
    report, (found,) = look(path, [])
    assert (report.photos[0].own, found.state) == ([str(first), str(second)], 'shared')


def trainer(root: Path) -> Path:
    (root / 'rulztrainer').mkdir(parents=True)
    (root / 'rulztrainer' / 'config.py').write_text('', encoding='utf-8')
    return root


@pytest.mark.parametrize('written', ['datasets/anna', 'datasets\\anna', './datasets/anna'])
def test_a_local_runs_relative_folder_is_read_from_its_trainer(tmp_path, written):
    root = trainer(tmp_path / 'trainer')
    own = root / 'datasets' / 'anna'
    a = picture(own / 'a.jpg')
    other = tmp_path / 'sets' / 'anna'
    picture(other / 'a.jpg', colour='blue')
    path = write_run(root / 'output', [written], [row(100, 0.8, written + '/a.jpg')])
    assert [f.state for f in look(path, [str(other)])[1]] == ['unlisted']
    (found,) = look(path, [str(other), str(root / 'datasets')])[1]
    assert (found.state, found.path, found.folder) == ('found', a.resolve(), own.resolve())


def test_a_relative_folder_is_never_read_from_the_current_directory_or_through_dots(tmp_path, monkeypatch):
    here = tmp_path / 'cwd'
    picture(here / 'datasets' / 'anna' / 'a.jpg')
    monkeypatch.chdir(here)
    loose = write_run(tmp_path / 'elsewhere' / 'output', ['datasets/anna'], [row(100, 0.8, 'datasets/anna/a.jpg')])
    report, (found,) = look(loose, [str(here)])  # the folder under the current directory is not the run's
    assert (report.root, found.state, found.unplaced) == (None, 'no_folder', True)
    root = trainer(tmp_path / 'trainer')
    picture(tmp_path / 'private' / 'a.jpg')
    path = write_run(root / 'output', ['../private'], [row(100, 0.8, '../private/a.jpg')])
    (found,) = look(path, [str(tmp_path)])[1]
    assert (found.state != 'found', found.path) == (True, None)


def test_a_known_trainer_folder_without_the_dataset_says_it_is_not_here(tmp_path):
    root = trainer(tmp_path / 'trainer')
    path = write_run(root / 'output' / 'sub', ['datasets/anna'], [row(100, 0.8, 'datasets/anna/a.jpg')])
    (found,) = look(path, [])[1]
    assert (found.state, found.unplaced) == ('no_folder', False)


@pytest.mark.parametrize('spoil', ['twice', 'outside'])
def test_the_given_folder_is_used_when_the_runs_own_cannot_tell(tmp_path, spoil):
    ds = tmp_path / 'own' / 'anna'
    if spoil == 'twice':
        picture(ds / 'p' / 'a.jpg')
        picture(ds / 'q' / 'a.jpg')
    else:
        ds.mkdir(parents=True)
        try:
            (ds / 'a.jpg').symlink_to(picture(tmp_path / 'else' / 'a.jpg'))
        except OSError:
            pytest.skip('no links here')
    clean = tmp_path / 'clean' / 'anna'
    picture(clean / 'a.jpg')
    path = write_run(tmp_path, [ds], [row(100, 0.8, ds / 'a.jpg')])
    (found,) = look(path, [str(ds)], {'anna': str(clean)})[1]
    assert (found.state, found.folder) == ('found', clean.resolve())
    (tmp_path / 'empty').mkdir()
    assert [f.state for f in look(path, [str(ds)], {'anna': str(tmp_path / 'empty')})[1]] == [spoil]


@pytest.mark.parametrize('score', [10 ** 400, float('nan'), -7])
def test_a_score_that_is_no_match_value_is_left_out(tmp_path, score):
    a = tmp_path / 'anna' / 'a.jpg'
    status = {'near_duplicates': {'count': 1, 'pairs': [['a.jpg', 'b.jpg', score]]}}
    report = report_of(write_run(tmp_path, [a.parent], [row(100, 0.8, a)], status=status))
    assert report.photos[0].partners == [('b.jpg', None)]


def test_a_link_out_of_the_folder_is_refused(tmp_path):
    ds = tmp_path / 'anna'
    ds.mkdir()
    outside = picture(tmp_path / 'private' / 'a.jpg')
    try:
        (ds / 'a.jpg').symlink_to(outside)
    except OSError:
        pytest.skip('no links here')
    path = write_run(tmp_path, [ds], [row(100, 0.8, ds / 'a.jpg')])
    assert [f.state for f in look(path, [str(ds)])[1]] == ['outside']


def test_only_known_ids_serve_a_small_copy_without_metadata(tmp_path):
    ds = tmp_path / 'anna'
    a = ds / 'a.jpg'
    ds.mkdir()
    exif = Image.Exif()
    exif[0x010E] = 'secret place'
    Image.new('RGB', (2000, 1500), 'red').save(a, exif=exif)
    served = photos.Served()
    key = served.add(a.resolve(), ds.resolve())
    data = photos.picture(key)
    assert data and b'secret place' not in data
    out = tmp_path / 'small.webp'
    out.write_bytes(data)
    with Image.open(out) as im:
        assert im.height == 300
    assert photos.picture('nope') is None
    served.drop()
    assert photos.picture(key) is None and a.is_file()


def test_the_picked_folder_is_kept_and_odd_entries_are_dropped(tmp_path):
    ds = tmp_path / 'anna'
    ds.mkdir()
    assert photos.keep_folder('anna', f'"{ds}"') == ''
    assert photos.picked_store.load() == {'anna': str(ds)}
    assert photos.keep_folder('bob', '//nas/bob') == photos.REFUSED_NETWORK
    assert photos.keep_folder('bob', str(tmp_path / 'none')) == 'That folder was not found.'
    file = settings.config_dir() / 'photo_folders.json'
    file.write_text(json.dumps({'a': 3, 'b': '//x/y', 'c': 'rel', 'anna': str(ds)}), encoding='utf-8')
    assert photos.picked_store.load() == {'anna': str(ds)}
    assert photos.keep_folder('anna', '') == ''
    assert photos.picked_store.load() == {}


def test_photo_names_do_not_reach_ask_ai(tmp_path):
    a = tmp_path / 'anna' / 'holiday_secret.jpg'
    status = {'near_duplicates': {'count': 1, 'pairs': [['holiday_secret.jpg', 'other_secret.jpg', 0.9]]}}
    run = runs.load_run(write_run(tmp_path, [a.parent], [row(100, 0.8, a)], status=status,
                                  loss={str(a): {'verdict': 'easy', 'history': [0.5]}}))
    findings = diagnose.detect(run)
    assert any(f.symptom == 'memorized' for f in findings)
    text = advisor.build_context(None, 'krea2', run=run, findings=findings)
    assert 'secret' not in text


# The page --------------------------------------------------------------------------------------------------------------

async def open_run(h, name='runA'):
    await wait_for(lambda: h.states and h.state.open_run is not None, what='the Runs tab')
    with h.user.client:
        await h.state.open_run(str(h.tmp / 'runs' / name))
    await wait_for(lambda: photos_section.TITLE in h.labels('runs'), what='the photo list')


def images(h):
    return [e for e in h.els(ui.element, None, 'runs') if e.tag == 'img' and e.props['src'].startswith('/run-photo/')]


@pytest.mark.parametrize('look_name', ['old', 'new'])
def test_the_list_sits_under_memorized_and_asks_for_the_folder_once(env, look_name):
    settings.get().ui = look_name
    local = env.tmp / 'here' / 'anna'
    picture(local / 'a.jpg')
    remote = '/workspace/datasets/anna'
    write_run(env.tmp / 'runs', [remote], [row(100, 0.8, remote + '/a.jpg')])

    async def scenario(h):
        await open_run(h)
        labels = h.labels('runs')
        memorized = next(i for i, t in enumerate(labels) if t.startswith('Copies training photos:'))
        assert labels.index(photos_section.TITLE) > memorized
        assert photos_section.NO_PICTURE['no_folder'] in labels
        assert 'Closest match in 1 probe above the copy limit: step 100.' in labels
        assert not images(h)
        field = h.field('Folder of dataset anna on this PC', ui.input, 'runs')
        field.set_value('//nas/anna')
        h.click(h.button('Use this folder', 'runs'))
        await wait_for(lambda: photos.REFUSED_NETWORK in h.labels('runs'), what='the refusal')
        field.set_value(str(local))
        h.click(h.button('Use this folder', 'runs'))
        await wait_for(lambda: images(h), what='the picture')
        (img,) = images(h)
        key = img.props['src'].rsplit('/', 1)[1]
        assert photos.picture(key)
        with h.user.client:
            await h.state.open_run('')
        assert photos.picture(key) is None

    env(scenario)


def test_a_common_folder_name_is_asked_for_each_run(env):
    local = env.tmp / 'here' / 'dataset'
    picture(local / 'a.jpg')
    write_run(env.tmp / 'runs', ['datasets/dataset'], [row(100, 0.8, 'datasets/dataset/a.jpg')])

    async def scenario(h):
        await open_run(h)
        assert photos_section.NO_PICTURE['common'] in h.labels('runs')
        assert photos_section.RUN_FOLDER_HINT in h.labels('runs')
        h.field('Folder of dataset dataset on this PC', ui.input, 'runs').set_value(str(local))
        h.click(h.button('Use this folder', 'runs'))
        await wait_for(lambda: images(h), what='the picture')
        assert list(photos.picked_store.load()) == [f'dataset @ {env.tmp / "runs" / "runA"}']

    env(scenario)


def test_no_probe_over_the_limit_is_said(env):
    write_run(env.tmp / 'runs', [], [dict(row(100, 0.2, 'x/a.jpg'), face_over=1.4)])

    async def scenario(h):
        await open_run(h)
        await wait_for(lambda: photos_section.NONE_OVER in h.labels('runs'), what='the line')

    env(scenario)


def test_an_unplaced_relative_folder_is_not_said_to_be_missing(env):
    write_run(env.tmp / 'runs', ['datasets/anna'], [row(100, 0.8, 'datasets/anna/a.jpg')])

    async def scenario(h):
        await open_run(h)
        assert photos_section.NO_PICTURE['unplaced'] in h.labels('runs')
        assert photos_section.NO_PICTURE['no_folder'] not in h.labels('runs')

    env(scenario)


def test_the_folders_of_saved_people_are_looked_in(tmp_path):
    folder = tmp_path / 'mine' / 'anna'
    photo = picture(folder / 'a.jpg')
    run = runs.load_run(write_run(tmp_path, ['datasets/anna'], [row(100, 0.8, 'datasets/anna/a.jpg')]))
    assert [f.state for f in photos_section._look_up(run, [])[1]] == ['no_folder']
    people.remember({'folders': [str(folder)], 'trigger': 'anna', 'model': 'krea2'})
    (found,) = photos_section._look_up(run, [])[1]
    assert (found.state, found.path) == ('found', photo)
